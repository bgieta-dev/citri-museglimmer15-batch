#!/usr/bin/env ruby
# Gate 1 before batched decode. Measures the parts of a batched round and the
# solo decode, and predicts the speedup of 4 and 2 lanes (gate1_model.rb).
# Prints one JSON object; progress goes to stderr. Times are in ms.
#
#   RUBYLIB=CORE/lib ruby tools/gate1.rb TARGET.gguf DRAFT.gguf > gate1.json
#
# Each configuration runs in a process of its own (CITRI_GATE_CHILD), since
# dropping dispatches applies when the schedules are recorded.
require 'json'
require 'rbconfig'
require_relative 'gate1_model'

module Gate1
  CAPACITY = 262_144
  CONTEXTS = [4000, 30_000, 100_000, 190_000].freeze
  ATTENTION = %w[muse_prompt_attention_short muse_prompt_attention_full_short].freeze
  VERIFY_WIDTHS = [4, 8, 16].freeze
  DECODE_WIDTHS = [16, 4, 8].freeze
  SEEDS = (1..4).freeze
  TEMPERATURES = [1.0, 0.0].freeze
  TOKENS = 256
  WARMUP = 10
  SAMPLES = 60
  RESULT = 'GATE1 '

  def self.run(target, draft)
    base = child('verify', target, draft)
    dropped = child('verify', target, draft, 'DROP' => ATTENTION.join(','))
    decode = child('decode', target, draft)
    fields = %w[v16_no_att a4 a8 d t1 y1 y4 y8 h].to_h { |name| [name, {}] }
    predicted = CONTEXTS.map(&:to_s).to_h do |c|
      fields['v16_no_att'][c] = dropped.fetch(c).fetch('16')
      fields['a4'][c] = base.fetch(c).fetch('4') - dropped.fetch(c).fetch('4')
      fields['a8'][c] = base.fetch(c).fetch('8') - dropped.fetch(c).fetch('8')
      decode.fetch(c).each { |name, value| fields.fetch(name)[c] = value }
      [c, predict(fields.to_h { |name, values| [name.to_sym, values.fetch(c)] })]
    end
    puts JSON.generate({capacity: CAPACITY, contexts: CONTEXTS, **fields, verify: base, verify_without_attention: dropped, predicted: predicted})
  end

  def self.child(mode, target, draft, env = {})
    env = {'CITRI_GATE_CHILD' => mode, 'DROP' => nil}.merge(env)
    out = IO.popen(env, [RbConfig.ruby, __FILE__, target, draft], &:read)
    line = out.lines.reverse.find { |l| l.start_with?(RESULT) }
    abort "#{mode} #{env['DROP']} failed" unless $?.success? && line
    JSON.parse(line.delete_prefix(RESULT))
  end
end

target_path, draft_path = ARGV
abort "usage: #{$0} TARGET.gguf DRAFT.gguf" unless target_path && draft_path
mode = ENV['CITRI_GATE_CHILD']
unless mode
  Gate1.run(target_path, draft_path)
  exit
end

require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/native'

module Gate1
  ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX
  GGUF, Vocab, Compute, MuseVerifier, MuseDraft, MuseDFlash, MuseSampling, DFlash2 =
    %i[GGUF Vocab Compute MuseVerifier MuseDraft MuseDFlash MuseSampling DFlash2].map { |name| ENGINE.const_get(name) }

  # Leaves the dispatches of the kernels in DROP out of the schedules.
  module DropKernels
    class << self
      attr_accessor :dropped
    end
    self.dropped = 0

    def record_prompt_rows(ctx, previous, width, dispatches)
      names = ENV['DROP'].to_s.split(',')
      kept = dispatches.reject do |kernel, _|
        kernel = @workspace_sources.fetch(kernel, kernel) if @workspace_sources
        names.include?(@prompt_kernels.key(kernel)&.first)
      end
      DropKernels.dropped += dispatches.size - kept.size if width <= 16
      super(ctx, previous, width, kept)
    end
  end
  ENGINE::MuseVerifierGraph.prepend(DropKernels)

  # Time spent inside Compute.run_chain; the rest of a round is host time.
  module ChainClock
    class << self
      attr_accessor :seconds
    end
    self.seconds = 0.0

    def run_chain(...)
      started = Gate1.clock
      super
    ensure
      ChainClock.seconds += Gate1.clock - started
    end
  end
  Compute.singleton_class.prepend(ChainClock)

  def self.clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  def self.median(times) = times.sort[times.size/2]

  def self.median_ms
    median((WARMUP+SAMPLES).times.map { started = clock; yield; clock - started }.drop(WARMUP)) * 1e3
  end

  # Token IDs of the six prompts and of the filler, and the chat format's
  # tokens around them. The files' text is never parsed as control tokens.
  class Texts
    attr_reader :head, :filler, :tails

    def initialize(vocab, sampling)
      head, tail = sampling.format_prompt('@@SPLIT@@').split('@@SPLIT@@', 2)
      @head = Vocab.tokens(vocab, head, true, true)
      tail = Vocab.tokens(vocab, tail, true, false)
      paths = Dir[File.join(__dir__, 'prompts', '*.txt')].sort
      filler, prompts = paths.partition { |path| File.basename(path) == 'filler.txt' }
      raise 'expected six prompts and filler.txt' unless prompts.size == 6 && filler.size == 1
      @filler = Vocab.tokens(vocab, File.binread(filler.first), false, false)
      @tails = prompts.map { |path| Vocab.tokens(vocab, "\n\n#{File.binread(path)}", false, false) + tail }
      needed = CONTEXTS.last + VERIFY_WIDTHS.max
      raise "filler.txt has #{@filler.size} tokens, #{needed} are needed" if @filler.size < needed
    end

    # Exactly `length` tokens: the head, then filler.
    def context(length) = @head + @filler.first(length - @head.size)
  end

  def self.sampling(model, temperature)
    MuseSampling.new(model: model, reasoning: MuseSampling::DEFAULT_EFFORT, temperature: temperature)
  end

  # Opens the verifier (and, with draft, the drafter) as the server does.
  def self.open(target_path, draft_path, drafter:)
    model = GGUF.new(target_path)
    draft = GGUF.new(draft_path)
    vocab = Vocab.open(target_path)
    texts = Texts.new(vocab, sampling(model, 1.0))
    lifetime = Compute::Lifetime.new
    taps = draft.metadata.fetch('dflash.target_layers')
    result = nil
    MuseVerifier.open(model, CAPACITY, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK, lifetime: lifetime) do |v|
      if drafter
        MuseDraft.open(draft, model, CAPACITY, v, lifetime: lifetime) do |d|
          result = yield(v, d, model, vocab, texts, draft.metadata.fetch('dflash.attention.sliding_window'))
        end
      else
        result = yield(v, nil, model, vocab, texts, nil)
      end
    end
    result
  ensure
    lifetime&.close
    Vocab.close(vocab) if vocab
  end

  # Prefills ids[from...to] and, with a drafter, injects the rows that its
  # window holds, as MusePromptCache#prefill_segment does.
  def self.prefill(v, d, window, ids, from, to)
    d.rewind(nil) if d && to-from > window
    tail = to - (window || 0)
    v.prefill(ids[from...to], tails: true) do |first, n|
      start = [tail, first].max
      d.inject(start, start-first, first+n-start) if d && first+n > start
    end
  end

  # {context => {width => median verify ms}}
  def self.verify_child(target_path, draft_path)
    open(target_path, draft_path, drafter: false) do |v, _, _, _, texts, _|
      CONTEXTS.to_h do |c|
        warn "gate1: verify at #{c} #{ENV['DROP']}"
        ids = texts.context(c)
        prefill(v, nil, nil, ids, v.position, c)
        times = VERIFY_WIDTHS.to_h do |width|
          next_ids = texts.filler[ids.size-texts.head.size, width]
          [width, median_ms { v.verify(next_ids) }]
        end
        raise 'no attention dispatch was dropped' if ENV['DROP'] && DropKernels.dropped.zero?
        [c, times]
      end
    end
  end

  # One drafter forecast that also injects one deferred row.
  def self.drafter_ms(v, d, id)
    v.step(id)
    d.inject(v.position-1, 0, 1, defer: true)
    d.lattice(v.position, id)
    ctx = d.instance_variable_get(:@ctx)
    median_ms { Compute.check(Compute.run_chain([ctx], 1, 1, true)) }
  end

  def self.decode_run(v, d, vocab, model, ids, width, seed, temperature)
    sampling = sampling(model, temperature)
    rng = Random.new(seed)
    token = sampling.sample(v.step(ids.last), rng)
    d.inject(v.position-1, 0, 1, defer: true)
    ChainClock.seconds = 0.0
    started = clock
    rounds, emitted, = MuseDFlash.decode(v, d, vocab, token, TOKENS, CAPACITY, width, sampling, rng,
                                         Random.new(seed ^ 0x85ebca6b), DFlash2::MIN_SURVIVAL) {}
    wall = clock - started
    [rounds, emitted, wall, wall - ChainClock.seconds]
  end

  # {context => {d, t1, y1, y4, y8, h}}. The prompts of a context share the
  # filler before them, so each run starts from a snapshot.
  def self.decode_child(target_path, draft_path)
    open(target_path, draft_path, drafter: true) do |v, d, model, vocab, texts, window|
      room = texts.tails.map(&:size).max
      CONTEXTS.to_h do |c|
        shared = c - room
        warn "gate1: decode at #{c}"
        prefill(v, d, window, texts.context(shared), v.position, shared)
        base = [v.snapshot, d.snapshot]
        totals = DECODE_WIDTHS.to_h { |width| [width, [0, 0, 0.0, 0.0]] }
        drafted = nil
        texts.tails.each_with_index do |tail, prompt|
          warn "gate1: decode at #{c}, prompt #{prompt+1}"
          v.rewind(shared, base[0])
          d.rewind(base[1])
          ids = texts.context(c - tail.size) + tail
          prefill(v, d, window, ids, shared, c-1)
          prompted = [v.snapshot, d.snapshot]
          drafted ||= drafter_ms(v, d, ids.last)
          DECODE_WIDTHS.product(TEMPERATURES, SEEDS.to_a) do |width, temperature, seed|
            v.rewind(c-1, prompted[0])
            d.rewind(prompted[1])
            run = decode_run(v, d, vocab, model, ids, width, seed, temperature)
            totals[width] = totals[width].zip(run).map(&:sum)
          end
        end
        v.rewind(shared, base[0])
        d.rewind(base[1])
        rounds, emitted, wall, host = totals.fetch(16)
        per_round = ->(width) { totals.fetch(width)[1].fdiv(totals.fetch(width)[0]) }
        [c, {d: drafted, t1: wall/rounds*1e3, y1: emitted.fdiv(rounds), y4: per_round.(4), y8: per_round.(8), h: host/rounds*1e3}]
      end
    end
  end
end

result = case mode
         when 'verify' then Gate1.verify_child(target_path, draft_path)
         when 'decode' then Gate1.decode_child(target_path, draft_path)
         else abort "unknown CITRI_GATE_CHILD #{mode}"
         end
puts Gate1::RESULT + JSON.generate(result)
