#!/usr/bin/env ruby
require 'json'
require 'optparse'

class RunSessions
  PROMPT_FILES = Dir[File.join(__dir__, 'prompts', '*.txt')].reject { |f| File.basename(f) == 'filler.txt' }.sort.freeze
  FILLER = File.join(__dir__, 'prompts', 'filler.txt').freeze
  FILLER_STRIDE = 10_000

  def initialize(opts)
    @engine_dir = opts[:engine]
    @core_dir = opts[:core]
    @model = opts[:model]
    @draft = opts[:draft]
    @concurrency = opts[:concurrency]
    @first = opts[:first]
    @context = opts[:context]
    @limit = opts[:limit]
    @temperature = opts[:temperature]
    @seeds = opts[:seeds]
    @batch = opts[:batch]
    @stagger = opts[:stagger]
    @out = opts[:out]
  end

  attr_reader :engine_dir, :core_dir, :model, :draft, :concurrency, :first, :context, :limit, :temperature, :seeds, :batch, :stagger, :out

  def run
    $LOAD_PATH.unshift(File.join(core_dir, 'lib'), File.join(engine_dir, 'lib'))
    require 'citri/engine/museglimmer15/rx7900xtx'
    muse = Citri::Engine::MuseGlimmer15::RX7900XTX
    engine = new_engine(muse)
    begin
      vocab = muse::Vocab.open(model)
      prompts = PROMPT_FILES.map { |f| [f, muse::Vocab.tokens(vocab, File.binread(f).force_encoding('UTF-8'))] }
      filler = muse::Vocab.tokens(vocab, File.binread(FILLER).force_encoding('UTF-8'))
      cache = engine.prompt_cache
      results = (first...first+concurrency).map do |i|
        spec = prompt_for(i, prompts, filler)
        Thread.new do
          sleep(stagger * (i - first)) if stagger.positive?
          sampling = muse::Sampling.new(temperature: temperature, presence_penalty: 0.0, repetition_penalty: 1.0)
          tokens = []
          cache.generate(spec[:ids], limit, sampling: sampling, seed: seeds[i % seeds.size], reuse: false) do |id|
            tokens << [id, Process.clock_gettime(Process::CLOCK_MONOTONIC)]
          end
          {prompt: spec[:prompt], seed: seeds[i % seeds.size], tokens: tokens,
           first_token_time: tokens.first&.last, end_time: tokens.last&.last}
        end
      end.map(&:value)
      File.write(out, JSON.generate(result_hash(results)))
    ensure
      engine&.close
    end
  end

  def new_engine(muse)
    sessions = [concurrency, 4].max
    # Headroom, so that prompts of `context` tokens are not near capacity.
    kwargs = {model: model, draft: draft, parallel: sessions, gpu_sessions: sessions, context_size: context + 4096, vision: false}
    kwargs[:batch_decode] = true if batch
    muse.new(**kwargs)
  rescue ArgumentError => e
    abort "engine does not accept batch_decode (drop --batch for the old engine): #{e.message}" if batch
    raise
  end

  def prompt_for(i, prompts, filler)
    file, base = prompts[i % prompts.size]
    ids = base.dup
    need = context - ids.size
    if need.positive? && !filler.empty?
      offset = (i * FILLER_STRIDE) % filler.size
      ids += filler[offset, need] || []
      ids += filler.first(context - ids.size) while ids.size < context
    end
    {prompt: File.basename(file), ids: ids.first(context)}
  end

  def result_hash(results)
    first = results.map { |r| r[:first_token_time] }.compact
    ends = results.map { |r| r[:end_time] }.compact
    window = first.empty? || ends.empty? ? 0.0 : ends.min - first.max
    counted = window.positive? ? results.sum { |r| r[:tokens].count { |_, t| t >= first.max && t <= ends.min } } : 0
    {concurrency: concurrency, context: context, limit: limit, temperature: temperature,
     batch: batch, stagger: stagger, total_tok_per_sec: window.positive? ? counted / window : 0.0,
     sessions: results.map { |r| {prompt: r[:prompt], seed: r[:seed], tokens: r[:tokens], first_token_time: r[:first_token_time], end_time: r[:end_time]} }}
  end
end

return unless __FILE__ == $PROGRAM_NAME

options = {first: 0, limit: 512, temperature: 0.0, seeds: [1, 2], batch: false, stagger: 0.0}
OptionParser.new do |o|
  o.on('--engine DIR') { |v| options[:engine] = v }
  o.on('--core DIR') { |v| options[:core] = v }
  o.on('--model FILE') { |v| options[:model] = v }
  o.on('--draft FILE') { |v| options[:draft] = v }
  o.on('--concurrency N', Integer) { |v| options[:concurrency] = v }
  o.on('--first I', Integer) { |v| options[:first] = v }
  o.on('--context C', Integer) { |v| options[:context] = v }
  o.on('--limit N', Integer) { |v| options[:limit] = v }
  o.on('--temperature T', Float) { |v| options[:temperature] = v }
  o.on('--seeds LIST') { |v| options[:seeds] = v.split(',').map(&:to_i) }
  o.on('--batch') { options[:batch] = true }
  o.on('--stagger S', Float) { |v| options[:stagger] = v }
  o.on('--out FILE') { |v| options[:out] = v }
end.parse!
%w[engine core model draft concurrency context out].each { |k| abort "missing --#{k}" unless options[k.to_sym] }
abort '--concurrency must be positive' unless options[:concurrency]&.positive?
abort '--context must be positive' unless options[:context]&.positive?
abort '--seeds must be nonempty' if options[:seeds].empty?

RunSessions.new(options).run
