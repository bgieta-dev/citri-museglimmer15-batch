#!/usr/bin/env ruby
require 'digest'
require 'json'
require 'rbconfig'
require 'tempfile'

LANES = Integer(ENV.fetch('LANE_CHECK_LANES', 4))
CAPACITY = 262_144
ROUNDS = 200
CONTEXTS = [2000, 9000, 30_000, 100_000].freeze
IDLE_SLOT = 1
TIMED_ROUNDS = 200
WARMUP_ROUNDS = 20
KV_CHUNK = 8192
PATHS = [[0], [0, 1], [0, 2], [0, 1, 3]].freeze
ROOT = File.expand_path('..', __dir__)
PROMPTS = Dir[File.join(__dir__, 'prompts', '*.txt')].reject { |f| File.basename(f) == 'filler.txt' }.sort.freeze
FILLER = File.join(__dir__, 'prompts', 'filler.txt').freeze

solo_kind, engine_root, solo_out = ARGV.shift(4).drop(1) if ARGV.first == '--solo'
target_path, draft_path, base_root = ARGV
unless target_path && draft_path && (solo_kind || base_root)
  abort "usage: #{$0} TARGET DRAFT BASE_ENGINE_DIR"
end

$LOAD_PATH.unshift(File.join(engine_root || ROOT, 'lib'))
require 'citri/engine/museglimmer15/rx7900xtx'

ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX

def check(name)
  result = yield
  puts "#{result ? 'PASS' : 'FAIL'} #{name}"
  result
rescue StandardError => e
  puts "FAIL #{name}: #{e.class}: #{e.message}"
  false
end

def tokens_of(vocab, path) = ENGINE::Vocab.tokens(vocab, File.binread(path).force_encoding('UTF-8'))

def open_target(target_path, draft_path, slots: nil, lanes: 0)
  model = ENGINE::GGUF.new(target_path)
  draft = ENGINE::GGUF.new(draft_path)
  vocab = ENGINE::Vocab.open(target_path)
  build = lanes.positive? ? ENGINE::MusePromptCache.build(model, draft, CAPACITY, lanes: lanes) : ENGINE::MusePromptCache.build(model, draft, CAPACITY)
  graphs = build.body + [build.head]
  session_slots = ENGINE::SessionSlots.new(graphs + [build.drafter], slots, aliases: true) if slots
  lifetime = ENGINE::Compute::Lifetime.new
  taps = draft.metadata.fetch('dflash.target_layers')
  ENGINE::MuseVerifier.open(model, CAPACITY, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK,
                            lifetime: lifetime, graphs: graphs, slots: session_slots) do |verifier|
    ENGINE::MuseDraft.open(draft, model, CAPACITY, verifier, lifetime: lifetime, graph: build.drafter,
                                                             slots: session_slots) do |drafter|
      yield verifier, drafter, session_slots, vocab
    end
  end
ensure
  lifetime&.close
  ENGINE::Vocab.close(vocab) if vocab
end

def solo_output(target_path, draft_path)
  engine = ENGINE.new(model: target_path, draft: draft_path, context_size: CAPACITY, vision: false)
  vocab = ENGINE::Vocab.open(target_path)
  PROMPTS.product([0.0, 1.0]).map do |file, temperature|
    sampling = ENGINE::Sampling.new(temperature: temperature, presence_penalty: 0.0, repetition_penalty: 1.0)
    out = []
    engine.prompt_cache.generate(tokens_of(vocab, file), 256, sampling: sampling, seed: 1, reuse: false) { |id| out << id }
    [File.basename(file), temperature, out]
  end
ensure
  engine&.close
  ENGINE::Vocab.close(vocab) if vocab
end

def solo_time(target_path, draft_path)
  open_target(target_path, draft_path) do |verifier, drafter, _slots, vocab|
    pool = tokens_of(vocab, FILLER)
    verifier.prefill(pool.first(9000)) { |first, n| drafter.inject(first, 0, n) }
    times = (WARMUP_ROUNDS + TIMED_ROUNDS).times.map do |round|
      ids = pool[9000 + round * 16, 16]
      position = verifier.position
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      drafter.lattice(position, ids.first)
      verifier.verify(ids)
      verifier.commit(1)
      drafter.inject(position, 0, 1, defer: true)
      Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    end
    times.drop(WARMUP_ROUNDS).sort[TIMED_ROUNDS / 2]
  end
end

if solo_kind
  result = solo_kind == 'output' ? solo_output(target_path, draft_path) : solo_time(target_path, draft_path)
  File.write(solo_out, JSON.generate(result))
  exit
end

def solo_run(kind, engine_root, target_path, draft_path)
  Tempfile.create(['lane_check', '.json']) do |file|
    ok = system(RbConfig.ruby, __FILE__, '--solo', kind, engine_root, file.path, target_path, draft_path)
    raise "solo #{kind} run failed for #{engine_root}" unless ok
    JSON.parse(File.read(file.path))
  end
end

def lane(slot, ids, position, parents: nil) = ENGINE::MuseVerifier::Lane.new(slot, ids, parents, position)

def use(slots, verifier, slot)
  slots.use(slot)
  verifier.position(slot: slot)
end

def fill(verifier, drafter, slots, slot, ids)
  slots.use(slot)
  verifier.rewind(0, nil, slot: slot)
  drafter.rewind(nil, slot: slot)
  verifier.prefill(ids) { |first, n| drafter.inject(first, 0, n, slot: slot) }
end

def context_ids(pool, size) = (pool * (size.fdiv(pool.size).ceil)).first(size)

def round_ids(pool, slot, round, width) = pool[(slot * 997 + round * width) % (pool.size - width), width]

def tree(width) = [nil, *(1...width).map { |i| (i - 1) / 2 }]

def round_lanes(verifier, pool, members, round, width)
  members.map do |slot|
    lane(slot, round_ids(pool, slot, round, width), verifier.position(slot: slot), parents: tree(width))
  end
end

def lane_rounds(verifier, pool, members, layout)
  width = layout.last
  rows = members.to_h { |slot| [slot, []] }
  ROUNDS.times do |round|
    lanes = round_lanes(verifier, pool, members, round, width)
    verifier.verify_lanes(lanes, layout).zip(members) { |out, slot| rows[slot] << out }
    verifier.commit_lanes(lanes, [PATHS[round % PATHS.size]] * lanes.size, layout)
  end
  rows
end

def alone_vs_mixed(verifier, drafter, slots, pool)
  CONTEXTS.each_with_index { |size, slot| fill(verifier, drafter, slots, slot, context_ids(pool, size)) }
  saved = (0...4).map { |slot| [verifier.position(slot: slot), verifier.snapshot(slot: slot)] }
  restore = ->(members) { members.each { |slot| verifier.rewind(*saved[slot], slot: slot) } }
  ENGINE::MuseVerifierGraph.lane_layouts(LANES).all? do |layout|
    alone = (0...4).to_h do |slot|
      restore.([slot])
      [slot, lane_rounds(verifier, pool, [slot], layout)[slot]]
    end
    (0...4).each_slice(layout.first).all? do |members|
      restore.(members)
      mixed = lane_rounds(verifier, pool, members, layout)
      members.all? { |slot| alone[slot].flatten == mixed[slot].flatten }
    end
  end
end

def positions_and_slots(verifier, drafter, slots, pool)
  4.times { |slot| fill(verifier, drafter, slots, slot, context_ids(pool, CONTEXTS.first)) }
  position = verifier.position(slot: 0)
  ENGINE::MuseVerifierGraph.lane_layouts(LANES).all? do |layout|
    count, width = layout
    ids = round_ids(pool, 0, 0, width)
    base = verifier.verify_lanes([lane(0, ids, position)], layout).first
    # Four sessions fill at most the first four lanes.
    (0...[count, 4].min).to_a.product((0...4).to_a).all? do |at, slot|
      lanes = ([0, 1, 2, 3] - [slot]).first(at).map { |other| lane(other, round_ids(pool, other, 1, width), position) }
      lanes << lane(slot, ids, position)
      verifier.verify_lanes(lanes, layout)[at] == base
    end
  end
end

def idle_state(verifier, drafter)
  kv = (0...CAPACITY).step(KV_CHUNK).map do |from|
    chunk = []
    verifier.transfer_kv(from + KV_CHUNK, chunk, from: from, slot: IDLE_SLOT)
    Digest::SHA256.digest(chunk.join)
  end
  [kv, verifier.snapshot(slot: IDLE_SLOT).first, drafter.snapshot(slot: IDLE_SLOT).first]
end

def idle_slot_unchanged(verifier, drafter, slots, pool)
  4.times { |slot| fill(verifier, drafter, slots, slot, context_ids(pool, CONTEXTS.first + slot * 100)) }
  before = idle_state(verifier, drafter)
  layouts = ENGINE::MuseVerifierGraph.lane_layouts(LANES)
  ROUNDS.times do |round|
    layout = layouts[round % layouts.size]
    count, width = layout
    members = ([0, 1, 2, 3] - [IDLE_SLOT]).first(count)
    lanes = round_lanes(verifier, pool, members, round, width)
    lanes.each { |l| drafter.lattice(l.position, l.ids.first, slot: l.slot) }
    drafter.flush_all
    verifier.verify_lanes(lanes, layout)
    path = PATHS[round % PATHS.size]
    verifier.commit_lanes(lanes, [path] * lanes.size, layout)
    lanes.each_with_index { |l, i| drafter.inject(l.position, i * width, path.size, defer: true, slot: l.slot) }
  end
  drafter.flush_all
  before == idle_state(verifier, drafter)
end

def logit_gap(a, b)
  a.zip(b).map do |x, y|
    left, right = [x, y].map { |row| row.unpack('L<e' * (row.bytesize / 8)).each_slice(2).to_h }
    shared = left.keys & right.keys
    raise 'the top candidate is missing' unless shared.include?(left.keys.first)
    shared.map { |id| (left[id] - right[id]).abs }.max
  end.max
end

def logits_within_noise(verifier, drafter, slots, pool)
  CONTEXTS.each_with_index { |size, slot| fill(verifier, drafter, slots, slot, context_ids(pool, size)) }
  noise = gap = 0.0
  4.times do |slot|
    position = use(slots, verifier, slot)
    10.times do |round|
      ids = round_ids(pool, slot, round, 16)
      eight = verifier.verify(ids.first(8))
      noise = [noise, logit_gap(eight, verifier.verify(ids).first(8))].max
      ENGINE::MuseVerifierGraph.lane_layouts(LANES).each do |layout|
        rows = ids.first(layout.last)
        solo = verifier.verify(rows)
        gap = [gap, logit_gap(solo, verifier.verify_lanes([lane(slot, rows, position)], layout).first)].max
      end
    end
  end
  puts "     lane vs solo #{gap}, noise (8 vs 16 solo rows) #{noise}"
  gap <= 2 * noise
end

def row_zero_written(verifier, drafter, slots, pool)
  width = 4
  start = CONTEXTS.first
  joint = start + width - 1
  fill(verifier, drafter, slots, 0, context_ids(pool, start))
  fill(verifier, drafter, slots, 1, context_ids(pool, joint))
  read = lambda do
    chunk = []
    verifier.transfer_kv(joint + 1, chunk, from: joint, slot: 1)
    raise 'no K/V at single-position granularity' if chunk.any?(&:empty?)
    chunk
  end
  use(slots, verifier, 1)
  verifier.verify([pool[1]])
  stale = read.()
  verifier.verify_lanes([lane(0, pool[2, width], start), lane(1, pool[2 + width, width], joint)], [4, width])
  stale.zip(read.()).all? { |old, new| old != new }
end

results = []

results << check('solo output new build vs base build, 6 prompts, greedy and seed 1, 256 tokens, byte-identical') do
  base = solo_run('output', base_root, target_path, draft_path)
  new = solo_run('output', ROOT, target_path, draft_path)
  differing = base.zip(new).reject { |a, b| a == b }
  differing.each { |a, _| puts "     differs: #{a[0]} temperature #{a[1]}" }
  base.size == PROMPTS.size * 2 && new.size == base.size && base.none? { |run| run.last.empty? } && differing.empty?
end

results << check('solo round time new build vs base build at most 1% slower') do
  base, new = 3.times.map do
    [solo_run('time', base_root, target_path, draft_path), solo_run('time', ROOT, target_path, draft_path)]
  end.transpose.map(&:min)
  puts format('     base %.3f ms, new %.3f ms (%+.2f%%)', base * 1000, new * 1000, (new / base - 1) * 100)
  new <= base * 1.01
end

open_target(target_path, draft_path, slots: 4, lanes: LANES) do |verifier, drafter, slots, vocab|
  pool = tokens_of(vocab, FILLER)
  args = [verifier, drafter, slots, pool]
  results << check('a lane alone vs same lane with other sessions (2k, 9k, 30k, 100k), 200 rounds, both layouts: 64 candidate ids and logits bit-identical') do
    alone_vs_mixed(*args)
  end
  results << check('same lane in each lane position and each slot, bit-identical') { positions_and_slots(*args) }
  results << check('K/V, rings and drafter rings of idle slot unchanged after 200 rounds of others') { idle_slot_unchanged(*args) }
  results << check('lane vs solo same rows, logits within 2*noise of 8 vs 16 solo rows') { logits_within_noise(*args) }
  results << check('lane 1 starting at lane 0 end: K/V of row 0 written') { row_zero_written(*args) }
end

exit(results.size == 7 && results.all? ? 0 : 1)
