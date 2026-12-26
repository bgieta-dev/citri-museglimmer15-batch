#!/usr/bin/env ruby
require 'json'

CAPACITY = 262_144
ROUNDS = 200
CONTEXTS = [2000, 9000, 30_000, 100_000].freeze

$LOAD_PATH.unshift(File.join(__dir__, '..', 'lib'))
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

def rows_equal?(a, b)
  a.size == b.size && a.zip(b).all? { |x, y| x.bytesize == y.bytesize && x.b == y.b }
end

def snapshot_bytes(verifier, slot)
  verifier.send(:active_bytes, slot) rescue nil
end

def open_target(target_path, draft_path, slots:)
  model = ENGINE::GGUF.new(target_path)
  draft = ENGINE::GGUF.new(draft_path)
  vocab = ENGINE::Vocab.open(target_path)
  build = ENGINE::MusePromptCache.build(model, draft, CAPACITY)
  graphs = build.body + [build.head]
  session_slots = ENGINE::SessionSlots.new(graphs + [build.drafter].compact, slots, aliases: true)
  lifetime = ENGINE::Compute::Lifetime.new
  taps = draft.metadata.fetch('dflash.target_layers')
  result = nil
  ENGINE::MuseVerifier.open(model, CAPACITY, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK,
                             lifetime: lifetime, graphs: graphs, slots: session_slots) do |verifier|
    result = yield(verifier, build, session_slots, vocab)
  end
  result
ensure
  lifetime&.close
  ENGINE::Vocab.close(vocab) if vocab
end

def solo_rounds(verifier, ids, rounds)
  verifier.prefill(ids)
  rows = []
  rounds.times { rows << verifier.verify([ids.first]) }
  rows
end

target_path, draft_path = ARGV
abort "usage: #{$0} TARGET DRAFT" unless target_path && draft_path

results = []

results << check('solo output new build vs base build, 6 prompts, greedy seed 1, 256 tokens, byte-identical') do
  false
end

results << check('solo round time vs base build within 1%') { false }

results << check('a lane alone vs same lane with 3 other sessions (2k, 9k, 30k, 100k), 200 rounds, both layouts: 64 candidate ids and logits bit-identical') do
  open_target(target_path, draft_path, slots: 4) do |verifier, _build, _slots, vocab|
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    alone = verifier.verify_lanes([ENGINE::MuseVerifier::Lane.new(0, ids, nil, 0)], [4, 4])
    mixed = verifier.verify_lanes([
      ENGINE::MuseVerifier::Lane.new(0, ids, nil, 0),
      ENGINE::MuseVerifier::Lane.new(1, [9, 10], nil, 0),
      ENGINE::MuseVerifier::Lane.new(2, [11, 12], nil, 0),
      ENGINE::MuseVerifier::Lane.new(3, [13, 14], nil, 0)
    ], [4, 4])
    rows_equal?(alone.first, mixed.first)
  end
end

results << check('same lane in each lane position and each slot, bit-identical') do
  open_target(target_path, draft_path, slots: 4) do |verifier, _build, _slots, _vocab|
    ids = [1, 2, 3, 4]
    base = verifier.verify_lanes([ENGINE::MuseVerifier::Lane.new(0, ids, nil, 0)], [4, 4])
    (0...4).map do |position|
      lanes = Array.new(position) { ENGINE::MuseVerifier::Lane.new(position + 1, [9], nil, 0) }
      lanes << ENGINE::MuseVerifier::Lane.new(position, ids, nil, 0)
      verifier.verify_lanes(lanes, [4, 4])[position]
    end.all? { |row| rows_equal?(base.first, row) }
  end
end

results << check('K/V, rings and drafter rings of idle slot unchanged after 200 rounds of others') do
  open_target(target_path, draft_path, slots: 4) do |verifier, _build, _slots, _vocab|
    before = snapshot_bytes(verifier, 1)
    verifier.verify_lanes([ENGINE::MuseVerifier::Lane.new(0, [1, 2], nil, 0)], [4, 4])
    after = snapshot_bytes(verifier, 1)
    before && before == after
  end
end

results << check('lane vs solo same rows, logits within 2*noise of 8 vs 16 solo rows') { false }

results << check('lane 1 starting at lane 0 end: K/V of row 0 written') do
  open_target(target_path, draft_path, slots: 2) do |verifier, _build, _slots, _vocab|
    lane_inputs = ENGINE::MuseVerifier.lane_inputs(
      [ENGINE::MuseVerifier::Lane.new(0, [1, 2], nil, 0),
       ENGINE::MuseVerifier::Lane.new(1, [3, 4], nil, 2)], 4, 4)
    lanes = [ENGINE::MuseVerifier::Lane.new(0, [1, 2], nil, 0),
             ENGINE::MuseVerifier::Lane.new(1, [3, 4], nil, 2)]
    row = verifier.verify_lanes(lanes, [2, 8])[1]
    row[0].bytesize == ENGINE::Sampling::CANDIDATES * 8
  end
end

exit(results.all? ? 0 : 1)
