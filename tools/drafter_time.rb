#!/usr/bin/env ruby
# Times the drafter for one and four sessions and the lane attention of a
# [4,4] round, after checking that every lane's lattice equals the solo one.
# CITRI_PROFILE_MODE adds GPU times by kernel: 1 the solo forecast, 4 the
# lane forecast, 6 the [4,4] round (timestamps slow that run a little).
$LOAD_PATH.unshift(File.join(File.expand_path('..', __dir__), 'lib'))
require 'citri/engine/museglimmer15/rx7900xtx'

ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX
CAPACITY = 262_144
SLOTS = 4
CONTEXT = Integer(ENV.fetch('CITRI_CONTEXT', 2000))
ROUNDS = 100
WARMUP = 10
FILLER = File.join(__dir__, 'prompts', 'filler.txt')

target_path, draft_path = ARGV
abort "usage: #{$0} TARGET DRAFT" unless draft_path

def median_ms
  times = Array.new(WARMUP+ROUNDS) do
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    yield
    (Process.clock_gettime(Process::CLOCK_MONOTONIC)-started)*1000
  end
  times.drop(WARMUP).sort[ROUNDS/2]
end

def report(title, times)
  return if times.empty?
  puts "#{title}: #{format('%.3f', times.values.sum)} ms GPU"
  times.sort_by { |_, ms| -ms }.each { |name, ms| puts format('  %-44s %8.3f ms', name, ms) }
end

model = ENGINE::GGUF.new(target_path)
draft = ENGINE::GGUF.new(draft_path)
vocab = ENGINE::Vocab.open(target_path)
lifetime = ENGINE::Compute::Lifetime.new
identical = false
begin
  build = ENGINE::MusePromptCache.build(model, draft, CAPACITY, lanes: true)
  graphs = build.body + [build.head]
  slots = ENGINE::SessionSlots.new(graphs + [build.drafter], SLOTS, aliases: true)
  ENGINE::MuseVerifier.open(model, CAPACITY, taps: draft.metadata.fetch('dflash.target_layers'),
                            batch: ENGINE::MuseGlimmer::RING_SLACK, lifetime: lifetime, graphs: graphs,
                            slots: slots) do |verifier|
    ENGINE::MuseDraft.open(draft, model, CAPACITY, verifier, lifetime: lifetime, graph: build.drafter,
                                                             slots: slots) do |drafter|
      ids = ENGINE::Vocab.tokens(vocab, File.binread(FILLER).force_encoding('UTF-8'))
      SLOTS.times do |slot|
        slots.use(slot)
        context = ids.rotate(slot*997).cycle.first(CONTEXT)
        verifier.prefill(context) { |first, n| drafter.inject(first, 0, n, slot: slot) }
      end
      requests = Array.new(SLOTS) { |slot| [slot, verifier.position(slot: slot), ids[slot*131]] }
      solo = -> ((slot, position, anchor)) { drafter.lattice(position, anchor, slot: slot) }

      expected = requests.map(&solo)
      four = drafter.lattices(requests)
      one = requests.map { |request| drafter.lattices([request]).first }
      identical = four == expected && one == expected
      puts "lattices equal the solo forecast: four lanes #{four == expected}, one lane #{one == expected}"

      puts format('drafter, 1 session:  solo %.3f ms, lane schedule %.3f ms',
                  median_ms { solo.(requests[0]) }, median_ms { drafter.lattices(requests[0, 1]) })
      puts format('drafter, 4 sessions: solo %.3f ms, lane schedule %.3f ms',
                  median_ms { requests.each(&solo) }, median_ms { drafter.lattices(requests) })

      parents = [nil, 0, 0, 1]
      lanes = requests.map do |slot, position, anchor|
        ENGINE::MuseVerifier::Lane.new(slot, [anchor, *ids[slot*211, 3]], parents, position)
      end
      puts format('[4,4] round: %.3f ms', median_ms { verifier.verify_lanes(lanes, [4, 4]) })

      case ENV['CITRI_PROFILE_MODE']
      when '1'
        solo.(requests[0])
        report('solo forecast', drafter.times)
      when '4'
        drafter.lattices(requests)
        report('lane forecast', drafter.lane_times)
      when '6'
        verifier.verify_lanes(lanes, [4, 4])
        times = verifier.verification_times([4, 4])
        report('[4,4] round', times)
        attention = times.sum { |name, ms| name.include?('muse_prompt_attention') ? ms : 0.0 }
        puts format('lane attention: %.3f ms a round, %.3f ms a lane', attention, attention/SLOTS)
      end
    end
  end
ensure
  lifetime.close
  ENGINE::Vocab.close(vocab)
end
exit(identical ? 0 : 1)
