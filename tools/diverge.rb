#!/usr/bin/env ruby
require 'json'
require_relative 'run_sessions'
require_relative 'compare_runs'

CAPACITY = 262_144
LAYOUTS = [[4, 4], [2, 8]].freeze

target_path, draft_path, a_path, *b_paths = ARGV
abort "usage: #{$0} TARGET DRAFT SOLO.json OTHER.json..." unless b_paths.any?

$LOAD_PATH.unshift(File.join(__dir__, '..', 'lib'))
require 'citri/engine/museglimmer15/rx7900xtx'
ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX

solo = JSON.parse(File.read(a_path))
diffs = b_paths.flat_map do |path|
  CompareRuns.compare(solo, JSON.parse(File.read(path)))[:token_differences].map { |d| d.merge(file: File.basename(path)) }
end
abort 'no differing pairs' if diffs.empty?

def tree(width) = [nil, *(1...width).map { |i| (i-1)/2 }]

def candidates(row) = row.unpack('L<e'*(row.bytesize/8)).each_slice(2).to_h

def lane(verifier, ids, parents = nil) = ENGINE::MuseVerifier::Lane.new(0, ids, parents, verifier.position)

def run_rows(verifier, shape, ids, parents = nil)
  return verifier.verify(ids, parents: parents) unless shape.is_a?(Array)
  verifier.verify_lanes([lane(verifier, ids, parents)], shape).first
end

def width_of(shape) = shape.is_a?(Array) ? shape.last : shape

def advance(verifier, shape, common)
  width = width_of(shape)
  done = 0
  while (left = common.size-1-done).positive?
    path = [0, 1, 3].first([left, 3].min)
    ids = Array.new(width, common[done])
    path.drop(1).each.with_index(1) { |row, step| ids[row] = common[done+step] }
    if shape.is_a?(Array)
      lanes = [lane(verifier, ids, tree(width))]
      verifier.verify_lanes(lanes, shape)
      verifier.commit_lanes(lanes, [path], shape)
    else
      verifier.verify(ids, parents: tree(width))
      verifier.commit(path)
    end
    done += path.size
  end
end

def decide(verifier, shape, anchor, other)
  ids = [anchor, *[other]*(width_of(shape)-1)]
  candidates(run_rows(verifier, shape, ids).first)
end

def gap(a, b) = (a.keys & b.keys).map { |id| (a[id]-b[id]).abs }.max

def report(name, row, diff, base)
  top1, top2 = row.first(2)
  puts format('  %-22s pick=%-7d id_a=%-10s id_b=%-10s margin=%.4f gap_vs_solo8=%.4f',
              name, top1[0], row[diff[:id_a]]&.round(4) || 'absent', row[diff[:id_b]]&.round(4) || 'absent',
              top1[1]-top2[1], gap(row, base))
end

model = ENGINE::GGUF.new(target_path)
draft = ENGINE::GGUF.new(draft_path)
vocab = ENGINE::Vocab.open(target_path)
prompts = RunSessions::PROMPT_FILES.map { |f| [f, ENGINE::Vocab.tokens(vocab, File.binread(f).force_encoding('UTF-8'))] }
filler = ENGINE::Vocab.tokens(vocab, File.binread(RunSessions::FILLER).force_encoding('UTF-8'))
sessions = RunSessions.new(context: solo['context'])
build = ENGINE::MusePromptCache.build(model, draft, CAPACITY, lanes: true)
graphs = build.body + [build.head]
session_slots = ENGINE::SessionSlots.new(graphs, 4, aliases: true)
taps = draft.metadata.fetch('dflash.target_layers')
lifetime = ENGINE::Compute::Lifetime.new
begin
  ENGINE::MuseVerifier.open(model, CAPACITY, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK,
                            lifetime: lifetime, graphs: graphs, slots: session_slots) do |verifier|
    diffs.each do |diff|
      index = RunSessions::PROMPT_FILES.index { |f| File.basename(f) == diff[:prompt] }
      prompt = sessions.prompt_for(index, prompts, filler)[:ids]
      common = solo['sessions'].find { |s| s['prompt'] == diff[:prompt] && s['seed'] == diff[:seed] }['tokens'].first(diff[:index]).map(&:first)
      puts "#{diff[:file]} prompt=#{diff[:prompt]} seed=#{diff[:seed]} index=#{diff[:index]} id_a=#{diff[:id_a]} id_b=#{diff[:id_b]}"
      next puts('  skipped: diverges at the first token') if common.empty?

      prefill = lambda do
        verifier.rewind(0, nil)
        verifier.prefill(prompt[0...-1], tails: true)
        verifier.step(prompt.last)
      end
      at = lambda do |shape|
        prefill.()
        verifier.prefill(common[0...-1], tails: true)
        decide(verifier, shape, common.last, diff[:id_a])
      end
      replayed = lambda do |write, read|
        prefill.()
        advance(verifier, write, common)
        expected = prompt.size+common.size-1
        raise "replay ended at #{verifier.position}, not #{expected}" unless verifier.position == expected
        decide(verifier, read, common.last, diff[:id_a])
      end

      fresh = {'solo 1 row' => 1, 'solo 8 rows' => 8, 'solo 16 rows' => 16}
              .merge(LAYOUTS.to_h { |l| ["lane #{l.join('x')}", l] })
              .transform_values { |shape| at.(shape) }
      history = [8, 16, *LAYOUTS].to_h do |shape|
        name = shape.is_a?(Array) ? "lane #{shape.join('x')}" : "solo #{shape} rows"
        ["after #{name}", replayed.(shape, shape)]
      end
      LAYOUTS.each { |l| history["1 row after lane #{l.join('x')}"] = replayed.(l, 1) }

      base = fresh.fetch('solo 8 rows')
      fresh.merge(history).each { |name, row| report(name, row, diff, base) }
      noise = [*fresh.values_at('solo 1 row', 'solo 16 rows'), *history.values_at('after solo 8 rows', 'after solo 16 rows')].map { |r| gap(base, r) }.max
      solo_picks = fresh.values_at('solo 1 row', 'solo 8 rows', 'solo 16 rows').map { |r| r.keys.first }.uniq
      others = fresh.merge(history).reject { |name, _| name.start_with?('solo') || name.start_with?('after solo') }
      outside = others.reject { |_, r| solo_picks.include?(r.keys.first) }.keys
      wide = others.select { |_, r| gap(base, r) > 2*noise }.keys
      verdict = if solo_picks.size > 1 then 'NUMERICS: the pick flips with solo row count alone'
                elsif wide.any? then "BUG SUSPECT: lane gap above 2*noise in #{wide.join(', ')}"
                elsif outside.any? then "lane-only flip within 2*noise: #{outside.join(', ')}"
                else 'no flip reproduced'
                end
      puts "  noise(solo rows)=#{noise.round(4)} #{verdict}"
    end
  end
ensure
  lifetime&.close
  ENGINE::Vocab.close(vocab)
end
