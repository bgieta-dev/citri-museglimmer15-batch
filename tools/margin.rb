#!/usr/bin/env ruby
require 'json'

CAPACITY = 262_144

$LOAD_PATH.unshift(File.join(__dir__, '..', 'lib'))
require 'citri/engine/museglimmer15/rx7900xtx'

ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX

target_path, draft_path, diffs_path = ARGV
abort "usage: #{$0} TARGET DRAFT DIFFS.json" unless target_path && draft_path && diffs_path
diffs = JSON.parse(File.read(diffs_path))

model = ENGINE::GGUF.new(target_path)
draft = ENGINE::GGUF.new(draft_path)
vocab = ENGINE::Vocab.open(target_path)
build = ENGINE::MusePromptCache.build(model, draft, CAPACITY)
graphs = build.body + [build.head]
taps = draft.metadata.fetch('dflash.target_layers')
lifetime = ENGINE::Compute::Lifetime.new
begin
  ENGINE::MuseVerifier.open(model, CAPACITY, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK,
                             lifetime: lifetime, graphs: graphs) do |verifier|
    diffs.each do |d|
      ids = ENGINE::Vocab.tokens(vocab, File.binread(File.join(__dir__, 'prompts', d['prompt'])).force_encoding('UTF-8'))
      ids += Array(d['common_tokens']) || []
      verifier.prefill(ids)
      row = verifier.verify(ids.last(1)).first
      candidates = row.unpack('L<e' * (row.bytesize / 8)).each_slice(2).to_a
      sorted = candidates.sort_by { |_, logit| -logit }
      top1, top2 = sorted[0], sorted[1]
      puts JSON.generate(prompt: d['prompt'], seed: d['seed'], index: d['index'],
                        id_a: d['id_a'], id_b: d['id_b'],
                        margin: top1[1] - top2[1], top1_id: top1[0], top1_logit: top1[1],
                        top2_id: top2[0], top2_logit: top2[1])
    end
  end
ensure
  lifetime&.close
  ENGINE::Vocab.close(vocab)
end
