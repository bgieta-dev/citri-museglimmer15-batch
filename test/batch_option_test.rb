require 'minitest/autorun'
require 'citri/launcher'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class BatchOptionTest < Minitest::Test
  ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX
  FINE = {draft: 'draft.gguf', share: false, images: false, sessions: 4, parallel: 4}.freeze

  def test_the_switch_parses_to_the_keyword
    assert ENGINE.valid_options.key?('--enable-batch-decode')
    assert_equal({batch_decode: true}, Citri::Launcher.parse(['--enable-batch-decode']).last)
    assert_raises(ArgumentError) { ENGINE.new(batch_decode: 'yes') }
  end

  def test_each_reason_to_take_turns
    assert_nil ENGINE.batch_refusal(**FINE)
    {{draft: nil} => /no drafter/, {share: true} => /shares GPU memory/, {images: true} => /image input/,
     {parallel: 1} => /--parallel is 1/, {sessions: 3} => /holds 3 sessions/}.each do |change, reason|
      assert_match reason, ENGINE.batch_refusal(**FINE.merge(change))
    end
  end
end
