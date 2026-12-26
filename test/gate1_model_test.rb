require 'minitest/autorun'
require_relative '../tools/gate1_model'

class Gate1ModelTest < Minitest::Test
  MEASURED = {v16_no_att: 20, a4: 1, a8: 2, d: 4, h: 0.5, y1: 4, y4: 3, y8: 6, t1: 25}.freeze

  def test_four_and_two_lane_predictions
    predicted = Gate1.predict(MEASURED)
    assert_in_delta 300/168.0, predicted[:s4]
    assert_in_delta 0.5*4/42, predicted[:host_share]
    assert_in_delta 2*6*25/(4*33.0), predicted[:s2]
  end

  def test_a_missing_measurement_is_an_error
    assert_raises(KeyError) { Gate1.predict(MEASURED.except(:h)) }
  end
end
