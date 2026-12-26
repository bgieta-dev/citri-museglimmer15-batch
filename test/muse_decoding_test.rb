require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_decoding'

M = Citri::Engine::MuseGlimmer15::RX7900XTX
module M::Vocab
  def self.eog?(_vocab, id) = id == 15
end

class MuseDecodingTest < Minitest::Test

  class ToyDrafter
    def initialize
      rng = Random.new(11)
      @lattice = 7.times.map do
        (0...16).to_a.concat(Array.new(256) { |i| i%16 < 4 ? 2*rng.rand : -30.0 }).pack('e*')
      end.join
    end
    def lattice(*_) = @lattice
    def rest_lattice = raise('no long round')
    def inject(*_) = nil
    def times = {}
  end

  class ToyTarget
    TOKENS = 16
    attr_reader :position
    def initialize(eog_first: false)
      rng = Random.new(11)
      @target = Hash.new { |h, k| h[k] = Array.new(TOKENS) { |t| t < 4 ? 1.5*rng.rand : -30.0 } }
      16.times { |a| 16.times { |b| @target[[a, b]] } }
      @target[[0, 1]] = Array.new(TOKENS) { |t| t == 15 ? 10.0 : -30.0 } if eog_first
      @context = [0]
      @position = 0
      @texts = nil
    end
    def row(before)
      (0...TOKENS).zip(@target[before.last(2)]).flatten.pack('L<e'*TOKENS)
    end
    def verify(ids, parents: nil)
      texts = [@context + [ids[0]]]
      (1...ids.size).each do |i|
        texts << (parents ? texts[parents[i]] : texts[i-1]) + [ids[i]]
      end
      @texts = texts
      texts.map { |t| row(t) }
    end
    def commit(rows)
      @context = @texts[rows.last].dup
    end
  end

  def run_decode(width:, temperature:, seed:, limit: 64, eog_first: false)
    tokens = []
    M::MuseDFlash.decode(ToyTarget.new(eog_first: eog_first), ToyDrafter.new, nil, 1, limit, 10_000, width,
                         M::Sampling.new(temperature: temperature, top_p: 1.0),
                         Random.new(seed), Random.new(seed+1000), M::DFlash2::MIN_SURVIVAL) { |id| tokens << id }
    tokens
  end

  def test_widths_emit_the_same_text_for_one_seed
    [0.0, 1.0].each do |temperature|
      texts = [4, 8, 16].map { |w| run_decode(width: w, temperature: temperature, seed: 42) }
      assert_equal texts.first, texts[1]
      assert_equal texts.first, texts[2]
    end
  end

  def test_two_hundred_seeds_at_each_temperature_and_width
    [0.0, 1.0].each do |temperature|
      [4, 8, 16].each do |width|
        200.times { |seed| assert_operator run_decode(width: width, temperature: temperature, seed: seed).size, :<=, 64 }
      end
    end
  end

  def test_stops_at_an_end_token
    assert_equal [1], run_decode(width: 8, temperature: 1.0, seed: 1, eog_first: true)
  end

  def test_stops_at_the_limit_in_the_middle_of_a_path
    assert_equal 3, run_decode(width: 16, temperature: 0.0, seed: 1, limit: 3).size
  end
end
