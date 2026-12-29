require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class LanesAliasTest < Minitest::Test
  def self.paths
    model = ENV['CITRI_TEST_MODEL']
    draft = ENV['CITRI_TEST_DRAFT']
    return [model, draft] if model && draft
    start = File.expand_path('~/glimmer/serve/start.sh')
    return unless File.file?(start)
    text = File.read(start)
    root = text[/^\s*S\s*=\s*(?:"([^"]+)"|(\S+))/, 1] || text[/^\s*S\s*=\s*(?:"([^"]+)"|(\S+))/, 2]
    text.scan(/"([^"]+\.gguf)"|(\S+\.gguf)/).map { |quoted, bare| quoted || bare }
        .first(2).map { |path| path.sub(/^\$S\//, "#{root}/") }
  end

  def setup
    @paths = self.class.paths
    skip 'no test models' unless @paths&.all? { |path| path && File.file?(path) }
    gguf = Citri::Engine::MuseGlimmer15::RX7900XTX::GGUF
    @build = Citri::Engine::MuseGlimmer15::RX7900XTX::MusePromptCache.build(gguf.new(@paths[0]), gguf.new(@paths[1]), 262_144)
  end

  def test_alias_views_of_session_slots
    count = 4
    [*@build.body, @build.drafter].compact.each do |graph|
      next unless graph.session_span
      before = graph.arena_bytes
      graph.alias_sessions(count)
      assert_equal before, graph.arena_bytes, 'alias_sessions changed arena_bytes'
      words = graph.session_words
      assert_operator graph.buffer_bytes, :<, 2**32, 'buffer_bytes exceeds 32 bits'
      assert_operator graph.alias_base*4, :>=, graph.arena_bytes, 'alias views overlap the arena'
      views = (0...count).map { |s| [graph.alias_base + s*words, graph.alias_base + (s+1)*words] }
      views.each_cons(2) { |(_, b), (c, _)| assert_operator b, :<=, c, 'alias views overlap each other' }
      (0...count).each { |s| assert_equal graph.alias_base + s*words, graph.session_span.first + graph.session_shift(s) }
      assert_equal 0, graph.session_shift(nil)
    end
  end
end

class LaneScheduleTest < Minitest::Test
  ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX

  def self.graphs
    @graphs ||= begin
      paths = LanesAliasTest.paths
      if paths&.all? { |path| path && File.file?(path) }
        target, draft = paths.map { |path| ENGINE::GGUF.new(path) }
        taps = draft.metadata.fetch('dflash.target_layers')
        [0, 4, 8, 16].map do |lanes|
          ENGINE::MuseVerifierGraph.body(target, 262_144, taps: taps, batch: ENGINE::MuseGlimmer::RING_SLACK, lanes: lanes)
        end
      end
    end
  end

  def setup
    skip 'no test models' unless self.class.graphs
    @solo, @four, @eight, @sixteen = self.class.graphs
  end

  def kernels(graph) = graph.instance_variable_get(:@prompt_kernels).invert
  def schedules(graph) = graph.instance_variable_get(:@verify)
  def dispatches(graph, key) = schedules(graph).fetch(key).last

  def attention(graph, layout)
    names = kernels(graph)
    dispatches(graph, layout).select { |id,| names[id]&.first&.start_with?('muse_prompt_attention') }
  end

  def test_each_layer_runs_its_lanes_side_by_side
    (@four.product([[4, 4]]) + @eight.product([[4, 4], [8, 4]]) + @sixteen.product([[4, 4], [8, 4], [16, 4]])).each do |graph, layout|
      count, width = layout
      runs = attention(graph, layout).each_slice(count).to_a
      assert_equal graph.instance_variable_get(:@session_layers).size, runs.size
      runs.each do |run|
        params = run.map { |_, data,| data.unpack('L16') }
        q, partial, pos, first, rope, seen = [0, 3, 4, 11, 14, 15].map { |i| params.map { |p| p[i] } }
        [pos, first, rope, seen].each { |words| assert_equal [width]*(count-1), words.each_cons(2).map { |a, b| b-a } }
        assert_equal 1, q.each_cons(2).map { |a, b| b-a }.uniq.size
        stride = params[0].values_at(5, 7).reduce(:*) * 130
        assert_equal [width*stride]*(count-1), partial.each_cons(2).map { |a, b| b-a }
        assert_equal [width]*count, params.map { |p| p[12] }
      end
    end
  end

  def test_only_lane_schedules_know_the_rows_of_a_lane
    @four.each { |graph| refute schedules(graph).key?([8, 4]) }
    (@four + @eight).each { |graph| refute schedules(graph).key?([16, 4]) }
    (@four + @eight + @sixteen).each do |graph|
      names = kernels(graph)
      keys = [[[4, 4], 4], [[2, 8], 8], [[8, 4], 4], [[16, 4], 4], [16, 0]].select { |key,| schedules(graph).key?(key) }
      keys.each do |key, rows|
        ops = dispatches(graph, key).filter_map do |id,|
          name, formats = names[id]
          formats if name == 'decode_muse_prompt'
        end
        lane_ops = ops.select { |code, _| [13, 28, 29].include?(code-1) }
        assert_equal [rows], lane_ops.map(&:last).uniq, "schedule #{key}"
        assert_equal [0], (ops-lane_ops).map(&:last).uniq, "schedule #{key}"
      end
    end
  end

  def test_the_last_merge_has_a_barrier
    (@four + @eight + @sixteen).each do |graph|
      names = kernels(graph)
      merges = dispatches(graph, [4, 4]).select { |id,| names[id]&.last&.first == 14 }
      merges.each_slice(4) { |run| assert_equal [true, true, true, nil], run.map { |op| op[4] } }
    end
  end

  def test_lanes_leave_the_other_schedules_as_they_were
    shape = lambda do |graph, list|
      names = kernels(graph)
      list.map { |id, _, groups, n, independent| [names[id]&.first, groups, n, independent] }
    end
    (@solo.zip(@four) + @solo.zip(@eight) + @solo.zip(@sixteen)).each do |solo, lanes|
      schedules(solo).each_key { |width| assert_equal shape.(solo, dispatches(solo, width)), shape.(lanes, dispatches(lanes, width)), "width #{width}" }
      prefill = ->(graph) { shape.(graph, graph.instance_variable_get(:@prompt_dispatches)) }
      assert_equal prefill.(solo), prefill.(lanes)
      assert_operator ENGINE::Graph::KERNELS.size + lanes.instance_variable_get(:@variants).size + kernels(lanes).size, :<, 256
    end
  end
end

class LaneInputsTest < Minitest::Test
  VERIFIER = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseVerifier
  IDLE = VERIFIER::IDLE

  def lane(*args) = VERIFIER::Lane.new(*args)

  def test_a_full_and_a_branching_lane
    ids, pos, rope, seen = VERIFIER.lane_inputs([lane(0, [1, 2, 3, 4], nil, 10), lane(1, [5, 6, 7, 8], [nil, 0, 0, 2], 20)], 2, 4)
    assert_equal [1, 2, 3, 4, 5, 6, 7, 8], ids
    assert_equal [10, 11, 12, 13, 20, 21, 22, 23], pos
    assert_equal [10, 11, 12, 13, 20, 21, 21, 22], rope
    assert_equal [1, 3, 7, 15, 1, 3, 5, 13], seen
  end

  def test_a_short_lane_repeats_its_last_row_and_missing_lanes_are_idle
    ids, pos, rope, seen = VERIFIER.lane_inputs([lane(2, [9, 8], nil, 5)], 2, 4)
    assert_equal [9, 8, 8, 8, 0, 0, 0, 0], ids
    assert_equal [5, 6, 6, 6, IDLE, IDLE, IDLE, IDLE], pos
    assert_equal [5, 6, 6, 6, 0, 0, 0, 0], rope
    assert_equal [1, 3, 3, 3, 0, 0, 0, 0], seen
  end

  def test_a_lane_may_start_where_another_ends
    _, pos, = VERIFIER.lane_inputs([lane(0, [1, 2], nil, 0), lane(1, [3, 4], nil, 1)], 2, 2)
    assert_equal [0, 1, 1, 2], pos
  end

  def test_too_many_lanes_or_rows_raise
    assert_raises(ArgumentError) { VERIFIER.lane_inputs([lane(0, [1]*5, nil, 0)], 4, 4) }
    assert_raises(ArgumentError) { VERIFIER.lane_inputs([lane(0, [1], nil, 0)]*5, 4, 4) }
  end

  def test_advance_moves_the_slot_in_use_and_one_away
    slots = Struct.new(:current).new(0)
    verifier = VERIFIER.allocate
    { :@slots => slots, :@tokens => [1], :@position => 1, :@away => {1=>[[2], 1]} }.each do |name, value|
      verifier.instance_variable_set(name, value)
    end
    verifier.send(:advance, 0, [3, 4])
    verifier.send(:advance, 1, [5])
    assert_equal [[1, 3, 4], 3], [verifier.tokens(slot: 0), verifier.position(slot: 0)]
    assert_equal [[2, 5], 2], [verifier.tokens(slot: 1), verifier.position(slot: 1)]
  end
end

class DraftSlotTest < Minitest::Test
  ENGINE = Citri::Engine::MuseGlimmer15::RX7900XTX

  class Graph
    def gather = 0
    def inject_position = 16
    def position = 200
    def shift = 300
    def output = 500
    def anchor = 400
    def lane_input(lane) = 600+lane
    def lane_output(lane) = 500+lane
    def lattice_bytes = 4
    def lane_count = 4
    def state_ranges = []
    def session_shift(slot) = slot ? 100+slot : 0
  end

  class Arena
    attr_reader :words

    def initialize = @words = []
    def [](_offset, size) = "\0"*size
    def []=(offset, _size, data)
      @words[offset/4, data.bytesize/4] = data.unpack('L<*')
    end
  end

  def setup
    @arena = Arena.new
    slots = Struct.new(:current) do
      def join(_member); end
      def use(_slot); end
    end.new(0)
    @draft = ENGINE::MuseDraft.new(Graph.new, nil, @arena, nil, slots)
    @shifts = []
  end

  def running
    run = lambda do |*|
      @shifts << [@arena.words[300], @arena.words[16]]
      0
    end
    ENGINE::Compute.stub(:run_chain, run) { ENGINE::Compute.stub(:write_state, nil) { yield } }
  end

  def test_one_run_takes_each_lanes_deferred_rows_and_leaves_the_others
    embedding = Object.new
    def embedding.gather(_ids) = yield(0)
    def @arena.pointer(*) = 0
    @draft.instance_variable_set(:@embedding, embedding)
    running do
      @draft.inject(10, 0, 1, defer: true, slot: 1)
      @draft.inject(20, 16, 2, defer: true, slot: 2)
      @draft.lattices([[1, 11, 5], [3, 30, 6]])
      @shifts.clear
      assert_equal [101, 103, 0, 0], @arena.words.values_at(300, 316, 332, 348)
      assert_equal [1, 0, 0, 0, 0, 0, 0, 0], @arena.words[0, 8]
      assert_equal [10, 45, 0xffffffff], @arena.words.values_at(16, 32, 48)
      assert_equal [11, 30, 0xffffffff], @arena.words.values_at(200, 216, 232)
      @draft.flush_all
    end
    assert_equal [[102, 20]], @shifts
  end

  def test_deferred_rows_wait_for_their_own_slot
    running do
      @draft.inject(10, 0, 1, defer: true, slot: 0)
      @draft.inject(20, 4, 1, defer: true, slot: 1)
      assert_empty @shifts
      @draft.flush_injection(slot: 0)
      @draft.flush_all
      @draft.flush_all
    end
    assert_equal [[100, 10], [101, 20]], @shifts
  end

  def test_rewinding_one_slot_keeps_the_others_rows
    running do
      @draft.inject(10, 0, 1, defer: true, slot: 0)
      @draft.inject(20, 4, 1, defer: true, slot: 1)
      @draft.rewind(nil, slot: 0)
      @shifts.clear
      @draft.flush_all
    end
    assert_equal [[101, 20]], @shifts
  end
end
