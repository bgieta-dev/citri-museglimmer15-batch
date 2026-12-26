require 'minitest/autorun'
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
