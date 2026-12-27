require 'minitest/autorun'
require_relative '../tools/quality'

class QualityTest < Minitest::Test
  def test_tasks_are_checkable_and_facts_are_planted
    tasks = Quality.tasks((1..200).map { |i| "line #{i}\n" }.join)
    assert_operator tasks.size, :>=, 40
    assert_equal tasks.size, tasks.map { |t| t[:id] }.uniq.size
    assert(tasks.none? { |t| t[:expected].empty? })
    recall = tasks.select { |t| t[:id].start_with?('recall') }
    recall.each { |t| assert_includes t[:prompt], "is #{t[:expected]}." }
  end

  def test_answer_comes_from_the_reply_not_the_reasoning
    words = [' to=self', 'ANSWER: 1', ' to=user', 'so **ANSWER:** 12,345.']
    marks = {90 => :message, 91 => :stop, 92 => :start}
    text = Quality.messages([0, 90, 1, 91, 92, 2, 90, 3], marks, ->(id) { words.fetch(id).b })
    assert_equal 'ANSWER: 1', text[:reasoning]
    assert_equal '12345', Quality.normalize(Quality.final_answer(text[:answer]))
    assert_nil Quality.final_answer('no final line')
  end

  def test_compare_counts_differing_tasks_per_mode
    row = ->(task, correct, tokens) { {'task' => task, 'mode' => 't0', 'correct' => correct, 'truncated' => false, 'tokens' => tokens} }
    result = Quality.compare({'results' => [row.('x', true, 10), row.('y', true, 30)]},
                             {'results' => [row.('y', false, 50), row.('x', true, 10)]})
    assert_equal ['y'], result['t0'][:differing]
    assert_equal [1.0, 0.5], [result['t0'][:a][:accuracy], result['t0'][:b][:accuracy]]
    assert_equal 30.0, result['t0'][:b][:mean_tokens]
  end
end
