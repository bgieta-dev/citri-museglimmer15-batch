require 'minitest/autorun'
require 'json'
require 'tmpdir'
require_relative '../tools/compare_runs'

class CompareRunsTest < Minitest::Test
  def run_json(a, b, *args)
    Dir.mktmpdir do |dir|
      a_path = File.join(dir, 'a.json')
      b_path = File.join(dir, 'b.json')
      File.write(a_path, JSON.generate(a))
      File.write(b_path, JSON.generate(b))
      out = nil
      status = nil
      IO.popen(['ruby', File.expand_path('../tools/compare_runs.rb', __dir__), a_path, b_path, *args], err: File::NULL) do |io|
        out = io.read
      end
      status = $?.exitstatus
      [status, out]
    end
  end

  def session(prompt, seed, ids, first: 0.0, last: 1.0)
    {'prompt' => prompt, 'seed' => seed, 'tokens' => ids.each_with_index.map { |id, i| [id, first + i * 0.1] }, 'end_time' => last}
  end

  def run_hash(sessions, tok_per_sec)
    {'concurrency' => sessions.size, 'context' => 4000, 'limit' => 512, 'temperature' => 0.0,
     'total_tok_per_sec' => tok_per_sec, 'sessions' => sessions}
  end

  def test_equal_runs_pass
    a = run_hash([session('code1.txt', 1, [10, 11, 12])], 10.0)
    status, out = run_json(a, Marshal.load(Marshal.dump(a)), '--tokens')
    assert_equal 0, status, out
  end

  def test_one_difference_reported
    a = run_hash([session('code1.txt', 1, [10, 11, 12])], 10.0)
    b = run_hash([session('code1.txt', 1, [10, 99, 12])], 10.0)
    status, out = run_json(a, b, '--tokens')
    assert_equal 1, status
    assert_includes out, 'index=1'
    assert_includes out, 'id_a=11'
    assert_includes out, 'id_b=99'
  end

  def test_speed_gate_ratio_1_49_fails_and_1_50_passes
    a = run_hash([session('code1.txt', 1, [10])], 100.0)
    assert_equal 1, run_json(a, run_hash([session('code1.txt', 1, [10])], 149.0), '--speed-gate', '1.5').first
    assert_equal 0, run_json(a, run_hash([session('code1.txt', 1, [10])], 150.0), '--speed-gate', '1.5').first
  end

  def test_session_ending_early_is_a_difference
    a = run_hash([session('code1.txt', 1, [10, 11, 12])], 10.0)
    b = run_hash([session('code1.txt', 1, [10, 11])], 10.0)
    status, out = run_json(a, b, '--tokens')
    assert_equal 1, status
    assert_includes out, 'early-end'
  end
end
