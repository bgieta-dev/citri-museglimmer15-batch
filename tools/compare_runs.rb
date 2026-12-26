#!/usr/bin/env ruby
require 'json'

module CompareRuns
  module_function

  def compare(a, b, tokens: true, speed_gate: nil)
    pairs = pair_sessions(a['sessions'], b['sessions'])
    token_diffs = tokens ? pairs.filter_map { |p| first_difference(p) } : []
    speed = speed_gate ? speed_check(a, b, speed_gate) : nil
    ok = (token_diffs.empty? || !tokens) && (!speed || speed[:pass])
    {ok: ok, tokens_checked: tokens, token_differences: token_diffs, speed_gate: speed}
  end

  def pair_sessions(a_sessions, b_sessions)
    by_key = {}
    b_sessions.each { |s| by_key[[s['prompt'], s['seed']]] = s }
    a_sessions.filter_map { |s| b = by_key[[s['prompt'], s['seed']]]; [s, b] if b }
  end

  def first_difference(pair)
    a, b = pair
    ids_a = a['tokens'].map(&:first)
    ids_b = b['tokens'].map(&:first)
    [ids_a.size, ids_b.size].min.times do |i|
      next if ids_a[i] == ids_b[i]
      return {prompt: a['prompt'], seed: a['seed'], index: i, id_a: ids_a[i], id_b: ids_b[i]}
    end
    return nil if ids_a.size == ids_b.size
    {prompt: a['prompt'], seed: a['seed'], index: [ids_a.size, ids_b.size].min,
     id_a: ids_a[ids_a.size], id_b: ids_b[ids_b.size], early_end: true}
  end

  def speed_check(a, b, gate)
    ratio = b['total_tok_per_sec'].fdiv(a['total_tok_per_sec'])
    {gate: gate, ratio: ratio, pass: ratio >= gate,
     a_tok_per_sec: a['total_tok_per_sec'], b_tok_per_sec: b['total_tok_per_sec']}
  end
end

if __FILE__ == $PROGRAM_NAME
  args = ARGV.dup
  speed_gate = nil
  if (i = args.index('--speed-gate'))
    speed_gate = args.delete_at(i + 1).to_f
    args.delete_at(i)
  end
  tokens = args.delete('--tokens')
  abort "usage: #{$0} A.json B.json [--speed-gate R] [--tokens]" unless args.size == 2
  a_path, b_path = args
  a = JSON.parse(File.read(a_path))
  b = JSON.parse(File.read(b_path))
  result = CompareRuns.compare(a, b, tokens: !!tokens, speed_gate: speed_gate)
  puts format('%-20s %-6s %8s %8s  %s', 'prompt', 'seed', 'A tok/s', 'B tok/s', 'result')
  result[:speed_gate] ? puts(format('%-20s %-6s %8.2f %8.2f  ratio %.4f (gate %.4f) %s',
                                    'total', '', result[:speed_gate][:a_tok_per_sec], result[:speed_gate][:b_tok_per_sec],
                                    result[:speed_gate][:ratio], speed_gate, result[:speed_gate][:pass] ? 'pass' : 'FAIL')) : nil
  result[:token_differences].each do |d|
    puts "difference prompt=#{d[:prompt]} seed=#{d[:seed]} index=#{d[:index]} id_a=#{d[:id_a].inspect} id_b=#{d[:id_b].inspect}#{' early-end' if d[:early_end]}"
  end
  puts result[:token_differences].empty? && !tokens ? '(token check not requested)' : nil
  puts JSON.generate(result.transform_keys(&:to_s).tap do |h|
    h['token_differences'] = result[:token_differences].map { |d| d.transform_keys(&:to_s) }
  end)
  exit(result[:ok] ? 0 : 1)
end
