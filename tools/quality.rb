#!/usr/bin/env ruby
require 'json'
require 'optparse'

class Quality
  FILLER = File.join(__dir__, 'prompts', 'filler.txt').freeze
  MODES = [['t0', 0.0, 1], ['t1s1', 1.0, 1], ['t1s2', 1.0, 2]].freeze
  INSTRUCTION = "\n\nEnd your reply with a line of the form `ANSWER: <value>` containing only the value.".freeze

  ARITHMETIC = [
    ['A shop sells 17 crates of 48 bottles each at 3 coins a bottle, then refunds 125 coins. How many coins does it keep?', 17*48*3 - 125],
    ['Compute 7919 * 6733 - 104729.', 7919*6733 - 104_729],
    ['A tank holds 2400 litres. It drains 35 litres a minute for 24 minutes, then fills 58 litres a minute for 13 minutes. How many litres are in it?', 2400 - 35*24 + 58*13],
    ['What is the remainder when 3 to the power 100 is divided by 94?', 3.pow(100, 94)],
    ['What is the sum of all multiples of 3 or 5 below 2000?', (1...2000).select { |n| n % 3 == 0 || n % 5 == 0 }.sum],
    ['A price of 4800 rises by 25%, then falls by 15%, then rises by 10%. What is the final price?', 4800*125*85*110 / 1_000_000],
    ['A train covers 360 km at 90 km/h, waits 35 minutes, then covers 210 km at 70 km/h. How many minutes does the whole trip take?', 240 + 35 + 180],
    ['Compute the greatest common divisor of 1071000 and 462000.', 1_071_000.gcd(462_000)],
    ['How many integers from 1 to 1000 are divisible by neither 2, 3 nor 5?', (1..1000).count { |n| [2, 3, 5].none? { |d| n % d == 0 } }],
    ['Compute the sum of the squares of the integers from 37 to 84 inclusive.', (37..84).sum { |n| n*n }],
    ['In how many ways can a committee of 4 be chosen from 15 people if two particular people refuse to serve together?', (0...15).to_a.combination(4).count { |c| !(c.include?(0) && c.include?(1)) }],
    ['A worker earns 23 per hour for the first 40 hours of a week and time and a half after that. What are the earnings for weeks of 46, 38 and 52 hours together?', [46, 38, 52].sum { |h| [h, 40].min*46 + [h-40, 0].max*69 } / 2],
  ].freeze

  TRACING = [
    'x = 4; 10.times { |i| x = i.even? ? x*3 : x-2 }; x',
    'a = [5, 2, 9, 1, 7]; a.sort.each_slice(2).map(&:sum).reduce(0) { |s, v| s*10 + v }',
    's = "mississippi"; s.chars.chunk_while { |a, b| a == b }.map { |g| "#{g.size}#{g[0]}" }.join',
    'h = Hash.new(0); (1..50).each { |n| h[n % 7] += n }; h.max_by { |_, v| v }.first',
    'f = ->(n) { n < 2 ? n : f.(n-1) + 2*f.(n-2) }; f.(12)',
    'q = [1, 2, 3, 4, 5, 6, 7]; q.push(q.shift + q.shift) while q.size > 2; q.first * 100 + q.last',
    'i = 0; j = 100; while i < j do i += 3; j -= i % 4 end; i + j',
    'w = %w[pear fig apple kiwi banana]; w.sort_by { |x| [x.size, x] }.map { |x| x[-1] }.join',
    'n = 1234567; n = n.digits.sum * 97 while n > 100 && n.even? == false; n',
    'm = [[1,2,3],[4,5,6],[7,8,9]]; 3.times { m = m.transpose.map(&:reverse) }; m.map(&:first).join',
  ].map { |code| ["What value does this Ruby program evaluate to?\n\n```ruby\n#{code}\n```", eval(code)] }.freeze

  LOGIC = [
    ['All bloops are razzies and all razzies are lazzies. Are all bloops necessarily lazzies? Answer yes or no.', 'yes'],
    ['Anna is older than Ben. Carl is younger than Ben. Dana is older than Anna. Who is the second oldest?', 'Anna'],
    ['Knights always tell the truth and knaves always lie. A says: "We are both knaves." Which of A and B is a knight? Answer with one letter.', 'B'],
    ['If the day after tomorrow is Friday, what day was yesterday?', 'Tuesday'],
    ['Runners P, Q, R, S and T race without ties. T finished last. R finished immediately before T. Q finished first. P finished before S. Who finished third? Answer with one letter.', 'S'],
    ['Three boxes are labelled "apples", "oranges" and "mixed", and every label is wrong. A fruit drawn from the box labelled "mixed" is an apple. What does the box labelled "oranges" contain: apples, oranges or mixed?', 'mixed'],
    ['100 lockers start closed. For every k from 1 to 100, person k toggles every k-th locker. How many lockers are open at the end?', 10],
    ['Kim, Lee, Max and Nia sit in seats 1 to 4, left to right. Kim is in neither end seat. Lee sits immediately left of Kim. Max is in seat 4. Nia is not in seat 1. Which seat number is Nia in?', 3],
    ['5 machines make 5 widgets in 5 minutes. How many minutes do 100 machines need to make 100 widgets?', 5],
    ['A snail at the bottom of a 10 m wall climbs 3 m each day and slides 2 m each night. On which day does it reach the top?', 8],
  ].freeze

  CODING = [
    ['Write a short function that tests primality, then use it to give the sum of all primes below 200.',
     (2...200).select { |n| (2..Integer.sqrt(n)).none? { |d| n % d == 0 } }.sum],
    ['Write a function for the Collatz sequence (halve if even, else 3n+1), then give the number of steps it takes 97 to reach 1.',
     Enumerator.produce(97) { |n| n.even? ? n/2 : 3*n+1 }.take_while { |n| n != 1 }.size],
    ['Write a function that tests for palindromes, then give how many integers from 100 to 999 are palindromes divisible by 7.',
     (100..999).count { |n| n % 7 == 0 && n.to_s == n.to_s.reverse }],
    ['Write a function that converts an integer to base 7, then give 100000 in base 7.', 100_000.to_s(7)],
  ].freeze

  FACTS = [
    ['the access phrase for the Varnholt archive', 'copper-heron-42'],
    ['the number of spare rotors in the Quillby depot', '317'],
    ['the surname of the night supervisor at Orsk station', 'Malinverni'],
    ['the calibration offset of sensor ZK-9', '-0.0473'],
    ['the colour of the emergency cabinet in hall Tessaly', 'turquoise'],
    ['the ticket number of the Brume coolant leak', 'HX-88213'],
    ['the city where the Pellory prototype is stored', 'Ljubljana'],
    ['the maximum load of crane Ardent in kilograms', '6450'],
    ['the codename of the replacement for the Sable scheduler', 'Marigold'],
    ['the year the Dunmore turbine was last overhauled', '2017'],
  ].freeze

  def self.tasks(filler)
    plain = {arithmetic: ARITHMETIC, tracing: TRACING, logic: LOGIC, coding: CODING}.flat_map do |category, list|
      list.each_with_index.map { |(question, expected), i| {id: "#{category}-#{i}", prompt: question + INSTRUCTION, expected: expected.to_s} }
    end
    document = plant(filler)
    recall = FACTS.each_with_index.map do |(what, value), i|
      {id: "recall-#{i}", expected: value,
       prompt: "Read the document below, then answer the question after it.\n\n<document>\n#{document}\n</document>\n\n" \
               "According to the notes in the document, what is #{what}?#{INSTRUCTION}"}
    end
    recall + plain
  end

  def self.plant(filler)
    lines = filler.lines
    order = [3, 7, 0, 9, 5, 1, 8, 2, 6, 4]
    step = lines.size / (order.size + 1)
    order.each_with_index.reverse_each do |fact, slot|
      what, value = FACTS[fact]
      lines.insert(step * (slot+1), "\nNote: #{what} is #{value}.\n\n")
    end
    lines.join
  end

  def self.normalize(value)
    text = value.to_s.strip.delete('*`$"\'').sub(/[.\s]+\z/, '').downcase
    text.match?(/\A-?\d{1,3}(,\d{3})+(\.\d+)?\z/) ? text.delete(',') : text
  end

  def self.final_answer(text)
    text.scan(/ANSWER:[*`\s]*([^\n]+)/i).last&.first
  end

  def self.messages(ids, marks, piece)
    header = +''.b
    body = nil
    found = {reasoning: +''.b, answer: +''.b}
    ids.each do |id|
      case marks[id]
      when :message
        body = header.match?(/\bto=self\b/) ? found[:reasoning] : found[:answer]
        header = nil
      when :stop, :start
        body = nil
        header = +''.b
      else
        (header || body)&.<<(piece.(id))
      end
    end
    found.transform_values { |s| s.force_encoding('UTF-8').scrub }
  end

  def self.compare(a, b)
    others = b['results'].to_h { |r| [[r['task'], r['mode']], r] }
    a['results'].group_by { |r| r['mode'] }.to_h do |mode, rows|
      pairs = rows.filter_map { |r| (other = others[[r['task'], mode]]) && [r, other] }
      side = ->(list) do
        {accuracy: list.count { |r| r['correct'] }.fdiv(list.size), truncated: list.count { |r| r['truncated'] },
         mean_tokens: list.sum { |r| r['tokens'] }.fdiv(list.size)}
      end
      differing = pairs.select { |x, y| x['correct'] != y['correct'] }.map { |x, _| x['task'] }
      [mode, {tasks: pairs.size, a: side.(pairs.map(&:first)), b: side.(pairs.map(&:last)), differing: differing}]
    end
  end

  def self.report(comparison)
    comparison.map do |mode, c|
      a, b = c.values_at(:a, :b)
      format("%-5s tasks=%d accuracy A=%.3f B=%.3f differ=%d truncated A=%d B=%d mean_tokens A=%.1f B=%.1f %s",
             mode, c[:tasks], a[:accuracy], b[:accuracy], c[:differing].size, a[:truncated], b[:truncated],
             a[:mean_tokens], b[:mean_tokens], c[:differing].join(',')).rstrip
    end
  end

  def initialize(opts)
    @opts = opts
  end

  def run
    $LOAD_PATH.unshift(File.join(@opts[:core], 'lib'), File.join(@opts[:engine], 'lib'))
    require 'citri/engine/museglimmer15/rx7900xtx'
    muse = Citri::Engine::MuseGlimmer15::RX7900XTX
    engine = new_engine(muse)
    begin
      vocab = muse::Vocab.open(@opts[:model])
      results = generate_all(muse, engine.prompt_cache, vocab)
      File.write(@opts[:out], JSON.pretty_generate(**@opts.slice(:concurrency, :batch, :context, :limit, :reasoning), results: results))
      MODES.each do |mode, *|
        rows = results.select { |r| r[:mode] == mode }
        puts "#{mode}: #{rows.count { |r| r[:correct] }}/#{rows.size} correct, #{rows.count { |r| r[:truncated] }} truncated"
      end
    ensure
      muse::Vocab.close(vocab) if vocab
      engine&.close
    end
  end

  private

  def new_engine(muse)
    sessions = [@opts[:concurrency], 4].max
    kwargs = {model: @opts[:model], draft: @opts[:draft], parallel: sessions, gpu_sessions: sessions, context_size: [@opts[:context] + 8192, 32_768].max, vision: false}
    kwargs[:batch_decode] = true if @opts[:batch]
    muse.new(**kwargs)
  rescue ArgumentError => e
    abort "engine does not accept batch_decode (drop --batch for the old engine): #{e.message}" if @opts[:batch]
    raise
  end

  def filler_text(muse, vocab)
    text = File.binread(FILLER).force_encoding('UTF-8')
    tokens = muse::Vocab.tokens(vocab, text).size
    text[0, text.size * @opts[:context] / tokens]
  end

  def generate_all(muse, cache, vocab)
    specials = muse::Chat.index_specials(muse::Vocab.specials(vocab).sort_by { |_, text, _| -text.bytesize })
    marks = {'<|message|>' => :message, '<|eom|>' => :stop, '<|eot|>' => :stop, '<|start|>' => :start}
              .transform_keys { |t| muse::Vocab.tokens(vocab, t, true, false).fetch(0) }
    model = muse::GGUF.new(@opts[:model])
    queue = Thread::Queue.new
    self.class.tasks(filler_text(muse, vocab)).each do |task|
      chat = muse::MuseChat.new([{'role' => 'user', 'content' => task[:prompt]}], [], 'auto', reasoning: @opts[:reasoning])
      ids = muse::Chat.tokens(vocab, specials, chat.prompt)
      MODES.each { |mode| queue << [task, ids, *mode] }
    end
    queue.close
    total = queue.size
    done = Thread::Queue.new
    Array.new(@opts[:concurrency]) do
      Thread.new do
        while (task, ids, mode, temperature, seed = queue.pop)
          sampling = muse::MuseSampling.new(model: model, temperature: temperature)
          output = []
          cache.generate(ids, @opts[:limit], sampling: sampling, seed: seed, reuse: false) { |id| output << id }
          text = self.class.messages(output, marks, ->(id) { muse::Vocab.piece(vocab, id) })
          answer = self.class.final_answer(text[:answer])
          done << {task: task[:id], mode: mode, expected: task[:expected], answer: answer,
                   correct: self.class.normalize(answer) == self.class.normalize(task[:expected]),
                   truncated: output.size >= @opts[:limit], tokens: output.size, **text.transform_keys(answer: :text)}
          warn "#{done.size}/#{total} #{task[:id]} #{mode} tokens=#{output.size}"
        end
      end
    end.each(&:join)
    Array.new(done.size) { done.pop }.sort_by { |r| [r[:mode], r[:task]] }
  end
end

return unless __FILE__ == $PROGRAM_NAME

options = {concurrency: 4, context: 30_000, limit: 4096, reasoning: 'low', batch: false}
compare = false
OptionParser.new do |o|
  o.on('--engine DIR') { |v| options[:engine] = v }
  o.on('--core DIR') { |v| options[:core] = v }
  o.on('--model FILE') { |v| options[:model] = v }
  o.on('--draft FILE') { |v| options[:draft] = v }
  o.on('--concurrency N', Integer) { |v| options[:concurrency] = v }
  o.on('--context C', Integer) { |v| options[:context] = v }
  o.on('--limit N', Integer) { |v| options[:limit] = v }
  o.on('--reasoning LEVEL') { |v| options[:reasoning] = v }
  o.on('--batch') { options[:batch] = true }
  o.on('--out FILE') { |v| options[:out] = v }
  o.on('--compare') { compare = true }
end.parse!

if compare
  abort 'usage: --compare A.json B.json' unless ARGV.size == 2
  puts Quality.report(Quality.compare(*ARGV.map { |f| JSON.parse(File.read(f)) }))
else
  %w[engine core model draft out].each { |k| abort "missing --#{k}" unless options[k.to_sym] }
  abort '--concurrency must be between 1 and 16' unless options[:concurrency].between?(1, 16)
  Quality.new(options).run
end
