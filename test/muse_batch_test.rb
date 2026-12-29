require 'minitest/autorun'
require 'timeout'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_batch'

M = Citri::Engine::MuseGlimmer15::RX7900XTX
module M::Vocab
  def self.eog?(_vocab, id) = id == 15
end

class MuseBatchTest < Minitest::Test
  LOST = Citri::PromptCache::Lost
  CAPACITY = 10_000

  class Slots
    attr_reader :current
    def initialize = @current = 0
    def use(slot) = @current = slot
  end

  class Drafter
    attr_reader :pending

    def initialize(slots, log)
      @slots, @log = slots, log
      @pending = {}
      rng = Random.new(11)
      row = -> { (0...16).to_a.concat(Array.new(256) { |i| i%16 < 4 ? 2*rng.rand : -30.0 }).pack('e*') }
      @lattice = 7.times.map { row.() }.join
      @rest = 8.times.map { row.() }.join
    end

    def lattice(_pos, _anchor, slot: @slots.current)
      @pending.delete(slot)
      @lattice
    end

    def rest_lattice = @rest

    def lattices(requests)
      requests.map { |slot, position, anchor| lattice(position, anchor, slot: slot) }
    end

    def inject(_position, _first, _count, defer: false, slot: @slots.current)
      defer ? @pending[slot] = true : @pending.delete(slot)
    end

    def flush_all
      @log << :flush_all
      @pending.clear
    end
  end

  class Target
    attr_accessor :fail_at
    attr_reader :runs, :stale, :layouts

    def initialize(slots, log)
      @slots, @log = slots, log
      rng = Random.new(11)
      @table = Hash.new
      (0...16).each { |a| (0...16).each { |b| @table[[a, b]] = Array.new(16) { |t| t < 4 ? 1.5*rng.rand : -30.0 } } }
      @history = Hash.new { |h, slot| h[slot] = [0, slot || 0] }
      @runs = 0
      @stale = 0
      @layouts = []
    end

    attr_accessor :drafter
    def widest = 16
    def history(slot) = @history[slot]
    def reset(slot) = @history.delete(slot)
    def position(slot: @slots.current) = @history[slot].size

    def run_started
      @runs += 1
      @stale += 1 unless drafter.pending.empty?
      raise 'device lost' if @runs == fail_at
      sleep 0
    end

    def rows(slot, ids, parents)
      texts = []
      ids.each_with_index do |id, i|
        before = i.zero? ? @history[slot] : texts[parents ? parents[i] : i-1]
        texts << before + [id]
      end
      [texts, texts.map { |t| (0...16).zip(@table[t.last(2)]).flatten.pack('L<e'*16) }]
    end

    def verify_lanes(lanes, layout)
      @layouts << layout
      run_started
      @last = lanes.to_h { |l| [l.slot, rows(l.slot, l.ids, l.parents)] }
      lanes.map { |l| @last[l.slot].last }
    end

    def commit_lanes(lanes, kept, _layout)
      lanes.zip(kept) { |l, keep| @history[l.slot] = @last[l.slot].first[keep.last] }
    end

    def verify(ids, parents: nil)
      run_started
      @texts, rows = rows(@slots.current, ids, parents)
      rows
    end

    def commit(keep) = @history[@slots.current] = @texts[keep.last]
  end

  class Rig
    attr_reader :log, :slots, :target, :drafter, :batch, :released, :gpu

    def initialize(capacity: CAPACITY, during_hand_over: nil)
      @log = []
      @slots = Slots.new
      @target = Target.new(@slots, @log)
      @drafter = Drafter.new(@slots, @log)
      @target.drafter = @drafter
      @released = 0
      gpu = @gpu = Mutex.new
      drive = lambda do |&block|
        gpu.synchronize do
          block.call(lambda do |&before|
            before.call
            @log << [:hand_over, @drafter.pending.size]
            gpu.unlock
            begin
              during_hand_over&.call(self)
              Thread.pass
            ensure
              gpu.lock
            end
          end)
        end
      end
      release = -> { @released += 1 if gpu.owned? }
      @batch = M::MuseBatch.new(@target, @drafter, capacity, @slots, drive: drive, release: release)
    end
  end

  def decoding(seed, limit)
    M::MuseDecoding.new(nil, 1, limit, M::Sampling.new(temperature: 1.0, top_p: 1.0), Random.new(seed), Random.new(seed+1000))
  end

  def alone(slot, seed, limit)
    slots = Slots.new
    slots.use(slot)
    target = Target.new(slots, [])
    drafter = Drafter.new(slots, [])
    target.drafter = drafter
    tokens = []
    M::MuseDFlash.decode(target, drafter, nil, 1, limit, CAPACITY, 16, M::Sampling.new(temperature: 1.0, top_p: 1.0),
                         Random.new(seed), Random.new(seed+1000), M::DFlash2::MIN_SURVIVAL) { |id| tokens << id }
    tokens
  end

  def request(rig, slot, seed, limit)
    Thread.new do
      tokens = []
      rig.batch.run(slot, decoding(seed, limit)) { |id| tokens << id }
      tokens
    end
  end

  def finish(threads) = Timeout.timeout(30) { threads.map(&:value) }

  def test_one_to_four_members_reply_as_alone
    (1..4).each do |count|
      rig = Rig.new
      replies = finish(count.times.map { |slot| request(rig, slot, 40+slot, 60) })
      assert_equal count.times.map { |slot| alone(slot, 40+slot, 60) }, replies
      assert_equal 0, rig.target.stale
    end
  end

  def test_eight_members_verify_as_one_eight_lane_round
    rig = Rig.new
    threads = nil
    rig.gpu.synchronize do
      threads = 8.times.map { |slot| request(rig, slot, 40+slot, 40) }
      Timeout.timeout(30) { Thread.pass until rig.batch.instance_variable_get(:@members).size == 8 }
    end
    assert_equal 8.times.map { |slot| alone(slot, 40+slot, 40) }, finish(threads)
    assert_equal [8, 4], rig.target.layouts.first
  end

  def test_sixteen_members_verify_as_one_sixteen_lane_round
    rig = Rig.new
    threads = nil
    rig.gpu.synchronize do
      threads = 16.times.map { |slot| request(rig, slot, 40+slot, 40) }
      Timeout.timeout(30) { Thread.pass until rig.batch.instance_variable_get(:@members).size == 16 }
    end
    assert_equal 16.times.map { |slot| alone(slot, 40+slot, 40) }, finish(threads)
    assert_equal [16, 4], rig.target.layouts.first
  end

  def test_members_near_the_context_end_get_solo_rounds
    rig = Rig.new(capacity: 40)
    replies = finish(3.times.map { |slot| request(rig, slot, 7+slot, 20) })
    assert_equal 3.times.map { |slot| alone(slot, 7+slot, 20) }, replies
  end

  def test_members_join_and_leave_at_round_boundaries
    200.times do |schedule|
      rng = Random.new(schedule)
      rig = Rig.new
      plans = Array.new(rng.rand(2..4)) { |slot| [slot, rng.rand(1000), rng.rand(1..24), rng.rand(0..6), rng.rand(1..30)] }
      threads = plans.map do |slot, seed, limit, delay, leave_after|
        Thread.new do
          delay.times { sleep 0 }
          tokens = []
          catch(:stop) do
            rig.batch.run(slot, decoding(seed, limit)) do |id|
              tokens << id
              throw :stop if tokens.size == leave_after
            end
          end
          tokens
        end
      end
      expected = plans.map { |slot, seed, limit, _, leave_after| alone(slot, seed, limit).first(leave_after) }
      assert_equal expected, finish(threads), "schedule #{schedule}"
      assert_equal 0, rig.target.stale, "schedule #{schedule}"
    end
  end

  def test_a_member_that_raises_or_throws_leaves_the_others_unchanged
    rig = Rig.new
    others = [0, 1].map { |slot| request(rig, slot, 40+slot, 60) }
    raising = Thread.new do
      assert_raises(IOError) { rig.batch.run(2, decoding(1, 60)) { raise IOError, 'gone' } }
    end
    throwing = Thread.new do
      catch(:stop) { rig.batch.run(3, decoding(2, 60)) { throw :stop, 'stop' } }
    end
    finish([raising, throwing])
    assert_equal [alone(0, 40, 60), alone(1, 41, 60)], finish(others)
  end

  def test_rows_are_flushed_before_every_hand_over
    rig = Rig.new
    finish(3.times.map { |slot| request(rig, slot, slot, 40) })
    hand_overs = rig.log.each_index.select { |i| rig.log[i].is_a?(Array) }
    refute_empty hand_overs
    hand_overs.each do |i|
      assert_equal :flush_all, rig.log[i-1]
      assert_equal 0, rig.log[i].last
    end
    rig.gpu.synchronize { assert_empty rig.drafter.pending }
  end

  def test_a_device_error_reaches_all_members_and_a_later_request_drives_again
    rig = Rig.new
    rig.target.fail_at = 1
    joined = Queue.new
    threads = nil
    rig.gpu.synchronize do
      threads = 3.times.map do |slot|
        Thread.new do
          rig.batch.run(slot, decoding(slot, 200)) { joined << true }
          nil
        rescue LOST => e
          e
        end
      end
      Timeout.timeout(30) { 3.times { joined.pop } }
    end
    errors = finish(threads)
    assert errors.all? { |e| e.is_a?(LOST) }, errors.inspect
    Timeout.timeout(30) { Thread.pass until rig.released == 1 }
    assert_equal alone(0, 9, 30), finish([request(rig, 0, 9, 30)]).first
    assert_equal 1, rig.released
  end

  def test_a_lost_device_state_fails_the_members_without_touching_it
    rounds_at_loss = nil
    rig = Rig.new(during_hand_over: lambda do |r|
      next if rounds_at_loss
      rounds_at_loss = r.target.runs
      r.batch.lose
    end)
    assert_raises(LOST) { Timeout.timeout(30) { rig.batch.run(0, decoding(1, 200)) {} } }
    assert_equal rounds_at_loss, rig.target.runs
    assert_raises(LOST) { rig.batch.run(1, decoding(2, 200)) {} }
    assert_equal 0, rig.released
  end

  def test_emit_runs_on_the_request_thread
    rig = Rig.new
    threads = 3.times.map do |slot|
      Thread.new do
        seen = []
        rig.batch.run(slot, decoding(slot, 30)) { seen << Thread.current }
        assert_equal [Thread.current], seen.uniq
      end
    end
    finish(threads)
  end
end
