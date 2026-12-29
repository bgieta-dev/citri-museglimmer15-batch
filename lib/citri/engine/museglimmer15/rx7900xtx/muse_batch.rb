require 'citri/prompt_cache'
require_relative 'muse_verifier'
require_relative 'muse_decoding'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Decodes the lent conversations of several requests together. One thread
  # holds the GPU and runs the rounds; each request's thread writes its own
  # tokens. Deferred drafter rows are injected before every target run,
  # hand-over and the driver's end.
  class MuseBatch
    LAYOUTS = {2=>[2, 8], 3=>[4, 4], 4=>[4, 4], **(5..8).to_h { |n| [n, [8, 4]] }, **(9..16).to_h { |n| [n, [16, 4]] }}.freeze
    LANES = LAYOUTS.keys.max
    LANE_ROWS = 16
    Member = Struct.new(:slot, :decoding, :tokens)
    # A lane's block, which the drafter's run for all lanes has made. Lanes
    # verify at most eight rows, so none asks for the other proposals.
    Forecast = Struct.new(:block) do
      def lattice(_position, _anchor) = block
    end

    # drive: as Citri::PromptCache#drive_generation. release: drops the device
    # state, called with the GPU held.
    def initialize(target, drafter, capacity, slots, drive:, release:)
      @target, @drafter, @capacity, @slots, @drive, @release = target, drafter, capacity, slots, drive, release
      @members = []
      @mutex, @changed = Mutex.new, ConditionVariable.new
      @driver = nil
      @busy = @lost = false
      @leaving = 0
    end

    # The target and the drafter are gone. Called with the GPU held.
    def lose = @lost = true

    def run(slot, decoding)
      member = Member.new(slot, decoding, Thread::Queue.new)
      decoding.emit = member.tokens.method(:push)
      decoding.start ? join(member) : member.tokens << :done
      while (id = member.tokens.pop) != :done
        raise id if id.is_a?(Exception)
        yield id
      end
    ensure
      leave(member)
    end

    private

    def join(member)
      @mutex.synchronize do
        raise Citri::PromptCache::Lost, 'the device state was lost' if @lost
        @members << member
        @driver ||= Thread.new { drive }
      end
    end

    # Waits for at most the round that runs: the driver starts no other one
    # while somebody leaves.
    def leave(member)
      @mutex.synchronize do
        @leaving += 1
        begin
          @changed.wait(@mutex) while @busy && @members.include?(member)
          @members.delete(member)
        ensure
          @leaving -= 1
          @changed.broadcast
        end
      end
    end

    def drive
      @drive.call do |hand_over|
        while (members = start_round)
          begin
            round(members)
          ensure
            end_round
          end
          hand_over.call { @drafter.flush_all }
        end
        @drafter.flush_all unless @lost
      rescue StandardError => e
        fail_members(e)
        @release.call
      end
    rescue StandardError => e
      fail_members(e)
    end

    def start_round
      @mutex.synchronize do
        @changed.wait(@mutex) while @leaving.positive?
        fail_locked('the device state was lost') if @lost
        if @members.empty?
          @driver = nil if @driver == Thread.current
          next
        end
        @busy = true
        @members.dup
      end
    end

    def end_round
      @mutex.synchronize do
        @busy = false
        @changed.broadcast
      end
    end

    def fail_members(error)
      warn "error: batched decoding failed: #{error.class}: #{error.message}"
      @mutex.synchronize { fail_locked("batched decoding failed: #{error.message}") }
    end

    def fail_locked(message)
      @members.each { |member| member.tokens << Citri::PromptCache::Lost.new(message) }
      @members.clear
      @driver = nil if @driver == Thread.current
      @changed.broadcast
    end

    def round(members)
      far, near = members.partition { |m| @target.position(slot: m.slot)+LANE_ROWS <= @capacity }
      far.each_slice(LANES) { |group| group.size > 1 ? lane_round(group) : near.concat(group) }
      near.each { |member| solo_round(member) }
    end

    def lane_round(group)
      layout = LAYOUTS.fetch(group.size)
      width = layout.last
      positions = group.map { |m| @target.position(slot: m.slot) }
      blocks = @drafter.lattices(group.zip(positions).map { |m, position| [m.slot, position, m.decoding.anchor] })
      lanes = group.zip(positions, blocks).map do |m, position, block|
        ids, parents = m.decoding.propose(Forecast.new(block), position, width)
        MuseVerifier::Lane.new(m.slot, [m.decoding.anchor]+ids, parents, position)
      end
      @drafter.flush_all
      rows = @target.verify_lanes(lanes, layout)
      settled = group.zip(rows).map { |m, lane_rows| m.decoding.settle(lane_rows) }
      kept = settled.map { |path, _| [0]+path }
      @target.commit_lanes(lanes, kept, layout)
      lanes.each_with_index { |l, i| @drafter.inject(l.position, i*width, kept[i].size, defer: true, slot: l.slot) }
      group.zip(settled) { |member, (path, next_id)| deliver(member, path, next_id) }
    end

    def solo_round(member)
      @slots.use(member.slot)
      decoding = member.decoding
      position = @target.position
      widest = @target.widest
      fits = [widest, 8].find { |w| w <= widest && position+w <= @capacity }
      ids, parents = decoding.propose(@drafter, position, fits)
      @drafter.flush_all
      rows = @target.verify([decoding.anchor]+ids, parents: parents)
      path, next_id = decoding.settle(rows)
      @target.commit([0]+path)
      @drafter.inject(position, 0, 1+path.size, defer: true)
      deliver(member, path, next_id)
    end

    def deliver(member, path, next_id)
      member.decoding.note_round
      member.decoding.deliver(path, next_id)
      return if member.decoding.live?
      @mutex.synchronize { member.tokens << :done if @members.delete(member) }
    end
  end
end
