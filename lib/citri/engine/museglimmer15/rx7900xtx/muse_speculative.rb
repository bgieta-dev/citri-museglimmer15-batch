require_relative 'base'
require_relative 'muse_decoding'
require_relative 'muse_verifier'
require_relative 'muse_drafter'
require_relative 'muse_sampling'
require_relative 'dflash2'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Runs the Muse Glimmer drafter on the target's device. Committed rows
  # stay in the target's tap groups: the drafter gathers them on the GPU, so
  # they must be injected before the target's next run replaces them.
  # Deferred rows (at most sixteen) run with the next forecast; others run
  # at once, sixteen at a time, without a forecast.
  class MuseDraft
    # With a lifetime (the server's), the drafter outlives the block and can
    # save and restore its K/V rings.
    # graph: the MuseDrafter, when the caller built it (for a SharedRegion,
    # region:). slots: the SessionSlots, if there are several.
    def self.open(draft, target, capacity, verifier, lifetime: nil, graph: nil, region: nil, slots: nil)
      contexts, offsets = verifier.tap_sources.transpose
      graph ||= MuseDrafter.new(draft, target, capacity, sources: offsets)
      raise ArgumentError, "the drafter's sources are not the verifier's taps" unless graph.sources == offsets
      embedding = Weights::MappedRows.new(target.path, target.tensors.fetch('token_embd.weight'))
      lifetime&.defer { embedding.close }
      graph.run(resident: true, shared: contexts, lifetime: lifetime, region: [region, slots]) do |ctx, arena, _|
        yield new(graph, ctx, arena, embedding, slots)
      end
    ensure
      embedding&.close unless lifetime
    end

    def state_bytes = @graph.state_ranges.sum { |_, words| words*4 }

    # The arena as uploaded, after another user of the shared region.
    def restore_image = Compute.check(Compute.restore_image(@ctx))

    # The K/V rings after the committed rows, including a deferred set, as
    # [ranges, nil] for the prompt cache.
    def snapshot(slot: nil)
      @slots&.use(slot) if slot
      flush_injection(slot: slot || current_slot)
      Compute.check(Compute.run_chain([@ctx], 1, Compute::SAVE_STATE))
      [Compute.read_state(@arena, @graph.state_ranges), nil]
    end

    # Rings from a snapshot, or cleared (nil): a cleared drafter sees no
    # context until rows are injected again.
    def rewind(snapshot, slot: nil)
      @slots&.use(slot) if slot
      @pending.delete(slot || current_slot)
      Compute.write_state(@arena, @graph.state_ranges, snapshot&.first)
      Compute.check(Compute.run_chain([@ctx], 1, Compute::LOAD_STATE))
    end

    # Injects a session's deferred set now, while the target's last run still
    # holds its rows.
    def flush_injection(slot: current_slot)
      pending = @pending.delete(slot)
      forecast(pending, pending[0], 0, MuseDrafter::INJECT_MODE, slot: slot) if pending
    end

    def flush_all = @pending.keys.each { |slot| flush_injection(slot: slot) }

    # The rows to inject are in memory that all sessions use.
    def leave_slot(slot) = flush_injection(slot: slot)
    def enter_slot(_slot); end

    def current_slot = @slots&.current

    def initialize(graph, ctx, arena, embedding, slots = nil)
      (@slots = slots)&.join(self)
      @graph, @ctx, @arena, @embedding = graph, ctx, arena, embedding
      @seconds = Hash.new(0.0)
      @pending = {}
    end

    # Rows first...first+count of the target's last run hold the features of
    # positions position... .
    def inject(position, first, count, defer: false, slot: current_slot)
      @seconds ||= Hash.new(0.0)
      # A deferred set that no forecast took (past the context's end) is
      # stale once the target has run again.
      @pending.delete(slot)
      (0...count).step(MuseDrafter::BLOCK) do |i|
        n = [count-i, MuseDrafter::BLOCK].min
        if defer && n == count
          @pending[slot] = [position, first, n]
        else
          forecast([position+i, first+i, n], position+i, 0, MuseDrafter::INJECT_MODE, slot: slot)
        end
      end
    end

    # The forecast for the block at pos..pos+15 that starts with the anchor,
    # as dflash2.comp's lattice rows: sixteen candidates and 256 scores per
    # proposal row.
    attr_reader :seconds

    def lattice(pos, anchor, slot: current_slot)
      @seconds ||= Hash.new(0.0)
      forecast(@pending[slot], pos, anchor, slot: slot)
      @pending.delete(slot)
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      result = @arena[@graph.output*4, @graph.lattice_bytes]
      @seconds[:read] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      result
    end

    # A position that marks a lane without a session.
    IDLE = 0xffffffff

    # lattice for up to the drafter's lane_count sessions in one run: requests
    # are [slot, pos, anchor], and the result holds their lattice rows in that order.
    def lattices(requests)
      lanes, block = @graph.lane_count, MuseDrafter::BLOCK
      raise ArgumentError, 'more lanes than the drafter has' if requests.size > lanes
      positions = Array.new(lanes*block, IDLE)
      injected = Array.new(lanes*block, IDLE)
      gather = Array.new(2*lanes, 0)
      shift = Array.new(lanes*block, 0)
      anchors = Array.new(lanes, 0)
      requests.each_with_index do |(slot, pos, anchor), lane|
        position, first, count = @pending[slot] || [pos+block-1, 0, 0]
        at = lane*block
        positions[at, block] = (pos...pos+block).to_a
        injected[at, block] = injected_positions(position, count)
        gather[2*lane, 2] = [count, first]
        shift[at, block] = [@graph.session_shift(slot)]*block
        anchors[lane] = anchor
        @embedding.gather([anchor]) { |bytes| @arena.pointer(@graph.lane_input(lane)*4, bytes) }
      end
      [[@graph.position, positions], [@graph.inject_position, injected], [@graph.gather, gather],
       [@graph.shift, shift], [@graph.anchor, anchors]].each do |at, words|
        @arena[at*4, 4*words.size] = words.pack('L<*')
      end
      run(MuseDrafter::LANE_MODE, :run)
      requests.each { |slot, _, _| @pending.delete(slot) }
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      results = requests.each_index.map { |lane| @arena[@graph.lane_output(lane)*4, @graph.lattice_bytes] }
      @seconds[:read] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      results
    end

    # The lattice rows of the block's other proposals, after lattice.
    def rest_lattice
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      Compute.check(Compute.run_chain([@ctx], 1, MuseDrafter::REST_MODE, true))
      @seconds[:rest] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      @seconds[:rests] += 1
      @arena[@graph.output*4+@graph.lattice_bytes, @graph.rest_bytes]
    end

    # GPU times of the last run, by kernel.
    def times = @graph.prompt_times(@ctx)

    def lane_times = @graph.lane_times(@ctx)

    private

    def forecast(rows, pos, anchor, mode = 1, slot:)
      position, first, count = rows || [pos+MuseDrafter::BLOCK-1, 0, 0]
      @arena[@graph.shift*4, 4*MuseDrafter::BLOCK] = [@graph.session_shift(slot)].pack('L<')*MuseDrafter::BLOCK
      @arena[@graph.gather*4, 8] = [count, first].pack('L<2')
      @arena[@graph.inject_position*4, 4*MuseDrafter::BLOCK] = injected_positions(position, count).pack('L<*')
      @arena[@graph.position*4, 4*MuseDrafter::BLOCK] = (pos...pos+MuseDrafter::BLOCK).to_a.pack('L<*')
      if mode == 1
        @embedding.gather([anchor]) { |bytes| @arena.pointer(@graph.input*4, bytes) }
        @arena[@graph.anchor*4, 4] = [anchor].pack('L<')
      end
      run(mode, mode == 1 ? :run : :inject)
    end

    # Without rows, row 0 writes into a block slot the forecast overwrites.
    # Rows past the count repeat the last position, which writes no K/V.
    def injected_positions(position, count)
      injected = (position...position+[count, 1].max).to_a
      injected + [injected.last]*(MuseDrafter::BLOCK-injected.size)
    end

    def run(mode, key)
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      Compute.check(Compute.run_chain([@ctx], 1, mode, true))
      @seconds[key] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      @seconds[key == :run ? :runs : :injections] += 1
    end
  end

  # The DFlash2 rounds after the first sampled token (the anchor): the
  # drafter forecasts a block after each anchor, and the target verifies
  # the anchor and a tree of the likeliest tokens after it in one pass (seven
  # tokens or fifteen, up to width-1: see DFlash2.tree). Yields each emitted
  # token, at most limit, and stops at an end-of-generation token. The
  # anchor's deferred injection must be pending in the drafter. between is
  # called between rounds, and may save the state of both and restore it.
  module MuseDFlash
    def self.decode(v, d, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, min_survival, between: nil)
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }
      elapsed = Hash.new(0.0)
      decoding = MuseDecoding.new(vocab, anchor, limit, sampling, rng, draft_rng, min_survival: min_survival) { |id| yield id }
      live = decoding.start
      while live
        pos = v.position
        t = clock.call
        fits = [width, 8].find { |w| w <= width && pos+w <= capacity }
        ids, parents, proposals = decoding.propose(d, pos, fits)
        elapsed[:draft] += clock.call-t
        t = clock.call
        rows = v.verify([decoding.anchor]+ids, parents: parents)
        elapsed[:verify_run] += clock.call-t
        path, next_id, = decoding.settle(rows)
        v.commit([0]+path)
        t = clock.call
        d.inject(pos, 0, 1+path.size, defer: true)
        elapsed[:features] += clock.call-t
        decoding.note_round
        if decoding.rounds == 20 && ENV['CITRI_PROFILE_DRAFT']
          d.times.sort_by { |_, ms| -ms }.each { |name, ms| warn 'draft GPU %-50s %8.3f ms' % [name, ms] }
          if ids.size == width-1
            v.verification_times(width).sort_by { |_, ms| -ms }.each { |name, ms| warn "verify #{width} GPU %-50s %8.3f ms" % [name, ms] }
          end
        end
        live = decoding.deliver(path, next_id)
        between&.call if live
      end
      [decoding.rounds, decoding.emitted, decoding.proposed, decoding.accepted, elapsed]
    end
  end
end
