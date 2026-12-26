require_relative 'base'
require_relative 'dflash2'
require_relative 'sampling'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Per-request DFlash2 state shared by the solo and batched rounds. The
  # caller verifies the rows and commits and injects before delivering.
  class MuseDecoding
    attr_reader :anchor, :sampling, :rounds, :emitted, :proposed, :accepted, :pace, :limit, :last_ids, :last_parents
    attr_writer :emit

    def initialize(vocab, anchor, limit, sampling, rng, draft_rng, min_survival: DFlash2::MIN_SURVIVAL, &emit)
      @vocab = vocab
      @anchor = anchor
      @limit = limit
      @sampling = sampling
      @rng = rng
      @draft_rng = draft_rng
      @min_survival = min_survival
      @emit = emit || ->(_) {}
      @rounds = 0
      @emitted = 0
      @proposed = 0
      @accepted = 0
      @pace = DFlash2::Pace.new
      @live = true
      @pending = []
    end

    def live? = @live

    def start
      emit_token(@anchor)
    end

    def propose(drafter, position, width)
      @sampling = @sampling.after_token(@anchor)
      proposals = []
      ids = []
      parents = nil
      if width && @sampling.penalties?
        proposals = DFlash2.propose(drafter, position, @anchor, width, @sampling, @draft_rng, @min_survival)
        ids = proposals.map(&:first)
      elsif width
        ids, parents, ms = DFlash2.tree(drafter, position, @anchor, width, @sampling, @pace)
        @last_ms = ms
      end
      @last_ids = ids
      @last_parents = parents
      @pending = proposals
      [ids, parents, proposals]
    end

    def settle(rows)
      proposals = @pending
      ids = @last_ids
      parents = @last_parents
      good, next_id, sampling = DFlash2.accept(proposals, rows.first(1+proposals.size), @sampling, @rng)
      path = (1..good).to_a
      if parents
        more, next_id, sampling = DFlash2.follow(ids, parents, rows, good, next_id, sampling, @rng)
        path += more
        @pace.add(path.size+1, @last_ms)
      end
      @sampling = sampling
      @anchor = next_id
      @pending = path
      [path, next_id, sampling]
    end

    def deliver(path, next_id)
      path.each do |row|
        return @live = false unless emit_token(@last_ids[row-1])
      end
      emit_token(next_id) if @live
    end

    def note_round
      @rounds += 1
      @accepted += @pending.size
      @proposed += @last_ids.size
    end

    private

    def emit_token(id)
      return @live = false if Vocab.eog?(@vocab, id)
      @emit.call(id)
      @emitted += 1
      @live = @emitted < @limit
      @live
    end
  end
end
