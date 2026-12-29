require_relative 'base'
require_relative 'muse_glimmer'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Meta's DFlash2 drafter for Muse Glimmer, as llama.cpp's dflash2 graph
  # runs it, recorded as one sixteen-row prompt schedule. The schedule first
  # injects up to sixteen committed rows (target features, gathered from the
  # target's tap groups on the GPU, through fc and the encoder norm into
  # each layer's K/V), then forecasts the block: the
  # anchor and fifteen mask tokens through five non-causal layers with
  # block convolutions, the target's output head, top-16 candidates per
  # proposal row and the selector's transition scores. Injected rows past
  # the committed count repeat a position, which writes no K/V. The block's
  # provisional K/V sit at the positions that committed rows later overwrite.
  class MuseDrafter < MuseGlimmer
    BLOCK = 16
    CANDIDATES = 16
    RANK = 256
    LAYERS = 5
    # Each layer's K/V ring holds the window plus the block and an injection.
    RING_EXTRA = 2*BLOCK
    LATTICE_WORDS = CANDIDATES + CANDIDATES*CANDIDATES
    # A forecast scores the first seven proposals, which with the anchor fill
    # the widest fast verification (eight rows). Another run (REST_MODE)
    # scores the other eight, for a verification of sixteen rows.
    PROPOSALS = 7
    REST = BLOCK-1-PROPOSALS
    attr_reader :gather, :inject_position, :anchor, :shift, :taps, :mask, :sources, :lane_count

    # sources: the word offsets of the five target taps (in tap order) in
    # the arenas bound at bindings 1 to 5. lanes: the sessions that one
    # forecast serves, as blocks of sixteen rows (LANE_MODE); 0 without.
    def initialize(draft, target, capacity, sources:, lanes: 0)
      meta = draft.metadata
      expected = { 'block_count' => LAYERS, 'block_size' => BLOCK, 'attention.causal' => 0, 'conv_kernel_size' => 2,
                   'selector_rank' => RANK, 'selector_top_k' => CANDIDATES, 'attention.key_length' => 128,
                   'embedding_length' => target.metadata.fetch('muse-glimmer.embedding_length') }
      unless meta['general.architecture'] == 'dflash' && expected.all? { |k, v| meta["dflash.#{k}"] == v } &&
             meta.fetch('dflash.target_layers').size == LAYERS && meta['dflash.attention.sliding_window_pattern'] == [1]*LAYERS
        raise ArgumentError, 'expected a Muse Glimmer DFlash2 drafter'
      end
      other = draft.tensors.each_value.find { |t| TILES.key?(t.type) && t.type != 'Q4_K' }
      raise ArgumentError, "the drafter's quantized matrices must be Q4_K: #{other.name} of #{draft.path} is #{other.type}" if other
      @target = target
      @sources = sources
      raise ArgumentError, 'expected five tap sources' unless sources.size == LAYERS
      @taps = meta.fetch('dflash.target_layers')
      @mask = meta.fetch('tokenizer.ggml.mask_token_id')
      @vocab = target.tensors.fetch('output.weight').dims.last
      @lane_count = lanes
      super(draft, 0...LAYERS, capacity, batch: lanes.positive? ? BLOCK*lanes : BLOCK)
    end

    def lanes? = @batch > BLOCK
    # A lane's anchor row in the input, and its lattice in the output.
    def lane_input(lane) = @input + lane*BLOCK*@emb
    def lane_output(lane) = @output + lane*(BLOCK-1)*LATTICE_WORDS
    def lattice_bytes = PROPOSALS*LATTICE_WORDS*4

    def lane_times(ctx) = prompt_times(ctx, *@part_schedules.fetch(LANE_MODE))
    def rest_bytes = REST*LATTICE_WORDS*4
    def window = meta('attention.sliding_window')

    # The device memory of the target's feature rings (MuseVerifier ring:)
    # for this drafter's window: one per tap.
    def ring_bytes = LAYERS * window * @emb * 4

    # The mode that only injects committed rows (a backlog's runs before
    # the last): fc, the encoder norm and each layer's K/V, without the
    # block's forecast.
    INJECT_MODE = 2
    # The mode that scores the REST proposals of the forecast just run.
    REST_MODE = 3
    # The mode that forecasts every lane's block in one run.
    LANE_MODE = 4

    private

    # Prompt schedules: the forecast, the injection's ops and the other
    # proposals' alone, and the forecast of all lanes.
    def build_prompt_schedule
      widest = @batch
      @batch = BLOCK
      @part = :forecast
      super
      main = [@prompt_base, @prompt_params, @prompt_dispatches]
      @part_schedules = {INJECT_MODE => :inject, REST_MODE => :rest}.transform_values do |part|
        @part = part
        super()
        [@prompt_base, @prompt_params, @prompt_dispatches]
      end
      @batch = widest
      if lanes?
        @part = :lanes
        super
        @part_schedules[LANE_MODE] = [@prompt_base, @prompt_params, @prompt_dispatches]
      end
      @prompt_base, @prompt_params, @prompt_dispatches = main
    end

    # A prompt kernel's id counts the tile variants registered before it, so
    # direct dispatches name their kernels until the graph is complete.
    def prompt_operations
      ops = super
      ops.each { |kernel, _, args| args[0] = prompt_kernel(*args[0]) if kernel == :direct && args[0].is_a?(Array) }
      last = ops.index { |op| op.equal?(@inject_last) } or raise 'injection ops were rewritten'
      rest = ops.index { |op| op.equal?(@rest_first) } or raise 'proposal ops were rewritten'
      case @part
      when :inject then ops.first(last+1)
      when :rest then ops.drop(rest)
      when :lanes then ops.first(rest).flat_map { |op| lane_copies(op) }
      else ops.first(rest)
      end
    end

    # A dispatch of one block's rows, once for each lane beside the others.
    def lane_copies(op)
      kernel, _, args = op
      strides = kernel == :direct && @lane_strides[args.object_id]
      return [op] unless strides
      shader, params, groups, rows = args
      words = params.unpack('L16')
      (0...@lane_count).map do |lane|
        packed = words.map.with_index { |word, i| word.zero? ? 0 : word + lane*strides.fetch(i, 0) }.pack('L16')
        [:direct, nil, [shader, packed, groups, rows, lane < @lane_count-1]]
      end
    end

    # A direct dispatch serves one block, whose lanes' words lie apart by
    # strides (parameter index => words).
    def direct_variant(kernel, formats, params, groups, rows, strides)
      @dispatches << [:direct, nil, [[kernel, formats], params.pack('L*').ljust(64, "\0"), groups, rows]]
      (@lane_strides ||= {})[@dispatches.last[2].object_id] = strides
    end

    def direct(kernel, params, groups, rows, strides) = direct_variant(kernel, nil, params, groups, rows, strides)

    # The matrix shaders below read more than sixteen tokens only on the
    # paths of the sixteen-row block, except the wide muse_verify_int8.
    def projection_route(first, second, args)
      return super if @batch <= BLOCK
      widest, @batch = @batch, BLOCK
      begin
        super
      ensure
        @batch = widest
      end
    end

    # Kernels that project every lane's rows in one dispatch, by batch width.
    LANE_PROJECTIONS = {64 => 'muse_verify_f16_64', 128 => 'muse_verify_f16_128', 256 => 'muse_verify_f16_256'}.freeze

    # One dispatch for all lanes where their rows lie contiguously; else one
    # muse_verify_f16 dispatch (at most sixteen tokens) per lane.
    def schedule_projection(kernel, groups, args)
      formats = @variants.key(kernel)
      return super unless @batch > BLOCK && projection_route(*formats, args) == :verify_f16
      name = LANE_PROJECTIONS[@batch]
      if name && @strides[args[0]] == args[3] && @strides[args[2]] == args[9]
        params = args.dup
        params[12] = @batch
        @prompt_dispatches << [prompt_kernel(name, [formats.first, 0]), params.pack('L16'), args[9]/16, 1]
        return
      end
      @lane_count.times do |lane|
        params = args.dup
        params[0] += lane*BLOCK*@strides.fetch(args[0])
        params[2] += lane*BLOCK*@strides.fetch(args[2])
        params[12] = BLOCK
        @prompt_dispatches << [prompt_kernel('muse_verify_f16', [formats.first, 0]), params.pack('L16'), args[9]/16, 1, lane < @lane_count-1]
      end
    end

    def short_rows = BLOCK
    def prompt_partial_slots(stride) = @batch > BLOCK ? @batch : super

    def schedule_prompt_attention(groups, args, heads, merge)
      @batch > BLOCK ? schedule_lane_attention(args, heads, merge) : super
    end

    def relocate_extra_schedules(resolve)
      super
      @part_schedules.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      Compute.check(Compute.begin_extra(ctx, INJECT_MODE-2))
      record_prompt_rows(ctx, previous, @batch, @part_schedules.fetch(INJECT_MODE).last)
      Compute.check(Compute.finish(ctx))
      # The inputs' memory may hold the forecast's results by now: no copies.
      Compute.check(Compute.begin_extra(ctx, REST_MODE-2))
      Compute.inputs(ctx, [])
      record_grids(ctx, @part_schedules.fetch(REST_MODE).last)
      Compute.output(ctx, @output*4+lattice_bytes, rest_bytes)
      Compute.check(Compute.finish(ctx))
      return unless lanes?
      Compute.check(Compute.begin_extra(ctx, LANE_MODE-2))
      anchors = @lane_count.times.map { |lane| [lane_input(lane)*4, @emb*4] }
      # One upload takes at most 16 ranges; 16 lanes have 22.
      [*anchors, [@position*4, @batch*4], [@gather*4, @lane_count*8], [@inject_position*4, @batch*4],
       [@anchor*4, @lane_count*4], [@shift*4, @batch*4]].each_slice(16) { |ranges| Compute.inputs(ctx, ranges) }
      record_grids(ctx, @part_schedules.fetch(LANE_MODE).last)
      Compute.output(ctx, @output*4, (lane_output(@lane_count-1)-@output)*4+lattice_bytes)
      Compute.check(Compute.finish(ctx))
    end

    def relocate_extra_inputs(resolve)
      super
      @gather, @inject_position, @anchor, @shift = [@gather, @inject_position, @anchor, @shift].map(&resolve)
    end

    def meta(key) = @model.metadata.fetch("dflash.#{key}")
    def extra_inputs = [[@gather, 1], [@inject_position, 1], [@anchor, 1], [@shift, 1]]

    # Attention and the rings are always reached through a shift word per
    # row (0 without session views), so any session's slot can be drafted.
    def shift_rows = @shift ||= alloc(1)
    def lane_rows = BLOCK
    def attention_formats = [1, 0]
    def attention_first(first) = shift_rows + first

    # Each run copies the anchor's embedding (the mask rows after it are
    # uploaded once), the positions, the gathered rows and the anchor.
    def record_prompt_rows(ctx, previous, width, dispatches)
      raise 'the drafter has no previous group' if previous
      Compute.inputs(ctx, [[@input*4, @emb*4], [@position*4, width*4], [@gather*4, 8], [@inject_position*4, width*4], [@anchor*4, 4], [@shift*4, width*4]])
      record_grids(ctx, dispatches)
    end

    def record_grids(ctx, dispatches)
      dispatches.each { |kernel, params, groups, n, independent| record_grid(ctx, kernel, params, groups, n, independent) }
    end

    def noncausal? = true
    def prompt_attention_waves = meta('attention.head_count') / meta('attention.head_count_kv')
    def prompt_attention_kernel = "muse_prompt_attention#{prompt_attention_waves}"
    # Only the prompt schedule runs.
    def record_scalar_grids(ctx); end

    def record_aux_outputs(ctx, width)
      Compute.output(ctx, @output*4, lattice_bytes)
    end

    def weight_row_bytes(t, expand) = expand ? t.dims.first*2 : super

    # The output head is the target's.
    def weight(name)
      return super unless name == 'output.weight' && @layer.nil?
      @head ||= begin
        t = @target_head = @target.tensors.fetch(name)
        @words = (@words + 15) & ~15
        [reserve((weight_row_bytes(t, false)*@vocab+3)/4), t, false]
      end
    end

    def weight_model(tensor) = tensor.equal?(@target_head) ? @target : super

    def upload_extra_parameters(arena)
      super
      rows = Weights::MappedRows.new(@target.path, @target.tensors.fetch('token_embd.weight'))
      begin
        mask = rows.gather([@mask])
      ensure
        rows.close
      end
      (lanes? ? @lane_count : 1).times do |lane|
        arena[(lane_input(lane)+@emb)*4, mask.bytesize*(BLOCK-1)] = mask*(BLOCK-1)
      end
      @part_schedules.each_value { |base, params, _| arena[base*4, params.bytesize] = params }
      offset, t, = @head
      File.open(@target.path, 'rb') { |io| Weights.load(io, t, arena+offset*4, false, tile_words: weight_layout(t)) }
      File.open(@model.path, 'rb') do |io|
        [[@predecessor, 'selector_predecessor.weight'], [@successor, 'selector_successor.weight']].each do |at, name|
          Weights.load(io, @model.tensors.fetch(name), arena+at*4, false)
        end
      end
    end

    def caches(layer)
      @caches ||= {}
      @caches[layer] ||= begin
        blocks = meta('attention.head_count_kv') * meta('attention.key_length') / 32
        ring = meta('attention.sliding_window') + RING_EXTRA
        [session_state(ring*blocks*16), session_state(ring*blocks*16), blocks, ring]
      end
    end

    def session_parts
      values = meta('attention.head_count_kv') * meta('attention.key_length')
      [(meta('attention.sliding_window') + RING_EXTRA) * values / 2] * (2*LAYERS)
    end

    def rotate(vec, name, heads, position)
      dim = meta('attention.key_length')
      y = alloc(dim * heads)
      record(0, heads, 5, vec, weight(name + '.weight').first, y, dim, dim, dim, position, @eps, bits(meta('rope.freq_base')), 1)
      y
    end

    # Writes each [layer, K, V] to its ring, kept as the target's
    # sliding-window layers keep theirs, and returns the rotated queries q of
    # the current layer (nil without). Only a K write depends on another of
    # these ops, its rotation: the others run without barriers between them.
    def write_kv(entries, position, q = nil)
      from = @dispatches.size
      rotated = entries.map do |layer, k, v|
        @layer = layer
        _, vc, blocks, ring = caches(layer)
        ring_cache(v, blocks*32, ring, position, true, vc)
        rotate(k, 'attn_k_norm', meta('attention.head_count_kv'), position)
      end
      queries = q && rotate(q, 'attn_q_norm', meta('attention.head_count'), position)
      unjoin(from)
      from = @dispatches.size
      entries.zip(rotated) do |(layer, _, _), k|
        kc, _, blocks, ring = caches(layer)
        ring_cache(k, blocks*32, ring, position, false, kc)
      end
      unjoin(from)
      queries
    end

    # The ops from index FROM on run without barriers between them.
    def unjoin(from) = @dispatches[from...-1].each { |op| op[3] = true }

    # Committed rows' target features become each layer's context K/V.
    def inject
      @gather = alloc(2)
      @inject_position = alloc(1)
      @anchor = alloc(1)
      @layer = nil
      features = alloc(LAYERS*@emb)
      direct('muse_features', [@gather, features, @emb, *@sources], [(@emb+127)/128, LAYERS], BLOCK,
             {0 => 2, 1 => BLOCK*LAYERS*@emb})
      g = input_norm(matrix('fc', features), nil, 'enc.output_norm').last
      # All layers' projections read the same input and run together.
      entries = LAYERS.times.map do |layer|
        @layer = layer
        [layer, matrix('attn_k', g), matrix('attn_v', g)]
      end
      write_kv(entries, @inject_position)
      @inject_last = @dispatches.last
    end

    # Op 0 in one workgroup per row (muse_norm), with the same results.
    def norm(x, name, dim, heads = 1)
      raise ArgumentError, "unsupported norm width #{dim}" unless heads == 1 && dim == @emb && (dim % 64).zero? && dim <= 8192
      out = alloc(dim)
      direct('muse_norm', [x, weight(name + '.weight').first, out, dim, @eps], 1, BLOCK,
             {0 => BLOCK*@emb, 2 => BLOCK*@emb})
      out
    end

    # muse_verify_f16 reads the BF16 matrices' FP32 inputs, which need no
    # quantization.
    def matrix(name, x)
      return super unless weight(name + '.weight')[1].type == 'BF16'
      raise "#{name}'s input is quantized for another matrix" if @quantized.key?(x)
      @quantized[x] = x
      super.tap { @quantized.delete(x) }
    end

    def convolution(x, dynamic, side, residual = 0)
      y = alloc(@emb)
      record(0, (@emb+63)/64, 24, x, dynamic, weight(@conv_base).first, y, side, residual, @emb, meta('conv_group_size'))
      y
    end

    def block_attention(q, layer)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      kc, vc, _, ring = caches(layer)
      out = alloc(dim * heads)
      record(1, [1, heads/prompt_attention_waves], q, kc, vc, 0, @position, dim, kvheads, heads/kvheads, 1, 1, ring,
             meta('attention.sliding_window'))
      record(0, heads * (dim/16), 13, 0, 0, out, dim, @position, 1, 32)
      out
    end

    def build_layer(x, layer)
      inject if layer.zero?
      @layer = layer
      n = norm(x, 'attn_norm', @emb)
      dynamic = matrix('attn_conv_proj', n)
      @conv_base = 'attn_conv_base'
      c = convolution(n, dynamic, 0)
      q, k, v = %w[attn_q attn_k attn_v].map { |name| matrix(name, c) }
      out = matrix('attn_output', block_attention(write_kv([[layer, k, v]], @position, q), layer))
      h = convolution(out, dynamic, 1, x)
      n = norm(h, 'ffn_norm', @emb)
      dynamic = matrix('ffn_conv_proj', n)
      @conv_base = 'ffn_conv_base'
      c = convolution(n, dynamic, 0)
      ffn = matrix('ffn_down', fused_projection(c, weight('ffn_gate.weight'), second: weight('ffn_up.weight')))
      out = convolution(ffn, dynamic, 1, h)
      layer == LAYERS-1 ? lattice(out) : out
    end

    # Top-16 candidates of the proposal rows (block rows 1 to 15) and their
    # transition scores, the first PROPOSALS and the REST as separate ops.
    def lattice(x)
      @layer = nil
      y = input_norm(x, nil, 'output_norm').last
      # The BF16 selector projection reads FP32 inputs.
      gate = matrix('selector_hidden', norm(x, 'output_norm', @emb))
      offset, t, = weight('output.weight')
      cols, = t.dims
      lanes = lanes? ? @lane_count : 1
      logits = reserve(8*@vocab*lanes)
      blocks = cols/32
      wide = lanes? && strips?(t)
      if wide
        tokens = lanes*8
        gather = reserve(tokens*blocks*10)
        direct('muse_gather_q8', [@quantized.fetch(y), gather, blocks], tokens, 1, nil)
        kernel = tokens <= 32 ? 'muse_verify_int8_head' : tokens <= 64 ? 'muse_verify_int8_64' : 'muse_verify_int8_128'
        direct_variant(kernel, [projection_format(t), 0],
                       [0, gather, logits, cols, offset, 0, 0, 0, @table_offset, @vocab, 0, 0, tokens],
                       @vocab/16, 1, nil)
      end
      tables = %w[selector_predecessor selector_successor].map { |name| @model.tensors.fetch(name + '.weight') }
      tables.each { |table| raise ArgumentError, "#{table.name} of #{@model.path} must be BF16, not #{table.type}" unless table.type == 'BF16' }
      @predecessor, @successor = Array.new(2) { reserve(@vocab*RANK/2) }
      result = alloc(@emb)
      before = 0
      [[0, PROPOSALS], [PROPOSALS, REST]].each do |first, rows|
        unless wide && first.zero?
          # One kernel reads the head once for up to eight rows, as
          # verification does.
          params = [0, @quantized.fetch(y)+(first+1)*10*cols/32, logits, cols, offset, 0, 0, 0, @table_offset, @vocab, 0, 0, rows]
          kernel, group_rows = strips?(t) ? ['muse_rows8', 32] : ['muse_verify_rows8', 8]
          direct_variant(kernel, [projection_format(t), 0], params, @vocab/group_rows, 1,
                         {1 => BLOCK*10*cols/32, 2 => 8*@vocab})
          @rest_first = @dispatches.last if first.positive?
        end
        list_words = rows*((@vocab+255)/256)*CANDIDATES*2
        lists = Array.new(2) { reserve(list_words*lanes) }
        input, count, pass = logits, @vocab, 0
        loop do
          groups = (count+255)/256
          out = lists[pass%2]
          direct('dflash2_top16', [input, out, count, pass.zero? ? 0 : 1], groups, rows,
                 {0 => pass.zero? ? 8*@vocab : list_words, 1 => list_words})
          input = out
          break if groups == 1
          count, pass = groups*CANDIDATES, pass+1
        end
        direct('muse_selector', [input, result+first*LATTICE_WORDS, @predecessor, @successor, gate, @anchor, first, before],
               CANDIDATES*CANDIDATES, rows,
               {0 => list_words, 1 => (BLOCK-1)*LATTICE_WORDS, 4 => BLOCK*RANK, 5 => 1})
        before = input + (rows-1)*2*CANDIDATES
      end
      result
    end
  end
end
