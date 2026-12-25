require_relative 'graph'
require_relative 'sampling'

module Citron
  # Qwen3.5/3.6 MoE trunk. Every fourth block is full attention with q/k RMS
  # norm, partial RoPE and an output gate folded into the q projection; the
  # others are gated DeltaNet layers (4-tap conv plus a delta-rule state).
  # Each block ends in a 90-expert MoE FFN with a sigmoid-gated shared expert.
  class Qwen35Moe < Graph
    # Compact projection IDs occupy the range starting at 32 and interleave an
    # equal-size tile, so the stored row keeps its GGUF byte size.
    TILES = %w[Q4_K Q6_K].to_h do |type|
      [type, [32 + GGUF::TYPES.index(type), :compact]]
    end.freeze

    def self.prefill_batch(tokens, verifier: false, model: nil, capacity: nil, **)
      # Eight prompt tokens share one weight tile per projection, including the
      # expert matrices (qwen35_tile_prompt).
      32
    end

    def self.prefill_runs(batch, tokens, fallback: false)
      widths = [[batch,1]]
      widths << [1,0] if fallback
      offset = 0
      widths.each_with_object([]) do |(width,mode),runs|
        while width.positive? && offset+width <= tokens
          runs << [offset,width,mode]
          offset += width
        end
      end
    end

    def self.groups(model, layers, capacity, batch:, **options)
      build_slice(model, layers.to_a, capacity, batch, options)
    end

    def self.build_slice(model, layers, capacity, batch, options)
      graph = new(model, layers, capacity, batch: batch, **options)
      return [graph] if graph.arena_bytes <= 0xffff_ffff
      raise RangeError, 'arena exceeds uint32' if layers.size == 1
      split = (layers.size+1)/2
      build_slice(model,layers.take(split),capacity,batch,options) +
        build_slice(model,layers.drop(split),capacity,batch,options)
    rescue RangeError => e
      raise unless e.message == 'temporary layout exceeds uint32' && layers.size > 1
      split = (layers.size+1)/2
      build_slice(model,layers.take(split),capacity,batch,options) +
        build_slice(model,layers.drop(split),capacity,batch,options)
    end

    def initialize(model, layers, capacity, candidates: 0, sampling: nil, batch: 1, **kwargs)
      @candidates = candidates
      @sampling = sampling
      @attention_workspaces = {}
      super(model, layers, capacity, batch: batch, **kwargs)
      # The prompt schedule emits qwen35_delta directly; decode reuses the same
      # kernel entry with a one-token batch and advances by operand stride.
      @delta_kernel = @dispatches.any? { |k,_,a| k.zero? && a.first == 2 } ? prompt_kernel('qwen35_delta') : nil
      @dispatches.each do |entry|
        next unless entry[0].zero? && entry[2].first == 2
        entry[0] = @delta_kernel
        entry[1] /= 2
        entry[2] = delta_params(entry[2],1)
      end
    end

    def write_penalty_history(arena, history, ids)
      rows = ids.map do |id|
        history = (history + [id]).last(Sampling::HISTORY)
        unique = history.uniq
        unique.fill(0xffffffff, unique.size...Sampling::HISTORY)
      end
      data = rows.flatten.pack('L<*')
      arena[@penalty_input*4,data.bytesize] = data
      history
    end

    private

    def meta(key) = @model.metadata.fetch("qwen35moe.#{key}")
    def tile_formats = TILES
    def input_width = @emb
    def decode_shader = 'decode_qwen35'
    # Op 8 (expert routing), op 21 (FP32 router row) and op 22 (expert combine)
    # carry token-local operands; every other op uses the shared generic table.
    MOE_FIELDS = { 8 => [1,2,3], 21 => [2,3], 22 => [1,2,3,4,7,8] }.freeze
    def token_fields(op) = MOE_FIELDS.fetch(op) { super }

    def prompt_shader(kernel)
      return 'decode_qwen35_prompt' if kernel.zero?
      super
    end

    # The DeltaNet update keeps each pair of state rows in registers for the
    # whole prompt batch (qwen35_delta.comp), so the state is written once.
    def schedule_delta(args, groups)
      @prompt_dispatches << [prompt_kernel('qwen35_delta'), delta_params(args,@batch).pack('L16'), groups/2, 1]
    end

    # Op 2 arguments to qwen35_delta push constants; strides carry the per-token
    # operand offsets for the prompt batch.
    def delta_params(args, batch)
      conv, alpha, beta, dt_bias, decay_weight, state, core = args[1, 7]
      width, kh, eps = args[10], args[11], args[12]
      [conv, alpha, beta, dt_bias, decay_weight, state, core, kh, meta('ssm.time_step_rank'), batch,
       @strides.fetch(conv), @strides.fetch(alpha), @strides.fetch(beta), @strides.fetch(core), eps, 0]
    end

    # Routed experts are grouped by expert before the prompt gate/up and down
    # projections, so one weight tile serves every token routed to it. The order
    # table is built on the device by op 37 and shared by both projections.
    def prepare_prompt_workspace
      override = ENV['CITRON_EXPERT_TILE']
      @expert_override = if override
                           unless override.match?(/\A(?:1|4|8)\z/)
                             raise ArgumentError, "invalid CITRON_EXPERT_TILE=#{override.inspect} (expected 1, 4 or 8)"
                           end
                           override.to_i
                         end
      @expert_tile = @expert_override || (@batch >= 64 ? 8 : @batch >= 8 ? 4 : 1)
      return if @expert_tile == 1
      jobs = @batch * meta('expert_used_count')
      # Round each expert's run up to a whole tile when ordering the jobs.
      @ordered_jobs = (jobs + meta('expert_count')*(@expert_tile-1)) / @expert_tile * @expert_tile
      @expert_order = reserve(@ordered_jobs)
      @previous_order = nil
    end

    # Prompt projections share one weight tile across eight tokens, including
    # the expert matrices, through the qwen35 tile variant. Grouped experts
    # instead dispatch the generic tile kernel, which reads the order table.
    def schedule_projection(kernel, groups, args)
      formats = @variants.key(kernel)
      if @expert_tile.to_i > 1 && (formats.first & 256) != 0
        ids = args[10]
        if @previous_order != ids
          sort = [37,ids,@expert_order,@batch*args[14],@expert_tile,@ordered_jobs]
          @prompt_dispatches << [0,sort.pack('L*').ljust(64,"\0"),1,1]
          @previous_order = ids
        end
        params = args.dup
        params[15] = @expert_order
        grouped = prompt_kernel("qwen35_expert_tile#{@expert_tile}",formats)
        @prompt_dispatches << [grouped,params.pack('L16'),[groups.first,1],@ordered_jobs/@expert_tile]
        return
      end
      tile = @batch % 8 == 0 ? 8 : 1
      kernel = prompt_kernel('qwen35_tile_prompt', formats) if tile == 8
      @prompt_dispatches << [kernel, args.pack('L16'), groups, @batch / tile]
    end

    def weight_row_bytes(t, expand)
      raise "unsupported compact weight format #{t.type} in #{t.name}" if expand
      Weights.row_size(t)
    end

    def extra_inputs
      @penalty_input ? [[@penalty_input,Sampling::HISTORY]] : []
    end

    def relocate_extra_inputs(resolve)
      @penalty_input = resolve.call(@penalty_input) if @penalty_input
    end

    def attention_workspace(stride, slots)
      @attention_workspaces[[stride,slots]] ||= reserve(stride*slots)
    end

    def build_layer(x, layer)
      @layer = layer
      normed = norm(x, 'attn_norm', @emb)
      branch = attention?(layer) ? attention(normed) : recurrent(normed)
      sum = elementwise(4, x, branch, @emb)
      experts(norm(sum, 'post_attention_norm', @emb), sum)
    end

    def attention?(layer) = (layer + 1) % meta('full_attention_interval') == 0

    def recurrent(x)
      width, kh, vh = %w[ssm.state_size ssm.group_count ssm.time_step_rank].map { |k| meta(k) }
      channels = width * (2 * kh + vh)
      raise 'expected 4-tap convolution' unless meta('ssm.conv_kernel') == 4
      raise 'expected 128-wide DeltaNet state' unless width == 128
      qkv = matrix('attn_qkv', x)
      z = matrix('attn_gate', x)
      convolved = alloc(channels)
      record(0, (channels + 63) / 64, 1, qkv, weight('ssm_conv1d.weight').first, state(channels * 3), convolved, channels)
      core = alloc(width * vh)
      record(0, width * vh, 2, convolved, matrix('ssm_alpha', x), matrix('ssm_beta', x),
             weight('ssm_dt.bias').first, weight('ssm_a').first, state(width * width * vh),
             core, 0, 0, width, kh, @eps)
      gated = elementwise(3, z, norm(core, 'ssm_norm', width, vh), width * vh)
      matrix('ssm_out', gated)
    end

    def router_projection(name, x)
      offset, t = weight("#{name}.weight")
      raise 'expected FP32 router' unless t.type == 'F32'
      cols, rows = t.dims
      rows ||= 1
      y = alloc(rows)
      record(0, rows, 21, offset, x, y, cols)
      y
    end

    def expert_stride(tensor)
      Weights.row_size(tensor) * tensor.dims[1] / 4
    end

    def expert_projection(name, x, ids, used, up: nil, per_slot: false)
      offset, t = weight("#{name}.weight")
      cols, rows, count = t.dims
      raise 'invalid expert matrix' unless count == meta('expert_count')
      fmt = tile_formats.fetch(t.type).first
      other, up_fmt, up_stride = 0, 0, 0
      if up
        other, u = weight("#{up}.weight")
        raise 'incompatible expert projections' unless u.dims == t.dims
        up_fmt = tile_formats.fetch(u.type).first
        up_stride = expert_stride(u)
      end
      blocks = cols / 32
      qx = @quantized[x] ||= begin
        n = blocks * (per_slot ? used : 1)
        dest = alloc(n * 10)
        record(2, n, x, 0, 0, 0, 0, dest, 0)
        dest
      end
      kernel, groups = projection_layout(cols, rows, fmt | 256, up_fmt)
      y = alloc(rows * used)
      record(kernel, [groups, used], x, qx, y, cols, offset, other, 0, 0, @table_offset,
             rows, ids, expert_stride(t), up_stride, per_slot ? 1 : 0, used)
      y
    end

    # Routed experts plus the sigmoid-gated shared expert, merged into the
    # pre-norm residual by op 22.
    def experts(x, residual)
      used = meta('expert_used_count')
      ids, routing = alloc(used), alloc(used)
      logits = router_projection('ffn_gate_inp', x)
      record(0, 1, 8, logits, ids, routing, meta('expert_count'), used)
      hidden = expert_projection('ffn_gate_exps', x, ids, used, up: 'ffn_up_exps')
      routed = expert_projection('ffn_down_exps', hidden, ids, used, per_slot: true)
      shared_hidden = fused_projection(x, weight('ffn_gate_shexp.weight'), second: weight('ffn_up_shexp.weight'))
      shared = matrix('ffn_down_shexp', shared_hidden)
      coefficient = router_projection('ffn_gate_inp_shexp', x)
      y = alloc(@emb)
      record(0, (@emb + 63) / 64, 22, routed, routing, shared, y, @emb, used, coefficient, residual)
      y
    end

    def output_projection(x)
      matrix('output', norm(x, 'output_norm', @emb))
    end

    def select_output(greedy)
      if @sampling&.penalties?
        @penalty_input = alloc(Sampling::HISTORY)
        record(0, 1, 52, @output, @penalty_input,
               bits(@sampling.presence_penalty), bits(@sampling.repetition_penalty))
      end
      return super if @candidates.zero?
      n = @output_size
      pairs = 0
      loop do
        groups = (n + 255) / 256
        dest = alloc(groups * @candidates * 2)
        record(0, groups, 51, @output, dest, n, @candidates, pairs)
        @output = dest
        n = groups * @candidates
        pairs = 1
        break if groups == 1
      end
      @output_size = @candidates * 2
    end
  end

  # The token embedding table stays on the host. Each token row is dequantized
  # to FP32 into the graph input, as for the Muse runner.
  class Qwen35MoeEmbedding
    def initialize(model)
      @embedding = model.tensors.fetch('token_embd.weight')
      @vocab_size = @embedding.dims.drop(1).reduce(1, :*)
      @rows = Weights::MappedRows.new(model.path, @embedding)
    end

    def write_inputs(active, ids)
      raise RangeError, 'invalid token ID' unless ids.all? { |id| id.between?(0,@vocab_size-1) }
      graph,_,arena = active.first
      @rows.gather_packed(ids.pack('L*'),1,prefetch: ids.size <= 8) do |bytes|
        arena.pointer(graph.input*4,bytes)
      end
    end

    def close = @rows.close
  end

  # Resident qwen35moe sequence with the same interface as MuseGlimmerSession
  # for Generation and PromptCache. The conv histories and DeltaNet states are
  # the graph's zero-initialized regions, so snapshots cover both.
  class Qwen35MoeSession
    attr_reader :position, :device, :tokens

    def self.open(model, capacity, gpu_index: nil, candidates: 1, sampling: nil, batch: 32,
                  lifetime: nil, prompt_tokens: nil, **options, &work)
      raise ArgumentError, '--langfix requires Qwen4' if options[:langfix]
      raise ArgumentError, '--looped requires Qwen4' if options[:looped]
      raise ArgumentError, '--draft is not supported for qwen35moe' if options[:draft]
      maximum = model.metadata.fetch('qwen35moe.context_length')
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1,maximum)
      layers = model.metadata.fetch('qwen35moe.block_count')
      groups = Qwen35Moe.groups(model,0...layers,capacity,batch:batch)
      groups << Qwen35Moe.new(model,[],capacity,logits:true,greedy:false,candidates:candidates,sampling:sampling,batch:1)
      embedding = Qwen35MoeEmbedding.new(model)
      lifetime&.defer { embedding.close }
      bind = lambda do |active,device|
        if active.size == groups.size
          work.call(new(active,embedding,capacity,candidates,device,batch,sampling,track:!!lifetime))
        else
          g = groups.fetch(active.size)
          previous = active.empty? ? nil : [active.last[1],active.last[0].output]
          g.run(resident:true,previous:previous,gpu_index:gpu_index,
                readback: g.equal?(groups.last),lifetime:lifetime) do |ctx,arena,name|
            bind.call(active+[[g,ctx,arena]],name)
          end
        end
      end
      bind.call([],nil)
    ensure
      embedding&.close unless lifetime
    end

    def initialize(active, embedding, capacity, candidates, device, batch, sampling = nil, track: false)
      @active, @embedding, @capacity, @candidates, @device = active, embedding, capacity, candidates, device
      @batch = batch
      @chain = active.map { |_,ctx,_| ctx }
      @track = track
      @tokens = []
      @position = 0
      @penalty_history = [] if sampling&.penalties?
    end

    def state_bytes
      @active.sum { |g,_,_| g.zero.sum { |_,words| words*4 } }
    end

    def kv_bytes(tokens) = @active.sum { |g,_,_| g.kv_bytes(tokens) }

    def transfer_kv(tokens, data = nil)
      reader = data&.each
      @active.flat_map { |g,ctx,_| g.transfer_kv(ctx,tokens,reader) }
    end

    def snapshot
      Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::SAVE_STATE))
      states = @active[0...-1].flat_map { |g,_,arena| Compute.read_state(arena,g.zero) }
      [states]
    end

    def rewind(position, snapshot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      if @track
        states = Array(snapshot).first
        reader = states&.each
        @active[0...-1].each do |g,_,arena|
          Compute.write_state(arena,g.zero,reader && Array.new(g.zero.size) { reader.next })
        end
        Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::LOAD_STATE))
      end
      @tokens.slice!(position..)
      @position = position
      @penalty_history = @tokens.last(Sampling::HISTORY) if @penalty_history
    end

    def prefill(ids)
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      Qwen35Moe.prefill_runs(@batch,ids.size,fallback:true).each do |offset,width,mode|
        forward(ids.slice(offset,width),mode,false)
        yield(@position-width,width) if block_given?
      end
    end

    def step(id)
      forward([id],0,true).first
    end

    private

    def forward(ids, mode, head)
      raise RangeError, 'input exceeds context' if @position+ids.size > @capacity
      @embedding.write_inputs(@active,ids)
      positions = (@position...@position+ids.size).to_a.pack('L<*')
      @active.each do |g,_,arena|
        next if !head && g.equal?(@active.last.first)
        arena[g.position*4,positions.bytesize] = positions
      end
      if @penalty_history
        if head
          graph,_,arena = @active.last
          history = graph.write_penalty_history(arena,@penalty_history,ids)
          @penalty_history = history
        else
          @penalty_history = (@penalty_history + ids.last(Sampling::HISTORY)).last(Sampling::HISTORY)
        end
      end
      count = head ? @active.size : @active.size-1
      Compute.check(Compute.run_chain(@chain,count,mode))
      @tokens.concat(ids)
      @position += ids.size
      return unless head
      graph,_,arena = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| arena[graph.output*4+i*bytes,bytes] }
    end
  end
end

