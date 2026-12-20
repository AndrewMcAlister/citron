require_relative 'graph'
require_relative 'sampling'

module Citron
  # Dense Muse-Glimmer trunk. Sliding-window layers use a 2048-position ring
  # K/V cache and RoPE; full-attention layers use a linear cache without RoPE.
  class MuseGlimmer < Graph
    TILES = %w[Q8_0 Q5_K Q6_K].to_h do |type|
      [type, [32 + GGUF::TYPES.index(type), :compact]]
    end.freeze
    SPLITS = 8
    HEADS_PER_GROUP = 4

    def self.prefill_batch(tokens, verifier: false, model: nil, capacity: nil, **)
      tokens < 4096 ? 32 : 64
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
      layers.to_a.each_slice(4).flat_map do |slice|
        build_slice(model, slice, capacity, batch, options)
      end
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

    def initialize(model, layers, capacity, candidates: 0, sampling: nil, batch: 1, prompt_tokens: nil, checkpoints: true, **kwargs)
      @candidates = candidates
      @sampling = sampling
      @dim = model.metadata.fetch('muse-glimmer.attention.key_length')
      @heads = model.metadata.fetch('muse-glimmer.attention.head_count')
      @kvheads = model.metadata.fetch('muse-glimmer.attention.head_count_kv')
      @window = model.metadata.fetch('muse-glimmer.attention.sliding_window')
      @swa_pattern = model.metadata.fetch('muse-glimmer.attention.sliding_window_pattern')
      @post_eps = bits(1.0e-8)
      raise 'expected 128-wide Muse attention' unless @dim == 128 && @heads == 32 && @kvheads == 2
      super(model, layers, capacity, batch: batch, **kwargs)
      # The prompt schedule was built from op 0/47 dispatches in decode.comp.
      # Decode runs those two width-wide vector ops on a dedicated wide kernel
      # loaded after all variants and prompt kernels, keeping their indices.
      @norm_kernel = KERNELS.size + @variants.size + @prompt_kernels.size
      @dispatches.each do |entry|
        entry[0] = @norm_kernel if entry[0].zero? && [0,47].include?(entry[2].first)
      end
    end

    def extra_kernels = ['muse_norm']

    def dispatch_label(i)
      entry = @dispatches[i]
      if entry[0] == @norm_kernel
        return entry[2].first == 47 ? 'muse_post_norm_add' : 'muse_norm'
      end
      super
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

    def meta(key) = @model.metadata.fetch("muse-glimmer.#{key}")
    def tile_formats = TILES
    def input_width = @emb
    def decode_shader = 'decode'
    def attention_shader = 'muse_attention'
    def prompt_shader(kernel)
      return 'muse_attention_prompt' if kernel == 1
      super
    end
    def attention_fields = [0,3,4]
    def merge_attention_op?(op) = op == 49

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

    def prepare_input(x)
      return x unless @layers.first == 0
      y = alloc(@emb)
      record(0, 1, 0, x, 0, y, @emb, @eps)
      y
    end

    def swa?(layer)
      value = @swa_pattern.fetch(layer)
      value == true || (value != false && value.to_i != 0)
    end

    def build_layer(x, layer)
      @layer = layer
      inp_sa = x
      attn_inp = norm(x, 'attn_norm', @emb)
      branch = attention(attn_inp, swa?(layer))
      ffn_inp = post_norm_add(branch, 'post_attention_norm', inp_sa)
      ffn_normed = norm(ffn_inp, 'ffn_norm', @emb)
      hidden = fused_projection(ffn_normed, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      ffn_out = matrix('ffn_down', hidden)
      post_norm_add(ffn_out, 'post_ffw_norm', ffn_inp)
    end

    def post_norm_add(input, name, residual)
      out = alloc(@emb)
      record(0, 1, 47, input, weight(name + '.weight').first, residual, out, @emb, @post_eps)
      out
    end

    def qk_norm(vec, name, rows, rot)
      out = alloc(@dim * rows)
      record(0, rows, 46, vec, weight(name + '.weight').first, out, @dim, @dim, rot,
             @position, @eps, bits(meta('rope.freq_base')))
      out
    end

    def media_cache(vec, blocks, swa)
      if swa
        words = @window * blocks * 9
        offset = reserve(words)
        @zero << [offset, words]
      else
        offset = reserve(@capacity * blocks * 9)
        @kv_layout << [offset, blocks * 9, 1]
      end
      record(0, blocks, 6, vec, offset, @position, blocks, swa ? @window - 1 : 0)
      offset
    end

    def attention(x, swa)
      dim, heads, kvheads = @dim, @heads, @kvheads
      q = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      gate = matrix('attn_gate', x)
      rot = swa ? dim : 0
      qrot = qk_norm(q, 'attn_q_norm', heads, rot)
      krot = qk_norm(k, 'attn_k_norm', kvheads, rot)
      blocks = kvheads * dim / 32
      kc = media_cache(krot, blocks, swa)
      vc = media_cache(v, blocks, swa)
      partial = alloc(SPLITS * heads * (dim + 2))
      out = alloc(dim * heads)
      head_groups = kvheads * (heads / kvheads / HEADS_PER_GROUP)
      record(1, [SPLITS, head_groups], qrot, kc, vc, partial, @position, dim, kvheads,
             heads / kvheads, swa ? @window : 0, swa ? @window - 1 : 0, SPLITS)
      record(0, heads, 49, partial, gate, out, dim, SPLITS, heads)
      matrix('attn_output', out)
    end

    def schedule_prompt_attention(groups, args, heads, merge)
      prompt_op(1, groups, args, 0, @batch)
      prompt_op(0, heads, merge, 0, @batch)
    end

    def output_projection(x)
      y = norm(x, 'output_norm', @emb)
      logits = fused_projection(y, weight('output.weight'))
      record(0, (@output_size + 63) / 64, 48, logits, logits, @output_size,
             bits(meta('logit_scale')), bits(meta('final_logit_softcapping')))
      logits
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

  # The token embedding table stays on the host. Each token row is gathered as
  # FP32 for the weightless embedding RMS norm.
  class MuseGlimmerEmbedding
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

  # Resident Muse sequence with the same interface as Qwen4Verifier for
  # Generation and PromptCache. Sliding-window ring caches are saved in state
  # snapshots; dense linear caches are transferred by absolute prefix.
  class MuseGlimmerSession
    attr_reader :position, :device, :tokens
    attr_writer :langfix_phase

    def self.open(model, capacity, gpu_index: nil, langfix: false, candidates: 1, sampling: nil,
                  batch: 32, lifetime: nil, prompt_tokens: nil, looped: nil, draft: nil, **options, &work)
      raise ArgumentError, '--langfix requires Qwen4' if langfix
      raise ArgumentError, '--looped requires Qwen4' if looped
      raise ArgumentError, '--draft is not supported for muse-glimmer' if draft
      maximum = model.metadata.fetch('muse-glimmer.context_length')
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1,maximum)
      layers = model.metadata.fetch('muse-glimmer.block_count')
      groups = MuseGlimmer.groups(model,0...layers,capacity,batch:batch)
      groups << MuseGlimmer.new(model,[],capacity,logits:true,greedy:false,candidates:candidates,sampling:sampling,batch:1)
      embedding = MuseGlimmerEmbedding.new(model)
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
      MuseGlimmer.prefill_runs(@batch,ids.size,fallback:true).each do |offset,width,mode|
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
