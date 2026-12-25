require_relative 'generation'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    # The Qwen3.5/3.6 template drops earlier assistant reasoning on every user
    # turn, rewriting history a few tokens before the previous prompt ended.
    # Attention rows roll back, but the DeltaNet conv/state can only rewind to a
    # saved chunk boundary, so an 8192 grid re-prefills the whole chat. One
    # chunk here costs ~65 MB of host state and bounds the loss to 256 tokens.
    QWEN35MOE_SPACING = 256
    # Keep this much of the early grid on the qwen35moe cache: another chat
    # shares the frozen system prompt and diverges near its end, while the same
    # chat continues from the tail, so the middle of a long history goes first.
    QWEN35MOE_HEAD = 4096
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    attr_reader :cached_tokens

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192)
      Generation.validate_options(model, draft: draft, langfix: langfix, looped: looped) if model.respond_to?(:metadata)
      @muse = model.respond_to?(:metadata) && model.metadata['general.architecture'] == 'muse-glimmer'
      @qwen35moe = model.respond_to?(:metadata) && model.metadata['general.architecture'] == 'qwen35moe'
      @spacing = @qwen35moe ? QWEN35MOE_SPACING : SPACING
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
    end

    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil,
                 dflash2_width: nil, dflash2_confidence: nil, dflash2_adaptive: nil, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling,ids.size-1)
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / @spacing + 1) * @spacing].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
          timings&.prompt_progress(n)
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop)
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        width = dflash2_width || 8
        confidence = dflash2_confidence || 0.35
        adaptive = dflash2_adaptive.nil? ? sampling.greedy_throughout? : dflash2_adaptive
        raise ArgumentError, '--dflash2-width must be 2, 4 or 8' unless [2, 4, 8].include?(width)
        raise ArgumentError, '--dflash2-confidence must be between 0 and 1' unless confidence.between?(0, 1)
        raise ArgumentError, 'adaptive verification requires greedy generation' if adaptive && !sampling.greedy_throughout?
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new if adaptive
        DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,width,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),confidence,adaptive,&emit)
      else
        if [dflash2_width, dflash2_confidence, dflash2_adaptive].any? { |value| !value.nil? }
          raise ArgumentError, 'DFlash2 options require --draft'
        end
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    private

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = if @muse
                MuseGlimmer.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
              elsif @qwen35moe
                Qwen35Moe.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft)
              else
                Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
              end
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      if @muse
        MuseGlimmerSession.open(@model,@capacity,gpu_index:@gpu_index,candidates:candidates,sampling:sampling,
                                batch:batch,lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
          @target = target
        end
      elsif @qwen35moe
        Qwen35MoeSession.open(@model,@capacity,gpu_index:@gpu_index,candidates:candidates,sampling:sampling,
                              batch:batch,lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
          @target = target
        end
      else
        draft = DraftGraph.new(@draft,8,target:@model) if @draft
        Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                           taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                           lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
          @target = target
          draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
        end
      end
      @configuration = key
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        @checkpoints = {}
      end
      position
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def trim_parked(count, reserved_bytes)
      @parked.shift while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      @parked.delete_if { |entry| entry.key == @key } if @key
      points = @checkpoints.dup
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),@target.snapshot,
                            @drafter&.snapshot,points,bytes)
    end

    def checkpoint(position)
      @checkpoints.delete_if { |n,_| n % @spacing != 0 }
      bytes = state_bytes
      return if bytes > @budget
      while !@checkpoints.empty? &&
        (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
        @checkpoints.delete((@qwen35moe && @checkpoints.keys.find { |n| n > QWEN35MOE_HEAD }) ||
                            @checkpoints.keys.first)
      end
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = [@target.snapshot,@drafter&.snapshot]
    end
  end
end
