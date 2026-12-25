module Citron
  class Sampling
    EFFORTS = %w[off low high xhigh].freeze
    MUSE_EFFORTS = %w[low medium high xhigh].freeze
    DEFAULT_EFFORT = 'high'.freeze
    MUSE_DEFAULT_EFFORT = 'xhigh'.freeze
    HISTORY = 64
    attr_reader :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty, :reasoning

    def self.efforts(architecture = nil)
      architecture == 'muse-glimmer' ? MUSE_EFFORTS : EFFORTS
    end

    def self.default_effort(architecture = nil)
      architecture == 'muse-glimmer' ? MUSE_DEFAULT_EFFORT : DEFAULT_EFFORT
    end

    def self.for_prompt(text, raw_prompt: false, reasoning: nil, architecture: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      prefixes = architecture == 'muse-glimmer' ? ['<|start|>', '<|begin_of_text|>'] : ['<|im_start|>']
      reasoning ||= default_effort(architecture) unless raw_prompt || prefixes.any? { |p| text.start_with?(p) }
      new(reasoning: reasoning, architecture: architecture, **options)
    end

    def initialize(reasoning: nil, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: 0.0, presence_penalty: nil, repetition_penalty: 1.0, architecture: nil)
      @muse = architecture == 'muse-glimmer'
      @qwen35moe = architecture == 'qwen35moe'
      raise ArgumentError, 'unknown reasoning effort' if reasoning && !Sampling.efforts(architecture).include?(reasoning)
      @reasoning = reasoning
      @temperature = Float(temperature || (reasoning == 'off' ? 0.7 : 1.0))
      @reasoning_temperature = Float(reasoning_temperature) unless reasoning_temperature.nil?
      @top_k = Integer(top_k || (@muse ? 64 : 20))
      @top_p = Float(top_p || (reasoning == 'off' ? 0.80 : 0.95))
      @min_p = min_p
      @presence_penalty = presence_penalty || (reasoning == 'off' ? 1.5 : 0.0)
      @repetition_penalty = repetition_penalty
      raise ArgumentError, 'temperature must be finite and nonnegative' unless @temperature.finite? && @temperature >= 0
      if @reasoning_temperature && !(@reasoning_temperature.finite? && @reasoning_temperature >= 0)
        raise ArgumentError, 'reasoning_temperature must be finite and nonnegative'
      end
      raise ArgumentError, 'top-k must be between 1 and 64' unless @top_k.between?(1,64)
      raise ArgumentError, 'top-p must be greater than 0 and at most 1' unless @top_p.positive? && @top_p <= 1
      raise ArgumentError, 'min-p must be between 0 and 1' unless @min_p.between?(0,1)
      raise ArgumentError, 'presence penalty must be finite' unless @presence_penalty.finite?
      raise ArgumentError, 'repetition penalty must be finite and positive' unless @repetition_penalty.finite? && @repetition_penalty.positive?
    end

    # Formatted chat begins generation just after <think> or </think>. For raw
    # input only an explicit opening token at the end enables the override.
    def for_generation(vocab, ids)
      return self if @reasoning_temperature.nil? || @reasoning_temperature == @temperature || @muse
      return self unless ids.last == Vocab.tokens(vocab, '<think>').fetch(0)
      dup.start_thinking(self, Vocab.tokens(vocab, '</think>').fetch(0))
    end

    protected def start_thinking(answer, end_token)
      @answer, @end_token = answer, end_token
      @temperature = @reasoning_temperature
      self
    end

    def after_token(id) = id == @end_token ? @answer : self
    def greedy_throughout? = @temperature.zero? && (!@answer || @answer.temperature.zero?)

    def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0

    def self.distribution(ids, logits, temp, top_p=1.0, min_p=0.0)
      peak = logits.max
      return {ids[logits.index(peak)]=>1.0} if temp.zero?
      values = logits.map { |v| Math.exp((v-peak)/temp) }
      limit = top_p*values.sum
      count = 0.0
      probs = {}
      ids.each_with_index do |id,i|
        break if values[i] < min_p
        probs[id] = values[i]
        count += values[i]
        break if count >= limit
      end
      probs.transform_values { |v| v/count }
    end

    def target(row)
      ids, logits = row.unpack('L<e'*(row.bytesize/8)).each_slice(2).to_a.transpose
      Sampling.distribution(ids,logits,@temperature,@top_p,@min_p)
    end

    def self.draw(dist,rng)
      r = rng.rand*dist.values.sum
      dist.each { |id,w| return id if (r-=w)<0 }
      dist.keys.last
    end

    def sample(row,rng)
      Sampling.draw(target(row),rng)
    end

    def format_prompt(text)
      return text unless @reasoning
      return qwen35moe_prompt(text) if @qwen35moe
      if @muse
        require_relative 'muse_chat' unless defined?(Citron::MuseChat)
        if text.start_with?('<|start|>', '<|begin_of_text|>')
          strength = MuseChat::EFFORT_MAP.fetch(@reasoning)
          return text.sub(/Reasoning strength: \d+\./, "Reasoning strength: #{strength}.")
        end
        return MuseChat.simple_prompt(text, effort: @reasoning)
      end
      header = "<|im_start|>system\nReasoning effort is set to #{@reasoning}."
      if text.start_with?('<|im_start|>')
        # Keep user/system turns and any tool descriptions in the effort header.
        previous = /\A<\|im_start\|>system\nReasoning effort is set to (?:off|low|high|xhigh)\.(?=\n\n|<\|im_end\|>)/
        text = text.match?(previous) ? text.sub(previous, header) : header + "<|im_end|>\n" + text
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = header + "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text + "<|im_start|>assistant\n<think>" + (@reasoning == 'off' ? '</think>' : '')
    end

    # Qwen3.5/3.6 ChatML: no reasoning-effort system header, and a complete
    # empty think block when thinking is disabled.
    def qwen35moe_prompt(text)
      if text.start_with?('<|im_start|>')
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = "<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text + "<|im_start|>assistant\n" + (@reasoning == 'off' ? "<think>\n\n</think>\n\n" : "<think>\n")
    end
  end
end
