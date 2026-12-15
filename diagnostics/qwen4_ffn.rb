require_relative '../lib/citron/qwen4'

module Citron
  # One-token production FFN path with the real router, routed experts and
  # shared expert. Uses the same compact tiles and qwen4_ffn_* kernels as
  # serving so the saved layer captures validate the current gfx906 path.
  class Qwen4FFN < Citron::Qwen4
    attr_reader :x, :ids, :routing, :out, :residual, :inject, :used, :experts, :dim

    def initialize(model)
      super(model, [], 1, batch: 1, split_ffn: true)
      @layer = 0
      @dim = meta('embedding_length')
      @used = meta('expert_used_count')
      @experts = meta('expert_count')
      feed_forward = meta('expert_feed_forward_length')
      shared_forward = meta('expert_shared_feed_forward_length')
      raise 'unsupported Qwen4 FFN shape' unless @dim == 2048 && @used == 8 && @experts == 256 &&
        feed_forward == 512 && shared_forward == 512
      fetch = ->(name) { weight("ffn_#{name}.weight") }
      gate, up, down, sg, su, sd = %w[gate_exps up_exps down_exps gate_shexp up_shexp down_shexp].map(&fetch)
      router, shared_router = fetch.call('gate_inp'), fetch.call('gate_inp_shexp')
      raise 'expected FP32 shared router' unless router[1].type == 'F32' && shared_router[1].type == 'F32'
      formats = [gate, down, sg, sd].map { |w| tile_formats.fetch(w[1].type).first }
      gf, df, sgf, sdf = formats
      logits, @ids, @routing, input_q, hidden_q = [257,8,8,10*@dim/32,9*16*10].map { |words| reserve(8*words) }
      @x = alloc(@dim)
      @residual = alloc(4*@dim)
      @inject = alloc(4)
      @out = alloc(4*@dim)
      route = [@x,router.first,shared_router.first,logits,input_q,@dim]
      gates = [input_q,hidden_q,@ids,gate.first,up.first,expert_stride(gate[1]),expert_stride(up[1]),
               sg.first,su.first,@dim,@table_offset,logits,@routing]
      down_args = [hidden_q,@ids,@routing,logits+256,down.first,expert_stride(down[1]),sd.first,512,
                   @table_offset,@residual,@inject,@out,@dim,0]
      @dispatches << [prompt_kernel('qwen4_ffn_input'),257+@dim/64,route+[0]*(16-route.size)]
      @dispatches << [prompt_kernel('qwen4_ffn_gate',[gf,sgf]),16*9,gates+[0]*(16-gates.size)]
      @dispatches << [prompt_kernel('qwen4_ffn_down',[df,sdf]),@dim/8,down_args+[0]*(16-down_args.size)]
    end

    def run(input)
      raise 'wrong FFN input size' unless input.bytesize == @dim*4
      super() do |ctx, arena, name|
        arena[@x*4,input.bytesize] = input
        arena[@residual*4,4*@dim*4] = "\0"*(4*@dim*4)
        arena[@inject*4,16] = "\0"*16
        yield ctx, arena, name
      end
    end

    private

    def expert_stride(tensor)
      Citron::Weights.row_size(tensor) * tensor.dims[1] / 4
    end
  end
end
