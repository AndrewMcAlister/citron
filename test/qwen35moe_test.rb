require 'minitest/autorun'
require_relative '../lib/citron/qwen35moe'

class Qwen35MoeTest < Minitest::Test
  Model = Struct.new(:metadata, :tensors)
  Tensor = Struct.new(:name, :dims, :type, :offset)

  METADATA = {
    'qwen35moe.embedding_length'=>2048, 'qwen35moe.block_count'=>4,
    'qwen35moe.context_length'=>4096, 'qwen35moe.full_attention_interval'=>4,
    'qwen35moe.attention.layer_norm_rms_epsilon'=>1e-6, 'qwen35moe.attention.head_count'=>16,
    'qwen35moe.attention.head_count_kv'=>2, 'qwen35moe.attention.key_length'=>256,
    'qwen35moe.attention.value_length'=>256, 'qwen35moe.rope.dimension_count'=>64,
    'qwen35moe.rope.freq_base'=>1e7, 'qwen35moe.expert_count'=>90, 'qwen35moe.expert_used_count'=>8,
    'qwen35moe.ssm.conv_kernel'=>4, 'qwen35moe.ssm.group_count'=>16,
    'qwen35moe.ssm.inner_size'=>4096, 'qwen35moe.ssm.state_size'=>128,
    'qwen35moe.ssm.time_step_rank'=>32
  }.freeze

  def model
    tensors = {}
    add = ->(name, dims, type) { tensors[name] = Tensor.new(name, dims, type, 0) }
    add.call('output_norm.weight', [2048], 'F32')
    add.call('output.weight', [2048,256], 'Q6_K')
    METADATA['qwen35moe.block_count'].times do |i|
      prefix = "blk.#{i}."
      [['attn_norm.weight','F32',[2048]], ['post_attention_norm.weight','F32',[2048]],
       ['ffn_gate_inp.weight','F32',[2048,90]], ['ffn_gate_inp_shexp.weight','F32',[2048]],
       ['ffn_gate_exps.weight','Q4_K',[2048,512,90]], ['ffn_up_exps.weight','Q4_K',[2048,512,90]],
       ['ffn_down_exps.weight', i.odd? ? 'Q6_K' : 'Q4_K', [512,2048,90]],
       ['ffn_gate_shexp.weight','Q4_K',[2048,512]], ['ffn_up_shexp.weight','Q4_K',[2048,512]],
       ['ffn_down_shexp.weight','Q6_K',[512,2048]]].each { |s,t,d| add.call(prefix+s, d, t) }
      if (i+1) % 4 == 0
        [['attn_q.weight','Q4_K',[2048,8192]], ['attn_k.weight','Q4_K',[2048,512]],
         ['attn_v.weight','Q6_K',[2048,512]], ['attn_q_norm.weight','F32',[256]],
         ['attn_k_norm.weight','F32',[256]], ['attn_output.weight','Q4_K',[4096,2048]]].each { |s,t,d| add.call(prefix+s, d, t) }
      else
        [['attn_qkv.weight','Q6_K',[2048,8192]], ['attn_gate.weight','Q4_K',[2048,4096]],
         ['ssm_alpha.weight','Q4_K',[2048,32]], ['ssm_beta.weight','Q4_K',[2048,32]],
         ['ssm_out.weight','Q4_K',[4096,2048]], ['ssm_conv1d.weight','F32',[4,8192]],
         ['ssm_a','F32',[32]], ['ssm_dt.bias','F32',[32]], ['ssm_norm.weight','F32',[128]]].each { |s,t,d| add.call(prefix+s, d, t) }
      end
    end
    Model.new(METADATA, tensors)
  end

  def test_prefill_batch_tiles_eight_tokens
    batch = Citron::Qwen35Moe.prefill_batch(1000)
    assert_equal 32, batch
    assert_equal 0, batch % 8
  end

  def test_layer_schedule_and_decode_ops
    graph = Citron::Qwen35Moe.new(model, 0...4, 4096, batch: 1)
    ops = graph.instance_variable_get(:@dispatches)
    op = ->(n) { ops.count { |k,_,a| k.zero? && a.first == n } }
    # Three DeltaNet blocks and one full-attention block.
    assert_equal 3, op.call(1)
    assert_equal 8, op.call(21)
    assert_equal 4, op.call(22)
    assert_equal 4, op.call(8)
    assert_equal 4, op.call(4)
    assert_equal 2, op.call(5)
    assert_equal 2, op.call(6)
    assert_equal 1, op.call(13)
    # Op 2 was replaced by the register-resident DeltaNet kernel.
    assert_equal 0, op.call(2)
    kernels = graph.instance_variable_get(:@prompt_kernels)
    assert_equal 'qwen35_delta', kernels.key(graph.instance_variable_get(:@delta_kernel)).first
    deltas = ops.select { |k,_,_| k == graph.instance_variable_get(:@delta_kernel) }
    assert_equal 3, deltas.size
    assert_equal [2048], deltas.map { |_,groups,_| groups }.uniq
    assert_equal [1], deltas.map { |_,_,a| a[9] }.uniq
    assert_equal [8192], deltas.map { |_,_,a| a[10] }.uniq
    assert_equal [4096], deltas.map { |_,_,a| a[13] }.uniq
  end

  def test_prompt_schedule_uses_tile_and_delta_kernels
    graph = Citron::Qwen35Moe.new(model, 0...4, 4096, batch: 32)
    kernels = graph.instance_variable_get(:@prompt_kernels)
    names = kernels.to_h { |key,id| [id, key.first] }
    prompt = graph.instance_variable_get(:@prompt_dispatches)
    counts = prompt.group_by { |kernel,_,_,_| names[kernel] }.transform_values(&:size)
    assert_equal 3, counts['qwen35_delta']
    assert_equal 5, counts['attention_tile_prompt']
    assert counts['qwen35_tile_prompt'].positive?, 'projections must use the eight-token tile kernel'
    assert_equal 0, counts.fetch('tile_prompt', 0)
    # The DeltaNet prompt dispatch carries the whole batch with operand strides.
    delta = prompt.find { |kernel,_,_,_| names[kernel] == 'qwen35_delta' }
    assert_equal 2048, delta[2]
    assert_equal 1, delta[3]
    params = delta[1].unpack('L16')
    assert_equal 32, params[9]
    assert_equal 4096, params[13]
  end

  def with_expert_tile(value)
    previous = ENV['CITRON_EXPERT_TILE']
    value.nil? ? ENV.delete('CITRON_EXPERT_TILE') : ENV['CITRON_EXPERT_TILE'] = value
    yield
  ensure
    previous.nil? ? ENV.delete('CITRON_EXPERT_TILE') : ENV['CITRON_EXPERT_TILE'] = previous
  end

  def prompt_schedule(graph)
    kernels = graph.instance_variable_get(:@prompt_kernels)
    names = kernels.to_h { |key,id| [id, key.first] }
    [graph.instance_variable_get(:@prompt_dispatches), names]
  end

  def test_prompt_experts_group_jobs_by_expert
    with_expert_tile(nil) do
      graph = Citron::Qwen35Moe.new(model, 0...4, 4096, batch: 32)
      prompt, names = prompt_schedule(graph)
      order = graph.instance_variable_get(:@expert_order)
      assert_equal 524, graph.instance_variable_get(:@ordered_jobs)
      grouped = prompt.select { |kernel,_,_,_| names[kernel] == 'qwen35_expert_tile4' }
      assert_equal 8, grouped.size
      # One ordering per layer builds the table shared by gate/up and down.
      sorts = prompt.select { |kernel,params,_,_| kernel.zero? && params.unpack1('L') == 37 }
      assert_equal 4, sorts.size
      sorts.each do |_,params,groups,count|
        op,ids,target,jobs,tile,ordered = params.unpack('L6')
        assert_equal [37,order,256,4,524], [op,target,jobs,tile,ordered]
        assert ids.positive?
        assert_equal [1,1], [groups,count]
      end
      gate, down = grouped.first(2)
      assert_equal [[128,1],131], [gate[2],gate[3]]
      assert_equal [[512,1],131], [down[2],down[3]]
      # Gate/up reads token inputs; down reads the per-slot quantized hidden state.
      assert_equal [8,0,order], gate[1].unpack('L16').values_at(14,13,15)
      assert_equal [8,1,order], down[1].unpack('L16').values_at(14,13,15)
    end
  end

  def test_expert_grouping_falls_back_to_the_tile_prompt_path
    with_expert_tile('1') do
      graph = Citron::Qwen35Moe.new(model, 0...4, 4096, batch: 32)
      prompt, names = prompt_schedule(graph)
      assert_equal 35, prompt.count { |kernel,_,_,_| names[kernel] == 'qwen35_tile_prompt' }
      assert_equal 0, prompt.count { |kernel,params,_,_| kernel.zero? && params.unpack1('L') == 37 }
    end
  end

  def test_head_graph_norms_before_output
    head = Citron::Qwen35Moe.new(model, [], 4096, logits: true, greedy: false, candidates: 1, batch: 1)
    ops = head.instance_variable_get(:@dispatches)
    assert_equal 4, ops.size
    labels = ops.map { |k,_,a| k.zero? ? "op#{a.first}" : k == 2 ? 'quantize' : 'matrix' }
    assert_equal %w[op0 quantize matrix op51], labels
    assert_equal 2, head.instance_variable_get(:@output_size)
  end
end
