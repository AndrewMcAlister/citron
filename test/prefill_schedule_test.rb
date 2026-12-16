require 'minitest/autorun'
require_relative '../lib/citron/generation'
require_relative '../lib/citron/qwen4_verifier'

class PrefillScheduleTest < Minitest::Test
  Model = Struct.new(:metadata, :tensors)
  Tensor = Struct.new(:type)
  GraphStub = Struct.new(:tail_modes)

  TAIL_MODES = {128=>1, 32=>14, 31=>20, 8=>21, 1=>0}.freeze

  def model(metadata, tensors)
    Model.new(metadata, tensors.transform_values { |type| Tensor.new(type) })
  end

  def test_prefill_batch_short_prompts_and_noncooperative_defaults
    run = ->(tokens, **options) { Citron::Qwen4.prefill_batch(tokens, **options) }
    Citron::Compute.stub(:cooperative?, false) do
      assert_equal 32, run.call(4095)
      assert_equal 128, run.call(4096)
      assert_equal 128, run.call(65_536, model:model({}, {}), capacity:65_536, looped:Object.new)
      assert_equal 32, run.call(65_536, verifier:true)
      assert_equal 32, run.call(4095, verifier:true)
    end
  end

  def test_prefill_batch_preserves_cooperative_and_model_specific_branches
    gsq = model(
      {'general.file_type'=>23, 'general.name'=>'Qwen4 35B A3B GSQ-RCO'},
      {'blk.0.ffn_gate_exps.weight'=>'IQ2_XXS', 'blk.0.ffn_down_exps.weight'=>'IQ3_S'}
    )
    unsloth = model(
      {'general.file_type'=>15, 'general.name'=>'Qwen4-35B-A3B'},
      {'blk.0.ffn_gate_exps.weight'=>'IQ4_XS', 'blk.0.ffn_down_exps.weight'=>'Q5_K'}
    )
    Citron::Compute.stub(:cooperative?, true) do
      assert_equal 32, Citron::Qwen4.prefill_batch(4095)
      assert_equal 32, Citron::Qwen4.prefill_batch(4095, verifier:true)
      assert_equal 768, Citron::Qwen4.prefill_batch(4096)
      assert_equal 512, Citron::Qwen4.prefill_batch(4096, verifier:true)
      assert_equal 128, Citron::Qwen4.prefill_batch(65_536, looped:Object.new)
      assert_equal 128, Citron::Qwen4.prefill_batch(65_536, verifier:true, looped:Object.new)
      assert_equal 4096, Citron::Qwen4.prefill_batch(32_768, model:gsq, capacity:65_536)
      assert_equal 768, Citron::Qwen4.prefill_batch(32_767, model:gsq, capacity:65_536)
      assert_equal 128, Citron::Qwen4.prefill_batch(32_768, model:gsq, capacity:65_536, looped:Object.new)
      assert_equal 4096, Citron::Qwen4.prefill_batch(32_768, model:unsloth, capacity:65_536)
      assert_equal 768, Citron::Qwen4.prefill_batch(32_768, model:unsloth, capacity:65_537)
      assert_equal 768, Citron::Qwen4.prefill_batch(32_767, model:unsloth, capacity:65_536)
    end
  end

  def test_batch128_tail_modes_cover_every_remainder_through_both_consumers
    assert_equal [[32,14],[31,20],[8,21]], Citron::Qwen4PromptGraph.tail_modes(128, nil)
    (0...128).each do |remainder|
      prompt_tokens = 256 + remainder
      tails = Citron::Qwen4PromptGraph.tail_modes(128, prompt_tokens)
      assert_equal [[32,14],[31,20],[8,21]], tails

      ids = Array.new(prompt_tokens + 1) { |i| i }
      graph = GraphStub.new(tails)
      runs = Citron::Generation.send(:prefill_runs, [graph], ids, 128)
      consumed = []
      runs.each do |offset,width,mode|
        assert_equal TAIL_MODES.fetch(width), mode
        assert_equal consumed.size, offset
        consumed.concat((offset...offset+width).to_a)
      end
      # Generation leaves the final token and any unscheduled rows to decode.
      (consumed.size...prompt_tokens).each { |pos| consumed << pos }
      assert_equal (0...prompt_tokens).to_a, consumed
      assert_operator prompt_tokens - runs.sum { |_,width,_| width }, :<=, 7
      assert_operator runs.sum { |_,width,_| width }, :>, 0
    end
  end

  def test_verifier_prefill_consumes_every_token_once_for_all_batch128_remainders
    (0...128).each do |remainder|
      ids = Array.new(256 + remainder) { |i| i }
      tails = Citron::Qwen4PromptGraph.tail_modes(128, 256 + remainder)
      calls = []
      yielded = []
      verifier = Citron::Qwen4Verifier.allocate
      graph = GraphStub.new(tails)
      verifier.instance_variable_set(:@active, [[graph,nil,nil]])
      verifier.instance_variable_set(:@batch, 128)
      verifier.instance_variable_set(:@capacity, ids.size + 8)
      verifier.instance_variable_set(:@position, 0)
      verifier.instance_variable_set(:@pending, nil)
      verifier.define_singleton_method(:forward) do |slice,mode,head,checkpoint:false|
        calls << [@position,slice,mode]
        @position += slice.size
      end
      verifier.prefill(ids) { |first,width| yielded << [first,width] }
      consumed = []
      calls.each do |position,slice,mode|
        assert_equal consumed.size, position
        assert_equal TAIL_MODES.fetch(slice.size), mode
        consumed.concat(slice)
      end
      assert_equal ids, consumed
      assert_equal ids.size, verifier.position
      assert_equal calls.map { |position,slice,_| [position,slice.size] }, yielded
      assert_operator calls.count { |_,_,mode| mode.zero? }, :<=, 7
    end
  end

  def test_reused_verifier_schedule_batch32_documents_width1_fallback_cost
    tails = Citron::Qwen4PromptGraph.tail_modes(32, 65_535)
    assert_equal [[31,21]], tails
    [127,137,163].zip([0,9,3]).each do |length,expected_single|
      calls = []
      verifier = Citron::Qwen4Verifier.allocate
      graph = GraphStub.new(tails)
      verifier.instance_variable_set(:@active, [[graph,nil,nil]])
      verifier.instance_variable_set(:@batch, 32)
      verifier.instance_variable_set(:@capacity, length + 8)
      verifier.instance_variable_set(:@position, 0)
      verifier.instance_variable_set(:@pending, nil)
      verifier.define_singleton_method(:forward) do |slice,mode,head,checkpoint:false|
        calls << [slice.size,mode]
        @position += slice.size
      end
      verifier.prefill(Array.new(length,7))
      single = calls.count { |_,mode| mode.zero? }
      assert_equal expected_single, single
      assert_equal length, calls.sum(&:first)
      assert_operator single, :<=, 30
    end
  end

  # Regression for 16d0ce9: on gfx906 (coopmat? false) the packed-mixer guard
  # must not suppress hc_attn_up/hc_ffn_up; on cooperative GPUs qwen4_hc_wmma
  # consumes the fused schedule and the separate projection is skipped.
  def test_schedule_projection_guards_packed_mixer_in_both_cooperative_branches
    kernel = 10
    first = Citron::Qwen4::TILES.fetch('Q8_0').first
    args = [100,101,102,2048,10_000,0,0,0,0,8192] + [0]*6
    [false,true].each do |cooperative|
      graph = Citron::Qwen4PromptGraph.allocate
      graph.instance_variable_set(:@batch, 128)
      graph.instance_variable_set(:@short_kernels, {})
      graph.instance_variable_set(:@variants, {[first,0]=>kernel})
      graph.instance_variable_set(:@prefill_mix, {args[2]=>[first,0]})
      graph.instance_variable_set(:@mixer_down_q8, {})
      graph.instance_variable_set(:@saving_prefix, nil)
      graph.instance_variable_set(:@prompt_kernels, {})
      graph.instance_variable_set(:@prompt_dispatches, [])
      graph.define_singleton_method(:coopmat?) { cooperative }
      graph.send(:schedule_projection, kernel, 4, args)
      if cooperative
        assert_empty graph.instance_variable_get(:@prompt_dispatches)
      else
        dispatches = graph.instance_variable_get(:@prompt_dispatches)
        assert_equal 1, dispatches.size
        id = dispatches.first.first
        key = graph.instance_variable_get(:@prompt_kernels).key(id)
        assert_equal 'qwen4_panel2_prompt', key&.first
      end
    end
  end

  def test_q8_panel_flag_selects_tiled_kernel_and_256_token_grid
    kernel = 10
    first = Citron::Qwen4::TILES.fetch('Q8_0').first
    args = [100,101,102,2048,10_000,0,0,0,0,12288] + [0]*6
    previous = ENV['CITRON_Q8_PANEL']
    ENV['CITRON_Q8_PANEL'] = '1'
    graph = Citron::Qwen4PromptGraph.allocate
    graph.instance_variable_set(:@batch, 128)
    graph.instance_variable_set(:@short_kernels, {})
    graph.instance_variable_set(:@variants, {[first,0]=>kernel})
    graph.instance_variable_set(:@prefill_mix, {})
    graph.instance_variable_set(:@mixer_down_q8, {})
    graph.instance_variable_set(:@saving_prefix, nil)
    graph.instance_variable_set(:@prompt_kernels, {})
    graph.instance_variable_set(:@prompt_dispatches, [])
    graph.define_singleton_method(:coopmat?) { false }
    graph.send(:schedule_projection, kernel, 3072, args)
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    assert_equal 1, dispatches.size
    id = dispatches.first.first
    key = graph.instance_variable_get(:@prompt_kernels).key(id)
    assert_equal 'qwen4_panel2_q8_prompt', key&.first
    assert_equal [768,8], dispatches.first[2,3]
  ensure
    ENV['CITRON_Q8_PANEL'] = previous
  end

  def with_expert_tile(value)
    previous = ENV['CITRON_EXPERT_TILE']
    value.nil? ? ENV.delete('CITRON_EXPERT_TILE') : ENV['CITRON_EXPERT_TILE'] = value
    yield
  ensure
    previous.nil? ? ENV.delete('CITRON_EXPERT_TILE') : ENV['CITRON_EXPERT_TILE'] = previous
  end

  def prompt_workspace_graph(batch, experts: 256)
    graph = Citron::Qwen4PromptGraph.allocate
    metadata = {
      'qwen4exp.expert_used_count'=>8,
      'qwen4exp.expert_count'=>experts,
      'qwen4exp.ssm.time_step_rank'=>32
    }
    graph.instance_variable_set(:@model, Model.new(metadata, {}))
    graph.instance_variable_set(:@batch, batch)
    graph.instance_variable_set(:@shared_scratch, false)
    graph.instance_variable_set(:@words, 0)
    graph.instance_variable_set(:@strides, {})
    graph.instance_variable_set(:@delta_coefficients, nil)
    graph.instance_variable_set(:@expert_order, nil)
    graph.send(:prepare_prompt_workspace)
    graph
  end

  def test_expert_tile_env_override_and_defaults
    with_expert_tile(nil) do
      [[128,4,1792],[64,4,1280],[32,1,256],[512,16,7936]].each do |batch,tile,ordered|
        graph = prompt_workspace_graph(batch)
        assert_equal tile, graph.instance_variable_get(:@expert_tile)
        assert_equal ordered, graph.instance_variable_get(:@ordered_jobs)
        refute_nil graph.instance_variable_get(:@expert_order)
      end
      graph = prompt_workspace_graph(128, experts:128)
      assert_equal 4, graph.instance_variable_get(:@expert_tile)
      assert_nil graph.instance_variable_get(:@expert_order)
    end
    [[1,1024],[4,1792],[8,2816],[16,4864]].each do |tile,ordered|
      with_expert_tile(tile.to_s) do
        graph = prompt_workspace_graph(128)
        assert_equal tile, graph.instance_variable_get(:@expert_tile)
        assert_equal ordered, graph.instance_variable_get(:@ordered_jobs)
        refute_nil graph.instance_variable_get(:@expert_order)
      end
    end
  end

  def test_expert_tile_env_rejects_invalid_values
    ['0','2','3','12','abc','8x','',' 8','16 '].each do |value|
      with_expert_tile(value) do
        assert_raises(ArgumentError) { prompt_workspace_graph(128) }
      end
    end
  end

  def expert_schedule_graph(tile, ordered_jobs, override: tile)
    format = Citron::Qwen4::TILES.fetch('IQ4_XS').first
    kernel = 10
    graph = Citron::Qwen4PromptGraph.allocate
    graph.instance_variable_set(:@batch, 128)
    graph.instance_variable_set(:@short_kernels, {})
    graph.instance_variable_set(:@variants, {[format|256, format]=>kernel})
    graph.instance_variable_set(:@prefill_mix, {})
    graph.instance_variable_set(:@mixer_down_q8, {})
    graph.instance_variable_set(:@saving_prefix, nil)
    graph.instance_variable_set(:@prompt_kernels, {})
    graph.instance_variable_set(:@prompt_dispatches, [])
    graph.instance_variable_set(:@expert_order, 5000)
    graph.instance_variable_set(:@expert_override, override)
    graph.instance_variable_set(:@expert_tile, tile)
    graph.instance_variable_set(:@ordered_jobs, ordered_jobs)
    graph.instance_variable_set(:@previous_order, nil)
    [graph, kernel]
  end

  def test_expert_tile8_selects_routed_kernel_and_paired_grid
    args = [100,101,102,2048,10_000,20_000,0,0,0,512,3000,4000,4001,0,8,0]
    [8,16].each do |tile|
      ordered = tile == 8 ? 2816 : 4864
      graph, kernel = expert_schedule_graph(tile, ordered)
      graph.send(:schedule_projection, kernel, [128,8], args)
      dispatches = graph.instance_variable_get(:@prompt_dispatches)
      assert_equal 2, dispatches.size
      sort = dispatches.first
      assert_equal 0, sort.first
      assert_equal [37,3000,5000,1024,tile,ordered], sort[1].unpack('L6')
      projection = dispatches.last
      key = graph.instance_variable_get(:@prompt_kernels).key(projection.first)
      assert_equal "qwen4_routed#{tile}_prompt", key&.first
      assert_equal [64, ordered / tile], projection[2,3]
      assert_equal 5000, projection[1].unpack('L16')[15]
    end
  end

  def test_expert_tile4_stays_unpaired_and_tile8_guard_falls_back
    args = [100,101,102,2048,10_000,20_000,0,0,0,512,3000,4000,4001,0,8,0]
    graph, kernel = expert_schedule_graph(4, 1792)
    graph.send(:schedule_projection, kernel, [128,8], args)
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    assert_equal 2, dispatches.size
    key = graph.instance_variable_get(:@prompt_kernels).key(dispatches.last.first)
    assert_equal 'qwen4_expert_tile4', key&.first
    assert_equal [128,448], dispatches.last[2,3]

    graph, kernel = expert_schedule_graph(8, 2816)
    graph.send(:schedule_projection, kernel, [127,8], args)
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    key = graph.instance_variable_get(:@prompt_kernels).key(dispatches.last.first)
    assert_equal 'qwen4_expert_tile8', key&.first
    assert_equal [127,352], dispatches.last[2,3]
  end

  def test_expert_tile_override_is_read_when_workspace_is_built
    with_expert_tile('8') do
      graph = prompt_workspace_graph(128)
      assert_equal 8, graph.instance_variable_get(:@expert_tile)
      ENV['CITRON_EXPERT_TILE'] = '4'
      assert_equal 8, graph.instance_variable_get(:@expert_tile)
    end
  end

  def test_panel4_uses_32_token_tiles
    kernel = 12
    first = Citron::Qwen4::TILES.fetch('Q8_0').first
    args = [100,101,102,4096,10_000,0,0,0,0,2048] + [0]*6
    graph = Citron::Qwen4PromptGraph.allocate
    graph.instance_variable_set(:@batch, 128)
    graph.instance_variable_set(:@short_kernels, {})
    graph.instance_variable_set(:@variants, {[first,0]=>kernel})
    graph.instance_variable_set(:@prefill_mix, {})
    graph.instance_variable_set(:@mixer_down_q8, {})
    graph.instance_variable_set(:@saving_prefix, nil)
    graph.instance_variable_set(:@prompt_kernels, {})
    graph.instance_variable_set(:@prompt_dispatches, [])
    graph.define_singleton_method(:coopmat?) { false }
    graph.send(:schedule_projection, kernel, 512, args)
    dispatches = graph.instance_variable_get(:@prompt_dispatches)
    assert_equal 1, dispatches.size
    key = graph.instance_variable_get(:@prompt_kernels).key(dispatches.first.first)
    assert_equal 'qwen4_panel4_prompt', key&.first
    assert_equal [256,4], dispatches.first[2,3]
  end

  def test_default_batch128_uses_compact_segment_path_for_expert_projections
    with_expert_tile(nil) do
      graph, kernel = expert_schedule_graph(4, 1792, override: nil)
      args = [100,101,102,2048,10_000,20_000,0,0,0,512,3000,4000,4001,0,8,0]
      graph.send(:schedule_projection, kernel, [128,8], args)
      dispatches = graph.instance_variable_get(:@prompt_dispatches)
      assert_equal 2, dispatches.size
      assert_equal [38,3000,5000,1024,32,280], dispatches.first[1].unpack('L6')
      key = graph.instance_variable_get(:@prompt_kernels).key(dispatches.last.first)
      assert_equal 'qwen4_segment_prompt', key&.first
      assert_equal [64,280], dispatches.last[2,3]

      format = Citron::Qwen4::TILES.fetch('Q5_K').first
      kernel = 11
      graph.instance_variable_set(:@variants, {[format|256|512, 0]=>kernel})
      graph.instance_variable_set(:@prompt_dispatches, [])
      graph.instance_variable_set(:@prompt_kernels, {})
      down = [100,101,102,512,10_000,0,0,0,0,2048,3000,4000,0,1,8,0]
      graph.send(:schedule_projection, kernel, [256,8], down)
      dispatches = graph.instance_variable_get(:@prompt_dispatches)
      assert_equal 1, dispatches.size
      key = graph.instance_variable_get(:@prompt_kernels).key(dispatches.last.first)
      assert_equal 'qwen4_segment_prompt', key&.first
      assert_equal [128,280], dispatches.last[2,3]
      assert_equal 5000, dispatches.last[1].unpack('L16')[15]
    end
  end
end
