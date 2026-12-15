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
end
