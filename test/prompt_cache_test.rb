require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
    def draft_buffers = []
  end

  class FakeDraft
    attr_reader :taps
    def initialize = @taps = []
    def run(buffers:, lifetime:) = yield(self)
    def flush_injection; end
    def inject(*, **); end
    def snapshot = nil
    def state_bytes = 0
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def with_cache(sessions: 4, ram_mib: 8192, draft: nil, capture: nil)
    cache = Citron::PromptCache.new(nil,nil,32768,draft:draft,sessions:sessions,ram_mib:ram_mib)
    open = ->(*args, **kwargs, &ready) do
      capture << [args,kwargs] if capture
      ready.call(Target.new)
    end
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  class FakeModel
    def initialize(architecture) = @architecture = architecture
    def metadata = { 'general.architecture' => @architecture }
  end

  def with_qwen35_cache(ram_mib: 8192)
    cache = Citron::PromptCache.new(FakeModel.new('qwen35moe'),nil,32768,sessions:4,ram_mib:ram_mib)
    open = ->(*args, **kwargs, &ready) { ready.call(Target.new) }
    Citron::Qwen35MoeSession.stub(:open, open) { yield cache }
  ensure
    cache&.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_qwen35moe_new_user_turn_reuses_the_shared_prefix
    with_qwen35_cache do |cache|
      ids = (0...1000).to_a
      assert_equal 0,warm(cache,ids)
      # The chat template drops earlier reasoning on a user turn, so the new
      # prompt diverges shortly before the previous prompt ended.
      edit = ids[0...700] + [2000,2001,2002]
      assert_equal 512,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
    end
  end

  def test_qwen35moe_checkpoint_grid_restores_at_the_shared_prefix
    with_qwen35_cache do |cache|
      ids = (0...300).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids[0...280] + [9]
      assert_equal 256,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
    end
  end

  def test_qwen35moe_long_history_keeps_the_early_grid_for_another_chat
    with_qwen35_cache do |cache|
      ids = (0...9000).to_a
      assert_equal 0,warm(cache,ids)
      assert_equal 512,warm(cache,ids[0...600] + [2000,2001])
    end
    with_qwen35_cache do |cache|
      ids = (0...9000).to_a
      assert_equal 0,warm(cache,ids)
      assert_equal 8448,warm(cache,ids[0...8600] + [9])
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  def test_prefill_reports_progress_to_timings
    with_cache do |cache|
      progress = []
      timings = Object.new
      timings.define_singleton_method(:start_prompt) { |fresh, cached| progress << [:start, fresh, cached] }
      timings.define_singleton_method(:prompt_progress) { |n| progress << [:progress, n] }
      timings.define_singleton_method(:finish_prompt) { progress << [:finish] }
      cache.generate([1,2,3,4],0,sampling:@sampling,seed:1,reuse:false,timings:timings)
      assert_equal [[:start,3,0],[:progress,3],[:finish]], progress
    end
  end

  def test_bind_records_batch128_and_reuses_the_schedule_for_other_prompt_lengths
    capture = []
    Citron::Compute.stub(:cooperative?, false) do
      with_cache(capture:capture) do |cache|
        assert_equal 0,warm(cache,[1,2,3])
        args,kwargs = capture.fetch(0)
        assert_equal [nil,32768], args
        assert_equal true, kwargs[:ordinary]
        assert_equal 128, kwargs[:batch]
        assert_equal 2, kwargs[:prompt_tokens]
        assert_equal 2,warm(cache,[1,2,3,4,5])
        assert_equal 1, capture.size, 'reused schedule should not rebuild the graphs'
      end
    end
  end

  def test_draft_verifier_bind_stays_on_batch32
    capture = []
    draft = FakeDraft.new
    draft_factory = ->(*, **) { draft }
    Citron::Compute.stub(:cooperative?, false) do
      Citron::DraftGraph.stub(:new, draft_factory) do
        with_cache(draft:Object.new, capture:capture) do |cache|
          assert_equal 0,warm(cache,[1,2,3])
          _,kwargs = capture.fetch(0)
          assert_equal false, kwargs[:ordinary]
          assert_equal 32, kwargs[:batch]
          assert_equal 2, kwargs[:prompt_tokens]
        end
      end
    end
  end
end
