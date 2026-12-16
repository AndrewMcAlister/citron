require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/server'

class ServerTest < Minitest::Test
  Request = Struct.new(:path,:request_method,:body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot, Mutex.new)
    @telemetry = Citron::Server::Telemetry.new(128)
    @server.instance_variable_set(:@telemetry, @telemetry)
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [])
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  def get(path)
    res = Response.new(200)
    @server.handle(Request.new(path, 'GET', nil), res)
    [res.status, res.body]
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_slots_expose_live_llama_cpp_counters
    @telemetry.start(9)
    @telemetry.prompt_start(6, 3)
    @telemetry.prompt_progress(4)
    @telemetry.token
    status, body = get('/slots')
    slot = JSON.parse(body).fetch(0)
    assert_equal 200, status
    assert slot.fetch('is_processing')
    assert_equal 9, slot['n_prompt_tokens']
    assert_equal 4, slot['n_prompt_tokens_processed']
    assert_equal 1, slot.dig('next_token', 0, 'n_decoded')
    @telemetry.finish
    _, body = get('/slots')
    refute JSON.parse(body).fetch(0).fetch('is_processing')
  end

  def test_metrics_expose_the_names_ai_monitor_scrapes
    @telemetry.start(4)
    @telemetry.prompt_start(4, 0)
    @telemetry.prompt_progress(4)
    @telemetry.token
    status, body = get('/metrics')
    assert_equal 200, status
    assert_includes body, 'llamacpp:requests_processing 1'
    assert_includes body, 'llamacpp:requests_deferred 0'
    assert_match(/^llamacpp:prompt_tokens_seconds [0-9]+\.[0-9]$/, body)
    assert_match(/^llamacpp:predicted_tokens_seconds [0-9]+\.[0-9]$/, body)
  end

  def test_timings_feed_the_live_slot_counters
    timings = Citron::Server::Timings.new(@telemetry)
    @telemetry.start(4)
    timings.start_prompt(4, 0)
    timings.prompt_progress(2)
    assert_equal 2, @telemetry.slots.fetch(0).fetch(:n_prompt_tokens_processed)
    timings.finish_prompt
    assert_equal 4, @telemetry.slots.fetch(0).fetch(:n_prompt_tokens_processed)
    timings.record_token
    assert_equal 1, @telemetry.slots.fetch(0).dig(:next_token, 0, :n_decoded)
  end

  def test_metrics_average_over_the_scrape_window_and_reset
    @telemetry.start(4)
    @telemetry.prompt_start(4, 0)
    @telemetry.prompt_progress(10)
    @telemetry.token
    @telemetry.instance_variable_set(:@scraped, Process.clock_gettime(Process::CLOCK_MONOTONIC) - 2.0)
    values = @telemetry.metrics
    assert_in_delta 5.0, values[:prompt_tps], 0.5
    assert_in_delta 0.5, values[:predicted_tps], 0.1
    values = @telemetry.metrics
    assert_equal 0.0, values[:prompt_tps]
    assert_equal 0.0, values[:predicted_tps]
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    prompt = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_models_alias_matches_v1_models
    ['/models', '/v1/models'].each do |path|
      status, body = get(path)
      assert_equal 200, status
      assert_equal 'test-model', JSON.parse(body).dig('data', 0, 'id')
    end
  end

  Model = Struct.new(:metadata)

  def test_model_name_replaces_src_placeholder_with_base_model
    path = 'D:/Models/Swift-Qwen4-35B-A3B-Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf'
    model = Model.new({'general.architecture' => 'qwen4exp', 'general.name' => 'Src'})
    assert_equal 'Qwen4-35B-A3B', Citron::Server.model_name(path, model)
  end

  def test_model_name_keeps_metadata_names
    model = Model.new({'general.name' => 'Qwen4 35B A3B GSQ-RCO'})
    assert_equal 'Qwen4 35B A3B GSQ-RCO', Citron::Server.model_name('Qwen4.gguf', model)
  end

  def test_model_name_uses_basename_when_name_is_missing
    model = Model.new({'general.basename' => 'Qwen4-35B-A3B'})
    assert_equal 'Qwen4-35B-A3B', Citron::Server.model_name('derived-00001-of-00002.gguf', model)
  end

  def test_model_name_falls_back_to_shardless_file_name
    model = Model.new({'general.architecture' => 'qwen4exp'})
    assert_equal 'Qwen4-35B-A3B', Citron::Server.model_name('Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf', model)
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  end
end
