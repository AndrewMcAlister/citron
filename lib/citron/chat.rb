require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns and function calls in the Qwen4 GGUF chat template.
  class Chat
    attr_reader :tools

    def initialize(messages, tools, choice, architecture: nil)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @qwen35moe = architecture == 'qwen35moe'
      @messages = messages
      @tools = choice == 'none' ? [] : tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        [f['name'],params.fetch('properties',{})]
      end
    end

    def prompt(sampling)
      return qwen35moe_prompt(sampling) if @qwen35moe
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{checked(JSON.generate(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise ArgumentError, 'expected a text content part' unless part.is_a?(Hash) && part['type'] == 'text'
            checked(part['text'])
          end.join
        end
        content = '' if content.nil? && role == 'assistant' && msg['tool_calls'].is_a?(Array)
        content = checked(content)
        if role == 'assistant'
          content = "<think>#{checked(msg.fetch('reasoning_content','')).strip}</think>#{content.strip}"
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>\s*/m.match(rest)
        return unless param
        key, val = param.captures
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    # Qwen3.5/3.6 GGUF chat template: optional tools header, <think> blocks on
    # recent assistant turns, and <tool_response> user turns for tool results.
    def qwen35moe_prompt(sampling)
      system = []
      @messages.each do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        break unless %w[system developer].include?(msg['role'])
        system << content_text(msg['content']).strip
      end
      system = system.first(2).join("\n")
      head = +''
      if @tools.empty?
        head << "<|im_start|>system\n#{system}<|im_end|>\n" unless system.empty?
      else
        head << "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        @tools.each { |tool| head << "#{JSON.generate(tool)}\n" }
        head << "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        head << "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" \
                "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" \
                "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" \
                "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" \
                "- Required parameters MUST be specified\n" \
                "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" \
                "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
        head << "\n\n#{system}" unless system.empty?
        head << "<|im_end|>\n"
      end
      skip = @messages.take_while { |m| %w[system developer].include?(m['role']) }.size
      last_query = skip - 1
      @messages.each_with_index do |msg, i|
        next unless i >= skip && msg['role'] == 'user'
        last_query = i unless content_text(msg['content']).strip.start_with?('<tool_response>')
      end
      turns = +''
      @messages.each_with_index do |msg, i|
        next if i < skip
        role = msg['role']
        text = msg['content'].nil? ? '' : content_text(msg['content']).strip
        case role
        when 'user'
          turns << "<|im_start|>user\n#{text}<|im_end|>\n"
        when 'assistant'
          reasoning = msg['reasoning_content']
          unless reasoning.is_a?(String)
            if text.include?('</think>')
              before, text = text.split('</think>', 2)
              reasoning = before.split('<think>').last.to_s
              text = text.lstrip
            end
          end
          turns << "<|im_start|>assistant\n"
          turns << "<think>\n#{reasoning.to_s.strip}\n</think>\n\n" if i > last_query
          turns << text
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each_with_index do |call, k|
            f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
            raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
            args = f['arguments']
            args = JSON.parse(args) if args.is_a?(String)
            raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
            turns << (k.zero? ? (text.empty? ? '' : "\n\n") : "\n")
            turns << "<tool_call>\n<function=#{f['name']}>\n"
            args.each do |key, value|
              raise ArgumentError, 'invalid parameter name' unless identifier?(key)
              turns << "<parameter=#{key}>\n#{value.is_a?(String) ? value : JSON.generate(value)}\n</parameter>\n"
            end
            turns << "</function>\n</tool_call>"
          end
          turns << "<|im_end|>\n"
        when 'tool'
          turns << '<|im_start|>user' unless i.positive? && @messages[i - 1]['role'] == 'tool'
          turns << "\n<tool_response>\n#{text}\n</tool_response>"
          turns << "<|im_end|>\n" unless @messages[i + 1] && @messages[i + 1]['role'] == 'tool'
        end
      end
      sampling.format_prompt(head + turns)
    end

    private

    def content_text(content)
      if content.is_a?(Array)
        content.map do |part|
          raise ArgumentError, 'expected a text content part' unless part.is_a?(Hash) && part['type'] == 'text'
          checked(part['text'])
        end.join
      else
        checked(content)
      end
    end

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      raise ArgumentError, 'message contains a reserved turn delimiter' if text.match?(/<\|(?:im_start|im_end|endoftext)\|>/)
      text
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{f['name']}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{key}>\n#{checked(value.is_a?(String) ? value : JSON.generate(value))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
