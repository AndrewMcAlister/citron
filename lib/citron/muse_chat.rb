require 'json'
require 'securerandom'

module Citron
  # Muse-Glimmer chat rendering. Text follows the model's tokenizer chat
  # template: assistant turns are recipient messages ("to=self", "to=user" or
  # "to=<tool>") terminated by <|eom|>/<|eot|>, and tool calls use ATEM markup.
  class MuseChat
    EFFORT_MAP = {'low'=>8, 'medium'=>32, 'high'=>256, 'xhigh'=>512}.freeze
    IDENTITY = 'You are an open source large language model trained by Meta Superintelligence Labs'.freeze
    CUTOFF_DATE = '2026-02-28'.freeze
    ROLES = %w[system developer user assistant tool].freeze

    attr_reader :tools

    def self.escape(text)
      text.to_s.gsub('<|','< |').gsub('<image>','< image>').gsub('<video>','< video>')
    end

    def self.header(text)
      escape(text).gsub(/[\r\n]/,' ')
    end

    def self.attribute(text)
      header(text).gsub('&','&amp;').gsub('"','&quot;').gsub("'",'&#39;')
                  .gsub('<','&lt;').gsub('>','&gt;')
    end

    def self.simple_prompt(text, effort: 'xhigh', current_date: Time.now.strftime('%Y-%m-%d'))
      raise ArgumentError, 'unknown reasoning effort' unless EFFORT_MAP.key?(effort)
      system = system_parts(nil, [], effort, current_date).join("\n\n")
      "<|start|>system<|message|>#{system}<|eot|>" \
        "<|start|>user<|message|>#{escape(text)}<|eot|><|start|>assistant"
    end

    def self.system_parts(instructions, tools, effort, current_date)
      parts = [IDENTITY, "Knowledge cutoff: #{CUTOFF_DATE}."]
      parts << "Current date: #{current_date}." if current_date
      parts << instructions if instructions && !instructions.empty?
      parts << render_tool_defs(tools) unless tools.empty?
      unless instructions.to_s.downcase.include?('reasoning strength:')
        parts << "Reasoning strength: #{EFFORT_MAP.fetch(effort)}."
      end
      parts << render_valid_recipients(tools)
      parts
    end

    def self.render_content(content)
      return nil if content.nil?
      return escape(content) if content.is_a?(String)
      raise ArgumentError, 'expected text message content' unless content.is_a?(Array)
      content.map do |part|
        raise ArgumentError, 'expected a content part object' unless part.is_a?(Hash)
        case part['type']
        when 'image', 'input_image', 'image_url' then '<|patch|>'
        when 'video', 'input_video', 'video_url' then '<|video|>'
        when 'text', 'input_text', 'output_text' then escape(part['text'])
        else ''
        end
      end.join
    end

    def self.function_of(tool)
      tool['function'].is_a?(Hash) ? tool['function'] : tool
    end

    def self.tool_name(tool)
      function_of(tool)['name']
    end

    def self.render_tool_defs(tools)
      text = +'In this environment you have access to a set of tools you can use to answer the user\'s question.' \
              "\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" \
              "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n" \
              "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n" \
              "</atem:invoke>\n</atem:function_calls>\n\n" \
              'String and scalar parameters should be specified as is, while lists and objects should use JSON format. ' \
              "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" \
              "Here are the functions available in JSONSchema format:\n"
      metadata = +''
      schemas = +''
      loose = false
      tools.each do |tool|
        if tool['type'] == 'namespace'
          deferred = tool['defer_loading'] ? true : false
          desc = tool['description'].to_s
          members = tool['tools'].is_a?(Array) ? tool['tools'] : []
          flags_t = members.any? { |m| function_of(m).fetch('defer_loading',true) != false }
          flags_f = members.any? { |m| function_of(m).fetch('defer_loading',true) == false }
          desc = "#{desc} " unless desc.empty?
          desc += deferred ? '[deferred: use tool_search to discover functions]' : ''
          metadata << "\n{\"name\": #{JSON.generate(tool['name'])}, \"description\": #{JSON.generate(escape(desc))}" \
                      "#{deferred ? ', \"has_deferred_functions\": true' : ''}}"
          members.each do |member|
            fn = function_of(member)
            eager = flags_t && flags_f && fn['defer_loading'] == false
            next unless !deferred || eager
            schemas << function_line("#{tool['name']}.#{fn['name']}", fn, deferred && !eager)
          end
        else
          fn = function_of(tool)
          metadata << "\n{\"name\": \"\", \"description\": \"\"}" unless loose
          loose = true
          schemas << function_line(fn['name'], fn, fn['defer_loading'] ? true : false)
        end
      end
      text << "// Tool metadata#{metadata}\n// Function schemas#{schemas}\n\n"
      text << "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" \
              "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" \
              "to=example_tool_name_1.example_function_name_1\n\n" \
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" \
              "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" \
              "</atem:invoke>\n</atem:function_calls>\n\n" \
              "to=example_tool_name_2.example_function_name_2\n\n" \
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" \
              "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" \
              "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" \
              "</atem:invoke>\n</atem:function_calls>\n\n" \
              "Tool Use Constraints:\n" \
              'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.'
      text
    end

    def self.function_line(name, fn, deferred)
      desc = fn['description'].to_s
      params = fn['parameters'].is_a?(Hash) ? fn['parameters'] : {}
      if deferred
        desc = "#{desc} " unless desc.empty?
        desc += '[deferred: use tool_search to load full schema]'
        return "\n{\"name\": #{JSON.generate(name)}, \"description\": #{JSON.generate(escape(desc))}, \"defer_loading\": true}"
      end
      params = if params.empty?
                 '{"type": "object", "properties": {}, "additionalProperties": false}'
               elsif !params.key?('additionalProperties')
                 "#{JSON.generate(params).delete_suffix('}')}, \"additionalProperties\": false}"
               else
                 JSON.generate(params)
               end
      "\n{\"name\": #{JSON.generate(name)}, \"description\": #{JSON.generate(escape(desc))}, \"parameters\": #{escape(params)}}"
    end

    def self.render_valid_recipients(tools)
      recipients = ['"self"']
      text = +"Use the appropriate recipient for each message:\n\n"
      text << "- \"self\": private reasoning and tool planning.\n"
      recipients << '"commentary"'
      text << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
      unless tools.empty?
        names = []
        first = nil
        tools.each do |tool|
          if tool['type'] == 'namespace'
            names << "#{tool['name']}.*"
          elsif first.nil?
            first = tool_name(tool)
            names << "[func_name] (e.g., #{first})"
          end
        end
        names.uniq.sort.each { |name| recipients << "\"#{header(name)}\"" }
        text << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
      end
      recipients << '"user"'
      text << "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
      text << "\n# Valid recipients: #{recipients.join(', ')}."
      text
    end

    def initialize(messages, tools, choice)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @tools = choice == 'none' ? [] : tools
      @schemas = {}
      @tools.each do |tool|
        if tool['type'] == 'namespace'
          members = tool['tools'].is_a?(Array) ? tool['tools'] : []
          members.each do |member|
            fn = self.class.function_of(member)
            name = fn['name']
            raise ArgumentError, 'expected a function tool definition' unless identifier?(name)
            params = fn.fetch('parameters',{})
            properties = params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash) ? params.fetch('properties',{}) : {}
            @schemas["#{tool['name']}.#{name}"] = properties
            @schemas[name] ||= properties
          end
        else
          fn = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
          fn = tool if fn.nil? && tool.is_a?(Hash) && tool.key?('name')
          raise ArgumentError, 'expected a function tool definition' unless fn.is_a?(Hash) && identifier?(fn['name'])
          params = fn.fetch('parameters',{})
          properties = params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash) ? params.fetch('properties',{}) : {}
          @schemas[fn['name']] = properties
        end
      end
    end

    def prompt(sampling)
      effort = sampling.reasoning || 'xhigh'
      raise ArgumentError, 'unknown reasoning effort' unless EFFORT_MAP.key?(effort)
      messages = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && ROLES.include?(msg['role'])
        msg
      end
      instructions = nil
      rest = messages
      if %w[system developer].include?(messages.first['role'])
        instructions = self.class.render_content(messages.first['content']).to_s
        instructions = instructions.gsub('Reasoning effort','Reasoning strength')
                                     .gsub('Reasoning Effort','Reasoning Strength')
                                     .gsub('reasoning effort','reasoning strength')
                                     .gsub('REASONING EFFORT','REASONING STRENGTH')
        rest = messages.drop(1)
      end
      system = self.class.system_parts(instructions,@tools,effort,Time.now.strftime('%Y-%m-%d')).join("\n\n")
      text = +"<|start|>system<|message|>#{system}<|eot|>"
      rest.each_with_index do |message,index|
        role = message['role']
        following = rest[index+1]
        end_token = following && following['role'] == role ? '<|eom|>' : '<|eot|>'
        case role
        when 'system', 'developer'
          text << "<|start|>#{role}<|message|>#{self.class.render_content(message['content'])}<|eot|>"
        when 'user'
          text << "<|start|>user<|message|>#{self.class.render_content(message['content'])}<|eot|>"
        when 'tool'
          name = message['name']
          unless name
            id = message['tool_call_id']
            found = nil
            messages.each do |m|
              Array(m['tool_calls']).each do |tc|
                fn = tc['function'] if tc.is_a?(Hash)
                found = fn['name'] if fn.is_a?(Hash) && id && tc['id'] == id
              end
            end
            name = found || id
          end
          raise ArgumentError, 'tool message has no name and no matching tool_call_id' unless name
          text << "<|start|>tool #{self.class.header(name)}<|message|><tool_output name=\"#{self.class.attribute(name)}\">\n"
          text << self.class.render_content(message['content']).to_s
          text << "\n</tool_output><|eot|>"
        when 'assistant'
          reasoning = message['reasoning_content'] || message['reasoning']
          if reasoning && !reasoning.to_s.empty?
            text << "<|start|>assistant to=self<|message|>#{self.class.escape(reasoning)}<|eom|>"
          end
          body = self.class.render_content(message['content'])
          calls = message['tool_calls'].is_a?(Array) ? message['tool_calls'] : []
          if !calls.empty?
            if body && !body.empty?
              text << "<|start|>assistant to=commentary<|message|>#{body}<|eom|>"
            end
            calls.each_with_index do |call, ci|
              fn = call['function'] if call.is_a?(Hash)
              raise ArgumentError, 'invalid assistant tool call' unless fn.is_a?(Hash) && identifier?(fn['name'])
              text << "<|start|>assistant to=#{self.class.header(fn['name'])}<|message|>"
              text << render_atem(call)
              text << (ci == calls.size-1 ? end_token : '<|eom|>')
            end
          elsif (body && !body.empty?) || !reasoning
            recipient = message['recipient'] || 'user'
            end_turn = if recipient == 'user'
                         true
                       elsif %w[self commentary].include?(recipient)
                         false
                       elsif !message['end_turn'].nil?
                         message['end_turn']
                       else
                         false
                       end
            text << "<|start|>assistant to=#{self.class.header(recipient)}<|message|>#{body}"
            text << (end_turn ? '<|eot|>' : '<|eom|>')
          end
        end
      end
      text << '<|start|>assistant'
    end

    def parse_call(text)
      match = /<atem:invoke\s+name="([^"]+)"[^>]*>\s*(.*?)\s*<\/atem:invoke>/m.match(text.to_s)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      match[2].scan(/<atem:parameter\s+name="([^"]+)">(.*?)<\/atem:parameter>/m) do |key,val|
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Keep scalar-looking values that are valid without JSON quoting.
          end
        end
        args[key] = val
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function',
       function: {name: match[1], arguments: JSON.generate(args)}}
    end

    # Strip recipient headers and control tokens from a Muse completion stream
    # so command-line output contains only reasoning and response text.
    class Printer
      def initialize(vocab, io = STDOUT)
        @vocab, @io = vocab, io
        @control = %w[<|start|> <|message|> <|eom|> <|eot|>].to_h do |token|
          [token, Vocab.tokens(vocab, token).last]
        end
        @mode = :header
        @header = +''.b
        @field = nil
        @reasoning_written = false
        @content_written = false
        @last_newline = true
      end

      def write(id)
        if id == @control['<|start|>']
          @header.clear if @mode == :header
        elsif id == @control['<|message|>']
          raw = @header.dup.force_encoding('UTF-8').scrub
          name = raw[/\bto=([^\s<]+)/, 1]
          @header.clear
          if name == 'self'
            @field = :reasoning_content
            @mode = :body
          elsif name.nil?
            start_content
            emit(raw) unless raw.empty?
            @mode = :body
          elsif %w[user commentary].include?(name)
            start_content
            @field = :content
            @mode = :body
          else
            @mode = :ignore
          end
        elsif id == @control['<|eom|>'] || id == @control['<|eot|>']
          flush_header
          @header.clear
          @mode = :header
          @field = nil
        elsif @mode == :header
          @header << Vocab.piece(@vocab, id).b
        elsif @mode == :body
          piece = Vocab.piece(@vocab, id)
          if @field == :reasoning_content
            @reasoning_written = true unless piece.empty?
            emit(piece)
          else
            emit(piece)
          end
        end
      end

      def finish
        flush_header
        @io.flush
      end

      private

      def flush_header
        return unless @mode == :header && !@header.empty?
        raw = @header.dup.force_encoding('UTF-8').scrub
        return if raw.lstrip.start_with?('assistant', 'to=')
        start_content
        emit(raw)
      end

      def start_content
        return if @content_written
        if @reasoning_written && !@last_newline
          @io.write("\n")
        end
        @content_written = true
      end

      def emit(piece)
        return if piece.empty?
        @io.write(piece)
        @io.flush
        @last_newline = piece.b.end_with?("\n".b)
      end
    end

    private

    def identifier?(name)
      name.is_a?(String) && !name.empty? && !name.match?(/[<>\r\n]/)
    end

    def render_atem(call)
      fn = call['function']
      args = fn['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      out = +"<atem:function_calls>\n<atem:invoke name=\"#{self.class.attribute(fn['name'])}\">\n"
      args.each do |key,value|
        rendered = case value
                   when true then 'true'
                   when false then 'false'
                   when nil then 'null'
                   when Hash, Array then self.class.escape(JSON.generate(value))
                   else self.class.escape(value)
                   end
        out << "<atem:parameter name=\"#{self.class.attribute(key)}\">#{rendered}</atem:parameter>\n"
      end
      out << "</atem:invoke>\n</atem:function_calls>"
    end
  end
end

