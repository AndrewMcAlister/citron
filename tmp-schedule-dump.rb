require 'citron/gguf'
require 'citron/qwen4_prompt_graph'
model = Citron::GGUF.new('D:/Models/Swift-Qwen4-35B-A3B-Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf')
batches = (ARGV.empty? ? [16,32,64,128] : ARGV.map(&:to_i))
layer = Integer(ENV.fetch('LAYER','3'))
pt = model.metadata.filter_map { |k,v| k.end_with?('attention.indexer.top_k') ? v : nil }.first
puts "layer=#{layer} top_k=#{pt}"
interesting = /./
batches.each do |batch|
  g = Citron::Qwen4PromptGraph.new(model, [layer], 65536, batch: batch, checkpoints: false)
  weights = g.instance_variable_get(:@weights)
  names = weights.values.to_h { |off,t,_| [off,t.name] }
  projs = g.instance_variable_get(:@prompt_dispatches)
  kernels = g.instance_variable_get(:@prompt_kernels)
  puts "=== batch #{batch}: prompt dispatches=#{projs.size} decode ops=#{g.instance_variable_get(:@dispatches).size} ==="
  tally = Hash.new(0)
  projs.each_with_index do |(k,params,gr,rows),i|
    shader = if k.zero?
               a = params.unpack('L16')
               "decode op #{a[0]}"
             else
               kernels.key(k)&.first || "variant #{k}"
             end
    tally[[shader,rows]] += 1
    a = params.unpack('L16') rescue []
    packed = %w[decode_qwen4_prompt decode_qwen4_prompt_strided prepare_prompt tile_prompt decode_qwen4].include?(shader)
    w = packed ? [] : [a[4],a[5]].reject(&:zero?).map { |x| names[x] || "0x#{x.to_s(16)}" }
    next unless shader =~ interesting
    if packed
      puts format('%3d %-34s grid=%-16s rows=%-4s schedule=%s', i, shader, gr.inspect, rows, a.first(2).inspect)
    else
      puts format('%3d %-34s grid=%-16s rows=%-4s a=%s', i, shader, gr.inspect, rows, a.first(10).inspect)
      puts "    weights=#{w.join('+')}" if w && !w.empty?
    end
  end
  puts "-- tally --"
  tally.sort_by { |(s,r),_| [s,r.to_i] }.each { |(s,r),c| puts format('  %-36s rows=%-5s x%d',s,r,c) }
  puts "-- decode ops --"
  g.instance_variable_get(:@dispatches).each_with_index do |(k,gr,a),i|
    puts format('  d%-3d k=%-2s grid=%-16s a=%s',i,k,gr.inspect,a.first(16).inspect)
  end
  puts "-- prompt param streams --"
  pp = g.instance_variable_get(:@prompt_params).unpack('L*')
  pbase = g.instance_variable_get(:@prompt_base)
  projs.each_with_index do |(k,params,gr,rows),i|
    shader = k.zero? ? "decode #{params.unpack1('L')}" : (kernels.key(k)&.first || '?')
    next unless %w[decode_qwen4_prompt decode_qwen4_prompt_strided].include?(shader)
    start, serial = params.unpack('L2')
    off = (start - pbase/16) * 16
    if serial > 0
      a = pp[off,16]
      puts format('  p%-3d serial op=%d x%d a=%s',i,a[0],serial,a[1,15].inspect)
    else
      # group consecutive tokens with same op
      ops = (0...rows).map { |t| pp[off+t*16,16] }
      runs = ops.chunk_while { |x,y| x[0]==y[0] }.to_a
      puts format('  p%-3d parallel rows=%d ops=%s',i,rows,runs.map { |r| "op#{r[0][0]}x#{r.size} a=#{r[0][1,15].inspect}" }.join(' | '))
    end
  end
end
