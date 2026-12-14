require 'citron/gguf'
require 'citron/qwen4_prompt_graph'
model = Citron::GGUF.new('D:/Models/Swift-Qwen4-35B-A3B-Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf')
puts "cooperative=#{Citron::Compute.cooperative?}"
[64, 128].each do |batch|
  g = Citron::Qwen4PromptGraph.new(model, [0], 65536, batch: batch, checkpoints: false)
  weights = g.instance_variable_get(:@weights)
  labels = g.instance_variable_get(:@weight_labels) rescue nil
  offsets = weights.transform_values { |off,t,_| [off,t.name] }
  by_name = offsets.values.map(&:reverse).to_h
  up = by_name['blk.0.hc_attn_up.weight']
  down = by_name['blk.0.hc_attn_down_inject.weight']
  projs = g.instance_variable_get(:@prompt_dispatches)
  hits_up = projs.select { |k,params,_,_| params && params.bytesize >= 40 && params.unpack1('L', offset: 16) == up rescue false }
  puts "batch #{batch}: dispatches=#{projs.size} up_offset=#{up} hits=#{hits_up.size} kernels=#{g.instance_variable_get(:@prompt_kernels).keys.map(&:first).tally.select { |k,v| k.to_s.include?('half') || k.to_s.include?('wmma') }}"
  # Show projection dispatch weight offsets and tensor names
  names = weights.values.to_h { |off,t,_| [off,t.name] }
  projs.each_with_index do |(k,params,gr,rows),i|
    a = params.unpack('L16') rescue []
    next if a.empty?
    w = [a[4],a[5]].reject(&:zero?).map { |x| names[x] || x.to_s }
    next if w.empty?
    puts "  #{i}: rows=#{rows} groups=#{gr.inspect} w=#{w.join('+')}" if w.any? { |n| n.include?('hc_attn') }
  end
end
