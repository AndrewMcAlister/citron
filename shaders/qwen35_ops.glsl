// Qwen35 MoE decode ops. The router is a raw FP32 matrix; the routed experts
// and the sigmoid-gated shared expert are merged into the FFN residual. The
// wide-vector ops unroll eight strided terms so independent loads overlap;
// every sum keeps the original ascending order, so decode and prompt replay
// stay bit-identical.
// Permute token/slot jobs by expert once, before the gate/up and down
// projections. Every job writes its original output row. Runs in one 64-lane
// workgroup on the decode scratch table, like the Qwen4 prompt expert order.
void order_experts() {
    for(uint i=lane;i<256;i+=64) sort_id[i]=0;
    if(p.d>1) for(uint i=lane;i<p.e;i+=64) w[p.b+i]=0xffffffffu;
    memoryBarrierBuffer();
    barrier();
    for(uint job=lane;job<p.c;job+=64)
        atomicAdd(sort_id[w[p.a+job]],1);
    barrier();
    if(lane==0) {
        uint offset=0;
        for(uint i=0;i<256;i++) {
            uint count=sort_id[i]; sort_id[i]=offset; offset+=(count+p.d-1)/p.d*p.d;
        }
    }
    barrier();
    for(uint job=lane;job<p.c;job+=64) {
        uint dest=atomicAdd(sort_id[w[p.a+job]],1);
        w[p.b+dest]=job;
    }
}
void qwen35_norm() {
    uint base=p.a+row*p.d;
    float ss=0;
    uint t=lane;
    for(;t+448<p.d;t+=512) {
        float x0=readf(base+t),x1=readf(base+t+64),x2=readf(base+t+128),x3=readf(base+t+192);
        float x4=readf(base+t+256),x5=readf(base+t+320),x6=readf(base+t+384),x7=readf(base+t+448);
        ss+=x0*x0; ss+=x1*x1; ss+=x2*x2; ss+=x3*x3;
        ss+=x4*x4; ss+=x5*x5; ss+=x6*x6; ss+=x7*x7;
    }
    for(;t<p.d;t+=64) { float x=readf(base+t); ss+=x*x; }
    float inv=inversesqrt(sum64(ss)/float(p.d)+uintBitsToFloat(p.e));
    t=lane;
    for(;t+448<p.d;t+=512) {
        float x0=readf(base+t)*inv,x1=readf(base+t+64)*inv,x2=readf(base+t+128)*inv,x3=readf(base+t+192)*inv;
        float x4=readf(base+t+256)*inv,x5=readf(base+t+320)*inv,x6=readf(base+t+384)*inv,x7=readf(base+t+448)*inv;
        if(p.b!=0) {
            uint w=p.b+row*p.f+t;
            x0*=readf(w); x1*=readf(w+64); x2*=readf(w+128); x3*=readf(w+192);
            x4*=readf(w+256); x5*=readf(w+320); x6*=readf(w+384); x7*=readf(w+448);
        }
        uint o=p.c+row*p.d+t;
        put(o,x0); put(o+64,x1); put(o+128,x2); put(o+192,x3);
        put(o+256,x4); put(o+320,x5); put(o+384,x6); put(o+448,x7);
    }
    for(;t<p.d;t+=64) {
        float x=readf(base+t)*inv;
        if(p.b!=0) x*=readf(p.b+row*p.f+t);
        put(p.c+row*p.d+t,x);
    }
}
// Softmax over the selected logits cancels the full-softmax denominator.
// Up to 128 experts and 64 slots fit two logits per lane in one subgroup.
void qwen35_route() {
    if(gl_SubgroupSize<64 || p.d>128 || p.e>64) { route(); return; }
    float lo=lane<p.d ? readf(p.a+lane) : -1.0/0.0;
    float hi=lane+64<p.d ? readf(p.a+lane+64) : -1.0/0.0;
    float peak=0,weight=0;
    for(uint slot=0;slot<p.e;slot++) {
        float best=subgroupMax(max(lo,hi));
        uint id=0xffffffffu;
        if(lo==best) id=min(id,lane);
        if(hi==best) id=min(id,lane+64);
        id=subgroupMin(id);
        if(slot==0) peak=best;
        if(lane==slot) { w[p.b+slot]=id; weight=exp(best-peak); }
        if(lane==id) lo=-1.0/0.0;
        if(lane+64==id) hi=-1.0/0.0;
    }
    float total=sum64(weight);
    if(lane<p.e) put(p.c+lane,weight/total);
}
void qwen35_router() {
    // out[row] = dot(weight row, x). One workgroup per output row.
    uint base=p.a+row*p.d;
    float s=0;
    uint c=lane;
    for(;c+448<p.d;c+=512) {
        float x0=readf(base+c),x1=readf(base+c+64),x2=readf(base+c+128),x3=readf(base+c+192);
        float x4=readf(base+c+256),x5=readf(base+c+320),x6=readf(base+c+384),x7=readf(base+c+448);
        float y0=readf(p.b+c),y1=readf(p.b+c+64),y2=readf(p.b+c+128),y3=readf(p.b+c+192);
        float y4=readf(p.b+c+256),y5=readf(p.b+c+320),y6=readf(p.b+c+384),y7=readf(p.b+c+448);
        s+=x0*y0; s+=x1*y1; s+=x2*y2; s+=x3*y3;
        s+=x4*y4; s+=x5*y5; s+=x6*y6; s+=x7*y7;
    }
    for(;c<p.d;c+=64) s+=readf(base+c)*readf(p.b+c);
    s=sum64(s);
    if(lane==0) put(p.c+row,s);
}
void qwen35_combine() {
    // out[i] = sum_slot routing[slot]*routed[slot][i] + sigmoid(coef)*shared[i]
    // plus the layer residual when p.h is nonzero.
    if(idx>=p.e) return;
    float v=0;
    for(uint i=0;i<p.f;i++) v+=readf(p.a+i*p.e+idx)*readf(p.b+i);
    v+=sigmoid(readf(p.g))*readf(p.c+idx);
    if(p.h!=0) v+=readf(p.h+idx);
    put(p.d+idx,v);
}
void qwen35_op() {
    if(p.op==37) { order_experts(); return; }
    if(p.op==0) { qwen35_norm(); return; }
    if(p.op==8) { qwen35_route(); return; }
    if(p.op==21) { qwen35_router(); return; }
    if(p.op==22) { qwen35_combine(); return; }
}
