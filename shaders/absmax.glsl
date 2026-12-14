#ifndef ABSMAX_GLSL
#define ABSMAX_GLSL
// gfx906's driver drops abs() when it feeds subgroup max builtins.
// Reduce with XOR shuffles inside each aligned width-lane cluster instead.
float cluster_absmax(float x, uint width) {
    float m = abs(x);
    for (uint off = width / 2; off > 0; off >>= 1)
        m = max(m, subgroupShuffleXor(m, off));
    return m;
}
#endif
