// Fused Sinkhorn gates + 4-stream collapse + RMSNorm, one row per threadgroup (256 threads).
// Rounds each collapsed element through U before summing squares so numerics match collapse + rmsNorm.
uint tid  = thread_position_in_threadgroup.x;
uint row  = threadgroup_position_in_grid.x;
uint lane = tid % 32;
uint sg   = tid / 32;
constexpr int MIX = (2 + HC) * HC;
constexpr float EPS = EPS_INT * 1e-9;
threadgroup float pre_shared[HC];
threadgroup float sg_ss[8];
if (sg == 0) {
    msv_hc_gates<HC, ITERS>(mixes + row * MIX, base, scale[0], scale[1], scale[2], EPS, lane,
                           pre_shared, post + row * HC, comb + row * HC * HC);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float p0 = pre_shared[0];
const float p1 = pre_shared[1];
const float p2 = pre_shared[2];
const float p3 = pre_shared[3];
const device T* x_row  = (const device T*)x_in + size_t(row) * (HC * D);
device U*       out_row = (device U*)normed + size_t(row) * D;
using T4 = vec<T, 4>;
using U4 = vec<U, 4>;
const device T4* x_row0 = (const device T4*)(x_row + 0 * D);
const device T4* x_row1 = (const device T4*)(x_row + 1 * D);
const device T4* x_row2 = (const device T4*)(x_row + 2 * D);
const device T4* x_row3 = (const device T4*)(x_row + 3 * D);
const device U4* nw4    = (const device U4*)nw;
device U4*       out4   = (device U4*)out_row;
constexpr uint D4 = (uint)D / 4;
constexpr uint MAX_ITERS = (D4 + 255) / 256;
U4 cached[MAX_ITERS];
float ss = 0.0f;
uint it = 0;
for (uint d4 = tid; d4 < D4; d4 += 256, ++it) {
    float4 x0 = float4(x_row0[d4]);
    float4 x1 = float4(x_row1[d4]);
    float4 x2 = float4(x_row2[d4]);
    float4 x3 = float4(x_row3[d4]);
    U4 c = U4(fma(float4(p0), x0, fma(float4(p1), x1, fma(float4(p2), x2, float4(p3) * x3))));
    cached[it] = c;
    float4 cf = float4(c);
    ss = fma(cf.x, cf.x, fma(cf.y, cf.y, fma(cf.z, cf.z, fma(cf.w, cf.w, ss))));
}
ss = simd_sum(ss);
if (lane == 0) sg_ss[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    float tot = lane < 8 ? sg_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0) sg_ss[0] = metal::precise::rsqrt(tot / float(D) + norm_eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = sg_ss[0];
it = 0;
for (uint d4 = tid; d4 < D4; d4 += 256, ++it) {
    out4[d4] = U4(float4(cached[it]) * inv * float4(nw4[d4]));
}
