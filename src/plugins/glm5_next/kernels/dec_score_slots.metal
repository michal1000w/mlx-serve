// Multi-slot DSA decode indexer scores for up to 22 slots a dispatch (26/31 Metal bindings).
// q [N, 32, DH], w [N, 32] f32 (pre-scaled by (IH*DH)^-0.5), cache0..cache21 [T_i, 2*DH].
// meta: [c0, P_max, unused, qpos_0 .. qpos_21]. out [C, P_max] f32.
// grid (SGS * 32, ceil(P_max / (SGS * PPS)), C), threadgroup (SGS * 32, 1, 1).
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const uint slot = threadgroup_position_in_grid.z;
const int c0 = meta[0];
const int P_max = meta[1];
const int q_pos = meta[3 + slot];
const int P = (q_pos + 1) / KPOOL;
const device T* cache = cache0;
switch (slot) {
#define MSV_C(i) case i: cache = cache##i; break;
  MSV_C(1) MSV_C(2) MSV_C(3) MSV_C(4) MSV_C(5) MSV_C(6) MSV_C(7) MSV_C(8) MSV_C(9) MSV_C(10) MSV_C(11)
  MSV_C(12) MSV_C(13) MSV_C(14) MSV_C(15) MSV_C(16) MSV_C(17) MSV_C(18) MSV_C(19) MSV_C(20) MSV_C(21)
#undef MSV_C
  default: break;
}
const device T* q_slot = q + size_t(c0 + int(slot)) * (32 * DH);
const float w_lane = w[size_t(c0 + int(slot)) * 32 + lane];
threadgroup float qT[DH * 32];
threadgroup float kp[SGS][DH];
for (uint i = tid; i < uint(32 * DH); i += SGS * 32) qT[(i % DH) * 32 + i / DH] = float(q_slot[i]);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int pp = 0; pp < PPS; ++pp) {
  const int p = (int(threadgroup_position_in_grid.y) * SGS + int(sg)) * PPS + pp;
  if (p >= P_max) return;
  if (p >= P) {
    if (lane == 0) out[size_t(slot) * P_max + p] = -FLT_MAX;
    continue;
  }
  const device vec<T, 4>* pooled = (const device vec<T, 4>*)(cache + (size_t(p) * KPOOL + KPOOL - 1) * (2 * DH) + DH);
  ((threadgroup float4*)kp[sg])[lane] = float4(pooled[lane]);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float dot = 0.0f;
  for (int d = 0; d < DH; ++d) dot = fma(qT[d * 32 + lane], kp[sg][d], dot);
  const float relu = isnan(dot) ? dot : metal::max(dot, 0.0f);
  const float sc = simd_sum(w_lane * relu);
  if (lane == 0) out[size_t(slot) * P_max + p] = (p * KPOOL + KPOOL - 1 <= q_pos) ? sc : -FLT_MAX;
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
