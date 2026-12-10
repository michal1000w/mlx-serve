// Streaming pre_norm over FP32 residual stream -> T normed (layer 0 input norm).
// grid: (N * TG, 1, 1), threadgroup: (TG, 1, 1).
constexpr int SG = TG / 32;
threadgroup float buf[SG > 0 ? SG : 1];
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int64_t base = int64_t(threadgroup_position_in_grid.x) * int64_t(D);

float sum_sq = 0.0f;
for (int d = int(t); d < D; d += TG) {
  const float s = stream[base + d];
  sum_sq += s * s;
}
sum_sq = simd_sum(sum_sq);
if constexpr (TG > 32) {
  if (lane == 0u) buf[sg] = sum_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum_sq = simd_sum(lane < uint(SG) ? buf[lane] : 0.0f);
}
const float rstd = metal::precise::rsqrt(sum_sq / float(D) + pre_eps);
for (int d = int(t); d < D; d += TG) {
  normed[base + d] = T(stream[base + d] * rstd * float(pre_w[d]));
}
