// Low-register streaming norm_add_norm over the FP32 residual stream.
// Pass 1: branch RMSNorm (with optional InputScaleRMSNorm pre-scaling in T when POST_SCALE != 0).
// Pass 2: gated FP32 residual update new_stream = alpha * stream + beta * n, accumulating sum_sq2.
// Pass 3: stream new_stream (hot in L1) and write T normed = new_stream * rstd2 * pre_w.
// grid: (N * TG, 1, 1), threadgroup: (TG, 1, 1).
constexpr int SG = TG / 32;
threadgroup float buf[SG > 0 ? SG : 1];
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int64_t base = int64_t(threadgroup_position_in_grid.x) * int64_t(D);

float sum_sq1 = 0.0f;
for (int d = int(t); d < D; d += TG) {
  float v = float(branch[base + d]);
  if constexpr (POST_SCALE != 0) {
    const float w = float(T(post_w[d]));
    v = float(T(w * v));
  }
  sum_sq1 += v * v;
}
sum_sq1 = simd_sum(sum_sq1);
if constexpr (TG > 32) {
  if (lane == 0u) buf[sg] = sum_sq1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum_sq1 = simd_sum(lane < uint(SG) ? buf[lane] : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float rstd1 = metal::precise::rsqrt(sum_sq1 / float(D) + post_eps);

float sum_sq2 = 0.0f;
for (int d = int(t); d < D; d += TG) {
  float v = float(branch[base + d]);
  if constexpr (POST_SCALE != 0) {
    const float w = float(T(post_w[d]));
    v = float(T(w * v));
  }
  const float n = float(T(v * rstd1));
  const float s = alpha[d] * stream[base + d] + beta[d] * n;
  new_stream[base + d] = s;
  sum_sq2 += s * s;
}
sum_sq2 = simd_sum(sum_sq2);
if constexpr (TG > 32) {
  if (lane == 0u) buf[sg] = sum_sq2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum_sq2 = simd_sum(lane < uint(SG) ? buf[lane] : 0.0f);
}
const float rstd2 = metal::precise::rsqrt(sum_sq2 / float(D) + pre_eps);

for (int d = int(t); d < D; d += TG) {
  normed[base + d] = T(new_stream[base + d] * rstd2 * float(pre_w[d]));
}
