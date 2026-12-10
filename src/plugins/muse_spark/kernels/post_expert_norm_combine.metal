// Per-expert InputScaleRMSNorm (eps = post_norm_eps) + weighted sum across k = 0..K-1.
// Sequential k loop keeps register pressure tiny (only acc[R] + w[R] live, buf[SG] = 64B at TG=512).
// INDEXED = 0: experts is [N, K, D] contiguous; INDEXED = 1: experts is sorted [R, D] indexed by inv_perm [N * K].
// grid: (N * TG, 1, 1), threadgroup: (TG, 1, 1).
constexpr int R = (D + TG - 1) / TG;
constexpr int SG = TG / 32;
threadgroup float buf[SG > 0 ? SG : 1];
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int64_t row = int64_t(threadgroup_position_in_grid.x);

float w[R];
float acc[R];
for (int i = 0; i < R; ++i) {
  const int d = int(t) + i * TG;
  w[i] = d < D ? float(norm_w[d]) : 0.0f;
  acc[i] = 0.0f;
}

const float ep = eps;
for (int k = 0; k < K; ++k) {
  int64_t route = row * K + k;
  if constexpr (INDEXED != 0) {
    route = int64_t(inv_perm[row * K + k]);
  }
  const device T* xr = experts + route * int64_t(D);
  float v[R];
  float sum_sq = 0.0f;
  for (int i = 0; i < R; ++i) {
    const int d = int(t) + i * TG;
    const float val = d < D ? (float(xr[d]) * w[i]) : 0.0f;
    v[i] = val;
    sum_sq += val * val;
  }
  sum_sq = simd_sum(sum_sq);
  if constexpr (TG > 32) {
    if (lane == 0u) buf[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum_sq = simd_sum(lane < uint(SG) ? buf[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = metal::precise::rsqrt(sum_sq / float(D) + ep);
  const float ew = float(T(weights[row * K + k]));
  for (int i = 0; i < R; ++i) {
    acc[i] += v[i] * inv * ew;
  }
}

device T* dst = out + row * int64_t(D);
for (int i = 0; i < R; ++i) {
  const int d = int(t) + i * TG;
  if (d < D) {
    dst[d] = T(acc[i]);
  }
}
