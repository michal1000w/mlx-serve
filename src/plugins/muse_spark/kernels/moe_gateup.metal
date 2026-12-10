// Register-direct affine (2/3/4/5/6/8-bit) fused gate+up+PreciseSwiGLU decode kernel (1-expert bindViews).
// Uses 32-weight 32-bit-aligned (3 x uint32_t) loads for 3-bit K % 1024 == 0, 16-weight loads otherwise.
// grid: (32, N / ROWS, TOKS * TOPK), threadgroup: (32, SGS, 1).
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint z = thread_position_in_grid.z;
const uint tok = z / uint(TOPK);
const uint e = z % uint(TOPK);
constexpr int KG = K / GS;
const int64_t xbase = int64_t(tok) * K;
const int64_t row = int64_t(inds[int64_t(tok) * TOPK + e]) * int64_t(N) + int64_t(row0);

float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
if constexpr (BITS == 3 && (K % 1024) == 0 && (GS % 32) == 0) {
  constexpr int KW32 = K / 32;
  for (int k = 0; k < K; k += 1024) {
    const int kk = k + int(lane) * 32;
    float xr[32];
    float xs = 0.0f;
    for (int g = 0; g < 32; g += 4) {
      const vec<T, 4> xv = *(const device vec<T, 4>*)(x + xbase + kk + g);
      xr[g + 0] = float(xv[0]); xs += xr[g + 0];
      xr[g + 1] = float(xv[1]); xs += xr[g + 1];
      xr[g + 2] = float(xv[2]); xs += xr[g + 2];
      xr[g + 3] = float(xv[3]); xs += xr[g + 3];
    }
    const bool x_bad = !metal::isfinite(xs);
    const int gi = kk / GS;
    for (int r = 0; r < ROWS; ++r) {
      const int64_t sg = (row + r) * KG + gi;
      const size_t c32 = size_t((row + r) * KW32 + kk / 32);
      const float gs = float(g_scales[sg]);
      const float gb = float(g_biases[sg]);
      const float us = float(u_scales[sg]);
      const float ub = float(u_biases[sg]);
      if (__builtin_expect(x_bad || !metal::isfinite(gs) || !metal::isfinite(gb), 0)) {
        ag[r] += mlxserve_a3_dot32_exact<T>(wg_q, c32, x + xbase + kk, gs, gb);
      } else {
        ag[r] += gs * mlxserve_a3_dot32(wg_q, c32, xr) + gb * xs;
      }
      if (__builtin_expect(x_bad || !metal::isfinite(us) || !metal::isfinite(ub), 0)) {
        au[r] += mlxserve_a3_dot32_exact<T>(wu_q, c32, x + xbase + kk, us, ub);
      } else {
        au[r] += us * mlxserve_a3_dot32(wu_q, c32, xr) + ub * xs;
      }
    }
  }
} else {
  constexpr int KW2 = K / 16;
  for (int k = 0; k < K; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < K) {
      float xr[16];
      float xs = 0.0f;
      for (int g = 0; g < 16; g += 4) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(x + xbase + kk + g);
        xr[g + 0] = float(xv[0]); xs += xr[g + 0];
        xr[g + 1] = float(xv[1]); xs += xr[g + 1];
        xr[g + 2] = float(xv[2]); xs += xr[g + 2];
        xr[g + 3] = float(xv[3]); xs += xr[g + 3];
      }
      const bool x_bad = !metal::isfinite(xs);
      const int gi = kk / GS;
      for (int r = 0; r < ROWS; ++r) {
        const int64_t sg = (row + r) * KG + gi;
        const size_t c = size_t((row + r) * KW2 + kk / 16);
        const float gs = float(g_scales[sg]);
        const float gb = float(g_biases[sg]);
        const float us = float(u_scales[sg]);
        const float ub = float(u_biases[sg]);
        if (__builtin_expect(x_bad || !metal::isfinite(gs) || !metal::isfinite(gb), 0)) {
          ag[r] += mlxserve_aff_dot16_exact<BITS, T>(wg_q, c, x + xbase + kk, gs, gb);
        } else {
          ag[r] += gs * mlxserve_aff_dot16<BITS>(wg_q, c, xr) + gb * xs;
        }
        if (__builtin_expect(x_bad || !metal::isfinite(us) || !metal::isfinite(ub), 0)) {
          au[r] += mlxserve_aff_dot16_exact<BITS, T>(wu_q, c, x + xbase + kk, us, ub);
        } else {
          au[r] += us * mlxserve_aff_dot16<BITS>(wu_q, c, xr) + ub * xs;
        }
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0u) {
    const float act = (g / (1.0f + metal::precise::exp(-g))) * u;
    y[int64_t(z) * N + row0 + r] = T(act);
  }
}
