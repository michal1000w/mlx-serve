// Register-direct affine (2/3/4/5/6/8-bit) per-expert down projection (1-expert bindViews).
// Uses 32-weight 32-bit-aligned (3 x uint32_t) loads for 3-bit K % 1024 == 0, 16-weight loads otherwise.
// grid: (32, N / ROWS, TOKS * TOPK), threadgroup: (32, SGS, 1).
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint z = thread_position_in_grid.z;
const uint tok = z / uint(TOPK);
const uint e = z % uint(TOPK);
constexpr int KG = K / GS;
const int64_t xbase = int64_t(z) * K;
const int64_t row = int64_t(inds[int64_t(tok) * TOPK + e]) * int64_t(N) + int64_t(row0);

float ad[ROWS] = {0.0f};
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
      const float ds = float(d_scales[sg]);
      const float db = float(d_biases[sg]);
      if (__builtin_expect(x_bad || !metal::isfinite(ds) || !metal::isfinite(db), 0)) {
        ad[r] += mlxserve_a3_dot32_exact<T>(wd_q, c32, x + xbase + kk, ds, db);
      } else {
        ad[r] += ds * mlxserve_a3_dot32(wd_q, c32, xr) + db * xs;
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
        const float ds = float(d_scales[sg]);
        const float db = float(d_biases[sg]);
        if (__builtin_expect(x_bad || !metal::isfinite(ds) || !metal::isfinite(db), 0)) {
          ad[r] += mlxserve_aff_dot16_exact<BITS, T>(wd_q, c, x + xbase + kk, ds, db);
        } else {
          ad[r] += ds * mlxserve_aff_dot16<BITS>(wd_q, c, xr) + db * xs;
        }
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float d = simd_sum(ad[r]);
  if (lane == 0u) {
    y[int64_t(z) * N + row0 + r] = T(d);
  }
}
