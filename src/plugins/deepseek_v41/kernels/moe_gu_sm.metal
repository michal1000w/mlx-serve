// Slot-major multi-row decode MoE gate+up+SwiGLU (L = 2..6): eight output rows per threadgroup.
// Tokens vary fastest within each routed slot; a single shared slice (u == NROWS * TOPK) reads sw once across all NROWS.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u = threadgroup_position_in_grid.y;
const uint n0 = (threadgroup_position_in_grid.z * NSG + sg) * RPS;
size_t rows[2 * RPS];
if (u < uint(NROWS * TOPK)) {
  const uint e = u / NROWS, tok = u % NROWS;
  float a[2 * RPS];
  const size_t eb = size_t(inds[tok * TOPK + e]) * 2 * N + n0;
  for (int r = 0; r < RPS; ++r) { rows[r] = eb + r; rows[RPS + r] = eb + N + r; }
  dsv41_dots<BITS, GS, K, 2 * RPS, false>(w, scales, biases, rows, x + size_t(tok) * K, lane, a);
  const float wt = wts[tok * TOPK + e];
  if (lane == 0) for (int r = 0; r < RPS; ++r) {
    float g = float(T(a[r])), up = float(T(a[RPS + r]));
    if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); up = metal::clamp(up, -lim[0], lim[0]); }
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    out[size_t(tok * (TOPK + 1) + e) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * up * wt);
  }
} else {
  for (int r = 0; r < RPS; ++r) { rows[r] = n0 + r; rows[RPS + r] = n0 + N + r; }
  if constexpr (SMX && K % 8 == 0 && SGS % 8 == 0) {
    // One (gate, up) row pair at a time keeps live accumulators to 2*NROWS floats, preserving M1/M2 occupancy.
    constexpr int KW = K / 4, KG = K / SGS, KP2 = K / 8;
    for (int r = 0; r < RPS; ++r) {
      float ag[NROWS], au[NROWS];
      for (int t = 0; t < NROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
      const size_t rg = rows[r], ru = rows[RPS + r];
      for (int pk = int(lane); pk < KP2; pk += 32) {
        const int kb = pk * 8, gi = kb / SGS;
        const device uint32_t* wpg = sw + rg * KW + size_t(pk) * 2;
        const uint g0 = wpg[0], g1 = wpg[1];
        const float scg = mlxserve_fp4_e8m0(uint8_t(sscales[rg * KG + gi]));
        const float2 glo0 = mlxserve_e4m3x2(g0), ghi0 = mlxserve_e4m3x2(g0 >> 8);
        const float2 glo1 = mlxserve_e4m3x2(g1), ghi1 = mlxserve_e4m3x2(g1 >> 8);
        const device uint32_t* wpu = sw + ru * KW + size_t(pk) * 2;
        const uint u0 = wpu[0], u1 = wpu[1];
        const float scu = mlxserve_fp4_e8m0(uint8_t(sscales[ru * KG + gi]));
        const float2 ulo0 = mlxserve_e4m3x2(u0), uhi0 = mlxserve_e4m3x2(u0 >> 8);
        const float2 ulo1 = mlxserve_e4m3x2(u1), uhi1 = mlxserve_e4m3x2(u1 >> 8);
        for (int t = 0; t < NROWS; ++t) {
          const device T* xt = x + size_t(t) * K + kb;
          const float x0 = float(xt[0]), x1 = float(xt[1]), x2 = float(xt[2]), x3 = float(xt[3]);
          const float x4 = float(xt[4]), x5 = float(xt[5]), x6 = float(xt[6]), x7 = float(xt[7]);
          const float dg = (x0 * glo0.x + x1 * ghi0.x + x2 * glo0.y + x3 * ghi0.y)
                         + (x4 * glo1.x + x5 * ghi1.x + x6 * glo1.y + x7 * ghi1.y);
          const float du = (x0 * ulo0.x + x1 * uhi0.x + x2 * ulo0.y + x3 * uhi0.y)
                         + (x4 * ulo1.x + x5 * uhi1.x + x6 * ulo1.y + x7 * uhi1.y);
          ag[t] += (dg * 256.0f) * scg;
          au[t] += (du * 256.0f) * scu;
        }
      }
      for (int t = 0; t < NROWS; ++t) {
        const float sg_v = metal::simd_sum(ag[t]);
        const float su_v = metal::simd_sum(au[t]);
        if (lane == 0) {
          float g = float(T(sg_v)), up = float(T(su_v));
          if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); up = metal::clamp(up, -lim[0], lim[0]); }
          const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
          out[size_t(t * (TOPK + 1) + TOPK) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * up);
        }
      }
    }
  } else if constexpr (DSV41_REUSE_AFFINE_SHARED && NSG == 8 && RPS == 1 && BITS == 3 && GS == 64 && !SMX && SBITS == 8 && SGS == 64) {
    const size_t pair[2] = {rows[0], rows[1]};
    float a[2][NROWS];
    dsv41_affine8_shared<K, NROWS>(sw, sscales, sbiases, pair, x, lane, a);
    if (lane == 0) for (int t = 0; t < NROWS; ++t) {
      float g = float(T(a[0][t])), up = float(T(a[1][t]));
      if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); up = metal::clamp(up, -lim[0], lim[0]); }
      const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
      out[size_t(t * (TOPK + 1) + TOPK) * N + n0] = T((g * (g < 0.0f ? y : 1.0f - y)) * up);
    }
  } else {
    for (int t = 0; t < NROWS; ++t) {
      float a[2 * RPS];
      dsv41_dots<SBITS, SGS, K, 2 * RPS, SMX>(sw, sscales, sbiases, rows, x + size_t(t) * K, lane, a);
      if (lane == 0) for (int r = 0; r < RPS; ++r) {
        float g = float(T(a[r])), up = float(T(a[RPS + r]));
        if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); up = metal::clamp(up, -lim[0], lim[0]); }
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        out[size_t(t * (TOPK + 1) + TOPK) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * up);
      }
    }
  }
}
