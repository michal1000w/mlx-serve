const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint z = thread_position_in_grid.z;
constexpr uint STRIDE = uint(TOPK + SE);
const uint tok = (TOKS == 1) ? 0u : (z / STRIDE);
const uint e = (TOKS == 1) ? z : (z % STRIDE);
constexpr int KW2 = K / 16;
const size_t xbase = size_t(tok) * K;
float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
if constexpr (SE > 0) {
  if (int(e) >= TOPK) {
    constexpr int SKG = K / SH_GS;
    const size_t row = size_t(int(e) - TOPK) * N + row0;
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
        const int gi = kk / SH_GS;
        for (int r = 0; r < ROWS; ++r) {
          const size_t sg = (row + r) * SKG + gi;
          const size_t c = (row + r) * KW2 + kk / 16;
          const float dg = mlxserve_aff_dot16<SH_BITS>(sg_q, c, xr);
          const float du = mlxserve_aff_dot16<SH_BITS>(su_q, c, xr);
          ag[r] += float(sg_scales[sg]) * dg + float(sg_biases[sg]) * xs;
          au[r] += float(su_scales[sg]) * du + float(su_biases[sg]) * xs;
        }
      }
    }
  } else {
    constexpr int KG = K / GS;
    const size_t row = size_t(inds[size_t(tok) * TOPK + e]) * N + row0;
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
        const int gi = kk / GS;
        for (int r = 0; r < ROWS; ++r) {
          const size_t sg = (row + r) * KG + gi;
          const size_t c = (row + r) * KW2 + kk / 16;
          const float dg = mlxserve_aff_dot16<BITS>(wg_q, c, xr);
          const float du = mlxserve_aff_dot16<BITS>(wu_q, c, xr);
          ag[r] += float(g_scales[sg]) * dg + float(g_biases[sg]) * xs;
          au[r] += float(u_scales[sg]) * du + float(u_biases[sg]) * xs;
        }
      }
    }
  }
} else {
  constexpr int KG = K / GS;
  const size_t row = size_t(inds[size_t(tok) * TOPK + e]) * N + row0;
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
      const int gi = kk / GS;
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * KG + gi;
        const size_t c = (row + r) * KW2 + kk / 16;
        const float dg = mlxserve_aff_dot16<BITS>(wg_q, c, xr);
        const float du = mlxserve_aff_dot16<BITS>(wu_q, c, xr);
        ag[r] += float(g_scales[sg]) * dg + float(g_biases[sg]) * xs;
        au[r] += float(u_scales[sg]) * du + float(u_biases[sg]) * xs;
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(z) * N + row0 + r] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}