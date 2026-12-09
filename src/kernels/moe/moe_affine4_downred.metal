const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint tok = (TOKS == 1) ? 0u : thread_position_in_grid.z;
constexpr int KW2 = I / 16;
constexpr int KG = I / GS;
float acc[ROWS] = {0.0f};
for (int e = 0; e < TOPK; ++e) {
  const size_t t_e = size_t(tok) * TOPK + e;
  const size_t row = size_t(inds[t_e]) * H + row0;
  const float sc = float(scores[t_e]);
  for (int k = 0; k < I; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < I) {
      float xr[16];
      float xs = 0.0f;
      const size_t abase = t_e * I + kk;
      for (int g = 0; g < 16; g += 4) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(act + abase + g);
        xr[g + 0] = float(xv[0]); xs += xr[g + 0];
        xr[g + 1] = float(xv[1]); xs += xr[g + 1];
        xr[g + 2] = float(xv[2]); xs += xr[g + 2];
        xr[g + 3] = float(xv[3]); xs += xr[g + 3];
      }
      const int gi = kk / GS;
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * KG + gi;
        const float dd = mlxserve_aff_dot16<BITS>(wd_q, (row + r) * KW2 + kk / 16, xr);
        acc[r] += sc * (float(d_scales[sg]) * dd + float(d_biases[sg]) * xs);
      }
    }
  }
}
if (SI > 0 && TOKS == 1) {
  constexpr int SW2 = SI / 16;
  constexpr int SG = SI / GS;
  for (int k = 0; k < SI; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < SI) {
      float xr[16];
      float xs = 0.0f;
      const size_t sbase = size_t(TOPK) * I + kk;
      for (int g = 0; g < 16; g += 4) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(act + sbase + g);
        xr[g + 0] = float(xv[0]); xs += xr[g + 0];
        xr[g + 1] = float(xv[1]); xs += xr[g + 1];
        xr[g + 2] = float(xv[2]); xs += xr[g + 2];
        xr[g + 3] = float(xv[3]); xs += xr[g + 3];
      }
      const int gi = kk / GS;
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = size_t(row0 + r) * SG + gi;
        const float sd = mlxserve_aff_dot16<BITS>(sd_q, size_t(row0 + r) * SW2 + kk / 16, xr);
        acc[r] += float(sd_scales[sg]) * sd + float(sd_biases[sg]) * xs;
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float v = simd_sum(acc[r]);
  if (lane == 0) {
    T out = T(v);
    if (SHARED != 0) {
      // The gated shared expert joins as the chain does it: sigmoid in T (MLX's Sigmoid op), the
      // product rounded to T, the sum rounded to T.
      const T gl = glog[tok];
      auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
      const T sig = (gl < 0) ? sy : 1 - sy;
      const T gated = T(float(sig) * float(sdown[size_t(tok) * H + row0 + r]));
      out = T(float(out) + float(gated));
    }
    y[size_t(tok) * H + row0 + r] = out;
  }
}
