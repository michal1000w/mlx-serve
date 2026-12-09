const uint lane = thread_index_in_simdgroup;
constexpr int GROUPS = 32 / KL;
const uint sub = (KL == 32) ? 0u : (lane / uint(KL));
const uint kl = (KL == 32) ? lane : (lane % uint(KL));
const int row0 = (int(thread_position_in_grid.y) * GROUPS + int(sub)) * ROWS;
const uint tok = (TOKS == 1) ? 0u : thread_position_in_grid.z;
constexpr int KSTEP = KL * 16;
constexpr int KW2 = I / 16;
constexpr int KG = I / GS;
constexpr size_t ACT_STRIDE = size_t(TOPK) * size_t(I) + size_t(SI);
float acc[ROWS] = {0.0f};
for (int e = 0; e < TOPK; ++e) {
  const size_t t_e = size_t(tok) * TOPK + e;
  const size_t row = size_t(inds[t_e]) * H + row0;
  const float sc = float(scores[t_e]);
  const size_t e_act = size_t(tok) * ACT_STRIDE + size_t(e) * I;
  for (int k = 0; k < I; k += KSTEP) {
    const int kk = k + int(kl) * 16;
    if (kk < I) {
      float xr[16];
      float xs = 0.0f;
      const size_t abase = e_act + kk;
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
float sacc[ROWS] = {0.0f};
if constexpr (SI > 0) {
  constexpr int SW2 = SI / 16;
  constexpr int SG = SI / SH_GS;
  const size_t s_act = size_t(tok) * ACT_STRIDE + size_t(TOPK) * I;
  for (int k = 0; k < SI; k += KSTEP) {
    const int kk = k + int(kl) * 16;
    if (kk < SI) {
      float xr[16];
      float xs = 0.0f;
      const size_t sbase = s_act + kk;
      for (int g = 0; g < 16; g += 4) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(act + sbase + g);
        xr[g + 0] = float(xv[0]); xs += xr[g + 0];
        xr[g + 1] = float(xv[1]); xs += xr[g + 1];
        xr[g + 2] = float(xv[2]); xs += xr[g + 2];
        xr[g + 3] = float(xv[3]); xs += xr[g + 3];
      }
      const int gi = kk / SH_GS;
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = size_t(row0 + r) * SG + gi;
        const float sd = mlxserve_aff_dot16<SH_BITS>(sd_q, size_t(row0 + r) * SW2 + kk / 16, xr);
        const float v = float(sd_scales[sg]) * sd + float(sd_biases[sg]) * xs;
        if constexpr (SH_GATED != 0) {
          sacc[r] += v;
        } else {
          acc[r] += v;
        }
      }
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  float v = acc[r];
  if constexpr (KL == 32) {
    v = simd_sum(v);
  } else {
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
  }
  float sv = 0.0f;
  if constexpr (SI > 0 && SH_GATED != 0) {
    sv = sacc[r];
    if constexpr (KL == 32) {
      sv = simd_sum(sv);
    } else {
      sv += simd_shuffle_xor(sv, ushort(4));
      sv += simd_shuffle_xor(sv, ushort(2));
      sv += simd_shuffle_xor(sv, ushort(1));
    }
  }
  if (kl == 0) {
    T out = T(v);
    if constexpr (SI > 0 && SH_GATED != 0) {
      const T gl = glog[tok];
      auto sy = 1 / (1 + metal::precise::exp(metal::abs(gl)));
      const T sig = (gl < 0) ? sy : 1 - sy;
      const T gated = T(float(sig) * float(T(sv)));
      out = T(float(out) + float(gated));
    } else if constexpr (SHARED != 0) {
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