// Fused QK-RMSNorm + Q-scale + traditional RoPE (optional) + direct [B, H, S, D] layout + V extract.
// Lane l owns contiguous pairs (2*l, 2*l+1) across pair = lane; pair < D/2; pair += 32:
// zero simd_shuffle_xor, coalesced access, works for any even D, precise trig for 1M context.
// grid: (B * S * (HQ + 2 * HK) * 32, 1, 1), threadgroup: (256, 1, 1).
const uint sg_row = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint H_TOT = uint(HQ + 2 * HK);
const uint B_dim = uint(params[0]);
const uint S_dim = uint(params[1]);
const uint total_rows = B_dim * S_dim * H_TOT;
if (sg_row >= total_rows) return;

const uint tok = sg_row / H_TOT;
const uint h = sg_row % H_TOT;
const uint b = tok / S_dim;
const uint s = tok % S_dim;
const int64_t row_stride = int64_t(2 * (HQ + HK) * D);

if (h >= uint(HQ + HK)) {
  // V extract directly to [B, HK, S, D].
  const uint vh = h - uint(HQ + HK);
  const device T* v_src = qkvg + int64_t(tok) * row_stride + int64_t(HQ + HK + int(vh)) * D;
  device T* v_dst = v_out + ((int64_t(b) * HK + int64_t(vh)) * S_dim + int64_t(s)) * D;
  for (int d = int(lane); d < D; d += 32) {
    v_dst[d] = v_src[d];
  }
  return;
}

const device T* src = qkvg + int64_t(tok) * row_stride + int64_t(h) * D;
constexpr int PAIRS = (D / 2 + 31) / 32;
float v0[PAIRS];
float v1[PAIRS];
float sum_sq = 0.0f;
for (int i = 0; i < PAIRS; ++i) {
  const int p = int(lane) + 32 * i;
  const int d0 = 2 * p;
  if (d0 + 1 < D) {
    v0[i] = float(src[d0]);
    v1[i] = float(src[d0 + 1]);
    sum_sq += v0[i] * v0[i] + v1[i] * v1[i];
  } else {
    v0[i] = 0.0f;
    v1[i] = 0.0f;
  }
}
const float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / float(D) + eps);
const bool is_q = h < uint(HQ);
const float qscale = scale;
float pos = 0.0f;
float l2b = 0.0f;
if constexpr (USE_ROPE != 0) {
  pos = float(int(s) + offset[OFFSET_STRIDE ? b : 0u]);
  l2b = log2_base;
}

device T* dst = is_q
    ? (q_out + ((int64_t(b) * HQ + int64_t(h)) * S_dim + int64_t(s)) * D)
    : (k_out + ((int64_t(b) * HK + int64_t(h - uint(HQ))) * S_dim + int64_t(s)) * D);

for (int i = 0; i < PAIRS; ++i) {
  const int p = int(lane) + 32 * i;
  const int d0 = 2 * p;
  if (d0 + 1 < D) {
    T y0 = T(v0[i] * rstd);
    T y1 = T(v1[i] * rstd);
    if (is_q) {
      y0 = T(float(y0) * qscale);
      y1 = T(float(y1) * qscale);
    }
    if constexpr (USE_ROPE != 0) {
      const float x0 = float(y0);
      const float x1 = float(y1);
      const float inv_freq = metal::precise::exp2(-(float(p) / float(D / 2)) * l2b);
      const float theta = pos * inv_freq;
      const float c = metal::precise::cos(theta);
      const float sn = metal::precise::sin(theta);
      y0 = T(x0 * c - x1 * sn);
      y1 = T(x1 * c + x0 * sn);
    }
    dst[d0] = y0;
    dst[d0 + 1] = y1;
  }
}
