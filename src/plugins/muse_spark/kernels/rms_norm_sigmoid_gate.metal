// Per-head weightless RMSNorm * sigmoid(gate) directly from strided sdpa_out [B, H, L, D]
// and contiguous qkvg [B, L, row_stride] at gate_offset = (HQ + 2*HK) * D.
// ensure_row_contiguous = false so sdpa_out needs no transpose copy; int64_t strides prevent overflow.
// grid: (B * L * H * 32, 1, 1), threadgroup: (256, 1, 1).
const uint row = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint B = uint(x_shape[0]);
const uint H = uint(x_shape[1]);
const uint L = uint(x_shape[2]);
if (row >= B * L * H) return;

const uint h = row % H;
const uint l = (row / H) % L;
const uint b = row / (H * L);
const int64_t xd = int64_t(x_strides[3]);
const device T* xr = x + int64_t(b) * int64_t(x_strides[0]) + int64_t(h) * int64_t(x_strides[1]) + int64_t(l) * int64_t(x_strides[2]);
const int64_t row_stride = int64_t(params[0]);
const int64_t gate_off = int64_t(params[1]);
const device T* gr = qkvg + (int64_t(b) * int64_t(L) + int64_t(l)) * row_stride + gate_off + int64_t(h) * int64_t(D);

constexpr int R = (D + 31) / 32;
float v[R];
float sum_sq = 0.0f;
for (int i = 0; i < R; ++i) {
  const int d = int(lane) + 32 * i;
  v[i] = d < D ? float(xr[int64_t(d) * xd]) : 0.0f;
  sum_sq += v[i] * v[i];
}
const float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / float(D) + eps);
device T* dst = out + int64_t(row) * int64_t(D);
for (int i = 0; i < R; ++i) {
  const int d = int(lane) + 32 * i;
  if (d < D) {
    const float gv = float(gr[d]);
    const float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
    dst[d] = T(v[i] * rstd * sig);
  }
}
