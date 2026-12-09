// Unweighted f32 expert reduction: y[t, h] = sum_{j=0..TOPK-1} float(down[inverse[t * TOPK + j], h]).
// Eliminates the [L*TOPK, H] take + f32 cast intermediates in DeepSeek-V4.1 routedRows.
// grid: (L * H, 1, 1), threadgroup: (256, 1, 1).
const uint idx = thread_position_in_grid.x;
const uint total = (uint(down_shape[0]) / uint(TOPK)) * uint(H);
if (idx >= total) return;
const uint t = idx / uint(H);
const uint h = idx - t * uint(H);
const uint base = t * uint(TOPK);
float acc = 0.0f;
#pragma clang loop unroll(full)
for (uint j = 0u; j < uint(TOPK); ++j) {
  const uint row = inverse[base + j];
  acc += float(down[size_t(row) * uint(H) + h]);
}
y[idx] = acc;
