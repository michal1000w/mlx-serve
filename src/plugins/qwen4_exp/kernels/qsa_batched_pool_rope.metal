uint lane = thread_position_in_threadgroup.x;
uint b = threadgroup_position_in_grid.y;
int h = init_len[b] + params[1];
size_t out_base = size_t(b) * 128 + lane * 4;

if ((h + 1) % R != 0) {
  for (uint j = 0; j < 4; ++j) out[out_base + j] = pooled_prev[out_base + j];
  return;
}

int ring_pos = params[0];
float xs[4];
float sumsq = 0.0f;
for (uint j = 0; j < 4; ++j) {
  float acc = 0.0f;
  for (int r = 0; r < R; ++r) {
    int slot = (ring_pos + RING_ROWS - (R - 1 - r)) % RING_ROWS;
    size_t idx = (size_t(b) * RING_ROWS + size_t(slot)) * 128 + lane * 4 + j;
    acc = float(ring_buf[idx]) + acc;
  }
  const T pooled = T(acc * inv_r);
  xs[j] = float(pooled);
  sumsq += xs[j] * xs[j];
}
sumsq = simd_sum(sumsq);
float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
for (uint j = 0; j < 4; ++j) {
  const T nv = norm_w[lane * 4 + j] * T(xs[j] * inv);
  const float nf = float(nv);
  const float up = simd_shuffle_down(nf, ushort(HALF / 4));
  const float dn = simd_shuffle_up(nf, ushort(HALF / 4));
  uint d = lane * 4 + j;
  T o = nv;
  if (d < uint(RD)) {
    const T rot = d < uint(HALF) ? T(-up) : T(dn);
    const T a = T(nf * float(cosv[size_t(b) * RD + d]));
    const T bv = T(float(rot) * float(sinv[size_t(b) * RD + d]));
    o = T(float(a) + float(bv));
  }
  out[out_base + j] = o;
}
