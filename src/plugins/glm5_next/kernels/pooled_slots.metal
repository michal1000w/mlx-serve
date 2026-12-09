// `pooled_rows` for one new row per slot, up to 24 slots a dispatch: row c0 + i of `rows` [N, 2 * DH] at position
// pos_i, the earlier rows of its pool read from slot i's cached indexer rows `prev<i>` [pos_i, 2 * DH].
// grid (DH, slots, 1), threadgroup (DH, 1, 1). meta: c0, pos_0 .. pos_23. out [slots, 2 * DH].
const uint d = thread_position_in_grid.x;
const uint i = thread_position_in_grid.y;
const int pos = meta[1 + i];
const device T* pp = prev0;
switch (i) {
#define MSV_P(n) case n: pp = prev##n; break;
  MSV_P(1) MSV_P(2) MSV_P(3) MSV_P(4) MSV_P(5) MSV_P(6) MSV_P(7) MSV_P(8) MSV_P(9) MSV_P(10) MSV_P(11) MSV_P(12)
  MSV_P(13) MSV_P(14) MSV_P(15) MSV_P(16) MSV_P(17) MSV_P(18) MSV_P(19) MSV_P(20) MSV_P(21) MSV_P(22) MSV_P(23)
#undef MSV_P
  default: break;
}
const device T* crow = rows + size_t(meta[0] + i) * (2 * DH);
device T* orow = out + size_t(i) * (2 * DH);
orow[d] = crow[d];
if ((pos + 1) % KPOOL != 0) {
  orow[DH + d] = crow[DH + d];
  return;
}
float lg[KPOOL];
T kv[KPOOL];
float mx = -INFINITY;
for (int j = 0; j < KPOOL; ++j) {
  const int q = pos - KPOOL + 1 + j;
  const device T* row = q == pos ? crow : pp + size_t(q) * (2 * DH);
  kv[j] = row[d];
  lg[j] = float(row[DH + d]) + ape[j * DH + d];
  mx = (isnan(mx) || isnan(lg[j])) ? NAN : metal::max(mx, lg[j]);
}
float sum = 0.0f;
for (int j = 0; j < KPOOL; ++j) { lg[j] = metal::precise::exp(lg[j] - mx); sum += lg[j]; }
float acc = 0.0f;
for (int j = 0; j < KPOOL; ++j) acc += float(T(T(lg[j] / sum) * kv[j]));
orow[DH + d] = T(acc);
