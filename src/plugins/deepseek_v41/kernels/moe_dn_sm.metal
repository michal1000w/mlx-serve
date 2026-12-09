// Slot-major multi-row decode MoE down + shared + hcExpand (L = 2..6): NSG=2 simdgroups/TG, RPS=4 rows/SG.
// Token varies fastest in grid.y and shared runs first so all NROWS threadgroups hit sw in lockstep in L2/SLC.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tok = threadgroup_position_in_grid.y;
const uint n0 = (threadgroup_position_in_grid.z * NSG + sg) * RPS;
float tot[RPS], sa[RPS], a[RPS];
size_t rows[RPS];
const device T* xt = x + size_t(tok * (TOPK + 1)) * K;
for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
dsv41_dots<SBITS, SGS, K, RPS, SMX>(sw, sscales, sbiases, rows, xt + size_t(TOPK) * K, lane, sa);
for (int r = 0; r < RPS; ++r) tot[r] = 0.0f;
for (int e = 0; e < TOPK; ++e) {
  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[tok * TOPK + e]) * N + n0 + r;
  dsv41_dots<BITS, GS, K, RPS, false>(w, scales, biases, rows, xt + size_t(e) * K, lane, a);
  for (int r = 0; r < RPS; ++r) tot[r] += float(T(a[r]));
}
if (lane == 0) for (int r = 0; r < RPS; ++r) {
  const uint d = n0 + r;
  const float y = float(T(tot[r] + float(T(sa[r]))));
  for (int i = 0; i < HC; ++i) {
    float acc = 0.0f;
    for (int j = 0; j < HC; ++j) acc = metal::fma(comb[(tok * HC + j) * HC + i], float(res[(tok * HC + j) * N + d]), acc);
    out[(tok * HC + i) * N + d] = T(metal::fma(post[tok * HC + i], y, acc));
  }
}
