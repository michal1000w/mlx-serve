// Multi-slot tiled simdgroup_matrix indexer scoring for up to 22 slots/launch (27/31 Metal bindings).
// grid: (ceil(max_nb / KT_TILE) * 128, G, 1), threadgroup: (128, 1, 1).
// meta: fixed [45] i32 = [max_nb, seen_0, row_0, ..., seen_21, row_21].
const uint s = threadgroup_position_in_grid.y;
const int n0 = int(threadgroup_position_in_grid.x) * KT_TILE;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int max_nb = meta[0];
const int seen = meta[1u + s * 2u];
const int row_g = meta[2u + s * 2u];
const int end = metal::min(max_nb, n0 + KT_TILE);
if (n0 >= seen) {
  for (int n = n0 + int(tid); n < end; n += 128) scores[size_t(s) * uint(max_nb) + uint(n)] = -INFINITY;
  return;
}

const device KT* keys = k0;
switch (s) {
  case 0u: keys = k0; break;
  case 1u: keys = k1; break;
  case 2u: keys = k2; break;
  case 3u: keys = k3; break;
  case 4u: keys = k4; break;
  case 5u: keys = k5; break;
  case 6u: keys = k6; break;
  case 7u: keys = k7; break;
  case 8u: keys = k8; break;
  case 9u: keys = k9; break;
  case 10u: keys = k10; break;
  case 11u: keys = k11; break;
  case 12u: keys = k12; break;
  case 13u: keys = k13; break;
  case 14u: keys = k14; break;
  case 15u: keys = k15; break;
  case 16u: keys = k16; break;
  case 17u: keys = k17; break;
  case 18u: keys = k18; break;
  case 19u: keys = k19; break;
  case 20u: keys = k20; break;
  default: keys = k21; break;
}

constexpr int RT = IH / 8, CT = KT_TILE / 32, C4 = IHD / 4;
using T4 = metal::vec<KT, 4>;
alignas(8) threadgroup KT kt[KT_TILE * IHD];
threadgroup float wt[IH], red[4][64];
for (uint i = tid; i < uint(KT_TILE * C4); i += 128u) {
  const int n = n0 + int(i / uint(C4));
  ((threadgroup T4*)kt)[i] = n < seen ? ((const device T4*)keys)[size_t(n) * uint(C4) + i % uint(C4)] : T4(0);
}
if (tid < uint(IH)) wt[tid] = float(w[size_t(row_g) * uint(IH) + tid]) * wsc[0];
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const device KT* qr = q + size_t(row_g) * uint(IH * IHD);
const threadgroup KT* kr = kt + sg * uint((KT_TILE / 4) * IHD);
metal::simdgroup_matrix<float, 8, 8> acc[RT][CT];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int c = 0; c < CT; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (int d = 0; d < IHD; d += 8) {
  metal::simdgroup_matrix<KT, 8, 8> a[RT], b[CT];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r) metal::simdgroup_load(a[r], qr + r * 8 * IHD + d, IHD);
  #pragma clang loop unroll(full)
  for (int c = 0; c < CT; ++c) metal::simdgroup_load(b[c], kr + c * 8 * IHD + d, IHD, metal::ulong2(0, 0), true);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < CT; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
}

// Threadgroup barriers around `red[sg]` mirror `idx_tile.metal` for M1 memory ordering.
const int col = int(lane & 7u), row = int((lane >> 3) * 2u);
float s_acc[CT];
#pragma clang loop unroll(full)
for (int c = 0; c < CT; ++c) s_acc[c] = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int c = 0; c < CT; ++c) {
    metal::simdgroup_store(acc[r][c], red[sg], 8);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float v0 = red[sg][row * 8 + col];
    const float v1 = red[sg][(row + 1) * 8 + col];
    float p = (metal::isnan(v0) ? v0 : metal::max(v0, 0.0f)) * wt[r * 8 + row] +
              (metal::isnan(v1) ? v1 : metal::max(v1, 0.0f)) * wt[r * 8 + row + 1];
    p += metal::simd_shuffle_xor(p, 8);
    p += metal::simd_shuffle_xor(p, 16);
    s_acc[c] += p;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
if (lane < 8u) {
  for (int c = 0; c < CT; ++c) {
    const int n = n0 + int(sg) * (KT_TILE / 4) + c * 8 + col;
    if (n < max_nb) scores[size_t(s) * uint(max_nb) + uint(n)] = n < seen ? s_acc[c] : -INFINITY;
  }
}
