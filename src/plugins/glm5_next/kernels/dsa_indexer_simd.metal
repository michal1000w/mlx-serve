// Portable simdgroup_matrix DSA indexer scoring: out[s, p] = sum_h w[s, h] * relu(q[s, h] . k[p]) in f32,
// -FLT_MAX for a pool past query s. Zero [1, S, H, P] materialization; runs on M1..M5.
// grid: (ceil(P / 32) * 128, ceil(S / 32), 1), threadgroup: (128, 1, 1) (4 simdgroups, 2x2 of 16x16 = 32x32 tile).
// params: [S, P, before, pool_len, ratio, H].
constexpr int D = 128;
constexpr int LDK = D + 8;
const int S = params[0];
const int P = params[1];
const int before = params[2];
const int pool_len = params[3];
const int ratio = params[4];
const int H = params[5];

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int sm = int(threadgroup_position_in_grid.y) * 32;
const int sn = int(threadgroup_position_in_grid.x) * 32;

const int s_last = metal::min(sm + 31, S - 1);
const bool live = sm < S && sn < P && sn < pool_len && (sn + 1) * ratio - 1 <= before + s_last;
if (!live) {
  for (uint i = tid; i < 32u * 32u; i += 128u) {
    const int sr = sm + int(i >> 5);
    const int pc = sn + int(i & 31u);
    if (sr < S && pc < P) out[size_t(sr) * uint(P) + uint(pc)] = -FLT_MAX;
  }
  return;
}

alignas(8) threadgroup T Ks[32 * LDK];
alignas(8) threadgroup T Qs[32 * LDK];
threadgroup float Ws[32];

// Stage 32 pooled keys once across all H heads (coalesced vec<T,4> loads).
for (uint v = tid; v < 32u * (D / 4); v += 128u) {
  const uint row = v >> 5;
  const uint col4 = v & 31u;
  const int pc = sn + int(row);
  vec<T, 4> val = vec<T, 4>(0);
  if (pc < P) val = *((const device vec<T, 4>*)(k + size_t(pc) * uint(D) + col4 * 4u));
  *((threadgroup vec<T, 4>*)(Ks + row * LDK + col4 * 4u)) = val;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint sg_m = sg >> 1;
const uint sg_n = sg & 1u;
const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;

simdgroup_float8x8 acc[2][2];
#pragma clang loop unroll(full)
for (int mi = 0; mi < 2; ++mi)
  #pragma clang loop unroll(full)
  for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

for (int h = 0; h < H; ++h) {
  for (uint v = tid; v < 32u * (D / 4); v += 128u) {
    const uint row = v >> 5;
    const uint col4 = v & 31u;
    const int sr = sm + int(row);
    vec<T, 4> val = vec<T, 4>(0);
    if (sr < S) val = *((const device vec<T, 4>*)(q + (size_t(sr) * uint(H) + uint(h)) * uint(D) + col4 * 4u));
    *((threadgroup vec<T, 4>*)(Qs + row * LDK + col4 * 4u)) = val;
  }
  if (tid < 32u) {
    const int sr = sm + int(tid);
    Ws[tid] = (sr < S) ? float(w[size_t(sr) * uint(H) + uint(h)]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 c[2][2];
  #pragma clang loop unroll(full)
  for (int mi = 0; mi < 2; ++mi)
    #pragma clang loop unroll(full)
    for (int ni = 0; ni < 2; ++ni) c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int d = 0; d < D; d += 8) {
    simdgroup_matrix<T, 8, 8> a[2], b[2];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi)
      simdgroup_load(a[mi], Qs + (sg_m * 16u + uint(mi) * 8u) * LDK + uint(d), LDK);
    #pragma clang loop unroll(full)
    for (int ni = 0; ni < 2; ++ni)
      simdgroup_load(b[ni], Ks + (sg_n * 16u + uint(ni) * 8u) * LDK + uint(d), LDK, ulong2(0, 0), true);
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; ++mi)
      #pragma clang loop unroll(full)
      for (int ni = 0; ni < 2; ++ni) simdgroup_multiply_accumulate(c[mi][ni], a[mi], b[ni], c[mi][ni]);
  }

  #pragma clang loop unroll(full)
  for (int mi = 0; mi < 2; ++mi) {
    const float wh = Ws[sg_m * 16u + uint(mi) * 8u + uint(fm)];
    #pragma clang loop unroll(full)
    for (int ni = 0; ni < 2; ++ni) {
      const auto ce = c[mi][ni].thread_elements();
      thread auto& ae = acc[mi][ni].thread_elements();
      const float r0 = metal::isnan(ce[0]) ? ce[0] : metal::max(ce[0], 0.0f);
      const float r1 = metal::isnan(ce[1]) ? ce[1] : metal::max(ce[1], 0.0f);
      ae[0] += r0 * wh;
      ae[1] += r1 * wh;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma clang loop unroll(full)
for (int mi = 0; mi < 2; ++mi) {
  const int sr = sm + int(sg_m * 16u) + mi * 8 + int(fm);
  if (sr >= S) continue;
  #pragma clang loop unroll(full)
  for (int ni = 0; ni < 2; ++ni) {
    const int pc0 = sn + int(sg_n * 16u) + ni * 8 + int(fn);
    const int pc1 = pc0 + 1;
    const auto ae = acc[mi][ni].thread_elements();
    if (pc0 < P) {
      const bool v0 = pc0 < pool_len && (pc0 + 1) * ratio - 1 <= before + sr;
      out[size_t(sr) * uint(P) + uint(pc0)] = v0 ? ae[0] : -FLT_MAX;
    }
    if (pc1 < P) {
      const bool v1 = pc1 < pool_len && (pc1 + 1) * ratio - 1 <= before + sr;
      out[size_t(sr) * uint(P) + uint(pc1)] = v1 ? ae[1] : -FLT_MAX;
    }
  }
}
