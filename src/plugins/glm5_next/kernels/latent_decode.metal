// One decode query per slot over every latent row it holds, for up to 24 slots a dispatch: out[h, slot] =
// softmax(scale q[c0 + slot, h] . K_i^T) K_i, K_i = `k<i>` [len_i, R] (keys are the values). A threadgroup takes one
// slot and 16 heads and walks the keys 16 at a time with an online softmax; the block is staged with zeros past len_i.
// The probabilities enter the value product in T, as the unfused softmax-then-matmul rounds them.
// grid (128 * H / 16, slots, 1), threadgroup (128, 1, 1). meta: scale bits, N, c0, len_0 .. len_23.
constexpr int HB = 16;
constexpr int KB = 16;
constexpr int LDK = R + 8;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint slot = threadgroup_position_in_grid.y;
const uint h0 = threadgroup_position_in_grid.x * HB;
const float scale = as_type<float>(meta[0]);
const uint c0 = uint(meta[2]);
const int len = meta[3 + slot];
const device T* kp = k0;
switch (slot) {
#define MSV_K(i) case i: kp = k##i; break;
  MSV_K(1) MSV_K(2) MSV_K(3) MSV_K(4) MSV_K(5) MSV_K(6) MSV_K(7) MSV_K(8) MSV_K(9) MSV_K(10) MSV_K(11) MSV_K(12)
  MSV_K(13) MSV_K(14) MSV_K(15) MSV_K(16) MSV_K(17) MSV_K(18) MSV_K(19) MSV_K(20) MSV_K(21) MSV_K(22) MSV_K(23)
#undef MSV_K
  default: break;
}
// q is [N, H, R] contiguous so all HB heads of one slot sit together in L1.
const device T* qp = q + (size_t(c0 + slot) * H + h0) * R;
constexpr size_t q_head = R;

threadgroup T Ks[KB * LDK];
threadgroup float Ss[HB * KB];
threadgroup T Ps[HB * KB];
threadgroup float Cs[HB];
threadgroup float Ls[HB];

const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
// Phase 3: simdgroup sg owns columns sg * R / 4 .. of both 8-head row blocks.
constexpr int CT = R / 4 / 8;
simdgroup_float8x8 acc[2][CT];
for (int mi = 0; mi < 2; ++mi)
  for (int ci = 0; ci < CT; ++ci) acc[mi][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
// Softmax rows: 8 threads a head, two keys each.
const uint sr = tid >> 3;
const uint sk = (tid & 7u) * 2;
float m_run = -INFINITY;
float l_run = 0.0f;

for (int k0 = 0; k0 < len; k0 += KB) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Stage KB rows: 128 threads, R / 8 values each... as vec4: KB * R / 4 vectors.
  for (uint v = tid; v < uint(KB * R / 4); v += 128) {
    const uint row = v / (R / 4);
    const uint col = (v % (R / 4)) * 4;
    vec<T, 4> val = vec<T, 4>(0);
    if (k0 + int(row) < len) val = *((const device vec<T, 4>*)(kp + size_t(k0 + row) * R + col));
    *((threadgroup vec<T, 4>*)(Ks + row * LDK + col)) = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Scores: simdgroup sg takes head block sg / 2 and keys (sg % 2) * 8.
  {
    const uint mi = sg >> 1;
    const uint ki = sg & 1u;
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; r += 8) {
      simdgroup_matrix<T, 8, 8> a, b;
      simdgroup_load(a, qp + mi * 8 * q_head + r, q_head);
      simdgroup_load(b, Ks + ki * 8 * LDK + r, LDK, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, a, b, s);
    }
    simdgroup_store(s, Ss + mi * 8 * KB + ki * 8, KB);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const bool in0 = k0 + int(sk) < len;
    const bool in1 = k0 + int(sk) + 1 < len;
    const float s0 = in0 ? Ss[sr * KB + sk] * scale : -INFINITY;
    const float s1 = in1 ? Ss[sr * KB + sk + 1] * scale : -INFINITY;
    auto fmax_n = [](float a, float b) { return isnan(a) ? a : (isnan(b) ? b : metal::max(a, b)); };
    float mx = fmax_n(s0, s1);
    for (uint o = 1; o < 8; o <<= 1) mx = fmax_n(mx, simd_shuffle_xor(mx, o));
    const float m_new = fmax_n(m_run, mx);
    const float corr = metal::precise::exp(m_run - m_new);
    const float p0 = in0 ? metal::precise::exp(s0 - m_new) : 0.0f;
    const float p1 = in1 ? metal::precise::exp(s1 - m_new) : 0.0f;
    float ps = p0 + p1;
    for (uint o = 1; o < 8; o <<= 1) ps += simd_shuffle_xor(ps, o);
    l_run = l_run * corr + ps;
    m_run = m_new;
    Ps[sr * KB + sk] = T(p0);
    Ps[sr * KB + sk + 1] = T(p1);
    if ((tid & 7u) == 0) Cs[sr] = corr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int mi = 0; mi < 2; ++mi) {
    const float c = Cs[mi * 8 + fm];
    for (int ci = 0; ci < CT; ++ci) {
      thread auto& e = acc[mi][ci].thread_elements();
      e[0] *= c;
      e[1] *= c;
    }
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < KB; kk += 8) {
      simdgroup_matrix<T, 8, 8> p;
      simdgroup_load(p, Ps + mi * 8 * KB + kk, KB);
      for (int ci = 0; ci < CT; ++ci) {
        simdgroup_matrix<T, 8, 8> v;
        simdgroup_load(v, Ks + kk * LDK + sg * (R / 4) + ci * 8, LDK);
        simdgroup_multiply_accumulate(acc[mi][ci], p, v, acc[mi][ci]);
      }
    }
  }
}
if ((tid & 7u) == 0) Ls[sr] = l_run;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int mi = 0; mi < 2; ++mi) {
  const uint h = h0 + mi * 8 + fm;
  const float inv = 1.0f / Ls[mi * 8 + fm];
  device T* orow = out + (size_t(h) * C + slot) * R + sg * (R / 4) + fn;
  for (int ci = 0; ci < CT; ++ci) {
    orow[ci * 8] = T(acc[mi][ci].thread_elements()[0] * inv);
    orow[ci * 8 + 1] = T(acc[mi][ci].thread_elements()[1] * inv);
  }
}
