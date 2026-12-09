// Multi-slot sparse latent decode attention for up to 22 slots a dispatch (26/31 Metal bindings):
// out[h, slot] = softmax(scale q[c0 + slot, h] . K_sel^T) K_sel where K_sel gathers rows sel[slot, 0..OUT_W]
// directly from k<slot> [len_slot, R] with -1 masked out.
// grid (256 * H / 16, C, 1), threadgroup (256, 1, 1). meta: [scale_bits, c0, len_0 .. len_21].
constexpr int HB = 16;
constexpr int KB = 16;
constexpr int LDK = R + 8;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint slot = threadgroup_position_in_grid.y;
const uint h0 = threadgroup_position_in_grid.x * HB;
const float scale = as_type<float>(meta[0]);
const uint c0 = uint(meta[1]);
const int len = meta[2 + slot];
const device T* kp = k0;
switch (slot) {
#define MSV_K(i) case i: kp = k##i; break;
  MSV_K(1) MSV_K(2) MSV_K(3) MSV_K(4) MSV_K(5) MSV_K(6) MSV_K(7) MSV_K(8) MSV_K(9) MSV_K(10) MSV_K(11)
  MSV_K(12) MSV_K(13) MSV_K(14) MSV_K(15) MSV_K(16) MSV_K(17) MSV_K(18) MSV_K(19) MSV_K(20) MSV_K(21)
#undef MSV_K
  default: break;
}
const device T* qp = q + (size_t(c0 + slot) * H + h0) * R;
constexpr size_t q_head = R;
const device int* sel_row = sel + size_t(slot) * OUT_W;

threadgroup T Ks[KB * LDK];
threadgroup int Kidx[KB];
threadgroup float Ss[2][HB * KB];
threadgroup T Ps[HB * KB];
threadgroup float Cs[HB];
threadgroup float Ls[HB];

const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
constexpr int CT = R / 8 / 8;
simdgroup_float8x8 acc[2][CT];
for (int mi = 0; mi < 2; ++mi)
  for (int ci = 0; ci < CT; ++ci) acc[mi][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
const uint sr = tid >> 3;
const uint sk = (tid & 7u) * 2;
float m_run = -INFINITY;
float l_run = 0.0f;

const uint mi_s = sg >> 2;
const uint ki_s = (sg >> 1) & 1u;
const uint ri_s = sg & 1u;
const int r_lo = int(ri_s) * (R / 2);
const int r_hi = r_lo + (R / 2);

for (int k0 = 0; k0 < OUT_W; k0 += KB) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(KB)) {
    const int pos = k0 + int(tid);
    const int idx = pos < OUT_W ? sel_row[pos] : -1;
    Kidx[tid] = (idx >= 0 && idx < len) ? idx : -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint v = tid; v < uint(KB * R / 4); v += 256) {
    const uint row = v / (R / 4);
    const uint col = (v % (R / 4)) * 4;
    const int idx = Kidx[row];
    vec<T, 4> val = vec<T, 4>(0);
    if (idx >= 0) val = *((const device vec<T, 4>*)(kp + size_t(idx) * R + col));
    *((threadgroup vec<T, 4>*)(Ks + row * LDK + col)) = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int r = r_lo; r < r_hi; r += 8) {
      simdgroup_matrix<T, 8, 8> a, b;
      simdgroup_load(a, qp + mi_s * 8 * q_head + r, q_head);
      simdgroup_load(b, Ks + ki_s * 8 * LDK + r, LDK, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, a, b, s);
    }
    simdgroup_store(s, Ss[ri_s] + mi_s * 8 * KB + ki_s * 8, KB);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const bool in0 = Kidx[sk] >= 0;
    const bool in1 = Kidx[sk + 1] >= 0;
    const uint idx0 = sr * KB + sk;
    const float s0 = in0 ? (Ss[0][idx0] + Ss[1][idx0]) * scale : -INFINITY;
    const float s1 = in1 ? (Ss[0][idx0 + 1] + Ss[1][idx0 + 1]) * scale : -INFINITY;
    auto fmax_n = [](float a, float b) { return isnan(a) ? a : (isnan(b) ? b : metal::max(a, b)); };
    float mx = fmax_n(s0, s1);
    for (uint o = 1; o < 8; o <<= 1) mx = fmax_n(mx, simd_shuffle_xor(mx, o));
    const float m_new = fmax_n(m_run, mx);
    const float corr = (m_run == -INFINITY && m_new == -INFINITY) ? 1.0f : metal::precise::exp(m_run - m_new);
    const float p0 = in0 ? metal::precise::exp(s0 - m_new) : 0.0f;
    const float p1 = in1 ? metal::precise::exp(s1 - m_new) : 0.0f;
    float ps = p0 + p1;
    for (uint o = 1; o < 8; o <<= 1) ps += simd_shuffle_xor(ps, o);
    l_run = l_run * corr + ps;
    m_run = m_new;
    Ps[idx0] = T(p0);
    Ps[idx0 + 1] = T(p1);
    if ((tid & 7u) == 0) Cs[sr] = corr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int mi = 0; mi < 2; ++mi) {
    const float c = Cs[mi * 8 + fm];
    for (int ci = 0; ci < CT; ++ci) {
      thread auto& e = acc[mi][ci].thread_elements();
      e[0] *= c;
      e[1] *= c;
    }
    for (int kk = 0; kk < KB; kk += 8) {
      simdgroup_matrix<T, 8, 8> p;
      simdgroup_load(p, Ps + mi * 8 * KB + kk, KB);
      for (int ci = 0; ci < CT; ++ci) {
        simdgroup_matrix<T, 8, 8> v;
        simdgroup_load(v, Ks + kk * LDK + sg * (R / 8) + ci * 8, LDK);
        simdgroup_multiply_accumulate(acc[mi][ci], p, v, acc[mi][ci]);
      }
    }
  }
}
if (tid < 128u && (tid & 7u) == 0) Ls[sr] = l_run;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int mi = 0; mi < 2; ++mi) {
  const uint h = h0 + mi * 8 + fm;
  const float inv = 1.0f / Ls[mi * 8 + fm];
  device T* orow = out + (size_t(h) * C + slot) * R + sg * (R / 8) + fn;
  for (int ci = 0; ci < CT; ++ci) {
    const auto e = acc[mi][ci].thread_elements();
    orow[ci * 8] = T(e[0] * inv);
    orow[ci * 8 + 1] = T(e[1] * inv);
  }
}
