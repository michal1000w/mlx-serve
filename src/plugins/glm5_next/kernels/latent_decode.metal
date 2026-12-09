// One decode query per slot over every latent row it holds, for up to 24 slots a dispatch: out[h, slot] =
// softmax(scale q[c0 + slot, h] . K_i^T) K_i, K_i = `k<i>` [len_i, R] (keys are the values).
// Reads K directly from device/L1 via simdgroup_load with KB=32 (no Ks TG buffer -> ~3.2 KB TG mem,
// all 256 threads active during online softmax, half the Q reloads and barriers of KB=16).
// grid (256 * H / 16, slots, 1), threadgroup (256, 1, 1). meta: scale bits, N, c0, len_0 .. len_23.
constexpr int HB = 16;
constexpr int KB = 32;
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
const device T* qp = q + (size_t(c0 + slot) * H + h0) * R;
constexpr size_t q_head = R;

threadgroup float Ss[HB * KB];
threadgroup T Ps[HB * KB];
threadgroup float Cs[HB];
threadgroup float Ls[HB];

const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
constexpr int CT = R / 8 / 8;
simdgroup_float8x8 acc[2][CT];
for (int mi = 0; mi < 2; ++mi)
  for (int ci = 0; ci < CT; ++ci) acc[mi][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
const uint sr = tid >> 4;
const uint sk = (tid & 15u) * 2;
float m_run = -INFINITY;
float l_run = 0.0f;

const uint mi_s = sg >> 2;
const uint ki_s = sg & 3u;

// Full 32-key blocks: direct device simdgroup_load with zero TG staging.
const int full_end = (len / KB) * KB;
for (int k0 = 0; k0 < full_end; k0 += KB) {
  {
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device T* kblk = kp + size_t(k0 + ki_s * 8) * R;
    for (int r = 0; r < R; r += 8) {
      simdgroup_matrix<T, 8, 8> a, b;
      simdgroup_load(a, qp + mi_s * 8 * q_head + r, q_head);
      simdgroup_load(b, kblk + r, R, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, a, b, s);
    }
    simdgroup_store(s, Ss + mi_s * 8 * KB + ki_s * 8, KB);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint idx0 = sr * KB + sk;
    const float s0 = Ss[idx0] * scale;
    const float s1 = Ss[idx0 + 1] * scale;
    auto fmax_n = [](float a, float b) { return isnan(a) ? a : (isnan(b) ? b : metal::max(a, b)); };
    float mx = fmax_n(s0, s1);
    for (uint o = 1; o < 16; o <<= 1) mx = fmax_n(mx, simd_shuffle_xor(mx, o));
    const float m_new = fmax_n(m_run, mx);
    const float corr = (m_run == -INFINITY && m_new == -INFINITY) ? 1.0f : metal::precise::exp(m_run - m_new);
    const float p0 = metal::precise::exp(s0 - m_new);
    const float p1 = metal::precise::exp(s1 - m_new);
    float ps = p0 + p1;
    for (uint o = 1; o < 16; o <<= 1) ps += simd_shuffle_xor(ps, o);
    l_run = l_run * corr + ps;
    m_run = m_new;
    Ps[idx0] = T(p0);
    Ps[idx0 + 1] = T(p1);
    if ((tid & 15u) == 0) Cs[sr] = corr;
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
      const device T* vblk = kp + size_t(k0 + kk) * R + sg * (R / 8);
      for (int ci = 0; ci < CT; ++ci) {
        simdgroup_matrix<T, 8, 8> v;
        simdgroup_load(v, vblk + ci * 8, R);
        simdgroup_multiply_accumulate(acc[mi][ci], p, v, acc[mi][ci]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Tail block (len % 32 != 0): scalar dot + weighted accumulation for the remaining 1..31 keys.
if (full_end < len) {
  const int rem = len - full_end;
  for (int h_off = 0; h_off < 2; ++h_off) {
    const uint hr = sg * 2 + uint(h_off);
    const device T* qr = qp + hr * R;
    for (int kk = 0; kk < rem; ++kk) {
      const device T* kr = kp + size_t(full_end + kk) * R;
      float d = 0.0f;
      for (int r = int(lane) * 4; r < R; r += 128) {
        const float4 qv = float4(*(const device vec<T, 4>*)(qr + r));
        const float4 kv = float4(*(const device vec<T, 4>*)(kr + r));
        d = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, d))));
      }
      d = simd_sum(d);
      if (lane == 0) Ss[hr * KB + kk] = d;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const bool in0 = int(sk) < rem;
    const bool in1 = int(sk) + 1 < rem;
    const uint idx0 = sr * KB + sk;
    const float s0 = in0 ? Ss[idx0] * scale : -INFINITY;
    const float s1 = in1 ? Ss[idx0 + 1] * scale : -INFINITY;
    auto fmax_n = [](float a, float b) { return isnan(a) ? a : (isnan(b) ? b : metal::max(a, b)); };
    float mx = fmax_n(s0, s1);
    for (uint o = 1; o < 16; o <<= 1) mx = fmax_n(mx, simd_shuffle_xor(mx, o));
    const float m_new = fmax_n(m_run, mx);
    const float corr = (m_run == -INFINITY && m_new == -INFINITY) ? 1.0f : metal::precise::exp(m_run - m_new);
    const float p0 = in0 ? metal::precise::exp(s0 - m_new) : 0.0f;
    const float p1 = in1 ? metal::precise::exp(s1 - m_new) : 0.0f;
    float ps = p0 + p1;
    for (uint o = 1; o < 16; o <<= 1) ps += simd_shuffle_xor(ps, o);
    l_run = l_run * corr + ps;
    m_run = m_new;
    Ps[idx0] = T(p0);
    Ps[idx0 + 1] = T(p1);
    if ((tid & 15u) == 0) Cs[sr] = corr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int mi = 0; mi < 2; ++mi) {
    const uint hr = mi * 8 + fm;
    const float c = Cs[hr];
    for (int ci = 0; ci < CT; ++ci) {
      thread auto& e = acc[mi][ci].thread_elements();
      e[0] *= c;
      e[1] *= c;
      const uint col0 = sg * (R / 8) + uint(ci * 8) + uint(fn);
      for (int kk = 0; kk < rem; ++kk) {
        const float pv = float(Ps[hr * KB + kk]);
        const device T* kr = kp + size_t(full_end + kk) * R + col0;
        e[0] = fma(pv, float(kr[0]), e[0]);
        e[1] = fma(pv, float(kr[1]), e[1]);
      }
    }
  }
}

if ((tid & 15u) == 0) Ls[sr] = l_run;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int mi = 0; mi < 2; ++mi) {
  const uint h = h0 + mi * 8 + fm;
  const float inv = 1.0f / Ls[mi * 8 + fm];
  device T* orow = out + (size_t(h) * C + slot) * R + sg * (R / 8) + fn;
  for (int ci = 0; ci < CT; ++ci) {
    orow[ci * 8] = T(acc[mi][ci].thread_elements()[0] * inv);
    orow[ci * 8 + 1] = T(acc[mi][ci].thread_elements()[1] * inv);
  }
}
