constexpr int NSG = 8;
constexpr int R = DV / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;
uint hk = hv / GRP;
threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
threadgroup float gb[2];

if (sg < 3) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  size_t cs_row0 = size_t(b) * 3 * C;
  size_t qkv_row = size_t(b) * QS + QO;
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 3; ++tap) acc += float(conv_state[cs_row0 + size_t(tap) * C + ch]) * float(conv_w[ch * 4 + tap]);
    T qv = qkv[qkv_row + ch];
    acc += float(qv) * float(conv_w[ch * 4 + 3]);
    const T conv = T(acc);
    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
    T sig = conv < T(0) ? sy : T(1) - sy;
    act[i] = conv * sig;
    float v = float(act[i]);
    sumsq += v * v;
    if (sg == 2 || hv % GRP == 0) {
      conv_out[cs_row0 + ch] = conv_state[cs_row0 + C + ch];
      conv_out[cs_row0 + C + ch] = conv_state[cs_row0 + 2 * C + ch];
      conv_out[cs_row0 + 2 * C + ch] = qv;
    }
  }
  if (sg < 2) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = sg == 0 ? q_scale : k_scale;
    threadgroup float* dst = sg == 0 ? qs : ks;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
  } else {
    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
  }
}
if (sg == 3 && lane == 31) {
  const T bv = b_in[size_t(b) * BS + BO + hv];
  T by = T(1) / (T(1) + metal::exp(metal::abs(bv)));
  T bsig = bv < T(0) ? by : T(1) - by;
  gb[1] = float(bsig);
  const GT apd = GT(float(a_in[size_t(b) * AS + AO + hv]) + float(dt_bias[hv]));
  float sp = msv_log1p(metal::precise::exp(float(apd)));
  float ea = metal::precise::exp(float(A_log[hv]));
  gb[0] = float(GT(metal::precise::exp(-(ea * sp))));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float g = gb[0], beta = gb[1];
const size_t st_head = (size_t(b) * HV + hv) * DV * DK;
const uint row0 = sg * R;
if constexpr (sizeof(StT) == 2 && DK == 128 && (R % 2 == 0)) {
  // 16-bit states: 2 rows per simdgroup, 16 lanes/row, 128-bit uint4 loads/stores with packed prefetch.
  const uint sub_sg = lane >> 4;
  const uint sub_lane = lane & 15u;
  float kk[8], qq[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    kk[i] = ks[sub_lane * 8 + i];
    qq[i] = qs[sub_lane * 8 + i];
  }
  uint4 raw_cur = *(const device uint4*)(state_in + st_head + size_t(row0 + sub_sg) * DK + sub_lane * 8);
  for (int j = 0; j < R; j += 2) {
    const uint dv = row0 + uint(j) + sub_sg;
    const size_t base = st_head + size_t(dv) * DK + sub_lane * 8;
    const uint4 raw_next = (j + 2 < R)
        ? *(const device uint4*)(state_in + st_head + size_t(dv + 2u) * DK + sub_lane * 8)
        : uint4(0u);
    float st[8];
    float kp[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const vec<StT, 2> p = as_type<vec<StT, 2>>(raw_cur[i]);
      st[2 * i] = float(p.x) * g;
      st[2 * i + 1] = float(p.y) * g;
      kp[2 * i] = st[2 * i] * kk[2 * i];
      kp[2 * i + 1] = st[2 * i + 1] * kk[2 * i + 1];
    }
    float kv_mem = ((kp[0] + kp[1]) + (kp[2] + kp[3])) + ((kp[4] + kp[5]) + (kp[6] + kp[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1u);
    kv_mem += simd_shuffle_xor(kv_mem, 2u);
    kv_mem += simd_shuffle_xor(kv_mem, 4u);
    kv_mem += simd_shuffle_xor(kv_mem, 8u);
    const float delta = (vs[dv] - kv_mem) * beta;
    float qp[8];
    uint4 out_raw;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const float s0 = st[2 * i] + kk[2 * i] * delta;
      const float s1 = st[2 * i + 1] + kk[2 * i + 1] * delta;
      qp[2 * i] = s0 * qq[2 * i];
      qp[2 * i + 1] = s1 * qq[2 * i + 1];
      out_raw[i] = as_type<uint>(vec<StT, 2>(static_cast<StT>(s0), static_cast<StT>(s1)));
    }
    float out = ((qp[0] + qp[1]) + (qp[2] + qp[3])) + ((qp[4] + qp[5]) + (qp[6] + qp[7]));
    out += simd_shuffle_xor(out, 1u);
    out += simd_shuffle_xor(out, 2u);
    out += simd_shuffle_xor(out, 4u);
    out += simd_shuffle_xor(out, 8u);
    *(device uint4*)(state_out + base) = out_raw;
    if (sub_lane == 0u) ys[dv] = float(static_cast<T>(out));
    raw_cur = raw_next;
  }
} else {
  float kk[4], qq[4];
  for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
  vec<StT, 4> sv_cur = *(const device vec<StT, 4>*)(state_in + st_head + size_t(row0) * DK + lane * 4);
  for (int j = 0; j < R; ++j) {
    const uint dv = row0 + uint(j);
    const size_t base = st_head + size_t(dv) * DK + lane * 4;
    const vec<StT, 4> sv_next = (j + 1 < R)
        ? *(const device vec<StT, 4>*)(state_in + st_head + size_t(dv + 1u) * DK + lane * 4)
        : vec<StT, 4>(0);
    const float4 sv = float4(sv_cur);
    float st[4];
    float kv_mem = 0.0f;
    for (int i = 0; i < 4; ++i) {
      st[i] = sv[i] * g;
      kv_mem += st[i] * kk[i];
    }
    kv_mem = simd_sum(kv_mem);
    const float delta = (vs[dv] - kv_mem) * beta;
    float out = 0.0f;
    for (int i = 0; i < 4; ++i) {
      st[i] = st[i] + kk[i] * delta;
      out += st[i] * qq[i];
    }
    out = simd_sum(out);
    *(device vec<StT, 4>*)(state_out + base) = vec<StT, 4>(static_cast<StT>(st[0]), static_cast<StT>(st[1]), static_cast<StT>(st[2]), static_cast<StT>(st[3]));
    if (lane == 0) ys[dv] = float(static_cast<T>(out));
    sv_cur = sv_next;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
  float xs[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    xs[i] = ys[lane * 4 + i];
    sumsq += xs[i] * xs[i];
  }
  sumsq = simd_sum(sumsq);
  const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
  const size_t z_base = size_t(b) * ZS + ZO + size_t(hv) * DV + lane * 4;
  const size_t g_base = (size_t(b) * HV + hv) * DV + lane * 4;
  const vec<T, 4> nw_v = *(const device vec<T, 4>*)(norm_w + lane * 4);
  const vec<T, 4> z_v = *(const device vec<T, 4>*)(z + z_base);
  vec<T, 4> out_v;
  for (int i = 0; i < 4; ++i) {
    const T normed = nw_v[i] * T(xs[i] * inv);
    const T zv = z_v[i];
    T sy = T(1) / (T(1) + metal::exp(metal::abs(zv)));
    T sig = zv < T(0) ? sy : T(1) - sy;
    out_v[i] = SWISH ? (zv * sig) * normed : normed * sig;
  }
  *(device vec<T, 4>*)(gated + g_base) = out_v;
}
