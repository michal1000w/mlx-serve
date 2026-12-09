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

float kk[4], qq[4];
for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
const float g = gb[0], beta = gb[1];
const size_t st_head = (size_t(b) * HV + hv) * DV * DK;
const uint row0 = sg * R;
for (int j = 0; j < R; ++j) {
  const uint dv = row0 + j;
  const size_t base = st_head + size_t(dv) * DK + lane * 4;
  const float4 sv = float4(*(const device vec<StT, 4>*)(state_in + base));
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
