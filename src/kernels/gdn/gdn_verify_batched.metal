constexpr int NSG = 8;
constexpr int R = DV / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;
uint hk = hv / GRP;
threadgroup float qs[TL][DK], ks[TL][DK], vs[TL][DV], ys[TL][DV];
threadgroup float gb[TL][2];

const size_t cs_row0 = size_t(b) * 3 * C;
for (int pw = int(sg); pw < 3 * TL; pw += NSG) {
  const int comp = pw % 3;
  const int t = pw / 3;
  uint cb = comp == 0 ? hk * DK : (comp == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
      const int w = t + tap;
      const T xv = w < 3
          ? conv_state[cs_row0 + size_t(w) * C + ch]
          : qkv[(size_t(b) * TL + size_t(w - 3)) * QS + QO + ch];
      acc += float(xv) * float(conv_w[ch * 4 + tap]);
    }
    const T conv = T(acc);
    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
    T sig = conv < T(0) ? sy : T(1) - sy;
    act[i] = conv * sig;
    float v = float(act[i]);
    sumsq += v * v;
  }
  if (comp < 2) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = comp == 0 ? q_scale : k_scale;
    threadgroup float* dst = comp == 0 ? qs[t] : ks[t];
    for (int i = 0; i < 4; ++i) {
      float val = float(scale * T(1) * T(float(act[i]) * inv));
      dst[lane * 4 + i] = val;
      if (comp == 1 && hv % GRP == 0) {
        pk[((size_t(b) * TL + size_t(t)) * HK + hk) * DK + lane * 4 + i] = val;
      }
    }
  } else {
    for (int i = 0; i < 4; ++i) {
      float val = float(act[i]);
      vs[t][lane * 4 + i] = val;
      pv[((size_t(b) * TL + size_t(t)) * HV + hv) * DV + lane * 4 + i] = val;
    }
  }
}

if (sg < 3 && (sg == 2 || hv % GRP == 0)) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  const size_t ci_row0 = size_t(b) * size_t(3 + TL) * C;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    for (int w = 0; w < 3 + TL; ++w) {
      conv_in[ci_row0 + size_t(w) * C + ch] = w < 3
          ? conv_state[cs_row0 + size_t(w) * C + ch]
          : qkv[(size_t(b) * TL + size_t(w - 3)) * QS + QO + ch];
    }
  }
}

if (sg == 3 && lane == 31) {
  float ea = metal::precise::exp(float(A_log[hv]));
  for (int t = 0; t < TL; ++t) {
    const T bv = b_in[(size_t(b) * TL + size_t(t)) * BS + BO + hv];
    T by = T(1) / (T(1) + metal::exp(metal::abs(bv)));
    T bsig = bv < T(0) ? by : T(1) - by;
    float beta_f = float(bsig);
    const GT apd = GT(float(a_in[(size_t(b) * TL + size_t(t)) * AS + AO + hv]) + float(dt_bias[hv]));
    float sp = msv_log1p(metal::precise::exp(float(apd)));
    float g_f = float(GT(metal::precise::exp(-(ea * sp))));
    gb[t][0] = g_f;
    gb[t][1] = beta_f;
    const size_t pg_off = ((size_t(b) * TL + size_t(t)) * HV + hv) * 2;
    pg[pg_off] = g_f;
    pg[pg_off + 1] = beta_f;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const size_t st_head = (size_t(b) * HV + hv) * DV * DK;
const uint row0 = sg * R;
if constexpr (sizeof(StT) == 2 && DK == 128 && (R % 2 == 0)) {
  const uint sub_sg = lane >> 4;
  const uint sub_lane = lane & 15u;
  uint4 raw_cur = *(const device uint4*)(state_in + st_head + size_t(row0 + sub_sg) * DK + sub_lane * 8);
  for (int j = 0; j < R; j += 2) {
    const uint dv = row0 + uint(j) + sub_sg;
    const uint4 raw_next = (j + 2 < R)
        ? *(const device uint4*)(state_in + st_head + size_t(dv + 2u) * DK + sub_lane * 8)
        : uint4(0u);
    float st[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const vec<StT, 2> p = as_type<vec<StT, 2>>(raw_cur[i]);
      st[2 * i] = float(p.x);
      st[2 * i + 1] = float(p.y);
    }
    for (int t = 0; t < TL; ++t) {
      const float g = gb[t][0];
      const float beta = gb[t][1];
      float kk[8], qq[8], kp[8];
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        kk[i] = ks[t][sub_lane * 8 + i];
        qq[i] = qs[t][sub_lane * 8 + i];
        st[i] = st[i] * g;
        kp[i] = st[i] * kk[i];
      }
      float kv_mem = ((kp[0] + kp[1]) + (kp[2] + kp[3])) + ((kp[4] + kp[5]) + (kp[6] + kp[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1u);
      kv_mem += simd_shuffle_xor(kv_mem, 2u);
      kv_mem += simd_shuffle_xor(kv_mem, 4u);
      kv_mem += simd_shuffle_xor(kv_mem, 8u);
      const float delta = (vs[t][dv] - kv_mem) * beta;
      float qp[8];
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        st[i] = st[i] + kk[i] * delta;
        qp[i] = st[i] * qq[i];
      }
      float out = ((qp[0] + qp[1]) + (qp[2] + qp[3])) + ((qp[4] + qp[5]) + (qp[6] + qp[7]));
      out += simd_shuffle_xor(out, 1u);
      out += simd_shuffle_xor(out, 2u);
      out += simd_shuffle_xor(out, 4u);
      out += simd_shuffle_xor(out, 8u);
      if (sub_lane == 0u) ys[t][dv] = float(static_cast<T>(out));
      if (t + 1 < TL) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) st[i] = float(static_cast<StT>(st[i]));
      }
    }
    raw_cur = raw_next;
  }
} else {
  vec<StT, 4> sv_cur = *(const device vec<StT, 4>*)(state_in + st_head + size_t(row0) * DK + lane * 4);
  for (int j = 0; j < R; ++j) {
    const uint dv = row0 + uint(j);
    const vec<StT, 4> sv_next = (j + 1 < R)
        ? *(const device vec<StT, 4>*)(state_in + st_head + size_t(dv + 1u) * DK + lane * 4)
        : vec<StT, 4>(0);
    float st[4];
    for (int i = 0; i < 4; ++i) st[i] = float(sv_cur[i]);
    for (int t = 0; t < TL; ++t) {
      const float g = gb[t][0];
      const float beta = gb[t][1];
      float kk[4], qq[4];
      float kv_mem = 0.0f;
      for (int i = 0; i < 4; ++i) {
        kk[i] = ks[t][lane * 4 + i];
        qq[i] = qs[t][lane * 4 + i];
        st[i] = st[i] * g;
        kv_mem += st[i] * kk[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (vs[t][dv] - kv_mem) * beta;
      float out = 0.0f;
      for (int i = 0; i < 4; ++i) {
        st[i] = st[i] + kk[i] * delta;
        out += st[i] * qq[i];
      }
      out = simd_sum(out);
      if (lane == 0) ys[t][dv] = float(static_cast<T>(out));
      if (t + 1 < TL) {
        for (int i = 0; i < 4; ++i) st[i] = float(static_cast<StT>(st[i]));
      }
    }
    sv_cur = sv_next;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg < TL) {
  float xs[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    xs[i] = ys[sg][lane * 4 + i];
    sumsq += xs[i] * xs[i];
  }
  sumsq = simd_sum(sumsq);
  const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
  const size_t z_base = (size_t(b) * TL + size_t(sg)) * ZS + ZO + size_t(hv) * DV + lane * 4;
  const size_t g_base = ((size_t(b) * TL + size_t(sg)) * HV + hv) * DV + lane * 4;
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
