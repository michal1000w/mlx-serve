constexpr int NSG = 8;
constexpr int R = DV / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;
uint hk = hv / GRP;

const int tl = tl_arr[0];
const int n_steps = clamp(steps[b], 0, tl);

if (sg < 3 && (sg == 2 || hv % GRP == 0)) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  const size_t ci_row0 = size_t(b) * size_t(3 + tl) * C;
  const size_t co_row0 = size_t(b) * 3 * C;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    for (int j = 0; j < 3; ++j) {
      conv_out[co_row0 + size_t(j) * C + ch] = conv_in[ci_row0 + size_t(n_steps + j) * C + ch];
    }
  }
}

const size_t st_head = (size_t(b) * HV + hv) * DV * DK;
const uint row0 = sg * R;
if constexpr (sizeof(StT) == 2 && DK == 128 && (R % 2 == 0)) {
  const uint sub_sg = lane >> 4;
  const uint sub_lane = lane & 15u;
  uint4 raw_cur = *(const device uint4*)(state_in + st_head + size_t(row0 + sub_sg) * DK + sub_lane * 8);
  for (int j = 0; j < R; j += 2) {
    const uint dv = row0 + uint(j) + sub_sg;
    const size_t base = st_head + size_t(dv) * DK + sub_lane * 8;
    const uint4 raw_next = (j + 2 < R)
        ? *(const device uint4*)(state_in + st_head + size_t(dv + 2u) * DK + sub_lane * 8)
        : uint4(0u);
    if (n_steps == 0) {
      *(device uint4*)(state_out + base) = raw_cur;
      raw_cur = raw_next;
      continue;
    }
    float st[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const vec<StT, 2> p = as_type<vec<StT, 2>>(raw_cur[i]);
      st[2 * i] = float(p.x);
      st[2 * i + 1] = float(p.y);
    }
    for (int t = 0; t < n_steps; ++t) {
      const size_t pg_off = ((size_t(b) * size_t(tl) + size_t(t)) * HV + hv) * 2;
      const float g = pg[pg_off];
      const float beta = pg[pg_off + 1];
      const size_t pk_off = ((size_t(b) * size_t(tl) + size_t(t)) * HK + hk) * DK + sub_lane * 8;
      float kk[8], kp[8];
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        kk[i] = pk[pk_off + i];
        st[i] = st[i] * g;
        kp[i] = st[i] * kk[i];
      }
      float kv_mem = ((kp[0] + kp[1]) + (kp[2] + kp[3])) + ((kp[4] + kp[5]) + (kp[6] + kp[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1u);
      kv_mem += simd_shuffle_xor(kv_mem, 2u);
      kv_mem += simd_shuffle_xor(kv_mem, 4u);
      kv_mem += simd_shuffle_xor(kv_mem, 8u);
      const float v_val = pv[((size_t(b) * size_t(tl) + size_t(t)) * HV + hv) * DV + dv];
      const float delta = (v_val - kv_mem) * beta;
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        st[i] = float(static_cast<StT>(st[i] + kk[i] * delta));
      }
    }
    uint4 out_raw;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      out_raw[i] = as_type<uint>(vec<StT, 2>(static_cast<StT>(st[2 * i]), static_cast<StT>(st[2 * i + 1])));
    }
    *(device uint4*)(state_out + base) = out_raw;
    raw_cur = raw_next;
  }
} else {
  vec<StT, 4> sv_cur = *(const device vec<StT, 4>*)(state_in + st_head + size_t(row0) * DK + lane * 4);
  for (int j = 0; j < R; ++j) {
    const uint dv = row0 + uint(j);
    const size_t base = st_head + size_t(dv) * DK + lane * 4;
    const vec<StT, 4> sv_next = (j + 1 < R)
        ? *(const device vec<StT, 4>*)(state_in + st_head + size_t(dv + 1u) * DK + lane * 4)
        : vec<StT, 4>(0);
    if (n_steps == 0) {
      *(device vec<StT, 4>*)(state_out + base) = sv_cur;
      sv_cur = sv_next;
      continue;
    }
    float st[4];
    for (int i = 0; i < 4; ++i) st[i] = float(sv_cur[i]);
    for (int t = 0; t < n_steps; ++t) {
      const size_t pg_off = ((size_t(b) * size_t(tl) + size_t(t)) * HV + hv) * 2;
      const float g = pg[pg_off];
      const float beta = pg[pg_off + 1];
      const size_t pk_off = ((size_t(b) * size_t(tl) + size_t(t)) * HK + hk) * DK + lane * 4;
      float kk[4];
      float kv_mem = 0.0f;
      for (int i = 0; i < 4; ++i) {
        kk[i] = pk[pk_off + i];
        st[i] = st[i] * g;
        kv_mem += st[i] * kk[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float v_val = pv[((size_t(b) * size_t(tl) + size_t(t)) * HV + hv) * DV + dv];
      const float delta = (v_val - kv_mem) * beta;
      for (int i = 0; i < 4; ++i) {
        st[i] = float(static_cast<StT>(st[i] + kk[i] * delta));
      }
    }
    *(device vec<StT, 4>*)(state_out + base) = vec<StT, 4>(
        static_cast<StT>(st[0]), static_cast<StT>(st[1]), static_cast<StT>(st[2]), static_cast<StT>(st[3]));
    sv_cur = sv_next;
  }
}
