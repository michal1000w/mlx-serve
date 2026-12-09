// Adapted from Apple's rms_single_row; preserve its four-value reduction and BF16 rounding.
// One threadgroup per token normalizes all HC streams in a single batched barrier pass, then writes raw = normed @ iw.
const int token = threadgroup_position_in_grid.x;
const int tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
threadgroup float partial[32 * HC];
threadgroup float inv[HC];
vec<T, 4> xv[HC];
float acc[HC];
const vec<T, 4> wo_v = WR ? *(const device vec<T, 4>*)(wo + (long)token * H + tid * 4) : vec<T, 4>(T(0));
#pragma clang loop unroll(full)
for (int h = 0; h < HC; h++) {
  const long row = (long)token * HC + h;
  float a = 0.0f;
  const vec<T, 4> x_v = *(const device vec<T, 4>*)(x + row * H + tid * 4);
  if (WR) {
    const float g = float(wi[token * HC + h]);
    vec<T, 4> st_v;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      const T delta = T(float(wo_v[i]) * g);
      const T val = T(float(x_v[i]) + float(delta));
      st_v[i] = val;
      const float vf = float(val);
      a += vf * vf;
    }
    xv[h] = st_v;
    *(device vec<T, 4>*)(stream + row * H + tid * 4) = st_v;
  } else {
    xv[h] = x_v;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      const float vf = float(x_v[i]);
      a += vf * vf;
    }
  }
  acc[h] = simd_sum(a);
}
if (sg == 0) {
  #pragma clang loop unroll(full)
  for (int h = 0; h < HC; h++) partial[h * 32 + lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
  #pragma clang loop unroll(full)
  for (int h = 0; h < HC; h++) partial[h * 32 + sg] = acc[h];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  #pragma clang loop unroll(full)
  for (int h = 0; h < HC; h++) {
    const float tot = simd_sum(partial[h * 32 + lane]);
    if (lane == 0) inv[h] = metal::precise::rsqrt(tot / float(H) + eps);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float ij[HC];
#pragma clang loop unroll(full)
for (int j = 0; j < HC; j++) ij[j] = 0.0f;
#pragma clang loop unroll(full)
for (int h = 0; h < HC; h++) {
  const long row = (long)token * HC + h;
  const float inv_h = inv[h];
  const vec<T, 4> w_v = *(const device vec<T, 4>*)(w + h * H + tid * 4);
  vec<T, 4> n_v;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) {
    const int col = h * H + tid * 4 + i;
    const T val = T(float(T(float(xv[h][i]) * inv_h)) * float(w_v[i]));
    n_v[i] = val;
    const float vf = float(val);
    if constexpr (HC == 4) {
      const vec<T, 4> iwv = *(const device vec<T, 4>*)(iw + (long)col * 4);
      ij[0] += vf * float(iwv[0]);
      ij[1] += vf * float(iwv[1]);
      ij[2] += vf * float(iwv[2]);
      ij[3] += vf * float(iwv[3]);
    } else {
      for (int j = 0; j < HC; j++) ij[j] += vf * float(iw[(long)col * HC + j]);
    }
  }
  *(device vec<T, 4>*)(normed + row * H + tid * 4) = n_v;
}
#pragma clang loop unroll(full)
for (int j = 0; j < HC; j++) {
  const float v = simd_sum(ij[j]);
  if (lane == 0) partial[sg * HC + j] = v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  const int nsg = H / 128;
  #pragma clang loop unroll(full)
  for (int j = 0; j < HC; j++) {
    const float v = simd_sum(lane < nsg ? partial[lane * HC + j] : 0.0f);
    if (lane == 0) raw[token * HC + j] = T(v);
  }
}
