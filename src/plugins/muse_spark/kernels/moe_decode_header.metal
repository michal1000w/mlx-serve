// Exact elementwise affine dequant-dot for Gate-1 nonfinite fallback (x/scale/bias contains NaN or Inf).
// Marked noinline and reads x from device memory so xr[] in the hot decode loop never escapes to stack.
template <int BITS, typename T>
__attribute__((noinline))
inline float mlxserve_aff_dot16_exact(const device uint32_t* p, size_t chunk, const device T* x, float sc, float bi) {
  float acc = 0.0f;
  if constexpr (BITS == 4) {
    const uint2 w = ((const device uint2*)p)[chunk];
    for (int j = 0; j < 8; ++j) {
      acc += fma(float((w.x >> (4 * j)) & 0xFu), sc, bi) * float(x[j]);
      acc += fma(float((w.y >> (4 * j)) & 0xFu), sc, bi) * float(x[8 + j]);
    }
  } else if constexpr (BITS == 3) {
    const device ushort* wp = (const device ushort*)p + chunk * 3;
    const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
    const uint w0 = u0 | (u1 << 16);
    const uint w1 = (u1 >> 8) | (u2 << 8);
    for (int j = 0; j < 8; ++j) {
      acc += fma(float((w0 >> (3 * j)) & 0x7u), sc, bi) * float(x[j]);
      acc += fma(float((w1 >> (3 * j)) & 0x7u), sc, bi) * float(x[8 + j]);
    }
  } else if constexpr (BITS == 8) {
    const uint4 w = ((const device uint4*)p)[chunk];
    const uchar4 c0 = as_type<uchar4>(w.x);
    const uchar4 c1 = as_type<uchar4>(w.y);
    const uchar4 c2 = as_type<uchar4>(w.z);
    const uchar4 c3 = as_type<uchar4>(w.w);
    const float q[16] = {
      float(c0.x), float(c0.y), float(c0.z), float(c0.w),
      float(c1.x), float(c1.y), float(c1.z), float(c1.w),
      float(c2.x), float(c2.y), float(c2.z), float(c2.w),
      float(c3.x), float(c3.y), float(c3.z), float(c3.w),
    };
    for (int j = 0; j < 16; ++j) acc += fma(q[j], sc, bi) * float(x[j]);
  } else if constexpr (BITS == 2) {
    const uint w = p[chunk];
    for (int j = 0; j < 8; ++j) {
      acc += fma(float((w >> (2 * j)) & 0x3u), sc, bi) * float(x[j]);
      acc += fma(float((w >> (16 + 2 * j)) & 0x3u), sc, bi) * float(x[8 + j]);
    }
  } else {
    const device ushort* u = (const device ushort*)p + chunk * BITS;
    ulong lo = 0, hi = 0;
    constexpr int H = 8 * BITS;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(u[i]);
      const int bit = 16 * i;
      if (bit < H) lo |= v << bit;
      if (bit + 16 > H) hi |= (bit >= H) ? (v << (bit - H)) : (v >> (H - bit));
    }
    constexpr ulong M = (1ul << BITS) - 1ul;
    for (int j = 0; j < 8; ++j) {
      acc += fma(float((lo >> (BITS * j)) & M), sc, bi) * float(x[j]);
      acc += fma(float((hi >> (BITS * j)) & M), sc, bi) * float(x[8 + j]);
    }
  }
  return acc;
}

// 32-weight 32-bit-aligned 3-bit affine dot (3 x uint32_t = 96 bits = 32 codes, 384B coalesced per simdgroup).
inline float mlxserve_a3_dot32(const device uint32_t* p, size_t c32, thread const float* x) {
  const device uint32_t* wp = p + c32 * 3;
  const uint w0 = wp[0];
  const uint w1 = wp[1];
  const uint w2 = wp[2];
  float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
  a += x[0] * float(w0 & 7u) + x[1] * float((w0 >> 3) & 7u) + x[2] * float((w0 >> 6) & 7u) + x[3] * float((w0 >> 9) & 7u);
  b += x[4] * float((w0 >> 12) & 7u) + x[5] * float((w0 >> 15) & 7u) + x[6] * float((w0 >> 18) & 7u) + x[7] * float((w0 >> 21) & 7u);
  c += x[8] * float((w0 >> 24) & 7u) + x[9] * float((w0 >> 27) & 7u) + x[10] * float(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u) + x[11] * float((w1 >> 1) & 7u);
  d += x[12] * float((w1 >> 4) & 7u) + x[13] * float((w1 >> 7) & 7u) + x[14] * float((w1 >> 10) & 7u) + x[15] * float((w1 >> 13) & 7u);
  a += x[16] * float((w1 >> 16) & 7u) + x[17] * float((w1 >> 19) & 7u) + x[18] * float((w1 >> 22) & 7u) + x[19] * float((w1 >> 25) & 7u);
  b += x[20] * float((w1 >> 28) & 7u) + x[21] * float(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u) + x[22] * float((w2 >> 2) & 7u) + x[23] * float((w2 >> 5) & 7u);
  c += x[24] * float((w2 >> 8) & 7u) + x[25] * float((w2 >> 11) & 7u) + x[26] * float((w2 >> 14) & 7u) + x[27] * float((w2 >> 17) & 7u);
  d += x[28] * float((w2 >> 20) & 7u) + x[29] * float((w2 >> 23) & 7u) + x[30] * float((w2 >> 26) & 7u) + x[31] * float((w2 >> 29) & 7u);
  return (a + b) + (c + d);
}

template <typename T>
__attribute__((noinline))
inline float mlxserve_a3_dot32_exact(const device uint32_t* p, size_t c32, const device T* x, float sc, float bi) {
  const device uint32_t* wp = p + c32 * 3;
  const uint w0 = wp[0];
  const uint w1 = wp[1];
  const uint w2 = wp[2];
  const uint q[32] = {
    w0 & 7u, (w0 >> 3) & 7u, (w0 >> 6) & 7u, (w0 >> 9) & 7u,
    (w0 >> 12) & 7u, (w0 >> 15) & 7u, (w0 >> 18) & 7u, (w0 >> 21) & 7u,
    (w0 >> 24) & 7u, (w0 >> 27) & 7u, ((w0 >> 30) | ((w1 & 1u) << 2)) & 7u, (w1 >> 1) & 7u,
    (w1 >> 4) & 7u, (w1 >> 7) & 7u, (w1 >> 10) & 7u, (w1 >> 13) & 7u,
    (w1 >> 16) & 7u, (w1 >> 19) & 7u, (w1 >> 22) & 7u, (w1 >> 25) & 7u,
    (w1 >> 28) & 7u, ((w1 >> 31) | ((w2 & 3u) << 1)) & 7u, (w2 >> 2) & 7u, (w2 >> 5) & 7u,
    (w2 >> 8) & 7u, (w2 >> 11) & 7u, (w2 >> 14) & 7u, (w2 >> 17) & 7u,
    (w2 >> 20) & 7u, (w2 >> 23) & 7u, (w2 >> 26) & 7u, (w2 >> 29) & 7u,
  };
  float acc = 0.0f;
  for (int j = 0; j < 32; ++j) acc += fma(float(q[j]), sc, bi) * float(x[j]);
  return acc;
}
