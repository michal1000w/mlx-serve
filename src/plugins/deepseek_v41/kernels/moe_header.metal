#ifndef DSV41_PACKED_AFFINE3
#define DSV41_PACKED_AFFINE3 1
#endif

template <int BITS, int GS, int K, int R, bool MX, typename X, typename S>
inline void dsv41_dots(const device uint32_t* w, const device S* sc, const device S* bi, thread const size_t* rows,
                       const device X* x, uint lane, thread float* acc) {
  for (int r = 0; r < R; ++r) acc[r] = 0.0f;
  if constexpr (MX) {
    // MXFP8: e4m3 bytes with one e8m0 exponent per 32 values; process 8 values (2 words) per step when aligned.
    constexpr int KW = K / 4, KG = K / GS;
    if constexpr (K % 8 == 0 && GS % 8 == 0) {
      constexpr int KP2 = K / 8;
      for (int pk = int(lane); pk < KP2; pk += 32) {
        const int kb = pk * 8, gi = kb / GS;
        float xp[8];
        for (int i = 0; i < 8; ++i) xp[i] = float(x[kb + i]);
        for (int r = 0; r < R; ++r) {
          const device uint32_t* wp = w + rows[r] * KW + size_t(pk) * 2;
          const uint q0 = wp[0], q1 = wp[1];
          const float s = mlxserve_fp4_e8m0(uint8_t(sc[rows[r] * KG + gi]));
          const float2 lo0 = mlxserve_e4m3x2(q0), hi0 = mlxserve_e4m3x2(q0 >> 8);
          const float2 lo1 = mlxserve_e4m3x2(q1), hi1 = mlxserve_e4m3x2(q1 >> 8);
          const float d = (xp[0] * lo0.x + xp[1] * hi0.x + xp[2] * lo0.y + xp[3] * hi0.y)
                        + (xp[4] * lo1.x + xp[5] * hi1.x + xp[6] * lo1.y + xp[7] * hi1.y);
          acc[r] += (d * 256.0f) * s;
        }
      }
    } else {
      constexpr int KP = K / 4;
      for (int pk = int(lane); pk < KP; pk += 32) {
        const int kb = pk * 4, gi = kb / GS;
        float xp[4];
        for (int i = 0; i < 4; ++i) xp[i] = float(x[kb + i]);
        for (int r = 0; r < R; ++r) {
          const uint q = w[rows[r] * KW + size_t(pk)];
          const float s = mlxserve_fp4_e8m0(uint8_t(sc[rows[r] * KG + gi]));
          const float2 lo = mlxserve_e4m3x2(q), hi = mlxserve_e4m3x2(q >> 8);
          const float d = xp[0] * lo.x + xp[1] * hi.x + xp[2] * lo.y + xp[3] * hi.y;
          acc[r] += (d * 256.0f) * s;
        }
      }
    }
  } else if constexpr (BITS == 2) {
    // 2-bit qmv_fast: 16 weights = 1 uint32 word per lane, unpacked as uchar4 to avoid 32-bit int->float conversions.
    constexpr int KW = K / 16, KG = K / GS, KP = K / 16;
    for (int pk = int(lane); pk < KP; pk += 32) {
      const int kb = pk * 16, gi = kb / GS;
      float xp[16], xs = 0.0f;
      for (int i = 0; i < 16; i += 4) {
        const float x0 = float(x[kb + i]), x1 = float(x[kb + i + 1]), x2 = float(x[kb + i + 2]), x3 = float(x[kb + i + 3]);
        xs += x0 + x1 + x2 + x3;
        xp[i] = x0;
        xp[i + 1] = x1 * 0.25f;
        xp[i + 2] = x2 * 0.0625f;
        xp[i + 3] = x3 * 0.015625f;
      }
      for (int r = 0; r < R; ++r) {
        const uchar4 b = as_type<uchar4>(w[rows[r] * KW + size_t(pk)]);
        float dq = xp[0] * (b.x & 0x03) + xp[1] * (b.x & 0x0c) + xp[2] * (b.x & 0x30) + xp[3] * (b.x & 0xc0);
        dq += xp[4] * (b.y & 0x03) + xp[5] * (b.y & 0x0c) + xp[6] * (b.y & 0x30) + xp[7] * (b.y & 0xc0);
        dq += xp[8] * (b.z & 0x03) + xp[9] * (b.z & 0x0c) + xp[10] * (b.z & 0x30) + xp[11] * (b.z & 0xc0);
        dq += xp[12] * (b.w & 0x03) + xp[13] * (b.w & 0x0c) + xp[14] * (b.w & 0x30) + xp[15] * (b.w & 0xc0);
        acc[r] += float(sc[rows[r] * KG + gi]) * dq + float(bi[rows[r] * KG + gi]) * xs;
      }
    }
  } else if constexpr (BITS == 3 && K % 16 == 0 && GS % 16 == 0) {
    // 3-bit qmv_fast: 2 packs = 16 weights = 6 bytes per lane sharing one scale/bias, 8-bit byte masks.
    constexpr int KB = (K / 8) * 3, KG = K / GS, KP = K / 16;
    const device uint8_t* w8 = (const device uint8_t*)w;
    for (int pk = int(lane); pk < KP; pk += 32) {
      const int kb = pk * 16, gi = kb / GS;
      float xp[16], xs = 0.0f;
      for (int i = 0; i < 16; i += 8) {
        const float x0 = float(x[kb + i]), x1 = float(x[kb + i + 1]), x2 = float(x[kb + i + 2]), x3 = float(x[kb + i + 3]);
        const float x4 = float(x[kb + i + 4]), x5 = float(x[kb + i + 5]), x6 = float(x[kb + i + 6]), x7 = float(x[kb + i + 7]);
        xs += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
        xp[i] = x0;
        xp[i + 1] = x1 * 0.125f;
        xp[i + 2] = x2 * 0.015625f;
        xp[i + 3] = x3 * 0.5f;
        xp[i + 4] = x4 * 0.0625f;
        xp[i + 5] = x5 * 0.0078125f;
        xp[i + 6] = x6 * 0.25f;
        xp[i + 7] = x7 * 0.03125f;
      }
      for (int r = 0; r < R; ++r) {
        const device uint8_t* wb = w8 + rows[r] * KB + size_t(pk) * 6;
        // Each lane reads three aligned halfwords. Only values 5 and 10 cross a word boundary.
#if DSV41_PACKED_AFFINE3
        const ushort3 v = ushort3(*reinterpret_cast<const device packed_ushort3*>(wb));
        float dq = 0.0f;
        dq += (v[0] & 0x0007) * xp[0];
        dq += (v[0] & 0x0038) * xp[1];
        dq += (v[0] & 0x01c0) * xp[2];
        dq += ((v[0] & 0x0e00) >> 8) * xp[3];
        dq += ((v[0] & 0x7000) >> 8) * xp[4];
        dq += (((uint(v[0]) | (uint(v[1]) << 16)) >> 8) & 0x380) * xp[5];
        dq += (v[1] & 0x001c) * xp[6];
        dq += (v[1] & 0x00e0) * xp[7];
        dq += ((v[1] & 0x0700) >> 8) * xp[8];
        dq += ((v[1] & 0x3800) >> 8) * xp[9];
        dq += (((uint(v[1]) | (uint(v[2]) << 16)) >> 8) & 0x1c0) * xp[10];
        dq += (v[2] & 0x000e) * xp[11];
        dq += (v[2] & 0x0070) * xp[12];
        dq += (v[2] & 0x0380) * xp[13];
        dq += ((v[2] & 0x1c00) >> 8) * xp[14];
        dq += ((v[2] & 0xe000) >> 8) * xp[15];
#else
        float dq = 0.0f;
        for (int p = 0; p < 2; ++p) {
          const device uint8_t* wp = wb + p * 3;
          const int o = p * 8;
          dq += (wp[0] & 0x07) * xp[o];
          dq += (wp[0] & 0x38) * xp[o + 1];
          dq += ((wp[0] & 0xc0) | ((wp[1] & 0x01) << 8)) * xp[o + 2];
          dq += (wp[1] & 0x0e) * xp[o + 3];
          dq += (wp[1] & 0x70) * xp[o + 4];
          dq += ((wp[1] & 0x80) | ((wp[2] & 0x03) << 8)) * xp[o + 5];
          dq += (wp[2] & 0x1c) * xp[o + 6];
          dq += (wp[2] & 0xe0) * xp[o + 7];
        }
#endif
        acc[r] += float(sc[rows[r] * KG + gi]) * dq + float(bi[rows[r] * KG + gi]) * xs;
      }
    }
  } else if constexpr (BITS == 4 && K % 16 == 0 && GS % 16 == 0) {
    // 4-bit qmv_fast: 2 packs = 16 weights = 8 bytes (4 uint16) per lane.
    constexpr int KW16 = K / 4, KG = K / GS, KP = K / 16;
    const device uint16_t* w16 = (const device uint16_t*)w;
    for (int pk = int(lane); pk < KP; pk += 32) {
      const int kb = pk * 16, gi = kb / GS;
      float xp[16], xs = 0.0f;
      for (int i = 0; i < 16; i += 4) {
        const float x0 = float(x[kb + i]), x1 = float(x[kb + i + 1]), x2 = float(x[kb + i + 2]), x3 = float(x[kb + i + 3]);
        xs += x0 + x1 + x2 + x3;
        xp[i] = x0;
        xp[i + 1] = x1 * 0.0625f;
        xp[i + 2] = x2 * 0.00390625f;
        xp[i + 3] = x3 * 0.000244140625f;
      }
      for (int r = 0; r < R; ++r) {
        const device uint16_t* ws = w16 + rows[r] * KW16 + size_t(pk) * 4;
        float dq = 0.0f;
        for (int i = 0; i < 4; ++i) {
          const uint16_t v = ws[i];
          dq += xp[4 * i] * (v & 0x000f) + xp[4 * i + 1] * (v & 0x00f0) + xp[4 * i + 2] * (v & 0x0f00) + xp[4 * i + 3] * (v & 0xf000);
        }
        acc[r] += float(sc[rows[r] * KG + gi]) * dq + float(bi[rows[r] * KG + gi]) * xs;
      }
    }
  } else {
    using P = mlxserve_pack_t<BITS>;
    constexpr int VPW = mlxserve_vpw<BITS>();
    constexpr int KW = K * BITS / 32, KG = K / GS, KP = K / VPW;
    constexpr P MASK = (P(1) << BITS) - P(1);
    for (int pk = int(lane); pk < KP; pk += 32) {
      const int kb = pk * VPW, gi = kb / GS;
      float xp[VPW], xs = 0.0f;
      for (int i = 0; i < VPW; ++i) { const float v = float(x[kb + i]); xs += v; xp[i] = v * (1.0f / float(P(1) << (BITS * i))); }
      for (int r = 0; r < R; ++r) {
        const P q = mlxserve_qpack<BITS>(w, rows[r] * KW, pk);
        float dq = 0.0f;
        for (int i = 0; i < VPW; ++i) dq += xp[i] * float(q & (MASK << (BITS * i)));
        acc[r] += float(sc[rows[r] * KG + gi]) * dq + float(bi[rows[r] * KG + gi]) * xs;
      }
    }
  }
  for (int r = 0; r < R; ++r) acc[r] = metal::simd_sum(acc[r]);
}

#ifndef DSV41_REUSE_AFFINE_SHARED
#define DSV41_REUSE_AFFINE_SHARED 1
#endif

// Make each packed weight and its affine parameters available to all tokens before advancing the lane.
template <int K, int L, typename X, typename S>
inline void dsv41_affine8_shared(const device uint32_t* w, const device S* sc, const device S* bi,
                                  thread const size_t (&rows)[2], const device X* x, uint lane,
                                  thread float (&acc)[2][L]) {
  constexpr int KW = K / 4, KG = K / 64, R = 2;
  for (int r = 0; r < R; ++r)
    for (int t = 0; t < L; ++t) acc[r][t] = 0.0f;
  for (int pk = int(lane); pk < KW; pk += 32) {
    const int kb = pk * 4, gi = kb / 64;
    uint q[R];
    float s[R], b[R];
    for (int r = 0; r < R; ++r) {
      q[r] = w[rows[r] * KW + size_t(pk)];
      s[r] = float(sc[rows[r] * KG + gi]);
      b[r] = float(bi[rows[r] * KG + gi]);
    }
    for (int t = 0; t < L; ++t) {
      const device X* xt = x + size_t(t) * K + kb;
      float xp[4], xs = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const float v = float(xt[i]);
        xs += v;
        xp[i] = v * (1.0f / float(uint(1) << (8 * i)));
      }
      for (int r = 0; r < R; ++r) {
        float dq = 0.0f;
        for (int i = 0; i < 4; ++i) dq += xp[i] * float(q[r] & (uint(0xff) << (8 * i)));
        acc[r][t] += s[r] * dq + b[r] * xs;
      }
    }
  }
  for (int r = 0; r < R; ++r)
    for (int t = 0; t < L; ++t) acc[r][t] = metal::simd_sum(acc[r][t]);
}
