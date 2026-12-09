#include <metal_simdgroup_matrix>

inline short2 hcs_mma_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2(fn, fm);
}

template <typename MT>
inline void hcs_mma(
    thread float2& d,
    thread const vec<MT, 2>& a,
    thread const vec<MT, 2>& b,
    thread const float2& c) {
  metal::simdgroup_float8x8 dm, cm;
  metal::simdgroup_matrix<MT, 8, 8> am, bm;
  reinterpret_cast<thread vec<MT, 2>&>(am.thread_elements()) = a;
  reinterpret_cast<thread vec<MT, 2>&>(bm.thread_elements()) = b;
  reinterpret_cast<thread float2&>(cm.thread_elements()) = c;
  metal::simdgroup_multiply_accumulate(dm, am, bm, cm);
  d = reinterpret_cast<thread float2&>(dm.thread_elements());
}

template <int BITS>
inline void hcs_load_w32(const device uchar* wt, thread uint* dst) {
  if constexpr (BITS % 4 == 0) {
    #pragma clang loop unroll(full)
    for (short l = 0; l < BITS; l += 4) {
      const uint4 v = *(const device uint4*)(wt + 4 * l);
      dst[l] = v.x;
      dst[l + 1] = v.y;
      dst[l + 2] = v.z;
      dst[l + 3] = v.w;
    }
  } else if constexpr (BITS % 2 == 0) {
    #pragma clang loop unroll(full)
    for (short l = 0; l < BITS; l += 2) {
      const uint2 v = *(const device uint2*)(wt + 4 * l);
      dst[l] = v.x;
      dst[l + 1] = v.y;
    }
  } else {
    #pragma clang loop unroll(full)
    for (short l = 0; l < BITS; l++) {
      dst[l] = ((const device uint*)wt)[l];
    }
  }
}

template <int BITS>
inline uint2 hcs_unpack_pair(const thread uint* w, short idx) {
  constexpr uint MASK = (1u << BITS) - 1u;
  if constexpr (BITS == 8) {
    const uint raw = w[idx >> 2] >> ((idx & 3) * 8);
    return uint2(raw & 0xffu, (raw >> 8) & 0xffu);
  } else if constexpr (BITS == 4) {
    const uint raw = w[idx >> 3] >> ((idx & 7) * 4);
    return uint2(raw & 0xfu, (raw >> 4) & 0xfu);
  } else if constexpr (BITS == 2) {
    const uint raw = w[idx >> 4] >> ((idx & 15) * 2);
    return uint2(raw & 0x3u, (raw >> 2) & 0x3u);
  } else {
    const short bit = idx * BITS;
    const short wd = bit >> 5;
    const short sh = bit & 31;
    uint raw = w[wd] >> sh;
    if (sh + 2 * BITS > 32) {
      raw |= w[wd + 1] << (32 - sh);
    }
    return uint2(raw & MASK, (raw >> BITS) & MASK);
  }
}
