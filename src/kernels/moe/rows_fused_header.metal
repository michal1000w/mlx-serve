#include <metal_simdgroup_matrix>

// Register-direct affine QMV-MMA primitives for sorted MoE tiles (BM in {8, 16}, BK = 128, zero TG staging of X/W).
// Each lane loads 32 aligned weights (one quant group for GS in {32,64,128}) and feeds simdgroup_matrix directly.

inline short2 msv_mma_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2(fn, fm);
}

template <typename MT>
inline void msv_mma(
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
inline void msv_load_w32(const device uchar* wt, thread uint* dst) {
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
inline void msv_unpack_4pairs(const thread uint* w, short g, thread uint* p) {
  constexpr uint MASK = (1u << BITS) - 1u;
  if constexpr (BITS == 2) {
    const uint lo = (w[0] >> (8 * g)) & 0xffu;
    const uint hi = (w[1] >> (8 * g)) & 0xffu;
    const uint q = lo | (hi << 16);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      p[i] = (q >> (2 * i)) & 0x00030003u;
    }
  } else if constexpr (BITS == 3) {
    uint lo, hi;
    if (g == 0) {
      lo = w[0];
      hi = w[1] >> 16;
    } else if (g == 1) {
      lo = w[0] >> 12;
      hi = (w[1] >> 28) | (w[2] << 4);
    } else if (g == 2) {
      lo = (w[0] >> 24) | (w[1] << 8);
      hi = w[2] >> 8;
    } else {
      lo = w[1] >> 4;
      hi = w[2] >> 20;
    }
    const uint q = (lo & 0x0fffu) | ((hi & 0x0fffu) << 16);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      p[i] = (q >> (3 * i)) & 0x00070007u;
    }
  } else if constexpr (BITS == 4) {
    const uint lo = w[g / 2];
    const uint hi = w[2 + g / 2];
    const uint q = (g % 2) == 0 ? (lo & 0xffffu) | (hi << 16)
                                : (lo >> 16) | (hi & 0xffff0000u);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      p[i] = (q >> (4 * i)) & 0x000f000fu;
    }
  } else if constexpr (BITS == 8) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      p[i] = ((w[g] >> (8 * i)) & 0xffu) | (((w[4 + g] >> (8 * i)) & 0xffu) << 16);
    }
  } else {
    uint q[2];
    #pragma clang loop unroll(full)
    for (short h = 0; h < 2; h++) {
      const short bit = (16 * h + 4 * g) * BITS;
      const short word = bit / 32;
      const short shift = bit % 32;
      q[h] = w[word] >> shift;
      if (shift + 4 * BITS > 32) {
        q[h] |= w[word + 1] << (32 - shift);
      }
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      p[i] = ((q[0] >> (BITS * i)) & MASK) | (((q[1] >> (BITS * i)) & MASK) << 16);
    }
  }
}

template <
    typename T,
    int BITS,
    int GS,
    int K,
    int N,
    int WK,
    int TN,
    int TM,
    int JOINED,
    int HAS_CLAMP,
    int HAS_WTS,
    int HAS_GSCALE,
    int HAS_USCALE,
    typename XrowP,
    typename WtsP,
    typename GsP,
    typename UsP,
    typename LimP>
inline void msv_rows_fused_gu_impl(
    const device T* x,
    const device uint* gw,
    const device T* gs,
    const device T* gb,
    const device uint* uw,
    const device T* us,
    const device T* ub,
    XrowP xrow,
    WtsP wts,
    GsP gscale,
    UsP uscale,
    LimP lim_arr,
    device T* y,
    threadgroup float* Ps,
    uint row0,
    uint expert,
    uint rows,
    uint y_col,
    uint sg,
    ushort lane) {
  constexpr int BK = 128;
  constexpr int64_t row_bytes = (int64_t(K) / 8) * BITS;
  constexpr int64_t row_scales = K / GS;
  constexpr int64_t bank_n = JOINED ? int64_t(2 * N) : int64_t(N);

  const short2 coord = msv_mma_coord(lane);
  const short fn = coord.x;
  const short fm = coord.y;

  const int64_t g_row0 = int64_t(expert) * bank_n + int64_t(y_col) + fm;
  const int64_t u_row0 = JOINED
      ? (int64_t(expert) * bank_n + int64_t(N) + int64_t(y_col) + fm)
      : (int64_t(expert) * int64_t(N) + int64_t(y_col) + fm);

  const device uchar* gwl = (const device uchar*)gw + g_row0 * row_bytes + 2 * fn * BITS;
  const device T* gsl = gs + g_row0 * row_scales + (16 * fn) / GS;
  const device T* gbl = gb + g_row0 * row_scales + (16 * fn) / GS;
  const device uchar* uwl = (const device uchar*)uw + u_row0 * row_bytes + 2 * fn * BITS;
  const device T* usl = us + u_row0 * row_scales + (16 * fn) / GS;
  const device T* ubl = ub + u_row0 * row_scales + (16 * fn) / GS;

  bool x_live[TM][2];
  const device T* x_ptrs[TM][2];
  float2 Cg[TN][TM];
  float2 Cu[TN][TM];
  #pragma clang loop unroll(full)
  for (short mt = 0; mt < TM; mt++) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; j++) {
      const uint r = uint(8 * mt + fn + j);
      x_live[mt][j] = r < rows;
      const uint src_r = x_live[mt][j] ? xrow[row0 + r] : 0u;
      x_ptrs[mt][j] = x + int64_t(src_r) * K + 16 * fm;
    }
    #pragma clang loop unroll(full)
    for (short t = 0; t < TN; t++) {
      Cg[t][mt] = float2(0.0f);
      Cu[t][mt] = float2(0.0f);
    }
  }

  for (int k = int(sg) * BK; k < K; k += WK * BK) {
    vec<T, 4> xs[TM][2][4];
    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; mt++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 2; j++) {
        const device T* xr = x_ptrs[mt][j] + k;
        #pragma clang loop unroll(full)
        for (short h = 0; h < 4; h++) {
          xs[mt][j][h] = x_live[mt][j] ? *(const device vec<T, 4>*)(xr + 4 * h) : vec<T, 4>(0);
        }
      }
    }

    // Gate pass
    {
      uint ws[TN][BITS];
      float sc[TN];
      float bs[TN];
      #pragma clang loop unroll(full)
      for (short t = 0; t < TN; t++) {
        msv_load_w32<BITS>(gwl + 8 * t * row_bytes + (k / 8) * BITS, ws[t]);
        const int64_t si = 8 * t * row_scales + k / GS;
        sc[t] = float(gsl[si]);
        bs[t] = float(gbl[si]);
      }
      #pragma clang loop unroll(full)
      for (short g = 0; g < 4; g++) {
        vec<T, 2> b[4][TM];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; mt++) {
            b[i][mt] = vec<T, 2>(xs[mt][0][g][i], xs[mt][1][g][i]);
          }
        }
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; t++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(ws[t], g, p);
          #pragma clang loop unroll(full)
          for (short i = 0; i < 4; i++) {
            const half2 v = as_type<half2>(p[i] | 0x64006400u) - half2(1024.0h);
            const vec<T, 2> a(T(fma(float(v.x), sc[t], bs[t])), T(fma(float(v.y), sc[t], bs[t])));
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; mt++) {
              msv_mma<T>(Cg[t][mt], a, b[i][mt], Cg[t][mt]);
            }
          }
        }
      }
    }

    // Up pass (reuses xs already in registers)
    {
      uint ws[TN][BITS];
      float sc[TN];
      float bs[TN];
      #pragma clang loop unroll(full)
      for (short t = 0; t < TN; t++) {
        msv_load_w32<BITS>(uwl + 8 * t * row_bytes + (k / 8) * BITS, ws[t]);
        const int64_t si = 8 * t * row_scales + k / GS;
        sc[t] = float(usl[si]);
        bs[t] = float(ubl[si]);
      }
      #pragma clang loop unroll(full)
      for (short g = 0; g < 4; g++) {
        vec<T, 2> b[4][TM];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; mt++) {
            b[i][mt] = vec<T, 2>(xs[mt][0][g][i], xs[mt][1][g][i]);
          }
        }
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; t++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(ws[t], g, p);
          #pragma clang loop unroll(full)
          for (short i = 0; i < 4; i++) {
            const half2 v = as_type<half2>(p[i] | 0x64006400u) - half2(1024.0h);
            const vec<T, 2> a(T(fma(float(v.x), sc[t], bs[t])), T(fma(float(v.y), sc[t], bs[t])));
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; mt++) {
              msv_mma<T>(Cu[t][mt], a, b[i][mt], Cu[t][mt]);
            }
          }
        }
      }
    }
  }

  constexpr int tile_elems = 2 * TN * TM * 2;
  if constexpr (WK > 1) {
    if (sg > 0u) {
      threadgroup float* p = Ps + (sg - 1u) * tile_elems * 32 + lane;
      #pragma clang loop unroll(full)
      for (short t = 0; t < TN; t++) {
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; mt++) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; j++) {
            p[((t * TM + mt) * 2 + j) * 32] = Cg[t][mt][j];
            p[((TN * TM + t * TM + mt) * 2 + j) * 32] = Cu[t][mt][j];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg == 0u) {
    if constexpr (WK > 1) {
      for (int s = 0; s < WK - 1; s++) {
        const threadgroup float* p = Ps + s * tile_elems * 32 + lane;
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; t++) {
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; mt++) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; j++) {
              Cg[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
              Cu[t][mt][j] += p[((TN * TM + t * TM + mt) * 2 + j) * 32];
            }
          }
        }
      }
    }

    const float g_es = HAS_GSCALE ? float(gscale[expert]) : 1.0f;
    const float u_es = HAS_USCALE ? float(uscale[expert]) : 1.0f;
    const float lim = HAS_CLAMP ? lim_arr[0] : 0.0f;

    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; mt++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 2; j++) {
        if (x_live[mt][j]) {
          const uint r = row0 + uint(8 * mt + fn + j);
          const float rw = HAS_WTS ? float(wts[r]) : 1.0f;
          device T* yr = y + int64_t(r) * N + int64_t(y_col) + fm;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; t++) {
            float g = Cg[t][mt][j];
            float u = Cu[t][mt][j];
            if (HAS_GSCALE) g *= g_es;
            if (HAS_USCALE) u *= u_es;
            if (HAS_CLAMP) {
              if (g > lim) g = lim;
              if (u > lim) u = lim;
              else if (u < -lim) u = -lim;
            }
            float act = (g / (1.0f + metal::precise::exp(-g))) * u;
            if (HAS_WTS) act *= rw;
            yr[8 * t] = T(act);
          }
        }
      }
    }
  }
}

template <
    typename T,
    int BITS,
    int GS,
    int K,
    int N,
    int WK,
    int TN,
    int TM>
inline void msv_rows_fused_dn_impl(
    const device T* x,
    const device uint* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    threadgroup float* Ps,
    uint row0,
    uint expert,
    uint rows,
    uint y_col,
    uint sg,
    ushort lane) {
  constexpr int BK = 128;
  constexpr int64_t row_bytes = (int64_t(K) / 8) * BITS;
  constexpr int64_t row_scales = K / GS;

  const short2 coord = msv_mma_coord(lane);
  const short fn = coord.x;
  const short fm = coord.y;

  const int64_t w_row0 = int64_t(expert) * int64_t(N) + int64_t(y_col) + fm;
  const device uchar* wl = (const device uchar*)w + w_row0 * row_bytes + 2 * fn * BITS;
  const device T* sl = scales + w_row0 * row_scales + (16 * fn) / GS;
  const device T* bl = biases + w_row0 * row_scales + (16 * fn) / GS;

  bool x_live[TM][2];
  const device T* x_ptrs[TM][2];
  float2 C[TN][TM];
  #pragma clang loop unroll(full)
  for (short mt = 0; mt < TM; mt++) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; j++) {
      const uint r = uint(8 * mt + fn + j);
      x_live[mt][j] = r < rows;
      x_ptrs[mt][j] = x + int64_t(row0 + (x_live[mt][j] ? r : 0u)) * K + 16 * fm;
    }
    #pragma clang loop unroll(full)
    for (short t = 0; t < TN; t++) {
      C[t][mt] = float2(0.0f);
    }
  }

  for (int k = int(sg) * BK; k < K; k += WK * BK) {
    vec<T, 4> xs[TM][2][4];
    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; mt++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 2; j++) {
        const device T* xr = x_ptrs[mt][j] + k;
        #pragma clang loop unroll(full)
        for (short h = 0; h < 4; h++) {
          xs[mt][j][h] = x_live[mt][j] ? *(const device vec<T, 4>*)(xr + 4 * h) : vec<T, 4>(0);
        }
      }
    }
    uint ws[TN][BITS];
    float sc[TN];
    float bs[TN];
    #pragma clang loop unroll(full)
    for (short t = 0; t < TN; t++) {
      msv_load_w32<BITS>(wl + 8 * t * row_bytes + (k / 8) * BITS, ws[t]);
      const int64_t si = 8 * t * row_scales + k / GS;
      sc[t] = float(sl[si]);
      bs[t] = float(bl[si]);
    }
    #pragma clang loop unroll(full)
    for (short g = 0; g < 4; g++) {
      vec<T, 2> b[4][TM];
      #pragma clang loop unroll(full)
      for (short i = 0; i < 4; i++) {
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; mt++) {
          b[i][mt] = vec<T, 2>(xs[mt][0][g][i], xs[mt][1][g][i]);
        }
      }
      #pragma clang loop unroll(full)
      for (short t = 0; t < TN; t++) {
        uint p[4];
        msv_unpack_4pairs<BITS>(ws[t], g, p);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
          const half2 v = as_type<half2>(p[i] | 0x64006400u) - half2(1024.0h);
          const vec<T, 2> a(T(fma(float(v.x), sc[t], bs[t])), T(fma(float(v.y), sc[t], bs[t])));
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; mt++) {
            msv_mma<T>(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }

  constexpr int tile_elems = TN * TM * 2;
  if constexpr (WK > 1) {
    if (sg > 0u) {
      threadgroup float* p = Ps + (sg - 1u) * tile_elems * 32 + lane;
      #pragma clang loop unroll(full)
      for (short t = 0; t < TN; t++) {
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; mt++) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 2; j++) {
            p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg == 0u) {
    if constexpr (WK > 1) {
      for (int s = 0; s < WK - 1; s++) {
        const threadgroup float* p = Ps + s * tile_elems * 32 + lane;
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; t++) {
          #pragma clang loop unroll(full)
          for (short mt = 0; mt < TM; mt++) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; j++) {
              C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
            }
          }
        }
      }
    }
    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; mt++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 2; j++) {
        if (x_live[mt][j]) {
          device T* yr = y + int64_t(row0 + uint(8 * mt + fn + j)) * N + int64_t(y_col) + fm;
          #pragma clang loop unroll(full)
          for (short t = 0; t < TN; t++) {
            yr[8 * t] = T(C[t][mt][j]);
          }
        }
      }
    }
  }
}
