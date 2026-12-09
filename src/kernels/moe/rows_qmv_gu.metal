// Coalesced multi-row affine QMV fused Gate+Up+SwiGLU over sorted MoE tiles (BM=4, BN=16, BK=256).
// 4 simdgroups (128 threads): 4 output rows/SG x 8 k-lanes (32 aligned weights/lane). Fast for sparse batches (R <= 192).
// grid: (max_tiles * 128, N / 16, 1), threadgroup: (128, 1, 1).
const uint t_idx = threadgroup_position_in_grid.x;
if (t_idx >= tile_count[0]) return;

const uint row0 = tiles[t_idx * 4u];
const uint expert = tiles[t_idx * 4u + 1u];
const uint rows = tiles[t_idx * 4u + 2u];
const uint y_col = threadgroup_position_in_grid.y * 16u;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_local = lane >> 3;
const uint kl = lane & 7u;
const uint out_r = y_col + sg * 4u + n_local;

constexpr int BK = 256;
constexpr int64_t row_bytes = (int64_t(K) / 8) * BITS;
constexpr int64_t row_scales = K / GS;
constexpr int64_t bank_n = JOINED ? int64_t(2 * N) : int64_t(N);

const int64_t g_row = int64_t(expert) * bank_n + int64_t(out_r);
const int64_t u_row = JOINED
    ? (int64_t(expert) * bank_n + int64_t(N) + int64_t(out_r))
    : (int64_t(expert) * int64_t(N) + int64_t(out_r));

const device uchar* gwl = (const device uchar*)gw + g_row * row_bytes + kl * 4u * BITS;
const device T* gsl = gs + g_row * row_scales;
const device T* gbl = gb + g_row * row_scales;
const device uchar* uwl = (const device uchar*)uw + u_row * row_bytes + kl * 4u * BITS;
const device T* usl = us + u_row * row_scales;
const device T* ubl = ub + u_row * row_scales;

const uint lm = tid >> 5;
const uint lu = tid & 31u;
const uint l_kl = lu >> 2;
const uint l_g = (lu & 3u) * 2u;
const device T* x_load_base = lm < rows ? (x + int64_t(xrow[row0 + lm]) * K + lu * 8u) : nullptr;

// Stride 9 avoids 32-bank conflicts across the 8 k-lanes reading vec<T, 4> (8 bytes).
threadgroup vec<T, 4> Xs[4][8][9];

float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

for (int k = 0; k < K; k += BK) {
  const bool tail = (K % BK != 0) && (k + BK > K);
  if (x_load_base != nullptr && (!tail || lu < 16u)) {
    Xs[lm][l_kl][l_g] = *(const device vec<T, 4>*)(x_load_base + k);
    Xs[lm][l_kl][l_g + 1u] = *(const device vec<T, 4>*)(x_load_base + k + 4);
  } else {
    Xs[lm][l_kl][l_g] = vec<T, 4>(0);
    Xs[lm][l_kl][l_g + 1u] = vec<T, 4>(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!tail || kl < 4u) {
    float xsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (short m = 0; m < 4; m++) {
      #pragma clang loop unroll(full)
      for (short g = 0; g < 8; g++) {
        const float4 xv = float4(Xs[m][kl][g]);
        xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
    const bool x_bad = !metal::isfinite(xsum[0]) || !metal::isfinite(xsum[1]) || !metal::isfinite(xsum[2]) || !metal::isfinite(xsum[3]);
    const int64_t si = (k + int(kl) * 32) / GS;

    // Gate pass
    {
      uint w[BITS];
      msv_load_w32<BITS>(gwl + (k / 8) * BITS, w);
      const float sc = float(gsl[si]);
      const float raw_b = float(gbl[si]);
      const float bs = fma(-1024.0f, sc, raw_b);
      if (x_bad || metal::isinf(sc) || metal::isinf(raw_b) || metal::isinf(bs)) {
        for (short g = 0; g < 4; g++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(w, g, p);
          for (short i = 0; i < 4; i++) {
            const float q0 = float(p[i] & 0xffffu);
            const float q1 = float(p[i] >> 16);
            const float w0 = fma(q0, sc, raw_b);
            const float w1 = fma(q1, sc, raw_b);
            for (short m = 0; m < 4; m++) {
              ag[m] += w0 * float(Xs[m][kl][g][i]) + w1 * float(Xs[m][kl][4 + g][i]);
            }
          }
        }
      } else {
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short g = 0; g < 4; g++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(w, g, p);
          float4 qlo, qhi;
          #pragma clang loop unroll(full)
          for (short i = 0; i < 4; i++) {
            const half2 v = as_type<half2>(p[i] | 0x64006400u);
            qlo[i] = float(v.x);
            qhi[i] = float(v.y);
          }
          #pragma clang loop unroll(full)
          for (short m = 0; m < 4; m++) {
            const float4 xl = float4(Xs[m][kl][g]);
            const float4 xh = float4(Xs[m][kl][4 + g]);
            dot[m] = fma(qlo.x, xl.x, fma(qlo.y, xl.y, fma(qlo.z, xl.z, fma(qlo.w, xl.w, dot[m]))));
            dot[m] = fma(qhi.x, xh.x, fma(qhi.y, xh.y, fma(qhi.z, xh.z, fma(qhi.w, xh.w, dot[m]))));
          }
        }
        #pragma clang loop unroll(full)
        for (short m = 0; m < 4; m++) {
          ag[m] += fma(sc, dot[m], bs * xsum[m]);
        }
      }
    }

    // Up pass
    {
      uint w[BITS];
      msv_load_w32<BITS>(uwl + (k / 8) * BITS, w);
      const float sc = float(usl[si]);
      const float raw_b = float(ubl[si]);
      const float bs = fma(-1024.0f, sc, raw_b);
      if (x_bad || metal::isinf(sc) || metal::isinf(raw_b) || metal::isinf(bs)) {
        for (short g = 0; g < 4; g++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(w, g, p);
          for (short i = 0; i < 4; i++) {
            const float q0 = float(p[i] & 0xffffu);
            const float q1 = float(p[i] >> 16);
            const float w0 = fma(q0, sc, raw_b);
            const float w1 = fma(q1, sc, raw_b);
            for (short m = 0; m < 4; m++) {
              au[m] += w0 * float(Xs[m][kl][g][i]) + w1 * float(Xs[m][kl][4 + g][i]);
            }
          }
        }
      } else {
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short g = 0; g < 4; g++) {
          uint p[4];
          msv_unpack_4pairs<BITS>(w, g, p);
          float4 qlo, qhi;
          #pragma clang loop unroll(full)
          for (short i = 0; i < 4; i++) {
            const half2 v = as_type<half2>(p[i] | 0x64006400u);
            qlo[i] = float(v.x);
            qhi[i] = float(v.y);
          }
          #pragma clang loop unroll(full)
          for (short m = 0; m < 4; m++) {
            const float4 xl = float4(Xs[m][kl][g]);
            const float4 xh = float4(Xs[m][kl][4 + g]);
            dot[m] = fma(qlo.x, xl.x, fma(qlo.y, xl.y, fma(qlo.z, xl.z, fma(qlo.w, xl.w, dot[m]))));
            dot[m] = fma(qhi.x, xh.x, fma(qhi.y, xh.y, fma(qhi.z, xh.z, fma(qhi.w, xh.w, dot[m]))));
          }
        }
        #pragma clang loop unroll(full)
        for (short m = 0; m < 4; m++) {
          au[m] += fma(sc, dot[m], bs * xsum[m]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const float g_es = HAS_GSCALE ? float(gscale[expert]) : 1.0f;
const float u_es = HAS_USCALE ? float(uscale[expert]) : 1.0f;
const float lim = HAS_CLAMP ? lim_arr[0] : 0.0f;

#pragma clang loop unroll(full)
for (uint m = 0; m < 4u; m++) {
  float gv = ag[m];
  float uv = au[m];
  gv += simd_shuffle_xor(gv, 1u);
  gv += simd_shuffle_xor(gv, 2u);
  gv += simd_shuffle_xor(gv, 4u);
  uv += simd_shuffle_xor(uv, 1u);
  uv += simd_shuffle_xor(uv, 2u);
  uv += simd_shuffle_xor(uv, 4u);
  if (kl == 0u && m < rows) {
    if constexpr (HAS_GSCALE) gv *= g_es;
    if constexpr (HAS_USCALE) uv *= u_es;
    if constexpr (HAS_CLAMP) {
      if (gv > lim) gv = lim;
      if (uv > lim) uv = lim;
      else if (uv < -lim) uv = -lim;
    }
    float out_v = (gv / (1.0f + metal::precise::exp(-gv))) * uv;
    if constexpr (HAS_WTS) out_v *= float(wts[row0 + m]);
    y[int64_t(row0 + m) * N + int64_t(out_r)] = T(out_v);
  }
}
