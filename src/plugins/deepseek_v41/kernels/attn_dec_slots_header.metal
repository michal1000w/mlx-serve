#include <metal_simdgroup_matrix>

// Single-pass 16-head MQA FlashAttention decode over per-slot ring + optional compressed topk rows.
// 8 simdgroups (256 threads) split D into 8 x (D/8), keeping Q and O in registers and K in 8-row TG tiles (~13 KB).
// Inverse RoPE rotates each lane's contiguous (e0, e1) pair directly in registers without simd_shuffle_xor.

template <
    typename QT,
    typename KT,
    typename OT,
    int D,
    int H,
    int RD,
    int HAS_COMP,
    typename SinkP,
    typename MetaP,
    typename ScalP,
    typename PerP,
    typename TopkP>
inline void msv_dsv41_attn_slot(
    const device QT* q,
    const device KT* ring,
    const device KT* comp,
    TopkP topk,
    SinkP sink,
    MetaP meta,
    ScalP scal,
    PerP periods,
    device OT* out,
    threadgroup QT* Ks,
    threadgroup float* Sp,
    threadgroup QT* Ptg,
    threadgroup float* mx_tg,
    threadgroup float* den_tg,
    threadgroup float* corr_tg,
    threadgroup float* inv_tg,
    threadgroup uchar* valid_tg,
    uint s,
    uint h0,
    uint tid,
    uint sg,
    ushort lane) {
  static_assert(D >= 128 && (D % 128) == 0, "D must be a multiple of 128");
  constexpr int D_PER_SG = D / 8;
  constexpr int ND = D_PER_SG / 8;
  constexpr int D_PAD = D + 8;
  constexpr int V = D / 32;

  const int p0 = meta[s * 7u + 0u];
  const int window = meta[s * 7u + 1u];
  const int cap = meta[s * 7u + 2u];
  const int K_s = HAS_COMP ? meta[s * 7u + 3u] : 0;
  const int nc = HAS_COMP ? meta[s * 7u + 4u] : 0;
  const int row_g = meta[s * 7u + 5u];
  const int k_stride = HAS_COMP ? meta[s * 7u + 6u] : 0;

  const int lo = metal::max(0, p0 - window + 1);
  const int nw = p0 - lo + 1;
  const int total_k = nw + K_s;
  const float scale = scal[0];

  const device QT* q_ptr = q + (size_t(row_g) * uint(H) + h0) * uint(D) + sg * uint(D_PER_SG);
  metal::simdgroup_matrix<QT, 8, 8> Qm[2][ND];
  metal::simdgroup_float8x8 Om[2][ND];
  #pragma clang loop unroll(full)
  for (int d = 0; d < ND; ++d) {
    metal::simdgroup_load(Qm[0][d], q_ptr + uint(d * 8), ulong(D));
    metal::simdgroup_load(Qm[1][d], q_ptr + uint(8 * D + d * 8), ulong(D));
    Om[0][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    Om[1][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  if (tid < 16u) {
    mx_tg[tid] = -INFINITY;
    den_tg[tid] = 0.0f;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint kb = tid >> 5;
  const uint kc = (tid & 31u) * uint(V);

  for (int t0 = 0; t0 < total_k; t0 += 8) {
    const int t = t0 + int(kb);
    const device KT* row = nullptr;
    uchar live = 0u;
    if (t < nw) {
      row = ring + size_t((lo + t) % cap) * uint(D);
      live = 1u;
    } else if (HAS_COMP && t < total_k) {
      const int c = topk[size_t(row_g) * uint(k_stride) + uint(t - nw)];
      if (c >= 0 && c < nc) {
        row = comp + size_t(c) * uint(D);
        live = 1u;
      }
    }
    threadgroup QT* kd = Ks + kb * uint(D_PAD) + kc;
    if (live) {
      #pragma clang loop unroll(full)
      for (int v = 0; v < V; v += 4) {
        const metal::vec<KT, 4> kv = *(const device metal::vec<KT, 4>*)(row + kc + uint(v));
        *(threadgroup metal::vec<QT, 4>*)(kd + uint(v)) = metal::vec<QT, 4>(QT(kv[0]), QT(kv[1]), QT(kv[2]), QT(kv[3]));
      }
    } else {
      #pragma clang loop unroll(full)
      for (int v = 0; v < V; v += 4) {
        *(threadgroup metal::vec<QT, 4>*)(kd + uint(v)) = metal::vec<QT, 4>(0);
      }
    }
    if ((tid & 31u) == 0u) valid_tg[kb] = live;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    metal::simdgroup_float8x8 Sm0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 Sm1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (int d = 0; d < ND; ++d) {
      metal::simdgroup_matrix<QT, 8, 8> Km;
      metal::simdgroup_load(Km, Ks + sg * uint(D_PER_SG) + uint(d * 8), ulong(D_PAD), ulong2(0, 0), true);
      metal::simdgroup_multiply_accumulate(Sm0, Qm[0][d], Km, Sm0);
      metal::simdgroup_multiply_accumulate(Sm1, Qm[1][d], Km, Sm1);
    }
    metal::simdgroup_store(Sm0, Sp + sg * 128u, 8);
    metal::simdgroup_store(Sm1, Sp + sg * 128u + 64u, 8);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (tid < 16u) {
      float s8[8];
      float bmax = -INFINITY;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 8; ++k) {
        if (valid_tg[k]) {
          float sum = 0.0f;
          #pragma clang loop unroll(full)
          for (int g = 0; g < 8; ++g) sum += Sp[uint(g) * 128u + tid * 8u + uint(k)];
          s8[k] = sum * scale;
          bmax = metal::isnan(s8[k]) ? s8[k] : (metal::isnan(bmax) ? bmax : metal::max(bmax, s8[k]));
        } else {
          s8[k] = -INFINITY;
        }
      }
      const float old_mx = mx_tg[tid];
      const float nm = metal::isnan(bmax) ? bmax : (metal::isnan(old_mx) ? old_mx : metal::max(old_mx, bmax));
      const float corr = (old_mx == -INFINITY && nm == -INFINITY) ? 1.0f : metal::exp(old_mx - nm);
      float d_add = 0.0f;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 8; ++k) {
        const float p = valid_tg[k] ? metal::exp(s8[k] - nm) : 0.0f;
        d_add += p;
        Ptg[tid * 8u + uint(k)] = QT(p);
      }
      mx_tg[tid] = nm;
      den_tg[tid] = den_tg[tid] * corr + d_add;
      corr_tg[tid] = corr;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float c0 = corr_tg[fm];
    const float c1 = corr_tg[8 + fm];
    metal::simdgroup_matrix<QT, 8, 8> Pm0, Pm1;
    metal::simdgroup_load(Pm0, Ptg, 8);
    metal::simdgroup_load(Pm1, Ptg + 64, 8);
    #pragma clang loop unroll(full)
    for (int d = 0; d < ND; ++d) {
      Om[0][d].thread_elements()[0] *= c0;
      Om[0][d].thread_elements()[1] *= c0;
      Om[1][d].thread_elements()[0] *= c1;
      Om[1][d].thread_elements()[1] *= c1;
      metal::simdgroup_matrix<QT, 8, 8> Vm;
      metal::simdgroup_load(Vm, Ks + sg * uint(D_PER_SG) + uint(d * 8), ulong(D_PAD));
      metal::simdgroup_multiply_accumulate(Om[0][d], Pm0, Vm, Om[0][d]);
      metal::simdgroup_multiply_accumulate(Om[1][d], Pm1, Vm, Om[1][d]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  if (tid < 16u) {
    const float sk = sink[h0 + tid];
    const float m_row = mx_tg[tid];
    const float M = metal::isnan(m_row) ? m_row : (metal::isnan(sk) ? sk : metal::max(sk, m_row));
    const float w_o = den_tg[tid] > 0.0f ? metal::exp(m_row - M) : 0.0f;
    const float total = metal::exp(sk - M) + den_tg[tid] * w_o;
    inv_tg[tid] = w_o / total;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  const float inv0 = inv_tg[fm];
  const float inv1 = inv_tg[8 + fm];
  const size_t out_h0 = (size_t(s) * uint(H) + h0 + uint(fm)) * uint(D);
  const size_t out_h1 = (size_t(s) * uint(H) + h0 + 8u + uint(fm)) * uint(D);
  #pragma clang loop unroll(full)
  for (int d = 0; d < ND; ++d) {
    const int d_col = int(sg) * D_PER_SG + d * 8 + int(fn);
    OT e0_0 = OT(Om[0][d].thread_elements()[0] * inv0);
    OT e0_1 = OT(Om[0][d].thread_elements()[1] * inv0);
    OT e1_0 = OT(Om[1][d].thread_elements()[0] * inv1);
    OT e1_1 = OT(Om[1][d].thread_elements()[1] * inv1);
    if (RD > 0 && d_col >= D - RD) {
      const float theta = float(p0) * (1.0f / periods[(d_col - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float a0 = float(e0_0), b0 = float(e0_1);
      e0_0 = OT(a0 * cs - b0 * sn);
      e0_1 = OT(a0 * sn + b0 * cs);
      const float a1 = float(e1_0), b1 = float(e1_1);
      e1_0 = OT(a1 * cs - b1 * sn);
      e1_1 = OT(a1 * sn + b1 * cs);
    }
    out[out_h0 + uint(d_col)] = e0_0;
    out[out_h0 + uint(d_col + 1)] = e0_1;
    out[out_h1 + uint(d_col)] = e1_0;
    out[out_h1 + uint(d_col + 1)] = e1_1;
  }
}
