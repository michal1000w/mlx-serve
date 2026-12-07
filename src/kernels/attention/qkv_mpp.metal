constexpr int VPW = 32 / BITS;
constexpr int MR = GQA * TQ;
constexpr int M = MPAD; // matmul2d wants rows in multiples of 8; pad rows carry zero queries
constexpr int N = 32;
constexpr int D = DK;
constexpr int NG = DK / GS; // N * NG dequant threads must fit the 256-thread group
const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.z;
const uint nsplit = threadgroups_per_grid.z;
const int Tk = tk[0];
const float scale = scl[0];
const uint mask_bits = (1u << BITS) - 1u;

threadgroup T tile[N * D];
threadgroup float scores[M * N];
threadgroup float probs[M * N];
threadgroup float rmax[M];
threadgroup float rsum[M];
threadgroup float pscale[M];

// Page rows -> tile: thread d dequantizes element d of the page's 32 rows.
auto load = [&](const int tok0, const bool from_v) {
  if (tid < uint(N * NG)) {
    const int n = int(tid) / NG;
    const int g = int(tid) % NG;
    const long r = (long)min(tok0 + n, Tk - 1);
    const float sj = from_v ? float(vsc[(long)hkv * vsc_strides[1] + r * vsc_strides[2] + g])
                            : float(ksc[(long)hkv * ksc_strides[1] + r * ksc_strides[2] + g]);
    const float bj = from_v ? float(vbi[(long)hkv * vbi_strides[1] + r * vbi_strides[2] + g])
                            : float(kbi[(long)hkv * kbi_strides[1] + r * kbi_strides[2] + g]);
    const long wb = from_v ? (long)hkv * vq_strides[1] + r * vq_strides[2] + (g * GS) / VPW
                           : (long)hkv * kq_strides[1] + r * kq_strides[2] + (g * GS) / VPW;
    for (int wi = 0; wi < GS / VPW; ++wi) {
      const uint w = from_v ? uint(vq[wb + wi]) : uint(kq[wb + wi]);
      for (int u = 0; u < VPW; ++u)
        tile[n * D + g * GS + wi * VPW + u] = T(float((w >> (u * BITS)) & mask_bits) * sj + bj);
    }
  }
};
qkv_mpp_pages<T, M, MR, TQ, D>(q, Tk, scale, tid, hkv, split, nsplit, tile, scores, probs, rmax, rsum, pscale, load,
                               m_out, l_out, o_out);
