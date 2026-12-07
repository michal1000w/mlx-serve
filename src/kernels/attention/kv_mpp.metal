constexpr int MR = GQA * TQ;
constexpr int M = MPAD; // matmul2d wants rows in multiples of 8; pad rows carry zero queries
constexpr int N = 32;
constexpr int D = DK;
const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.z;
const uint nsplit = threadgroups_per_grid.z;
const int Tk = k_shape[2];
const float scale = scl[0];

threadgroup T tile[N * D];
threadgroup float scores[M * N];
threadgroup float probs[M * N];
threadgroup float rmax[M];
threadgroup float rsum[M];
threadgroup float pscale[M];

// Page rows -> tile: thread d copies element d of the page's 32 cache rows.
auto load = [&](const int tok0, const bool from_v) {
  for (int n = 0; n < N; ++n) {
    const long r = (long)min(tok0 + n, Tk - 1);
    tile[n * D + tid] = from_v ? v[(long)hkv * v_strides[1] + r * v_strides[2] + (long)tid * v_strides[3]]
                               : k[(long)hkv * k_strides[1] + r * k_strides[2] + (long)tid * k_strides[3]];
  }
};
qkv_mpp_pages<T, M, MR, TQ, D>(q, Tk, scale, tid, hkv, split, nsplit, tile, scores, probs, rmax, rsum, pscale, load,
                               m_out, l_out, o_out);
