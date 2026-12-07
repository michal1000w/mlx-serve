constexpr int MR = GQA;
constexpr int M = MPAD; // matmul2d wants rows in multiples of 8; pad rows carry zero queries
constexpr int N = 32;
constexpr int D = DK;
const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.z;
const uint nsplit = threadgroups_per_grid.z;
// The decode row's keys, as msv_qsa_dec_parts reads them: the first min(nb, KB) selected blocks of RATIO tokens,
// then the incomplete tail from nb * RATIO.
const int kL = k_shape[2];
const int nb = kL / RATIO;
const int sel_len = min(nb, KB) * RATIO;
const int tail_start = nb * RATIO;
const int Tk = sel_len + (kL - tail_start);
const float scale = scl[0];

threadgroup T tile[N * D];
threadgroup float scores[M * N];
threadgroup float probs[M * N];
threadgroup float rmax[M];
threadgroup float rsum[M];
threadgroup float pscale[M];
threadgroup int rows[N];

// Page rows -> tile: the page's 32 key positions are resolved once, then thread d copies element d of each row.
auto load = [&](const int tok0, const bool from_v) {
  if (!from_v && tid < uint(N)) {
    const int j = min(tok0 + int(tid), Tk - 1);
    rows[tid] = j < sel_len ? blocks[j / RATIO] * RATIO + j % RATIO : tail_start + (j - sel_len);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int n = 0; n < N; ++n) {
    const long r = (long)rows[n];
    tile[n * D + tid] = from_v ? v[(long)hkv * v_strides[1] + r * v_strides[2] + (long)tid * v_strides[3]]
                               : k[(long)hkv * k_strides[1] + r * k_strides[2] + (long)tid * k_strides[3]];
  }
};
qkv_mpp_pages<T, M, MR, 1, D>(q, Tk, scale, tid, hkv, split, nsplit, tile, scores, probs, rmax, rsum, pscale, load,
                              m_out, l_out, o_out);
