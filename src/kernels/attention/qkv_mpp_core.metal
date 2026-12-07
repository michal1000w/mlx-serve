// The matmul2d few-row attention page loop shared by msv_qkv_mpp (packed KV) and msv_kv_mpp (bf16/f16 KV): one
// threadgroup (256 threads, 8 simdgroups) per (kv head, split) walks 32-key pages. `load(tok0, from_v)` fills `tile`
// with page rows tok0.. of K or V as T (rows past Tk repeat the last row; their scores are masked). Output is the
// (m, l, unnormalized O) partial per padded query row of this split.
template <typename T, int M, int MR, int TQ, int D, typename Load>
inline void qkv_mpp_pages(
    const device T* q, const int Tk, const float scale, const uint tid, const uint hkv, const uint split,
    const uint nsplit, threadgroup T* tile, threadgroup float* scores, threadgroup float* probs,
    threadgroup float* rmax, threadgroup float* rsum, threadgroup float* pscale, Load load,
    device float* m_out, device float* l_out, device float* o_out) {
  using namespace mpp::tensor_ops;
  constexpr int N = 32;
  const int pages = (Tk + N - 1) / N;
  const int per = (pages + int(nsplit) - 1) / int(nsplit);
  const int pb = int(split) * per;
  const int pe = min(pages, pb + per);

  if (tid < uint(M)) { rmax[tid] = -INFINITY; rsum[tid] = 0.0f; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;
  auto qt = tensor((device T*)q + (long)hkv * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto tt = tensor(tile, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto st = tensor(scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto t0 = tt.template slice<D, N>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(t0), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (running.is_valid_element(i)) running[i] = 0.0f;

  for (int page = pb; page < pe; ++page) {
    const int tok0 = page * N;
    load(tok0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto page_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(t0), float>();
    qk.run(q0, t0, page_scores);
    page_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(M)) {
      const int m = int(tid);
      const int lim = m < MR ? Tk - TQ + 1 + (m % TQ) : Tk;
      float lmax = -INFINITY;
      for (int n = 0; n < N; ++n)
        if (tok0 + n < lim) lmax = max(lmax, scores[m * N + n] * scale);
      const float prev = rmax[m];
      const float next = max(prev, lmax);
      float lsum = 0.0f;
      for (int n = 0; n < N; ++n) {
        const float pr = (tok0 + n < lim) ? metal::exp(scores[m * N + n] * scale - next) : 0.0f;
        probs[m * N + n] = pr;
        lsum += pr;
      }
      const float sc = (next == -INFINITY || next == prev) ? 1.0f : metal::exp(prev - next);
      pscale[m] = sc;
      rsum[m] = rsum[m] * sc + lsum;
      rmax[m] = next;
    }
    load(tok0, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      if (!running.is_valid_element(i)) continue;
      const auto c = running.get_multidimensional_index(i);
      running[i] *= pscale[c[1]];
    }
    pv.run(p0, t0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const long slot = (long)hkv * nsplit + split;
  auto target = tensor(o_out + slot * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(target.template slice<D, M>(0, 0));
  if (tid < uint(M)) {
    m_out[slot * M + tid] = max(rmax[tid], -1e30f);
    l_out[slot * M + tid] = rsum[tid];
  }
}
