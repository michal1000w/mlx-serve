// Fused DFlash2 codebook edge dot + greedy path trace over pre-computed top-K candidates.
// 1 threadgroup of K * 32 threads (K simdgroups of 32 lanes, K <= 32):
//   For each block position t = 0..M-1:
//     1. Each simdgroup sg < K computes exact codebook edge dot against the chosen predecessor.
//     2. Emit greedy token id maximizing vals[t, j] + edge (NaNs lose to finite values;
//        ties break to lowest slot j; all-NaN falls back to slot 0).
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
threadgroup float sh_scores[32];
threadgroup int shared_prev;

for (uint t = 0; t < M; ++t) {
    if (sg < K) {
        int cand = cands[t * K + sg];
        int prev = (t == 0) ? anchor[0] : shared_prev;
        const auto pc = pred_cb + (size_t)prev * RANK;
        const auto scb = succ_cb + (size_t)cand * RANK;
        const auto hpt = hp + (size_t)t * RANK;
        float e_acc = 0.0f;
        for (uint d = lane; d < RANK; d += 32) {
            e_acc += float(pc[d]) * float(hpt[d]) * float(scb[d]);
        }
        float edge = simd_sum(e_acc);
        if (lane == 0) sh_scores[sg] = vals[t * K + sg] + edge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        uint win = 0;
        bool has_valid = false;
        float best = -INFINITY;
        for (uint j = 0; j < K; ++j) {
            float v = sh_scores[j];
            if (!isnan(v) && (!has_valid || v > best)) {
                best = v;
                win = j;
                has_valid = true;
            }
        }
        int tok = cands[t * K + win];
        out_ids[t] = tok;
        shared_prev = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
