// Zero-sync 1-TG-per-row merge of base top-32 draft candidates with dynamic context-ring logits.
// Inputs:
//   base_idx     [M, 32]       i32   local indices into base_id_map
//   base_val     [M, 32]       f32   base top-32 scores
//   base_id_map  [BASE_ROWS]   i32   local index -> global vocab ID
//   ctx_logits   [M, R]        T     context-ring logits (1 <= R <= 1024)
//   ctx_ids      [R]           i32   global vocab IDs of context-ring rows
//   ctx_suppress [R]           uint8 nonzero = masked out
// Output:
//   out_ids      [M, 32]       i32   top-32 global vocab IDs (NaNs lose; ties break to lowest ID)

constexpr uint K = 32;
constexpr uint TG = 256;
constexpr uint NSG = TG / 32;

uint m = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;

uint R = uint(ctx_logits_shape[1]);
uint base_rows = uint(base_id_map_shape[0]);

// IEEE-754 float -> order-preserving uint32 ordinal:
// 0 = masked / empty, 1 = NaN, [2..0xFFFFFFFF] = [-inf..+inf] (bit-shifted by +1? No: clamp NaN to 1, -inf to 2).
// Use 0 for masked/empty, 1 for NaN, and for finite/Inf f map via standard float-key shifted into [2..UINT_MAX]
// (clamping -0/+0 identically; -inf maps to 2, +inf maps to UINT_MAX).
auto to_ord = [](float v) -> uint {
    if (isnan(v)) return 1u;
    if (v == 0.0f) v = 0.0f; // unify -0.0f and +0.0f
    uint u = as_type<uint>(v);
    uint key = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    // Reserve 0 (empty) and 1 (NaN): shift keys [0..0xFFFFFFFF] -> [2..0xFFFFFFFF] saturating top 2 ULPs of +inf (which are NaNs anyway).
    return (key >= 0xFFFFFFFDu) ? 0xFFFFFFFFu : (key + 2u);
};

threadgroup uint sh_ord[64];
threadgroup int sh_id[64];
threadgroup uint sg_best_ord[NSG];
threadgroup int sg_best_id[NSG];
threadgroup uint sg_best_slot[NSG];
threadgroup uint sh_win_slot;
threadgroup uint sh_done;

// 1. Load 32 base candidates into sh_ord[0..31], sh_id[0..31].
if (tid < K) {
    int li = base_idx[size_t(m) * K + tid];
    int gid = (li >= 0 && uint(li) < base_rows) ? base_id_map[li] : 0x7FFFFFFF;
    float v = base_val[size_t(m) * K + tid];
    sh_ord[tid] = (li >= 0 && uint(li) < base_rows) ? to_ord(v) : 0u;
    sh_id[tid] = gid;
}
if (tid == 0) sh_done = 0u;

// 2. Load up to 4 context-ring elements per thread into registers (supports R <= 1024).
uint reg_ord[4];
int reg_id[4];
for (uint c = 0; c < 4; ++c) {
    uint j = tid + c * TG;
    if (j < R && ctx_suppress[j] == 0) {
        float v = float(ctx_logits[size_t(m) * R + j]);
        reg_ord[c] = to_ord(v);
        reg_id[c] = ctx_ids[j];
    } else {
        reg_ord[c] = 0u;
        reg_id[c] = 0x7FFFFFFF;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Compute the weakest (minimum) base entry so ctx extraction can exit early once no ctx row can beat it.
threadgroup uint sh_min_ord;
threadgroup int sh_min_id;
if (sg == 0) {
    uint o = sh_ord[lane];
    int id = sh_id[lane];
    for (uint off = 16; off > 0; off >>= 1) {
        uint oo = simd_shuffle_down(o, off);
        int oi = simd_shuffle_down(id, off);
        if (oo < o || (oo == o && oi > id)) {
            o = oo;
            id = oi;
        }
    }
    if (lane == 0) {
        sh_min_ord = o;
        sh_min_id = id;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 3. Extract up to min(K, R) best context-ring rows that beat the weakest base candidate.
uint n_added = 0;
uint max_rounds = (R < K) ? R : K;
for (uint round = 0; round < max_rounds; ++round) {
    uint best_o = 0u;
    int best_id = 0x7FFFFFFF;
    uint best_slot = 0xFFFFFFFFu;
    for (uint c = 0; c < 4; ++c) {
        uint o = reg_ord[c];
        int id = reg_id[c];
        if (o > best_o || (o == best_o && o != 0u && id < best_id)) {
            best_o = o;
            best_id = id;
            best_slot = tid + c * TG;
        }
    }
    // Simdgroup reduce.
    for (uint off = 16; off > 0; off >>= 1) {
        uint oo = simd_shuffle_down(best_o, off);
        int oi = simd_shuffle_down(best_id, off);
        uint os = simd_shuffle_down(best_slot, off);
        if (oo > best_o || (oo == best_o && oo != 0u && oi < best_id)) {
            best_o = oo;
            best_id = oi;
            best_slot = os;
        }
    }
    if (lane == 0) {
        sg_best_ord[sg] = best_o;
        sg_best_id[sg] = best_id;
        sg_best_slot[sg] = best_slot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint go = 0u;
        int gid = 0x7FFFFFFF;
        uint gslot = 0xFFFFFFFFu;
        for (uint s = 0; s < NSG; ++s) {
            uint oo = sg_best_ord[s];
            int oi = sg_best_id[s];
            if (oo > go || (oo == go && oo != 0u && oi < gid)) {
                go = oo;
                gid = oi;
                gslot = sg_best_slot[s];
            }
        }
        bool beats_min = (go > sh_min_ord) || (go == sh_min_ord && go != 0u && gid < sh_min_id);
        if (go == 0u || !beats_min) {
            sh_done = 1u;
            sh_win_slot = 0xFFFFFFFFu;
        } else {
            sh_ord[K + n_added] = go;
            sh_id[K + n_added] = gid;
            sh_win_slot = gslot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh_done != 0u) break;
    uint ws = sh_win_slot;
    for (uint c = 0; c < 4; ++c) {
        if (tid + c * TG == ws) {
            reg_ord[c] = 0u;
            reg_id[c] = 0x7FFFFFFF;
        }
    }
    n_added += 1;
}

// 4. Select exact top-32 out of total = K + n_added (<= 64) in simdgroup 0 (deduplicating any duplicate global IDs).
uint total = K + n_added;
if (sg == 0) {
    uint o0 = (lane < total) ? sh_ord[lane] : 0u;
    int id0 = (lane < total) ? sh_id[lane] : 0x7FFFFFFF;
    uint o1 = (lane + 32 < total) ? sh_ord[lane + 32] : 0u;
    int id1 = (lane + 32 < total) ? sh_id[lane + 32] : 0x7FFFFFFF;

    for (uint out_k = 0; out_k < K; ++out_k) {
        uint lo = o0;
        int lid = id0;
        uint lpick = lane;
        if (o1 > lo || (o1 == lo && o1 != 0u && id1 < lid)) {
            lo = o1;
            lid = id1;
            lpick = lane + 32;
        }
        for (uint off = 16; off > 0; off >>= 1) {
            uint oo = simd_shuffle_down(lo, off);
            int oi = simd_shuffle_down(lid, off);
            uint op = simd_shuffle_down(lpick, off);
            if (oo > lo || (oo == lo && oo != 0u && oi < lid)) {
                lo = oo;
                lid = oi;
                lpick = op;
            }
        }
        int win_id = simd_broadcast(lid, 0);
        uint win_pick = simd_broadcast(lpick, 0);
        if (lane == 0) {
            out_ids[size_t(m) * K + out_k] = win_id;
        }
        // Clear winning slot and any duplicate with the same global ID.
        if (lane == win_pick || id0 == win_id) {
            o0 = 0u;
            id0 = 0x7FFFFFFF;
        }
        if (lane + 32 == win_pick || id1 == win_id) {
            o1 = 0u;
            id1 = 0x7FFFFFFF;
        }
    }
}
