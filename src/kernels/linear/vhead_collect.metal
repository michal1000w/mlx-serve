// Stage 1b of exact progressive verify lm_head: reduce per-TG max lower bound into threshold thr[m]
// and deterministically compact surviving vocab row IDs (upper[m, r] >= thr[m]) into surv_ids[m, MAX_SURV]
// using a 256-thread simd/TG prefix sum (zero atomics, byte-identical across runs).
// Grid: (M * 256, 1, 1), TG: (256, 1, 1).

constexpr uint TG = 256;
constexpr uint NSG = TG / 32;
constexpr uint MAX_SURV = 2048;

uint m = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;

uint V = uint(upper_shape[1]);
uint num_tgs = uint(tg_max_lower_shape[1]);

threadgroup float sh_thr[NSG];
threadgroup uint sh_ovf[NSG];
threadgroup uint sh_sg_cnt[NSG];
threadgroup float sh_final_thr;
threadgroup uint sh_final_ovf;

// 1. Reduce per-TG max lower bound and overflow flags across num_tgs.
float local_max = -INFINITY;
uint local_ovf = 0u;
size_t tg_base = size_t(m) * num_tgs;
for (uint i = tid; i < num_tgs; i += TG) {
    float v = tg_max_lower[tg_base + i];
    local_ovf |= tg_ovf[tg_base + i];
    if (isnan(v)) local_ovf = 1u;
    if (v > local_max) local_max = v;
}
local_max = simd_max(local_max);
local_ovf = simd_or(local_ovf);
if (lane == 0) {
    sh_thr[sg] = local_max;
    sh_ovf[sg] = local_ovf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0) {
    float gmax = sh_thr[0];
    uint govf = sh_ovf[0];
    for (uint s = 1; s < NSG; ++s) {
        if (sh_thr[s] > gmax) gmax = sh_thr[s];
        govf |= sh_ovf[s];
    }
    if (!isfinite(gmax)) govf = 1u;
    sh_final_thr = gmax;
    sh_final_ovf = govf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

size_t s_base = size_t(m) * MAX_SURV;
if (sh_final_ovf != 0u) {
    for (uint i = tid; i < MAX_SURV; i += TG) surv_ids[s_base + i] = 0;
    if (tid == 0) {
        surv_cnt[m] = 0u;
        overflow[m] = 1u;
    }
    return;
}

// 2. Deterministic TG-wide prefix-sum compaction in ascending row order.
float thr = sh_final_thr;
size_t u_base = size_t(m) * V;
uint running_cnt = 0u;

for (uint base = 0u; base < V; base += TG) {
    uint r = base + tid;
    uint keep = (r < V && upper[u_base + r] >= thr) ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(keep);
    uint sg_sum = simd_sum(keep);
    if (lane == 0) sh_sg_cnt[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    uint chunk_sum = 0u;
    for (uint s = 0; s < NSG; ++s) {
        if (s < sg) tg_off += sh_sg_cnt[s];
        chunk_sum += sh_sg_cnt[s];
    }
    uint slot = running_cnt + tg_off + sg_off;
    if (keep != 0u && slot < MAX_SURV) {
        surv_ids[s_base + slot] = int(r);
    }
    running_cnt += chunk_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Zero unused tail slots so output bytes are 100% deterministic across runs.
uint valid_written = min(running_cnt, MAX_SURV);
for (uint i = valid_written + tid; i < MAX_SURV; i += TG) {
    surv_ids[s_base + i] = 0;
}

if (tid == 0) {
    if (running_cnt == 0u || running_cnt > MAX_SURV) {
        surv_cnt[m] = 0u;
        overflow[m] = 1u;
    } else {
        surv_cnt[m] = running_cnt;
        overflow[m] = 0u;
    }
}
