// Shared-prefix Cascade Attention Pass 1 (zero-copy over strided slot0 prefix KV buffer).
// Flattens (slot, gqa_h, seq_idx) into fixed BQ=32 Q-tiles (8 simdgroups x 4 queries/sg)
// sharing each BK=32 tile of K_prefix/V_prefix loaded once into 16 KB threadgroup memory.
// Compiled with ensure_row_contiguous=false to read strided KVCache views with zero copy.
// Template params: T (bfloat/half), KV_BITS (0=dense, 8=affine8/g64), D (64), GQA (>=1).
// Inputs: q [N, Hq, S, D], k_p [1, Hk, >=P, stride_d], v_p [1, Hk, >=P, stride_d],
//         k_s, k_b, v_s, v_b (affine scales/biases when KV_BITS==8, dummy [1] when 0),
//         params [5] u32 = { P, N, S, NSPLIT, Hk }, scale_arr [1] f32.
// Outputs: part_m [Hk, Q_PER_HK, NSPLIT], part_l [Hk, Q_PER_HK, NSPLIT],
//          part_o [Hk, Q_PER_HK, NSPLIT, D] (all f32).

constexpr uint NSG = 8;
constexpr uint Q_PER_SG = 4;
constexpr uint BQ = NSG * Q_PER_SG; // 32
constexpr uint BK = 32;
constexpr uint VPL = D / 32; // 2 for D=64

uint q_tile = threadgroup_position_in_grid.x;
uint hk = threadgroup_position_in_grid.y;
uint sp = threadgroup_position_in_grid.z;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint tid = thread_position_in_threadgroup.x;

uint P = params[0];
uint N = params[1];
uint S = params[2];
uint NSPLIT = params[3];
uint Hk = params[4];
uint Hq = Hk * GQA;
uint Q_PER_HK = N * GQA * S;
float scale = scale_arr[0];

// Partition [0, P) across NSPLIT splits rounded up to multiples of BK.
uint blocks_total = (P + BK - 1u) / BK;
uint blocks_per_split = (blocks_total + NSPLIT - 1u) / NSPLIT;
uint k_start = sp * blocks_per_split * BK;
uint k_end = min(P, (sp + 1u) * blocks_per_split * BK);

uint q_base = q_tile * BQ + sg * Q_PER_SG;

// Empty split: emit safe sentinel (m=-1e30f, l=0.0f, o=0.0f) to avoid NaN in merge.
if (k_start >= k_end) {
    for (uint r = 0; r < Q_PER_SG; ++r) {
        uint qi = q_base + r;
        if (qi < Q_PER_HK) {
            size_t ml_idx = (size_t(hk) * Q_PER_HK + qi) * NSPLIT + sp;
            if (lane == 0) {
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
            size_t o_idx = ml_idx * D + lane * VPL;
            for (uint d = 0; d < VPL; ++d) part_o[o_idx + d] = 0.0f;
        }
    }
    return;
}

// Load 4 query rows per simdgroup into registers (pre-scaled by scale).
float q_reg[Q_PER_SG][VPL];
float o_reg[Q_PER_SG][VPL];
float m_reg[Q_PER_SG];
float l_reg[Q_PER_SG];
bool q_valid[Q_PER_SG];

for (uint r = 0; r < Q_PER_SG; ++r) {
    uint qi = q_base + r;
    q_valid[r] = (qi < Q_PER_HK);
    m_reg[r] = -INFINITY;
    l_reg[r] = 0.0f;
    for (uint d = 0; d < VPL; ++d) {
        q_reg[r][d] = 0.0f;
        o_reg[r][d] = 0.0f;
    }
    if (q_valid[r]) {
        uint slot = qi / (GQA * S);
        uint rem = qi - slot * (GQA * S);
        uint gh = rem / S;
        uint si = rem - gh * S;
        uint hq = hk * GQA + gh;
        long q_off = (long)slot * (long)q_strides[0] +
                     (long)hq * (long)q_strides[1] +
                     (long)si * (long)q_strides[2] +
                     (long)(lane * VPL) * (long)q_strides[3];
        for (uint d = 0; d < VPL; ++d) {
            q_reg[r][d] = float(q[q_off + (long)d * (long)q_strides[3]]) * scale;
        }
    }
}

threadgroup float sh_k[BK][D];
threadgroup float sh_v[BK][D];

long kp_h_base = (long)hk * (long)k_p_strides[1];
long vp_h_base = (long)hk * (long)v_p_strides[1];
long ks_h_base = 0;
long kb_h_base = 0;
long vs_h_base = 0;
long vb_h_base = 0;
if constexpr (KV_BITS == 8) {
    ks_h_base = (long)hk * (long)k_s_strides[1];
    kb_h_base = (long)hk * (long)k_b_strides[1];
    vs_h_base = (long)hk * (long)v_s_strides[1];
    vb_h_base = (long)hk * (long)v_b_strides[1];
}

for (uint k0 = k_start; k0 < k_end; k0 += BK) {
    uint tile_len = min(BK, k_end - k0);

    // Cooperative load of BK x D into threadgroup memory (256 threads, each loads BK*D/256 = 8 elements for D=64).
    if constexpr (KV_BITS == 0) {
        for (uint idx = tid; idx < BK * D; idx += 256u) {
            uint kk = idx / D;
            uint dd = idx - kk * D;
            if (kk < tile_len) {
                long kp_pos = kp_h_base + (long)(k0 + kk) * (long)k_p_strides[2] + (long)dd * (long)k_p_strides[3];
                long vp_pos = vp_h_base + (long)(k0 + kk) * (long)v_p_strides[2] + (long)dd * (long)v_p_strides[3];
                sh_k[kk][dd] = float(k_p[kp_pos]);
                sh_v[kk][dd] = float(v_p[vp_pos]);
            } else {
                sh_k[kk][dd] = 0.0f;
                sh_v[kk][dd] = 0.0f;
            }
        }
    } else {
        // 8-bit affine gs=64: D/4 = 16 uint32 words per row; 32 * 16 = 512 words -> 2 words per thread.
        constexpr uint WORDS_PER_ROW = D / 4;
        for (uint widx = tid; widx < BK * WORDS_PER_ROW; widx += 256u) {
            uint kk = widx / WORDS_PER_ROW;
            uint wi = widx - kk * WORDS_PER_ROW;
            uint dd = wi * 4u;
            if (kk < tile_len) {
                uint grp = dd >> 6;
                float ksc = float(k_s[ks_h_base + (long)(k0 + kk) * (long)k_s_strides[2] + (long)grp * (long)k_s_strides[3]]);
                float kbi = float(k_b[kb_h_base + (long)(k0 + kk) * (long)k_b_strides[2] + (long)grp * (long)k_b_strides[3]]);
                float vsc = float(v_s[vs_h_base + (long)(k0 + kk) * (long)v_s_strides[2] + (long)grp * (long)v_s_strides[3]]);
                float vbi = float(v_b[vb_h_base + (long)(k0 + kk) * (long)v_b_strides[2] + (long)grp * (long)v_b_strides[3]]);
                uint kw = k_p[kp_h_base + (long)(k0 + kk) * (long)k_p_strides[2] + (long)wi * (long)k_p_strides[3]];
                uint vw = v_p[vp_h_base + (long)(k0 + kk) * (long)v_p_strides[2] + (long)wi * (long)v_p_strides[3]];
                sh_k[kk][dd + 0u] = ksc * float((kw >> 0u) & 255u) + kbi;
                sh_k[kk][dd + 1u] = ksc * float((kw >> 8u) & 255u) + kbi;
                sh_k[kk][dd + 2u] = ksc * float((kw >> 16u) & 255u) + kbi;
                sh_k[kk][dd + 3u] = ksc * float((kw >> 24u) & 255u) + kbi;
                sh_v[kk][dd + 0u] = vsc * float((vw >> 0u) & 255u) + vbi;
                sh_v[kk][dd + 1u] = vsc * float((vw >> 8u) & 255u) + vbi;
                sh_v[kk][dd + 2u] = vsc * float((vw >> 16u) & 255u) + vbi;
                sh_v[kk][dd + 3u] = vsc * float((vw >> 24u) & 255u) + vbi;
            } else {
                sh_k[kk][dd + 0u] = 0.0f;
                sh_k[kk][dd + 1u] = 0.0f;
                sh_k[kk][dd + 2u] = 0.0f;
                sh_k[kk][dd + 3u] = 0.0f;
                sh_v[kk][dd + 0u] = 0.0f;
                sh_v[kk][dd + 1u] = 0.0f;
                sh_v[kk][dd + 2u] = 0.0f;
                sh_v[kk][dd + 3u] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Accumulate tile_len keys into this simdgroup's 4 queries.
    uint d_base = lane * VPL;
    for (uint kk = 0; kk < tile_len; ++kk) {
        float kv[VPL];
        float vv[VPL];
        for (uint d = 0; d < VPL; ++d) {
            kv[d] = sh_k[kk][d_base + d];
            vv[d] = sh_v[kk][d_base + d];
        }
        for (uint r = 0; r < Q_PER_SG; ++r) {
            float dot_part = 0.0f;
            for (uint d = 0; d < VPL; ++d) dot_part += q_reg[r][d] * kv[d];
            float score = simd_sum(dot_part);
            float m_new = (isnan(score) || isnan(m_reg[r])) ? NAN : max(m_reg[r], score);
            float alpha = (l_reg[r] > 0.0f) ? exp(m_reg[r] - m_new) : 0.0f;
            float p = exp(score - m_new);
            l_reg[r] = l_reg[r] * alpha + p;
            for (uint d = 0; d < VPL; ++d) {
                o_reg[r][d] = o_reg[r][d] * alpha + p * vv[d];
            }
            m_reg[r] = m_new;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint r = 0; r < Q_PER_SG; ++r) {
    uint qi = q_base + r;
    if (q_valid[r]) {
        size_t ml_idx = (size_t(hk) * Q_PER_HK + qi) * NSPLIT + sp;
        if (lane == 0) {
            part_m[ml_idx] = m_reg[r];
            part_l[ml_idx] = l_reg[r];
        }
        size_t o_idx = ml_idx * D + lane * VPL;
        for (uint d = 0; d < VPL; ++d) part_o[o_idx + d] = o_reg[r][d];
    }
}
