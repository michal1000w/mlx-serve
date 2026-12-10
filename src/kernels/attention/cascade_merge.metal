// Shared-prefix Cascade Attention Pass 2: exact FP32 online log-sum-exp merge of NSPLIT prefix
// partials with each slot's short causal suffix [P .. lens[slot]) -> final output [N, Hq, S, D].
// 1 simdgroup (32 lanes) per (slot, hq, si), TG=128 (4 simdgroups, 0 bytes TG mem, M1/M2=1024).
// Template params: T (bfloat/half), D (64), GQA (>=1).
// Inputs: q [N, Hq, S, D], part_m [Hk, Q_PER_HK, NSPLIT], part_l [Hk, Q_PER_HK, NSPLIT],
//         part_o [Hk, Q_PER_HK, NSPLIT, D], k_suf [N, Hk, MAX_SUF, D], v_suf [N, Hk, MAX_SUF, D],
//         suf_lens [N] u32, params [5] u32 = { N, S, MAX_SUF, NSPLIT, Hk }, scale_arr [1] f32.
// Output: out [N, Hq, S, D] (T).

constexpr uint NSG = 4;
constexpr uint VPL = D / 32; // 2 for D=64

uint tg_id = threadgroup_position_in_grid.x;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

uint N = params[0];
uint S = params[1];
uint MAX_SUF = params[2];
uint NSPLIT = params[3];
uint Hk = params[4];
uint Hq = Hk * GQA;
uint Q_PER_HK = N * GQA * S;
uint TOTAL_Q = N * Hq * S;
float scale = scale_arr[0];

uint flat_q = tg_id * NSG + sg;
if (flat_q >= TOTAL_Q) return;

uint slot = flat_q / (Hq * S);
uint rem = flat_q - slot * (Hq * S);
uint hq = rem / S;
uint si = rem - hq * S;
uint hk = hq / GQA;
uint gh = hq - hk * GQA;
uint qi = (slot * GQA + gh) * S + si;

// 1. Reduce NSPLIT prefix partials via exact FP32 online log-sum-exp.
float m_acc = -INFINITY;
float l_acc = 0.0f;
float o_acc[VPL];
for (uint d = 0; d < VPL; ++d) o_acc[d] = 0.0f;

size_t ml_base = (size_t(hk) * Q_PER_HK + qi) * NSPLIT;
for (uint sp = 0; sp < NSPLIT; ++sp) {
    float pl = part_l[ml_base + sp];
    if (pl == 0.0f) continue;
    float pm = part_m[ml_base + sp];
    float m_new = (isnan(m_acc) || isnan(pm)) ? NAN : max(m_acc, pm);
    float a_old = (l_acc > 0.0f) ? exp(m_acc - m_new) : 0.0f;
    float a_new = exp(pm - m_new);
    l_acc = l_acc * a_old + pl * a_new;
    size_t po_base = (ml_base + sp) * D + lane * VPL;
    for (uint d = 0; d < VPL; ++d) {
        o_acc[d] = o_acc[d] * a_old + part_o[po_base + d] * a_new;
    }
    m_acc = m_new;
}

// 2. Fold slot's short causal suffix [0 .. suf_len - S + si] into (m_acc, l_acc, o_acc).
uint slen = suf_lens[slot];
uint ks_limit = min(MAX_SUF, (slen >= S) ? (slen - S + 1u + si) : slen);

float q_reg[VPL];
size_t q_off = (((size_t(slot) * Hq + hq) * S + si) * D) + lane * VPL;
for (uint d = 0; d < VPL; ++d) q_reg[d] = float(q[q_off + d]) * scale;

size_t kv_base = (size_t(slot) * Hk + hk) * MAX_SUF * D + lane * VPL;
for (uint ks = 0; ks < ks_limit; ++ks) {
    size_t k_off = kv_base + size_t(ks) * D;
    float dot_part = 0.0f;
    for (uint d = 0; d < VPL; ++d) dot_part += q_reg[d] * float(k_suf[k_off + d]);
    float score = simd_sum(dot_part);
    float m_new = (isnan(m_acc) || isnan(score)) ? NAN : max(m_acc, score);
    float alpha = (l_acc > 0.0f) ? exp(m_acc - m_new) : 0.0f;
    float p = exp(score - m_new);
    l_acc = l_acc * alpha + p;
    for (uint d = 0; d < VPL; ++d) {
        o_acc[d] = o_acc[d] * alpha + p * float(v_suf[k_off + d]);
    }
    m_acc = m_new;
}

float inv_l = (l_acc == 0.0f) ? 0.0f : (1.0f / l_acc);
for (uint d = 0; d < VPL; ++d) {
    out[q_off + d] = T(o_acc[d] * inv_l);
}
