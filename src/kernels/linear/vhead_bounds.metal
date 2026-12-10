// Stage 1a of exact progressive verify lm_head: compute coarse dot products and Cauchy-Schwarz
// upper/lower bounds over 4 vocab rows per TG (sharing the coarse weight read across all M rows).
// Template params: T (bf16/f16/f32), BITS (3 or 4), M (1..8), K (multiple of 64), ROUND_BF16 (0/1).
// Inputs: x [M, K], x_norm [M], q_w [V, K*BITS/32], q_s [V, K/64], q_b [V, K/64],
//         row_err [V], suppress_bits [ceil(V/32)], params [1] (valid_vocab), xform [2] (mult, cap).
// Outputs: upper [M, V], tg_max_lower [M, NUM_TGS], tg_ovf [M, NUM_TGS].

constexpr uint NSG = 4;
constexpr uint NUM_GROUPS = K / 64;

uint tg_id = threadgroup_position_in_grid.x;
uint num_tgs = threadgroups_per_grid.x;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

uint V = uint(q_w_shape[0]);
uint valid_vocab = params[0];
uint r = tg_id * NSG + sg;

threadgroup float sh_lo[M][NSG];
threadgroup uint sh_ovf[M][NSG];

float xn[M];
bool x_bad[M];
for (uint m = 0; m < M; ++m) {
    xn[m] = x_norm[m];
    x_bad[m] = !isfinite(xn[m]);
}

bool valid_row = (r < V);
bool masked = (!valid_row) || (r >= valid_vocab) || ((suppress_bits[r >> 5] & (1u << (r & 31u))) != 0u);

if (masked) {
    if (lane == 0) {
        for (uint m = 0; m < M; ++m) {
            if (valid_row) upper[size_t(m) * V + r] = -INFINITY;
            sh_lo[m][sg] = -INFINITY;
            sh_ovf[m][sg] = x_bad[m] ? 1u : 0u;
        }
    }
} else {
    float acc[M];
    for (uint m = 0; m < M; ++m) acc[m] = 0.0f;

    uint w_stride = uint(q_w_shape[1]);
    size_t w_row_base = size_t(r) * w_stride;
    size_t sb_row_base = size_t(r) * NUM_GROUPS;

    for (uint g = 0; g < NUM_GROUPS; ++g) {
        float sc = float(q_s[sb_row_base + g]);
        float bi = float(q_b[sb_row_base + g]);

        uint q0 = 0u;
        uint q1 = 0u;
        if constexpr (BITS == 4) {
            uint word = q_w[w_row_base + g * 8u + (lane >> 2)];
            uint shift = (lane & 3u) * 8u;
            q0 = (word >> shift) & 15u;
            q1 = (word >> (shift + 4u)) & 15u;
        } else {
            // 3-bit packed: 64 values = 192 bits = 6 uint32 words per group.
            uint base_w = g * 6u;
            uint b0 = lane * 6u;
            uint wi0 = b0 >> 5;
            uint sh0 = b0 & 31u;
            uint w0 = q_w[w_row_base + base_w + wi0];
            uint w1 = (sh0 + 6u > 32u) ? q_w[w_row_base + base_w + wi0 + 1u] : 0u;
            uint pair6 = (sh0 + 6u <= 32u) ? ((w0 >> sh0) & 63u) : (((w0 >> sh0) | (w1 << (32u - sh0))) & 63u);
            q0 = pair6 & 7u;
            q1 = (pair6 >> 3u) & 7u;
        }

        float wv0 = sc * float(q0) + bi;
        float wv1 = sc * float(q1) + bi;
        uint k_off = g * 64u + lane * 2u;
        for (uint m = 0; m < M; ++m) {
            float xv0 = float(x[size_t(m) * K + k_off]);
            float xv1 = float(x[size_t(m) * K + k_off + 1u]);
            acc[m] += xv0 * wv0 + xv1 * wv1;
        }
    }

    float err = row_err[r];
    bool err_bad = !isfinite(err);
    float mult = xform[0];
    float cap = xform[1];
    for (uint m = 0; m < M; ++m) {
        float y_hat = simd_sum(acc[m]);
        if (lane == 0) {
            float bound = err * xn[m];
            float slack = (ROUND_BF16 != 0) ? max(0.01f, (fabs(y_hat) + bound) * 0.008f) : 0.0f;
            float lo = y_hat - bound - slack;
            float hi = y_hat + bound + slack;
            if (cap > 0.0f) {
                float inv_cap = 1.0f / cap;
                lo = cap * tanh((lo * mult) * inv_cap);
                hi = cap * tanh((hi * mult) * inv_cap);
            } else if (mult != 1.0f) {
                lo *= mult;
                hi *= mult;
            }
            bool bad = x_bad[m] || err_bad || !isfinite(y_hat) || !isfinite(lo) || !isfinite(hi);
            if (bad) {
                upper[size_t(m) * V + r] = INFINITY;
                sh_lo[m][sg] = -INFINITY;
                sh_ovf[m][sg] = 1u;
            } else {
                upper[size_t(m) * V + r] = hi;
                sh_lo[m][sg] = lo;
                sh_ovf[m][sg] = 0u;
            }
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0 && lane < M) {
    uint m = lane;
    float best = sh_lo[m][0];
    uint ovf = sh_ovf[m][0];
    for (uint s = 1; s < NSG; ++s) {
        best = max(best, sh_lo[m][s]);
        ovf |= sh_ovf[m][s];
    }
    tg_max_lower[size_t(m) * num_tgs + tg_id] = best;
    tg_ovf[size_t(m) * num_tgs + tg_id] = ovf;
}
