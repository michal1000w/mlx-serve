// Stage 2 of exact progressive verify lm_head: rescore ONLY surviving candidate rows at exact
// full trunk precision (dense BF16/F16, affine 8-bit/gs64, or affine 6-bit/gs64), apply target
// BF16 rounding and optional output_multiplier/logit_softcap, and reduce exact lowest-ID argmax.
// Grid: (M * 256, 1, 1), TG: (256, 1, 1) (8 simdgroups, M1/M2 Gate 5 compliant).
// Template params: T (bf16/f16/f32), SRC_BITS (16=dense, 8=affine8/g64, 6=affine6/g64),
//                  K (multiple of 64), ROUND_BF16 (0/1).

constexpr uint TG = 256;
constexpr uint NSG = TG / 32;
constexpr uint MAX_SURV = 2048;
constexpr uint NUM_GROUPS = K / 64;

uint m = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;

uint cnt = surv_cnt[m];
uint ovf_in = overflow_in[m];

if (ovf_in != 0u || cnt == 0u || cnt > MAX_SURV) {
    if (sg == 0 && lane == 0) {
        out_ids[m] = 0;
        out_vals[m] = 0.0f;
        overflow_out[m] = 1u;
    }
    return;
}

float mult = xform[0];
float cap = xform[1];
size_t x_base = size_t(m) * K;
size_t s_base = size_t(m) * MAX_SURV;

float best_val = -INFINITY;
int best_id = 0x7FFFFFFF;
uint any_bad = 0u;

for (uint idx = sg; idx < cnt; idx += NSG) {
    int r_i = surv_ids[s_base + idx];
    uint r = uint(r_i);
    float acc = 0.0f;

    if constexpr (SRC_BITS == 16) {
        size_t w_base = size_t(r) * K;
        for (uint g = 0; g < NUM_GROUPS; ++g) {
            uint k_off = g * 64u + lane * 2u;
            acc += float(x[x_base + k_off]) * float(lm_w[w_base + k_off]);
            acc += float(x[x_base + k_off + 1u]) * float(lm_w[w_base + k_off + 1u]);
        }
    } else if constexpr (SRC_BITS == 8) {
        uint w_stride = uint(lm_w_shape[1]);
        size_t w_base = size_t(r) * w_stride;
        size_t sb_base = size_t(r) * NUM_GROUPS;
        for (uint g = 0; g < NUM_GROUPS; ++g) {
            float sc = float(lm_s[sb_base + g]);
            float bi = float(lm_b[sb_base + g]);
            uint word = lm_w[w_base + g * 16u + (lane >> 1)];
            uint sh = (lane & 1u) * 16u;
            uint q0 = (word >> sh) & 255u;
            uint q1 = (word >> (sh + 8u)) & 255u;
            uint k_off = g * 64u + lane * 2u;
            float x0 = float(x[x_base + k_off]);
            float x1 = float(x[x_base + k_off + 1u]);
            acc += sc * (x0 * float(q0) + x1 * float(q1)) + bi * (x0 + x1);
        }
    } else {
        // Affine 6-bit/gs64: 64 values = 384 bits = 12 uint32 words per group.
        uint w_stride = uint(lm_w_shape[1]);
        size_t w_base = size_t(r) * w_stride;
        size_t sb_base = size_t(r) * NUM_GROUPS;
        for (uint g = 0; g < NUM_GROUPS; ++g) {
            float sc = float(lm_s[sb_base + g]);
            float bi = float(lm_b[sb_base + g]);
            uint base_w = g * 12u;
            uint b0 = lane * 12u;
            uint wi0 = b0 >> 5;
            uint sh0 = b0 & 31u;
            uint w0 = lm_w[w_base + base_w + wi0];
            uint w1 = (sh0 + 12u > 32u) ? lm_w[w_base + base_w + wi0 + 1u] : 0u;
            uint pair12 = (sh0 + 12u <= 32u) ? ((w0 >> sh0) & 4095u) : (((w0 >> sh0) | (w1 << (32u - sh0))) & 4095u);
            uint q0 = pair12 & 63u;
            uint q1 = (pair12 >> 6u) & 63u;
            uint k_off = g * 64u + lane * 2u;
            float x0 = float(x[x_base + k_off]);
            float x1 = float(x[x_base + k_off + 1u]);
            acc += sc * (x0 * float(q0) + x1 * float(q1)) + bi * (x0 + x1);
        }
    }

    float val = simd_sum(acc);
    if (lane == 0) {
        if (!isfinite(val)) {
            any_bad = 1u;
        } else {
            if constexpr (ROUND_BF16 != 0) {
                val = float(bfloat(val));
            }
            if (mult != 1.0f) val *= mult;
            if (cap > 0.0f) val = cap * tanh(val * (1.0f / cap));
            if (!isfinite(val)) {
                any_bad = 1u;
            } else if (val > best_val || (val == best_val && r_i < best_id)) {
                best_val = val;
                best_id = r_i;
            }
        }
    }
}

threadgroup float sh_val[NSG];
threadgroup int sh_id[NSG];
threadgroup uint sh_bad[NSG];

if (lane == 0) {
    sh_val[sg] = best_val;
    sh_id[sg] = best_id;
    sh_bad[sg] = any_bad;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0 && lane == 0) {
    float gv = sh_val[0];
    int gid = sh_id[0];
    uint gbad = sh_bad[0];
    for (uint s = 1; s < NSG; ++s) {
        gbad |= sh_bad[s];
        float v = sh_val[s];
        int id = sh_id[s];
        if (v > gv || (v == gv && id < gid)) {
            gv = v;
            gid = id;
        }
    }
    if (gbad != 0u || !isfinite(gv) || gid == 0x7FFFFFFF) {
        out_ids[m] = 0;
        out_vals[m] = 0.0f;
        overflow_out[m] = 1u;
    } else {
        out_ids[m] = gid;
        out_vals[m] = gv;
        overflow_out[m] = 0u;
    }
}
