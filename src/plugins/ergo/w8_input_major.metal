// Threads cooperatively load an 8x16 activation tile and a 16xTILE_N weight tile.
const uint col0 = threadgroup_position_in_grid.x * TILE_N;
const uint row0 = threadgroup_position_in_grid.y * 8 * MR;
const uint part = threadgroup_position_in_grid.z;
const uint rows = x_shape[x_ndim - 2];
const uint tid = thread_index_in_threadgroup;
const uint simd = simdgroup_index_in_threadgroup;

// A single row visits the same k order inside each 256-value split as the MMA.
if constexpr (SINGLE) {
    const uint col = thread_position_in_grid.x * 4;
    if (col >= N) return;
    const uint row = thread_position_in_grid.y;
    const auto input_row = x + size_t(row) * K;
    float4 sum(0.f);
    #pragma unroll 4
    for (uint k = part * SLICE_K; k < (part + 1) * SLICE_K; ++k) {
        const float input = float(input_row[k]) * scale[k];
        const float4 weights = ergo_w8_load4(q + size_t(k) * N + col, 0);
        sum = fma(float4(input), weights, sum);
    }
    *reinterpret_cast<device packed_float4*>(y + (size_t(part) * rows + row) * N + col) = packed_float4(sum);
    return;
}

threadgroup float A[MR][8 * 16];
threadgroup float B[16 * TILE_N];
threadgroup float C[MR][8 * TILE_N];
// Direct prefill folds the same K slices in the same order within the threadgroup.
simdgroup_float8x8 total[MR][TILE_N / 32];
#pragma unroll
for (uint m = 0; m < MR; ++m) {
    #pragma unroll
    for (uint nb = 0; nb < TILE_N / 32; ++nb) {
        total[m][nb] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
}
const uint first = DIRECT ? 0 : part;
const uint last = DIRECT ? (K + SLICE_K - 1) / SLICE_K : part + 1;
for (uint split = first; split < last; ++split) {
    const uint begin = split * SLICE_K;
    const uint end = min(begin + SLICE_K, uint(K));
    simdgroup_float8x8 acc[MR][TILE_N / 32];
    #pragma unroll
    for (uint m = 0; m < MR; ++m) {
        #pragma unroll
        for (uint nb = 0; nb < TILE_N / 32; ++nb) {
            acc[m][nb] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint kb = begin; kb < end; kb += 16) {
        #pragma unroll
        for (uint m = 0; m < MR; ++m) {
            const uint rk = kb + tid % 16;
            const uint row = row0 + m * 8 + tid / 16;
            A[m][tid] = (rk < K && row < rows) ? float(x[size_t(row) * K + rk]) * scale[rk] : 0.f;
        }
        #pragma unroll
        for (uint j = tid; j < 16 * TILE_N / 4; j += 128) {
            const uint rk = kb + j / (TILE_N / 4);
            const uint col = col0 + j % (TILE_N / 4) * 4;
            float4 w;
            if constexpr (N % TILE_N == 0 && K % 16 == 0) {
                w = ergo_w8_load4(q + size_t(rk) * N + col, 0);
            } else {
                for (uint c = 0; c < 4; ++c) {
                    w[c] = rk < K && col + c < N ? float(q[size_t(rk) * N + col + c]) : 0.f;
                }
            }
            *reinterpret_cast<threadgroup packed_float4*>(B + j * 4) = packed_float4(w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < 16; ks += 8) {
            simdgroup_float8x8 a[MR];
            #pragma unroll
            for (uint m = 0; m < MR; ++m) {
                simdgroup_load(a[m], A[m] + ks, 16);
            }
            #pragma unroll
            for (uint nb = 0; nb < TILE_N / 32; ++nb) {
                simdgroup_float8x8 b;
                simdgroup_load(b, B + ks * TILE_N + (simd + nb * 4) * 8, TILE_N);
                #pragma unroll
                for (uint m = 0; m < MR; ++m) {
                    simdgroup_multiply_accumulate(acc[m][nb], a[m], b, acc[m][nb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint m = 0; m < MR; ++m) {
        #pragma unroll
        for (uint nb = 0; nb < TILE_N / 32; ++nb) {
            if (DIRECT) {
                total[m][nb].thread_elements()[0] += acc[m][nb].thread_elements()[0];
                total[m][nb].thread_elements()[1] += acc[m][nb].thread_elements()[1];
            } else {
                total[m][nb] = acc[m][nb];
            }
        }
    }
}

#pragma unroll
for (uint m = 0; m < MR; ++m) {
    #pragma unroll
    for (uint nb = 0; nb < TILE_N / 32; ++nb) {
        simdgroup_store(total[m][nb], C[m] + (simd + nb * 4) * 8, TILE_N);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint m = 0; m < MR; ++m) {
    for (uint j = tid; j < 8 * TILE_N / 4; j += 128) {
        const uint row = row0 + m * 8 + j / (TILE_N / 4);
        const uint col = col0 + j % (TILE_N / 4) * 4;
        if (row < rows && col < N) {
            auto out = y + ((size_t(part) * rows + row) * N + col);
            if (!DIRECT && N % 4 == 0) {
                *reinterpret_cast<device packed_float4*>(out) = *reinterpret_cast<threadgroup packed_float4*>(C[m] + j * 4);
            } else {
                for (uint c = 0; c < 4 && col + c < N; ++c) {
                    out[c] = metal::conditional_t<DIRECT, bfloat16_t, float>(C[m][j * 4 + c]);
                }
            }
        }
    }
}
