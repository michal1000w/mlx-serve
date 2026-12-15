    // A SIMD group owns one packed weight row and reuses it for up to R inputs.
    const uint column = thread_position_in_grid.x / 32;
    const uint row0 = thread_position_in_grid.y * R;
    const uint lane = thread_index_in_simdgroup;
    if (column >= N) return;

    const size_t q0 = size_t(column) * K;
    if constexpr (!DENSE && K == 8192 && R == 5 && TAIL == 4) {
        // Separate full and tail loops keep the two verifier groups free of row predicates.
        const auto values = x + size_t(row0) * K;
        const auto weights = q + q0;
        auto output = y + size_t(row0) * N + column;
        if (row0 == 0) {
            ergo_w8_verify_rows<R, K, N>(values, weights, output, scale[column], lane);
        } else {
            ergo_w8_verify_rows<TAIL, K, N>(values, weights, output, scale[column], lane);
        }
        return;
    }

    const uint row_count = TAIL == R || thread_position_in_grid.y + 1 < threadgroups_per_grid.y ? R : TAIL;
    float4 sums[R] = {};
    float4 extra[R] = {};
    if (K % 512 == 0) {
        // Each lane reads sixteen neighboring weights and has two accumulator banks.
        const auto weights = q + q0;
        for (size_t i = lane * 4; i < K / 4; i += 128) {
            const float4 wa = ergo_w8_load4(weights, i);
            const float4 wb = ergo_w8_load4(weights, i + 1);
            const float4 wc = ergo_w8_load4(weights, i + 2);
            const float4 wd = ergo_w8_load4(weights, i + 3);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                if (r < row_count) {
                    const size_t j = size_t(row0 + r) * (K / 4) + i;
                    sums[r] = fma(ergo_w8_load4(x, j), wa, sums[r]);
                    extra[r] = fma(ergo_w8_load4(x, j + 1), wb, extra[r]);
                    sums[r] = fma(ergo_w8_load4(x, j + 2), wc, sums[r]);
                    extra[r] = fma(ergo_w8_load4(x, j + 3), wd, extra[r]);
                }
            }
        }
    } else if (K % 4 == 0) {
        const auto weights = q + q0;
        for (size_t i = lane; i < K / 4; i += 32) {
            const float4 wv = ergo_w8_load4(weights, i);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                if (r < row_count) {
                    const float4 xv = ergo_w8_load4(x, size_t(row0 + r) * (K / 4) + i);
                    sums[r] = fma(xv, wv, sums[r]);
                }
            }
        }
    } else {
        for (size_t i = lane; i < K; i += 32) {
            const float wv = ergo_w8_scalar(q[q0 + i]);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                if (r < row_count) {
                    sums[r].x = fma(float(x[size_t(row0 + r) * K + i]), wv, sums[r].x);
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float4 v = sums[r] + extra[r];
        const float sum = simd_sum((v.x + v.y) + (v.z + v.w));
        if (lane == 0 && r < row_count) {
            ergo_w8_store(y, size_t(row0 + r) * N + column, DENSE ? sum : sum * scale[column]);
        }
    }
