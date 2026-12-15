    constexpr uint lanes = 32;
    constexpr uint registers = 8;
    constexpr uint groups = 4;
    threadgroup float exchange[1024];

    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    const size_t base = size_t(threadgroup_position_in_grid.x) * 1024;
    float values[registers];
    #pragma unroll
    for (uint r = 0; r < registers; ++r) {
        values[r] = x[base + (group * registers + r) * lanes + lane];
    }

    #pragma unroll
    for (uint bit = 1; bit < lanes; bit <<= 1) {
        #pragma unroll
        for (uint r = 0; r < registers; ++r) {
            const float peer = simd_shuffle_xor(values[r], bit);
            values[r] = (lane & bit) ? peer - values[r] : values[r] + peer;
        }
    }

    #pragma unroll
    for (uint bit = 1; bit < registers; bit <<= 1) {
        #pragma unroll
        for (uint r = 0; r < registers; ++r) {
            if (!(r & bit)) {
                const float a = values[r];
                const float b = values[r + bit];
                values[r] = a + b;
                values[r + bit] = a - b;
            }
        }
    }

    // Redistribute the high-bit butterflies by register so each SIMD group can finish both stages.
    #pragma unroll
    for (uint r = 0; r < registers; ++r) {
        exchange[(group * registers + r) * lanes + lane] = values[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = group; r < registers; r += groups) {
        const uint col = r * lanes + lane;
        const float u0 = exchange[col];
        const float u1 = exchange[256 + col];
        const float u2 = exchange[512 + col];
        const float u3 = exchange[768 + col];
        const float a = u0 + u1;
        const float b = u0 - u1;
        const float c = u2 + u3;
        const float d = u2 - u3;
        y[base + col] = (a + c) * 0.03125f;
        y[base + 256 + col] = (b + d) * 0.03125f;
        y[base + 512 + col] = (a - c) * 0.03125f;
        y[base + 768 + col] = (b - d) * 0.03125f;
    }
