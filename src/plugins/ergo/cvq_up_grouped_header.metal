struct ErgoCvqUpPacket {
    uint first;
    uint tail;
    uint leading;
};

template<int R, typename Codes>
inline ErgoCvqUpPacket ergo_cvq_up_packet(Codes src, uint group) {
    const uint first = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(src)));
    const uint tail = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(src + R - 4)));
    uint previous = 0;
    if (group > 0) {
        const uchar2 bytes = *reinterpret_cast<const device packed_uchar2*>(src - 2);
        previous = uint(as_type<ushort>(bytes));
    }
    return {first, tail, (first << 16) | previous};
}

template<int R, int P>
inline uint ergo_cvq_up_window(ErgoCvqUpPacket packet) {
    constexpr int end = (P + 1) * R;
    constexpr int begin = end - 15;
    constexpr int tail_base = (R - 4) * 8;
    // leading covers [-16, 16), first covers [0, 32), and tail ends at R * 8.
    if constexpr (begin < 0) {
        return (packet.leading >> (end + 1)) & 32767u;
    } else if constexpr (end <= 32) {
        return (packet.first >> begin) & 32767u;
    } else if constexpr (begin >= tail_base) {
        return (packet.tail >> (begin - tail_base)) & 32767u;
    } else {
        return ((packet.first >> begin) | (packet.tail << (tail_base - begin))) & 32767u;
    }
}

template<typename Lut>
inline float2 ergo_cvq_up_weights(Lut lut, uint hash) {
    return float2(float(lut[hash >> 24]), float(lut[(hash >> 16) & 255]));
}

template<typename Lut>
inline float2 ergo_cvq_up_state_weights(Lut lut, uint state) {
    return ergo_cvq_up_weights(lut, state * 2654435761u);
}

template<int R, int P, typename Lut>
inline float2 ergo_cvq_up_fma(ErgoCvqUpPacket packet, Lut lut, float2 x, float2 accum) {
    const float2 weights = ergo_cvq_up_state_weights(lut, ergo_cvq_up_window<R, P>(packet));
    return fma(x, weights, accum);
}

template<int P, bool Lanes>
inline float2 ergo_cvq_up_act(const device float* x, uint group) {
    if constexpr (Lanes) {
        const uint index = ((group / 32) * 8 + P) * 32 + group % 32;
        return reinterpret_cast<const device float2*>(x)[index];
    } else {
        const auto act = reinterpret_cast<const device packed_vec<float, 2>*>(x + group * 16);
        return float2(act[P]);
    }
}

template<int R, bool Lanes, typename Codes, typename Lut>
inline float ergo_cvq_up_dot(Codes row, Lut lut, const device float* x, uint lane) {
    float2 accum[8] = {};
    for (uint group = lane; group < 512; group += 32) {
        const auto packet = ergo_cvq_up_packet<R>(row + group * R, group);
        accum[0] = ergo_cvq_up_fma<R, 0>(packet, lut, ergo_cvq_up_act<0, Lanes>(x, group), accum[0]);
        accum[1] = ergo_cvq_up_fma<R, 1>(packet, lut, ergo_cvq_up_act<1, Lanes>(x, group), accum[1]);
        accum[2] = ergo_cvq_up_fma<R, 2>(packet, lut, ergo_cvq_up_act<2, Lanes>(x, group), accum[2]);
        accum[3] = ergo_cvq_up_fma<R, 3>(packet, lut, ergo_cvq_up_act<3, Lanes>(x, group), accum[3]);
        accum[4] = ergo_cvq_up_fma<R, 4>(packet, lut, ergo_cvq_up_act<4, Lanes>(x, group), accum[4]);
        accum[5] = ergo_cvq_up_fma<R, 5>(packet, lut, ergo_cvq_up_act<5, Lanes>(x, group), accum[5]);
        accum[6] = ergo_cvq_up_fma<R, 6>(packet, lut, ergo_cvq_up_act<6, Lanes>(x, group), accum[6]);
        accum[7] = ergo_cvq_up_fma<R, 7>(packet, lut, ergo_cvq_up_act<7, Lanes>(x, group), accum[7]);
    }
    const float2 total = ((accum[0] + accum[1]) + (accum[2] + accum[3]))
        + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
    return simd_sum(total.x + total.y);
}

inline float ergo_cvq_up_relu2(float dot, float gain) {
    float z = dot * gain;
    if (z <= 0.0f) z = 0.0f;
    return z * z;
}

template<int R, int P, bool Lanes, int I = P, int N, int L, typename Lut>
inline void ergo_cvq_up_grouped_fma(
    ErgoCvqUpPacket packet, Lut lut, const device float* x, thread const uint (&offsets)[N], uint group,
    thread float2 (&accum)[L][N]
) {
    const uint hash = ergo_cvq_up_window<R, P>(packet) * 2654435761u;
    const float2 weights = ergo_cvq_up_weights(lut, hash);
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        accum[I][r] = fma(ergo_cvq_up_act<P, Lanes>(x + offsets[r], group), weights, accum[I][r]);
    }
}

template<int R, int N, bool Lanes, typename Codes, typename Lut>
inline void ergo_cvq_up_grouped_dot(
    Codes row, Lut lut, const device float* x, const device uint* picks, uint lane, uint neuron,
    float scale, device float* y
) {
    float2 accum[8][N] = {};
    uint offsets[N];
    uint slots[N];
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        slots[r] = picks[r];
        const uint p = slots[r] == 0xffffffffu ? picks[0] : slots[r];
        offsets[r] = (p / 8) * 8192;
    }
    for (uint group = lane; group < 512; group += 32) {
        const auto packet = ergo_cvq_up_packet<R>(row + group * R, group);
        ergo_cvq_up_grouped_fma<R, 0, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 1, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 2, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 3, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 4, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 5, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 6, Lanes>(packet, lut, x, offsets, group, accum);
        ergo_cvq_up_grouped_fma<R, 7, Lanes>(packet, lut, x, offsets, group, accum);
    }
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        const float2 total = ((accum[0][r] + accum[1][r]) + (accum[2][r] + accum[3][r]))
            + ((accum[4][r] + accum[5][r]) + (accum[6][r] + accum[7][r]));
        const float sum = simd_sum(total.x + total.y);
        if (lane == 0 && slots[r] != 0xffffffffu)
            y[size_t(slots[r]) * 4096 + neuron] = ergo_cvq_up_relu2(sum, scale);
    }
}

template<int R, int TILE, bool Lanes, typename Codes, typename Lut>
inline void ergo_cvq_up_grouped_dispatch(
    Codes row, Lut lut, const device float* x, const device uint* picks, uint lane, uint neuron,
    float scale, device float* y
) {
    if (picks[1] == 0xffffffffu) {
        const float sum = ergo_cvq_up_dot<R, Lanes>(row, lut, x + size_t(picks[0] / 8) * 8192, lane);
        if (lane == 0) y[size_t(picks[0]) * 4096 + neuron] = ergo_cvq_up_relu2(sum, scale);
    } else {
        ergo_cvq_up_grouped_dot<R, TILE, Lanes>(row, lut, x, picks, lane, neuron, scale, y);
    }
}

template<int TILE, bool Lanes, typename Lut>
inline void ergo_cvq_up_grouped_project(
    const device uint* plan, const device uint* ids, const device uint* slabs,
    const device uchar* codes, size_t codes_len, const device float* scale, uint experts,
    const device float* x, Lut lut, uint tile, uint neuron, uint lane, device float* y
) {
    if (tile >= plan[0]) return;
    const device uint* picks = plan + 1 + tile * TILE;
    const uint expert = ids[picks[0]];
    const bool valid_expert = expert < experts;

    uint offset = 0;
    uint rate = 0;
    bool valid = false;
    if (valid_expert) {
        const uint slab = (expert * 32 + neuron / 128) * 4;
        offset = slabs[slab];
        rate = slabs[slab + 2];
        valid = rate >= 5 && rate <= 8 && slabs[slab + 1] == 0 && slabs[slab + 3] == 0
            && size_t(offset) + 65536 * rate <= codes_len;
    }
    if (!valid) {
        if (lane == 0) {
            #pragma unroll
            for (uint r = 0; r < TILE; ++r) {
                if (picks[r] != 0xffffffffu)
                    y[size_t(picks[r]) * 4096 + neuron] = as_type<float>(0x7fc00000u);
            }
        }
        return;
    }

    const auto row = codes + size_t(offset) + (neuron % 128) * (512 * rate);
    const float gain = scale[expert * 4096 + neuron];
    switch (rate) {
        case 5: ergo_cvq_up_grouped_dispatch<5, TILE, Lanes>(row, lut, x, picks, lane, neuron, gain, y); break;
        case 6: ergo_cvq_up_grouped_dispatch<6, TILE, Lanes>(row, lut, x, picks, lane, neuron, gain, y); break;
        case 7: ergo_cvq_up_grouped_dispatch<7, TILE, Lanes>(row, lut, x, picks, lane, neuron, gain, y); break;
        default: ergo_cvq_up_grouped_dispatch<8, TILE, Lanes>(row, lut, x, picks, lane, neuron, gain, y); break;
    }
}
