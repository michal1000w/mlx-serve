template<int R, typename Codes, typename Lut>
inline float ergo_cvq_up_dot(Codes row, Lut lut, const device float* x, uint lane) {
    float2 accum[8] = {};
    for (uint group = lane; group < 512; group += 32) {
        const auto src = row + group * R;
        uint state = 0;
        if (group > 0) state = (uint(src[-2]) | (uint(src[-1]) << 8)) >> 1;

        const uint low = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(src)));
        uint high;
        if (R == 8) {
            high = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(src + 4)));
        } else {
            high = uint(src[4]);
            if (R >= 6) high |= uint(src[5]) << 8;
            if (R >= 7) high |= uint(src[6]) << 16;
        }

        const auto act = reinterpret_cast<const device packed_vec<float, 2>*>(x + group * 16);
        #pragma unroll
        for (uint pair = 0; pair < 8; ++pair) {
            const uint bit = pair * R;
            uint symbol = bit < 32 ? low >> (bit & 31) : high >> (bit & 31);
            if (bit < 32 && bit + R > 32) symbol |= high << (32 - bit);
            symbol &= (1u << R) - 1;
            state = (state >> R) | (symbol << (15 - R));
            const uint hash = state * 2654435761u;
            const float2 weights = float2(float(lut[hash >> 24]), float(lut[(hash >> 16) & 255]));
            accum[pair] = fma(float2(act[pair]), weights, accum[pair]);
        }
    }
    const float2 total = ((accum[0] + accum[1]) + (accum[2] + accum[3]))
        + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
    return simd_sum(total.x + total.y);
}
