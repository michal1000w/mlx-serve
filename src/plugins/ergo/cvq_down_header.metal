template<uint R, typename Lut>
inline void msv_ergo_down_slab(device const uchar* start, Lut lut, uint group,
                               threadgroup const float* gain, threadgroup const uint* masks,
                               thread float2 (&accum)[8]) {
    const uint stride = 512 * R;
    start += group * R;
    for (uint block = 0; block < 4; ++block) {
        uint active = masks[block];
        while (active != 0) {
            const uint neuron = block * 32 + ctz(active);
            active &= active - 1;
            const device uchar* row = start + neuron * stride;
            const float a = gain[neuron];

            // Eight symbols begin on a byte boundary. Prefix them with the two history bytes.
            const uint prev = group == 0 ? 0 : uint(row[-2]) | (uint(row[-1]) << 8);
            const uint lo = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(row)));
            uint hi = 0;
            if (R == 8) {
                hi = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(row + 4)));
            } else {
                #pragma unroll
                for (uint j = 4; j < R; ++j) hi |= uint(row[j]) << (8 * (j - 4));
            }
            const uint words[3] = { prev | (lo << 16), (lo >> 16) | (hi << 16), hi >> 16 };
            #pragma unroll
            for (uint pair = 0; pair < 8; ++pair) {
                const uint bit = 1 + (pair + 1) * R;
                const uint word = bit >> 5;
                const uint shift = bit & 31;
                uint state = words[word] >> shift;
                if (shift > 17) state |= words[word + 1] << (32 - shift);
                const uint h = (state & 32767u) * 0x9E3779B1u;
                const float2 w = float2(float(lut[h >> 24]), float(lut[(h >> 16) & 255]));
                accum[pair] = fma(float2(a), w, accum[pair]);
            }
        }
    }
}
