// The packed types need only scalar alignment, including for sliced MLX inputs.
// MLX passes buffers smaller than eight elements in the constant address space.
inline float4 ergo_w8_load4(const device int8_t* p, size_t i) {
    return float4(reinterpret_cast<const device packed_char4*>(p)[i]);
}

inline float4 ergo_w8_load4(const constant int8_t* p, size_t i) {
    return float4(reinterpret_cast<const constant packed_char4*>(p)[i]);
}

// The shared affine head flips bit 7 of every signed checkpoint code.
inline float4 ergo_w8_load4(const device uint8_t* p, size_t i) {
    const uchar4 codes = reinterpret_cast<const device packed_uchar4*>(p)[i];
    return float4(as_type<char4>(as_type<uint>(codes) ^ 0x80808080u));
}

inline float4 ergo_w8_load4(const constant uint8_t* p, size_t i) {
    const uchar4 codes = reinterpret_cast<const constant packed_uchar4*>(p)[i];
    return float4(as_type<char4>(as_type<uint>(codes) ^ 0x80808080u));
}

template<typename T>
inline float ergo_w8_scalar(T value) {
    return float(value);
}

inline float ergo_w8_scalar(uint8_t value) {
    return float(as_type<int8_t>(uint8_t(value ^ 0x80)));
}

inline float4 ergo_w8_load4(const device bfloat* p, size_t i) {
    return float4(reinterpret_cast<const device packed_vec<bfloat, 4>*>(p)[i]);
}

inline float4 ergo_w8_load4(const constant bfloat* p, size_t i) {
    return float4(reinterpret_cast<const constant packed_vec<bfloat, 4>*>(p)[i]);
}

template<typename T>
inline void ergo_w8_store(device T *y, size_t index, float value) {
    y[index] = T(value);
}

template<int Rows, int K, int N, typename W, typename Y>
inline void ergo_w8_verify_rows(const device bfloat *x, const device W *q, device Y *y, float scale, uint lane) {
    float4 sums[Rows] = {};
    float4 extra[Rows] = {};
    for (uint i = lane * 4; i < uint(K) / 4; i += 128) {
        const float4 wa = ergo_w8_load4(q, i);
        const float4 wb = ergo_w8_load4(q, i + 1);
        const float4 wc = ergo_w8_load4(q, i + 2);
        const float4 wd = ergo_w8_load4(q, i + 3);
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint j = r * (uint(K) / 4) + i;
            sums[r] = fma(ergo_w8_load4(x, j), wa, sums[r]);
            extra[r] = fma(ergo_w8_load4(x, j + 1), wb, extra[r]);
            sums[r] = fma(ergo_w8_load4(x, j + 2), wc, sums[r]);
            extra[r] = fma(ergo_w8_load4(x, j + 3), wd, extra[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float4 v = sums[r] + extra[r];
        const float sum = simd_sum((v.x + v.y) + (v.z + v.w));
        if (lane == 0) ergo_w8_store(y, size_t(r) * N, sum * scale);
    }
}
