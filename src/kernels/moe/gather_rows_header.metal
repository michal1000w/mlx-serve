// `gather_rows.metal`'s dot: one simdgroup's MSV_GR_ROWS output rows for W routes of one expert, x loaded once a
// k-step for every row. `Rows` is the route rows' pointer (MLX binds a small input in `constant`).
constant constexpr uint MSV_GR_ROWS = 16;

template <typename T, uint W, uint BITS, uint GS, uint K, uint N, typename Rows>
inline void msv_gather_rows(const device T* x, const device uint32_t* w, const device T* scales, const device T* biases,
                            Rows xrow, device T* y, uint e, uint row, uint n, uint out_row, uint lane) {
  constexpr uint ROW_BYTES = K * BITS / 8;
  constexpr ulong MASK = (1ul << BITS) - 1;
  typedef metal::conditional_t<BITS <= 4, uint, ulong> Word; // 8 codes
  const device T* xp[W];
  for (uint j = 0; j < W; ++j) xp[j] = x + size_t(xrow[row + metal::min(j, n - 1)]) * K;
  const device uchar* wb = (const device uchar*)w + (size_t(e) * N + out_row) * ROW_BYTES;
  const size_t g0 = (size_t(e) * N + out_row) * (K / GS);
  float result[MSV_GR_ROWS][W];
  for (uint r = 0; r < MSV_GR_ROWS; ++r)
    for (uint j = 0; j < W; ++j) result[r][j] = 0;
  for (uint k = lane * 8; k < K; k += 256) {
    float xv[8][W];
    float xs[W];
    for (uint j = 0; j < W; ++j) {
      const metal::vec<T, 4> a = *(const device metal::vec<T, 4>*)(xp[j] + k);
      const metal::vec<T, 4> b = *(const device metal::vec<T, 4>*)(xp[j] + k + 4);
      xs[j] = 0;
      for (uint i = 0; i < 4; ++i) {
        xv[i][j] = float(a[i]);
        xv[i + 4][j] = float(b[i]);
        xs[j] += xv[i][j] + xv[i + 4][j];
      }
      // code i is read in place (masked, not shifted down): its x carries the 2^(i*BITS) the shift would remove
      for (uint i = 1; i < 8; ++i) xv[i][j] *= 1.0f / float(1ul << (i * BITS));
    }
    const uint gk = k / GS;
    for (uint r = 0; r < MSV_GR_ROWS; ++r) {
      const device uchar* p = wb + r * ROW_BYTES + k * BITS / 8;
      Word pk = 0;
      if (BITS == 2) pk = Word(*(const device ushort*)p);
      else if (BITS == 4) pk = Word(*(const device uint*)p);
      else if (BITS == 8) pk = Word(*(const device ulong*)p);
      else for (uint b = 0; b < BITS; ++b) pk |= Word(p[b]) << (8 * b);
      float acc[W];
      for (uint j = 0; j < W; ++j) acc[j] = 0;
      for (uint i = 0; i < 8; ++i) {
        const float q = float(pk & (Word(MASK) << (i * BITS)));
        for (uint j = 0; j < W; ++j) acc[j] += q * xv[i][j];
      }
      const size_t g = g0 + r * (K / GS) + gk;
      const float s = float(scales[g]), bi = float(biases[g]);
      for (uint j = 0; j < W; ++j) result[r][j] += s * acc[j] + bi * xs[j];
    }
  }
  for (uint r = 0; r < MSV_GR_ROWS; ++r)
    for (uint j = 0; j < W; ++j) {
      const float v = metal::simd_sum(result[r][j]);
      if (lane == 0 && j < n) y[size_t(row + j) * N + out_row + r] = T(v);
    }
}
