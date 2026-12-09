// Non-NAX fused hyper-connection SiLU(down) @ up_w^T -> sigmoid -> mix(xn) -> mean(hc=4).
// Tile: BM=16 rows, BN=32 hidden columns (4 SGs x 8 cols, each SG owns all 4 streams), BK=64.
// grid: ((H / 32) * 128, ceil(M / 16), 1), threadgroup: (128, 1, 1).
constexpr int BM = 16;
constexpr int BN = 32;
constexpr int BK = 64;
constexpr int BKP = 72; // +8 padding avoids 32-bank conflicts on column-wise As loads.
constexpr int64_t row_bytes = (int64_t(R) / 8) * BITS;
constexpr int64_t row_scales = R / GS;

const int M = int(down_shape[0]);
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);
const int h0 = int(threadgroup_position_in_grid.x) * BN;
const int y_row = int(threadgroup_position_in_grid.y) * BM;

const short2 coord = hcs_mma_coord(lane);
const short fn = coord.x;
const short fm = coord.y;
const int col = h0 + int(sg) * 8 + int(fm);

const device uchar* wl_base = (const device uchar*)w + int64_t(col) * row_bytes;
const device T* sl_base = scales + int64_t(col) * row_scales;
const device T* bl_base = biases + int64_t(col) * row_scales;

// Cooperative load coordinates: 128 threads x 8 elements = 16 x 64 tile.
const int load_r = int(tid >> 3);        // 0..15
const int load_c = int((tid & 7u) * 8u); // 0, 8, ..., 56
const bool load_live = (y_row + load_r) < M;
const device T* down_ptr = load_live ? (down + int64_t(y_row + load_r) * R + load_c) : nullptr;

// Shared staging: first As[16][72] (1152 elems) in K-loop, then Up[4][16][32] (2048 elems) in epilogue.
threadgroup T smem[2048];

float2 C[4][2];
#pragma clang loop unroll(full)
for (short s = 0; s < 4; s++) {
  C[s][0] = float2(0.0f);
  C[s][1] = float2(0.0f);
}

for (int k = 0; k < R; k += BK) {
  if (load_live) {
    const vec<T, 4> v0 = *(const device vec<T, 4>*)(down_ptr + k);
    const vec<T, 4> v1 = *(const device vec<T, 4>*)(down_ptr + k + 4);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      const T a0 = v0[i];
      const T a1 = v1[i];
      smem[load_r * BKP + load_c + i] = T(float(a0) * float(sigtab[as_type<ushort>(a0)]));
      smem[load_r * BKP + load_c + 4 + i] = T(float(a1) * float(sigtab[as_type<ushort>(a1)]));
    }
  } else {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
      smem[load_r * BKP + load_c + i] = T(0);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (short kh = 0; kh < 2; kh++) {
    const int k_base = k + int(kh) * 32;
    const int64_t w_k_off = (int64_t(k_base) / 8) * BITS;
    const int64_t s_k_off = int64_t(k_base) / GS;

    vec<T, 2> b0[4];
    vec<T, 2> b1[4];
    #pragma clang loop unroll(full)
    for (short sub = 0; sub < 4; sub++) {
      const short kc = kh * 32 + sub * 8 + fm;
      b0[sub] = vec<T, 2>(smem[fn * BKP + kc], smem[(fn + 1) * BKP + kc]);
      b1[sub] = vec<T, 2>(smem[(8 + fn) * BKP + kc], smem[(8 + fn + 1) * BKP + kc]);
    }

    #pragma clang loop unroll(full)
    for (short s = 0; s < 4; s++) {
      const int64_t s_row = int64_t(s) * int64_t(H);
      uint wq[BITS];
      hcs_load_w32<BITS>(wl_base + s_row * row_bytes + w_k_off, wq);
      const float sc = float(sl_base[s_row * row_scales + s_k_off]);
      const float bs = float(bl_base[s_row * row_scales + s_k_off]);
      #pragma clang loop unroll(full)
      for (short sub = 0; sub < 4; sub++) {
        const uint2 q = hcs_unpack_pair<BITS>(wq, sub * 8 + fn);
        const vec<T, 2> a(T(fma(float(q.x), sc, bs)), T(fma(float(q.y), sc, bs)));
        hcs_mma<T>(C[s][0], a, b0[sub], C[s][0]);
        hcs_mma<T>(C[s][1], a, b1[sub], C[s][1]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage MMA tile into smem[4][16][32] so xn reads and mixed writes coalesce as vec4 (64B/row).
const int col_l = int(sg) * 8 + int(fm);
#pragma clang loop unroll(full)
for (short s = 0; s < 4; s++) {
  const int s_off = int(s) * (BM * BN);
  #pragma clang loop unroll(full)
  for (short mt = 0; mt < 2; mt++) {
    const int r0 = int(8 * mt + fn);
    smem[s_off + r0 * BN + col_l] = T(C[s][mt][0]);
    smem[s_off + (r0 + 1) * BN + col_l] = T(C[s][mt][1]);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int ep_r = int(tid >> 3);
const int ep_c = int((tid & 7u) * 4u);
const int out_row = y_row + ep_r;
if (out_row < M) {
  vec<T, 4> acc = vec<T, 4>(T(0));
  #pragma clang loop unroll(full)
  for (short s = 0; s < 4; s++) {
    const size_t xoff = (size_t(out_row) * 4u + uint(s)) * size_t(H) + size_t(h0 + ep_c);
    const vec<T, 4> nv = *(const device vec<T, 4>*)(xn + xoff);
    const int uoff = int(s) * (BM * BN) + ep_r * BN + ep_c;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
      const T up_v = smem[uoff + i];
      const T sig = sigtab[as_type<ushort>(up_v)];
      const T prod = T(float(sig) * float(nv[i]));
      acc[i] = (s == 0) ? prod : T(float(prod) + float(acc[i]));
    }
  }
  vec<T, 4> out_v;
  #pragma clang loop unroll(full)
  for (short i = 0; i < 4; i++) out_v[i] = T(float(acc[i]) * 0.25f);
  *(device vec<T, 4>*)(mixed + size_t(out_row) * size_t(H) + size_t(h0 + ep_c)) = out_v;
}
