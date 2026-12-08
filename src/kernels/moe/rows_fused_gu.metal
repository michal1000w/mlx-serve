// Register-direct fused Gate+Up+SwiGLU over sorted MoE tiles (BM in {8, 16}, BN=8*TN, BK=128*WK).
// MAX_TM=1 (BM=8) compiles without TM=2 registers for sparse routes; MAX_TM=2 (BM=16) handles denser tiles.
// grid: (max_tiles * 32 * WK, N / (8 * TN), 1), threadgroup: (32 * WK, 1, 1).
const uint t_idx = threadgroup_position_in_grid.x;
if (t_idx >= tile_count[0]) return;

const uint row0 = tiles[t_idx * 4u];
const uint expert = tiles[t_idx * 4u + 1u];
const uint rows = tiles[t_idx * 4u + 2u];
const uint y_col = threadgroup_position_in_grid.y * uint(8 * TN);
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);

constexpr int PS_SIZE = (WK > 1 ? (WK - 1) : 1) * (2 * TN * MAX_TM * 2) * 32;
threadgroup float Ps[PS_SIZE];

if constexpr (MAX_TM == 1) {
  msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 1, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
      x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0, expert, rows, y_col, sg, lane);
} else {
  if (rows <= 8u) {
    msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 1, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
        x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0, expert, rows, y_col, sg, lane);
  } else {
    msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 2, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
        x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0, expert, rows, y_col, sg, lane);
  }
}
