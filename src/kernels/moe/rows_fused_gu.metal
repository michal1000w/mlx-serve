// Register-direct fused Gate+Up+SwiGLU over sorted MoE tiles (BM=8*MAX_TM*WM, BN=8*TN*WN, BK=128*WK).
// WM/WN > 1 run with WK=1 (zero Ps reduction, zero barrier, TM=1 low-register occupancy).
// grid: (max_tiles * 32 * WK * WM * WN, N / (8 * TN * WN), 1), threadgroup: (32 * WK * WM * WN, 1, 1).
static_assert(WK == 1 || (WM == 1 && WN == 1), "WM/WN > 1 requires WK == 1 for uniform barriers and Ps layout");
const uint t_idx = threadgroup_position_in_grid.x;
if (t_idx >= tile_count[0]) return;

const uint row0 = tiles[t_idx * 4u];
const uint expert = tiles[t_idx * 4u + 1u];
const uint rows = tiles[t_idx * 4u + 2u];
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);

const uint sg_k = (WK == 1) ? 0u : (sg % uint(WK));
const uint sg_mn = (WK == 1) ? sg : (sg / uint(WK));
const uint sg_n = (WN == 1) ? 0u : (sg_mn % uint(WN));
const uint sg_m = (WN == 1) ? sg_mn : (sg_mn / uint(WN));
const uint m_off = sg_m * uint(8 * MAX_TM);
if (m_off >= rows) return;
const uint m_rows = min(uint(8 * MAX_TM), rows - m_off);
const uint y_col = threadgroup_position_in_grid.y * uint(8 * TN * WN) + sg_n * uint(8 * TN);

constexpr int PS_SIZE = (WK > 1 ? (WK - 1) : 1) * (2 * TN * MAX_TM * 2) * 32;
threadgroup float Ps[PS_SIZE];

if constexpr (MAX_TM == 1) {
  msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 1, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
      x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0 + m_off, expert, m_rows, y_col, sg_k, lane);
} else {
  if (m_rows <= 8u) {
    msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 1, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
        x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0 + m_off, expert, m_rows, y_col, sg_k, lane);
  } else {
    msv_rows_fused_gu_impl<T, BITS, GS, K, N, WK, TN, 2, JOINED, HAS_CLAMP, HAS_WTS, HAS_GSCALE, HAS_USCALE>(
        x, gw, gs, gb, uw, us, ub, xrow, wts, gscale, uscale, lim_arr, y, Ps, row0 + m_off, expert, m_rows, y_col, sg_k, lane);
  }
}
