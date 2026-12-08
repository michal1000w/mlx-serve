// y[r] = W[eid[r]] x[xrow[r]] for routes sorted by expert: a threadgroup takes the up to 4 routes of one expert that
// start at a 4-aligned place in its run, and 32 output rows (2 simdgroups of 16); each packed weight is read once for
// those routes and dotted at the run's own width (1 to 4). Affine `BITS`-bit codes as MLX packs them (a
// little-endian bit stream), groups of `GS`.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint3 tg = threadgroup_position_in_grid;
const uint row = tg.z, R = uint(eid_shape[0]);
const uint e = eid[row];
uint first = row;
while (first > 0 && eid[first - 1] == e) --first;
if ((row - first) % 4 != 0) return;
uint n = 1;
while (n < 4 && row + n < R && eid[row + n] == e) ++n;
const uint out_row = tg.y * (2 * MSV_GR_ROWS) + sg * MSV_GR_ROWS;
if (n == 1) msv_gather_rows<T, 1, BITS, GS, K, N>(x, w, scales, biases, xrow, y, e, row, n, out_row, lane);
else if (n == 2) msv_gather_rows<T, 2, BITS, GS, K, N>(x, w, scales, biases, xrow, y, e, row, n, out_row, lane);
else if (n == 3) msv_gather_rows<T, 3, BITS, GS, K, N>(x, w, scales, biases, xrow, y, e, row, n, out_row, lane);
else msv_gather_rows<T, 4, BITS, GS, K, N>(x, w, scales, biases, xrow, y, e, row, n, out_row, lane);
