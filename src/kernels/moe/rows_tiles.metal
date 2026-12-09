// Static-grid tile builder for sorted MoE routes `eid` [R]: emits uint4(row_start, expert, rows, 0) tiles
// of at most BM routes of one expert. `params` = {R, E, max_tiles}. grid (256, 1, 1), threadgroup (256, 1, 1).
const int M = params[0];
const int E = params[1];
const uint max_tiles = uint(params[2]);
const uint lid = thread_index_in_threadgroup;
const uint tg_size = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
threadgroup uint run_start[MAXE];
threadgroup uint run_end[MAXE];
threadgroup uint simd_tot[32];
for (int e = int(lid); e < E; e += int(tg_size)) {
  run_start[e] = 0u;
  run_end[e] = 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = int(lid); i < M; i += int(tg_size)) {
  const uint e = eid[i];
  if (e < uint(E)) {
    if (i == 0 || eid[i - 1] != e) run_start[e] = uint(i);
    if (i + 1 == M || eid[i + 1] != e) run_end[e] = uint(i + 1);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint n_simd = (tg_size + 31u) / 32u;
uint running = 0u;
for (int base = 0; base < E; base += int(tg_size)) {
  const int e = base + int(lid);
  uint start = 0u;
  uint cnt = 0u;
  if (e < E) {
    start = run_start[e];
    const uint end = run_end[e];
    cnt = end > start ? end - start : 0u;
  }
  const uint nt = (cnt + uint(BM) - 1u) / uint(BM);
  const uint local = simd_prefix_exclusive_sum(nt);
  const uint stot = simd_sum(nt);
  if (lane == 0u) simd_tot[sg] = stot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint prefix = 0u;
  uint total = 0u;
  for (uint i = 0u; i < n_simd; ++i) {
    const uint val = simd_tot[i];
    prefix += (i < sg) ? val : 0u;
    total += val;
  }
  const uint off = running + prefix + local;
  for (uint j = 0u; j < nt && off + j < max_tiles; ++j) {
    const uint r = start + j * uint(BM);
    *((device uint4*)tiles + off + j) = uint4(r, uint(e), min(uint(BM), start + cnt - r), 0u);
  }
  running += total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint emitted = min(running, max_tiles);
for (uint t = emitted + lid; t < max_tiles; t += tg_size) {
  *((device uint4*)tiles + t) = uint4(0u);
}
if (lid == 0u) tile_count[0] = emitted;
