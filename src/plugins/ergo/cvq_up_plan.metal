// One threadgroup compacts up to 32 rows into stable per-expert tiles.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const uint threads = threads_per_threadgroup.x;
const uint expert_count = uint(scale_shape[0]);
const uint block = threadgroup_position_in_grid.y;
const uint row0 = block * 32;
const uint slots = (min(uint(ids_shape[0]) - row0, 32u)) * 8;
const uint slot0 = row0 * 8;
const uint max_slots = min(uint(ids_shape[0]), 32u) * 8;
const uint buckets = min(max_slots, expert_count + 1);
const uint max_tiles = (max_slots + (TILE - 1) * buckets) / TILE;
const uint stride = 1 + max_tiles * TILE;
device uint* plan = y + block * stride;

threadgroup uint expert_for[256];
threadgroup uint totals[9];
for (uint p = tid; p < slots; p += threads) expert_for[p] = min(ids[slot0 + p], expert_count);
threadgroup_barrier(mem_flags::mem_threadgroup);

uint count = 0;
if (tid <= expert_count) {
    for (uint p = 0; p < slots; ++p) count += expert_for[p] == tid;
}
const uint tiles = (count + TILE - 1) / TILE;
const uint local = simd_prefix_exclusive_sum(tiles);
const uint simd_total = simd_sum(tiles);
if (lane == 0) totals[simd] = simd_total;
threadgroup_barrier(mem_flags::mem_threadgroup);

uint base = local;
for (uint i = 0; i < simd; ++i) base += totals[i];
uint total = 0;
for (uint i = 0; i < threads / 32; ++i) total += totals[i];
if (tid == 0) plan[0] = total;
for (uint p = total * TILE + tid; p < max_tiles * TILE; p += threads)
    plan[1 + p] = 0xffffffffu;


if (count != 0) {
    device uint* picks = plan + 1 + base * TILE;
    uint j = 0;
    for (uint p = 0; p < slots; ++p) {
        if (expert_for[p] == tid) picks[j++] = slot0 + p;
    }
    for (; j < tiles * TILE; ++j) picks[j] = 0xffffffffu;
}
