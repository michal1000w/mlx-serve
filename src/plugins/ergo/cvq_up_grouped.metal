const uint neuron = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.y;
const uint block = thread_position_in_grid.z;
const device uint* plan = groups + size_t(block) * uint(groups_shape[1]);
const size_t codes_len = size_t(codes_shape[0]) * (codes_ndim == 2 ? size_t(codes_shape[1]) : 1);
const uint experts = uint(scale_shape[0]);

if constexpr (LANE_LAYOUT) {
    // All threads stage the sign-exact LUT before the projection can return early.
    threadgroup half cached_lut[256];
    for (uint i = thread_index_in_threadgroup; i < 256; i += threads_per_threadgroup.x) {
        cached_lut[i] = half(lut[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ergo_cvq_up_grouped_project<TILE, true>(
        plan, ids, slabs, codes, codes_len, scale, experts, x, cached_lut, tile, neuron, lane, y);
} else {
    ergo_cvq_up_grouped_project<TILE, false>(
        plan, ids, slabs, codes, codes_len, scale, experts, x, lut, tile, neuron, lane, y);
}
