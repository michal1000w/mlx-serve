const uint group = thread_position_in_grid.x;
const uint slot = thread_position_in_grid.y;
const uint split = thread_position_in_grid.z;
const uint expert = ids[slot];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t codes_len = size_t(codes_shape[0]) * (codes_ndim == 2 ? size_t(codes_shape[1]) : 1);
threadgroup float gain[128];
threadgroup uint masks[4];
float2 accum[8] = {};
bool invalid = expert >= uint(scale_shape[0]);
if (!invalid) {
    const uint begin = split * SLABS_PER_SPLIT;
    for (uint slab = begin; slab < begin + SLABS_PER_SPLIT; ++slab) {
        const uint descriptor = (expert * 32 + slab) * 4;
        const uint off = slabs[descriptor];
        const uint rate = slabs[descriptor + 2];
        const bool valid = rate >= 4 && rate <= 8 && slabs[descriptor + 1] == 0 && slabs[descriptor + 3] == 0 &&
                           off <= codes_len && 65536 * rate <= codes_len - off;
        for (uint neuron = tid; neuron < 128; neuron += threads_per_threadgroup.x) {
            const uint index = slab * 128 + neuron;
            const float a = x[slot * 4096 + index];
            const bool active = a != 0;
            if (active && valid) gain[neuron] = a * scale[expert * 4096 + index];
            const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
            if (lane == 0) masks[neuron / 32] = mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid) {
            invalid = (masks[0] | masks[1] | masks[2] | masks[3]) != 0;
            if (invalid) break;
        } else if (group < WIDTH / 16) {
            const device uchar* start = codes + size_t(off);
            switch (rate) {
                case 4: msv_ergo_down_slab<4>(start, lut, group, gain, masks, accum); break;
                case 5: msv_ergo_down_slab<5>(start, lut, group, gain, masks, accum); break;
                case 6: msv_ergo_down_slab<6>(start, lut, group, gain, masks, accum); break;
                case 7: msv_ergo_down_slab<7>(start, lut, group, gain, masks, accum); break;
                case 8: msv_ergo_down_slab<8>(start, lut, group, gain, masks, accum); break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

if (group < WIDTH / 16) {
    const size_t out = (size_t(split) * threadgroups_per_grid.y + slot) * WIDTH + group * 16;
    device float2* dst = reinterpret_cast<device float2*>(y + out);
    #pragma unroll
    for (uint pair = 0; pair < 8; ++pair) dst[pair] = invalid ? float2(NAN) : accum[pair];
}
