const uint neuron = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.y;
const uint block = thread_position_in_grid.z;
const device uint* plan = groups + size_t(block) * uint(groups_shape[1]);
if (tile >= plan[0]) return;
const device uint* picks = plan + 1 + tile * TILE;
const uint expert = ids[picks[0]];
const bool valid_expert = expert < uint(scale_shape[0]);

uint offset = 0;
uint rate = 0;
bool valid = false;
if (valid_expert) {
    const uint slab = (expert * 32 + neuron / 128) * 4;
    offset = slabs[slab];
    rate = slabs[slab + 2];
    const size_t codes_len = size_t(codes_shape[0]) * (codes_ndim == 2 ? size_t(codes_shape[1]) : 1);
    valid = rate >= 5 && rate <= 8 && slabs[slab + 1] == 0 && slabs[slab + 3] == 0
        && size_t(offset) + 65536 * rate <= codes_len;
}
if (!valid) {
    if (lane == 0) {
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (picks[r] != 0xffffffffu)
                y[size_t(picks[r]) * 4096 + neuron] = as_type<float>(0x7fc00000u);
        }
    }
    return;
}

const auto row = codes + size_t(offset) + (neuron % 128) * (512 * rate);
const float gain = scale[expert * 4096 + neuron];
switch (rate) {
    case 5: ergo_cvq_up_grouped_dispatch<5, TILE, LANE_LAYOUT>(row, lut, x, picks, lane, neuron, gain, y); break;
    case 6: ergo_cvq_up_grouped_dispatch<6, TILE, LANE_LAYOUT>(row, lut, x, picks, lane, neuron, gain, y); break;
    case 7: ergo_cvq_up_grouped_dispatch<7, TILE, LANE_LAYOUT>(row, lut, x, picks, lane, neuron, gain, y); break;
    default: ergo_cvq_up_grouped_dispatch<8, TILE, LANE_LAYOUT>(row, lut, x, picks, lane, neuron, gain, y); break;
}
