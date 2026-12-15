    const uint neuron = thread_position_in_grid.x / 32;
    const uint slot = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint expert = ids[slot];
    const uint out = slot * 4096 + neuron;
    if (expert >= uint(scale_shape[0])) {
        if (lane == 0) y[out] = as_type<float>(0x7fc00000u);
        return;
    }

    const uint slab = (expert * 32 + neuron / 128) * 4;
    const uint offset = slabs[slab];
    const uint rate = slabs[slab + 2];
    const size_t codes_len = size_t(codes_shape[0]) * (codes_ndim == 2 ? size_t(codes_shape[1]) : 1);
    const uint slab_bytes = 65536 * rate;
    if (rate < 5 || rate > 8 || slabs[slab + 1] != 0 || slabs[slab + 3] != 0 ||
        size_t(offset) + slab_bytes > codes_len) {
        if (lane == 0) y[out] = as_type<float>(0x7fc00000u);
        return;
    }

    const auto row = codes + size_t(offset) + (neuron % 128) * (512 * rate);
    const auto act = x + (slot / 8) * 8192;
    float sum;
    switch (rate) {
        case 5: sum = ergo_cvq_up_dot<5>(row, lut, act, lane); break;
        case 6: sum = ergo_cvq_up_dot<6>(row, lut, act, lane); break;
        case 7: sum = ergo_cvq_up_dot<7>(row, lut, act, lane); break;
        default: sum = ergo_cvq_up_dot<8>(row, lut, act, lane); break;
    }
    if (lane == 0) {
        float value = sum * scale[expert * 4096 + neuron];
        if (value <= 0.0f) value = 0.0f;
        y[out] = value * value;
    }
