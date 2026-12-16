// Lay adjacent SIMD lanes' float2 inputs next to each other for each FMA.
const uint dest = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint lane = dest % 32;
const uint pair = (dest / 32) % 8;
const uint group = (dest / (32 * 8)) * 32 + lane;
const auto in = reinterpret_cast<const device packed_vec<float, 2>*>(x);
auto out = reinterpret_cast<device float2*>(y);
out[row * 4096 + dest] = float2(in[row * 4096 + group * 8 + pair]);
