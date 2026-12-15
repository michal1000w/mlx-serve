const uint N = x_shape[1] * x_shape[2];
const uint column = thread_position_in_grid.x;
if (column >= N) return;
float sum = 0.0f;
for (uint p = 0; p < uint(x_shape[0]); ++p) {
    sum += x[size_t(p) * N + column];
}
y[column] = bfloat16_t(sum);
