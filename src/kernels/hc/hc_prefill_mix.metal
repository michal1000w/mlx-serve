const int idx = thread_position_in_grid.x;
const int n4 = rows * (H / 4);
if (idx >= n4) return;
const int row = idx / (H / 4);
const int col4 = (idx % (H / 4)) * 4;
vec<T, 4> acc = vec<T, 4>(T(0));
const float inv_hc = float(T(1.0f / float(HC)));
for (int h = 0; h < HC; h++) {
  const size_t off = size_t(row * HC + h) * H + col4;
  const vec<T, 4> u = *(const device vec<T, 4>*)(up + off);
  const vec<T, 4> n = *(const device vec<T, 4>*)(normed + off);
  for (int i = 0; i < 4; i++) {
    const T sig = sigtab[as_type<ushort>(u[i])];
    const T prod = T(float(sig) * float(n[i]));
    acc[i] = (h == 0) ? prod : T(float(prod) + float(acc[i]));
  }
}
vec<T, 4> res;
for (int i = 0; i < 4; i++) res[i] = T(float(acc[i]) * inv_hc);
*(device vec<T, 4>*)(out + size_t(row) * H + col4) = res;
