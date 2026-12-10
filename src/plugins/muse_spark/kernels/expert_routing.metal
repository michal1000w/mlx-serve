// Muse Spark expert routing: stable precise sigmoid(logits * multiplier) + bias, top-K with
// deterministic lowest-index tie-break, all-NaN clamp to [0, E-1], normalized weights.
// grid: (N * 32, 1, 1), threadgroup: (256, 1, 1).
constexpr int R = (E + 31) / 32;
const uint token = thread_position_in_grid.x / 32u;
const uint lane = thread_index_in_simdgroup;
const uint N_toks = uint(params[0]);
if (token >= N_toks) return;

const device float* row = logits + int64_t(token) * int64_t(E);
const float mult = scalars[0];
const float eps = scalars[1];
const float rscale = scalars[2];

float score[R];
float biased[R];
for (int i = 0; i < R; ++i) {
  const int e = int(lane) + 32 * i;
  score[i] = 0.0f;
  biased[i] = -INFINITY;
  if (e < E) {
    const float x = row[e] * mult;
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    score[i] = x < 0.0f ? y : (1.0f - y);
    biased[i] = score[i] + bias[e];
  }
}

float w[K];
for (int k = 0; k < K; ++k) {
  float best = -INFINITY;
  uint best_e = uint(E);
  for (int i = 0; i < R; ++i) {
    const uint e = lane + 32u * uint(i);
    if (int(e) < E && (biased[i] > best || (biased[i] == best && e < best_e))) {
      best = biased[i];
      best_e = e;
    }
  }
  const float top = simd_max(best);
  const uint cand = simd_min((best == top && best_e < uint(E)) ? best_e : uint(E));
  const uint winner = metal::min(cand, uint(E - 1));
  float s = 0.0f;
  for (int i = 0; i < R; ++i) {
    if (lane + 32u * uint(i) == winner) {
      s = score[i];
      biased[i] = -INFINITY;
    }
  }
  w[k] = simd_sum(s);
  if (lane == 0u) {
    inds[int64_t(token) * K + k] = winner;
  }
}

float total = 0.0f;
for (int k = 0; k < K; ++k) {
  total += w[k];
}
if (lane == 0u) {
  const float denom = total + eps;
  for (int k = 0; k < K; ++k) {
    weights[int64_t(token) * K + k] = (w[k] / denom) * rscale;
  }
}
