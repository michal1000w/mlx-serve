// Portable SIMD QSA block scoring for narrow single-slot widths (S = 1..8):
// scores[r, b] = sum_{h=0..3} relu(dot(q[0, h, r], pooled[0, b])) in f32.
// grid: (256, ceil(nb / 32), 1), threadgroup: (256, 1, 1) (8 simdgroups, PPS=4 blocks/sg).
// Streams each bf16 pooled key once across all S query rows cached in threadgroup memory.
constexpr int NH = 4;
constexpr int DH = 128;
constexpr int SGS = 8;
constexpr int PPS = 4;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32u + lane;
const int nb = pooled_shape[1];

alignas(16) threadgroup float qs[S * NH * DH];
for (uint i = tid; i < uint(S * NH * DH); i += SGS * 32u) {
  const uint r = i >> 9;
  const uint h = (i >> 7) & 3u;
  const uint d = i & 127u;
  qs[i] = float(q[(size_t(h) * uint(S) + r) * uint(DH) + d]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint c4 = lane * 4u;

#pragma clang loop unroll(full)
for (int pp = 0; pp < PPS; ++pp) {
  const int b = (int(threadgroup_position_in_grid.y) * SGS + int(sg)) * PPS + pp;
  if (b >= nb) return;
  const float4 kv = float4(*((const device vec<bfloat, 4>*)(pooled + size_t(b) * uint(DH) + c4)));
  for (int r = 0; r < S; ++r) {
    const threadgroup float* qr = qs + (r * NH) * DH + c4;
    const float4 q0 = *((const threadgroup float4*)(qr + 0 * DH));
    const float4 q1 = *((const threadgroup float4*)(qr + 1 * DH));
    const float4 q2 = *((const threadgroup float4*)(qr + 2 * DH));
    const float4 q3 = *((const threadgroup float4*)(qr + 3 * DH));
    const float d0 = simd_sum(dot(q0, kv));
    const float d1 = simd_sum(dot(q1, kv));
    const float d2 = simd_sum(dot(q2, kv));
    const float d3 = simd_sum(dot(q3, kv));
    if (lane == 0u) {
      const float r0 = metal::isnan(d0) ? d0 : metal::max(d0, 0.0f);
      const float r1 = metal::isnan(d1) ? d1 : metal::max(d1, 0.0f);
      const float r2 = metal::isnan(d2) ? d2 : metal::max(d2, 0.0f);
      const float r3 = metal::isnan(d3) ? d3 : metal::max(d3, 0.0f);
      scores[size_t(r) * size_t(nb) + size_t(b)] = (r0 + r1) + (r2 + r3);
    }
  }
}
