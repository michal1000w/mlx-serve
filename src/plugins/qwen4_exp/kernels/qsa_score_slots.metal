// Multi-slot portable SIMD QSA block scoring for up to 24 slots/launch (27/31 Metal bindings):
// scores[s, b] = sum_{h=0..3} relu(dot(q[row_g, h], pooled_s[b])) in f32, -FLT_MAX for b >= nb_s.
// grid: (256, ceil(max_nb / 32), G), threadgroup: (256, 1, 1) (8 simdgroups, PPS=4 blocks/sg).
// meta: fixed [49] i32 = [max_nb, nb_0, row_0, ..., nb_23, row_23].
constexpr int NH = 4;
constexpr int DH = 128;
constexpr int SGS = 8;
constexpr int PPS = 4;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32u + lane;
const uint slot = threadgroup_position_in_grid.z;
const int max_nb = meta[0];
const int nb_s = meta[1u + slot * 2u];
const int row_g = meta[2u + slot * 2u];

alignas(16) threadgroup float qs[NH * DH];
for (uint i = tid; i < uint(NH * DH); i += SGS * 32u) {
  qs[i] = float(q[size_t(row_g) * uint(NH * DH) + i]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const device bfloat* pooled = p0;
switch (slot) {
  case 0u: pooled = p0; break;
  case 1u: pooled = p1; break;
  case 2u: pooled = p2; break;
  case 3u: pooled = p3; break;
  case 4u: pooled = p4; break;
  case 5u: pooled = p5; break;
  case 6u: pooled = p6; break;
  case 7u: pooled = p7; break;
  case 8u: pooled = p8; break;
  case 9u: pooled = p9; break;
  case 10u: pooled = p10; break;
  case 11u: pooled = p11; break;
  case 12u: pooled = p12; break;
  case 13u: pooled = p13; break;
  case 14u: pooled = p14; break;
  case 15u: pooled = p15; break;
  case 16u: pooled = p16; break;
  case 17u: pooled = p17; break;
  case 18u: pooled = p18; break;
  case 19u: pooled = p19; break;
  case 20u: pooled = p20; break;
  case 21u: pooled = p21; break;
  case 22u: pooled = p22; break;
  default: pooled = p23; break;
}

const uint c4 = lane * 4u;
const float4 q0 = *((const threadgroup float4*)(qs + 0 * DH + c4));
const float4 q1 = *((const threadgroup float4*)(qs + 1 * DH + c4));
const float4 q2 = *((const threadgroup float4*)(qs + 2 * DH + c4));
const float4 q3 = *((const threadgroup float4*)(qs + 3 * DH + c4));

#pragma clang loop unroll(full)
for (int pp = 0; pp < PPS; ++pp) {
  const int b = (int(threadgroup_position_in_grid.y) * SGS + int(sg)) * PPS + pp;
  if (b >= max_nb) return;
  if (b >= nb_s) {
    if (lane == 0u) scores[size_t(slot) * uint(max_nb) + uint(b)] = -FLT_MAX;
    continue;
  }
  const float4 kv = float4(*((const device vec<bfloat, 4>*)(pooled + size_t(b) * uint(DH) + c4)));
  const float d0 = simd_sum(dot(q0, kv));
  const float d1 = simd_sum(dot(q1, kv));
  const float d2 = simd_sum(dot(q2, kv));
  const float d3 = simd_sum(dot(q3, kv));
  if (lane == 0u) {
    const float r0 = metal::isnan(d0) ? d0 : metal::max(d0, 0.0f);
    const float r1 = metal::isnan(d1) ? d1 : metal::max(d1, 0.0f);
    const float r2 = metal::isnan(d2) ? d2 : metal::max(d2, 0.0f);
    const float r3 = metal::isnan(d3) ? d3 : metal::max(d3, 0.0f);
    scores[size_t(slot) * uint(max_nb) + uint(b)] = (r0 + r1) + (r2 + r3);
  }
}
