// Multi-slot indexer scoring: scores up to 22 slots' compressed index keys against [N, IH, IHD] f32 queries.
// Zero metadata-suffix references so total Metal bindings stay 27/31 (4 shared + 22 key buffers + 1 output).
// grid: (ceil(MAX_NB / 64) * 64, G, 1), threadgroup: (64, 1, 1).
const uint s = threadgroup_position_in_grid.y;
const int n = int(thread_position_in_grid.x);
const uint tid = thread_index_in_threadgroup;
const uint tgn = threads_per_threadgroup.x;
const int max_nb = meta[0];
const int seen = meta[1u + s * 2u];
const int row_g = meta[2u + s * 2u];

threadgroup float qs[IH * IHD];
threadgroup float ws[IH];
for (uint k = tid; k < uint(IH * IHD); k += tgn) {
  qs[k] = q[size_t(row_g) * uint(IH * IHD) + k];
}
for (uint h = tid; h < uint(IH); h += tgn) {
  ws[h] = float(w[size_t(row_g) * uint(IH) + h]) * wsc[0];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (n >= max_nb) return;
if (n >= seen) {
  scores[size_t(s) * uint(max_nb) + uint(n)] = -INFINITY;
  return;
}

const device KT* keys = k0;
switch (s) {
  case 0u: keys = k0; break;
  case 1u: keys = k1; break;
  case 2u: keys = k2; break;
  case 3u: keys = k3; break;
  case 4u: keys = k4; break;
  case 5u: keys = k5; break;
  case 6u: keys = k6; break;
  case 7u: keys = k7; break;
  case 8u: keys = k8; break;
  case 9u: keys = k9; break;
  case 10u: keys = k10; break;
  case 11u: keys = k11; break;
  case 12u: keys = k12; break;
  case 13u: keys = k13; break;
  case 14u: keys = k14; break;
  case 15u: keys = k15; break;
  case 16u: keys = k16; break;
  case 17u: keys = k17; break;
  case 18u: keys = k18; break;
  case 19u: keys = k19; break;
  case 20u: keys = k20; break;
  default: keys = k21; break;
}

float dots[IH];
#pragma clang loop unroll(full)
for (int h = 0; h < IH; ++h) dots[h] = 0.0f;
const device KT* kr = keys + size_t(n) * uint(IHD);
for (int j = 0; j < IHD; ++j) {
  const float kv = float(kr[j]);
  #pragma clang loop unroll(full)
  for (int h = 0; h < IH; ++h) dots[h] += qs[h * IHD + j] * kv;
}
float acc = 0.0f;
#pragma clang loop unroll(full)
for (int h = 0; h < IH; ++h) acc += ws[h] * (metal::isnan(dots[h]) ? dots[h] : metal::max(dots[h], 0.0f));
scores[size_t(s) * uint(max_nb) + uint(n)] = acc;
