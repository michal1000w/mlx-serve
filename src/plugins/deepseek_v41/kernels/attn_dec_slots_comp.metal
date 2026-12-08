// Window + compressed-topk batched slot decode attention: up to 11 slots/launch (29/31 Metal bindings).
// grid: (256 * (H / 16), G, 1), threadgroup: (256, 1, 1).
const uint s = threadgroup_position_in_grid.y;
const uint h0 = threadgroup_position_in_grid.x * 16u;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);

const device KT* ring = r0;
const device KT* comp = c0;
switch (s) {
  case 0u: ring = r0; comp = c0; break;
  case 1u: ring = r1; comp = c1; break;
  case 2u: ring = r2; comp = c2; break;
  case 3u: ring = r3; comp = c3; break;
  case 4u: ring = r4; comp = c4; break;
  case 5u: ring = r5; comp = c5; break;
  case 6u: ring = r6; comp = c6; break;
  case 7u: ring = r7; comp = c7; break;
  case 8u: ring = r8; comp = c8; break;
  case 9u: ring = r9; comp = c9; break;
  default: ring = r10; comp = c10; break;
}

threadgroup QT Ks[8 * (D + 8)];
threadgroup float Sp[8 * 16 * 8];
threadgroup QT Ptg[16 * 8];
threadgroup float mx_tg[16];
threadgroup float den_tg[16];
threadgroup float corr_tg[16];
threadgroup float inv_tg[16];
threadgroup uchar valid_tg[8];

msv_dsv41_attn_slot<QT, KT, OT, D, H, RD, 1, K_STRIDE>(
    q, ring, comp, topk, sink, meta, scal, periods, out,
    Ks, Sp, Ptg, mx_tg, den_tg, corr_tg, inv_tg, valid_tg, s, h0, tid, sg, lane);
