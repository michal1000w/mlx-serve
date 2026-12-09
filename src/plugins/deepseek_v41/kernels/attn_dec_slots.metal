// Window-only batched slot decode attention: up to 22 slots/launch (28/31 Metal bindings).
// grid: (256 * (H / 16), G, 1), threadgroup: (256, 1, 1).
const uint s = threadgroup_position_in_grid.y;
const uint h0 = threadgroup_position_in_grid.x * 16u;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);

const device KT* ring = r0;
switch (s) {
  case 0u: ring = r0; break;
  case 1u: ring = r1; break;
  case 2u: ring = r2; break;
  case 3u: ring = r3; break;
  case 4u: ring = r4; break;
  case 5u: ring = r5; break;
  case 6u: ring = r6; break;
  case 7u: ring = r7; break;
  case 8u: ring = r8; break;
  case 9u: ring = r9; break;
  case 10u: ring = r10; break;
  case 11u: ring = r11; break;
  case 12u: ring = r12; break;
  case 13u: ring = r13; break;
  case 14u: ring = r14; break;
  case 15u: ring = r15; break;
  case 16u: ring = r16; break;
  case 17u: ring = r17; break;
  case 18u: ring = r18; break;
  case 19u: ring = r19; break;
  case 20u: ring = r20; break;
  default: ring = r21; break;
}

threadgroup QT Ks[8 * (D + 8)];
threadgroup float Sp[8 * 16 * 8];
threadgroup QT Ptg[16 * 8];
threadgroup float mx_tg[16];
threadgroup float den_tg[16];
threadgroup float corr_tg[16];
threadgroup float inv_tg[16];
threadgroup uchar valid_tg[8];

// HAS_COMP=1 prevents M1/M2 unrolling register spill (384 vs 224 threads); k_count == 0 keeps comp/topk unread.
msv_dsv41_attn_slot<QT, KT, OT, D, H, RD, 1>(
    q, ring, ring, meta, sink, meta, scal, periods, out,
    Ks, Sp, Ptg, mx_tg, den_tg, corr_tg, inv_tg, valid_tg, s, h0, tid, sg, lane);
