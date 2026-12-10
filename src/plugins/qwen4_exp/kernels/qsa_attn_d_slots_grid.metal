// Multi-slot dense bf16 QSA sparse attention split prologue: up to 12 slots/launch (30/31 Metal bindings).
// meta: [Hq, Hk, KB, kv_0, cap_0, ..., kv_11, cap_11] (27 i32s).
const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int qL = 1;
const int Hq = meta[0];
const int Hk = meta[1];
const int gqa = Hq / Hk;
const int KB = meta[2];
const int kL = meta[3 + 2 * bb];
const long cap = meta[4 + 2 * bb];
const device T* kq = kq0;
const device T* vq = vq0;
switch (bb) {
  case 0: kq = kq0; vq = vq0; break;
  case 1: kq = kq1; vq = vq1; break;
  case 2: kq = kq2; vq = vq2; break;
  case 3: kq = kq3; vq = vq3; break;
  case 4: kq = kq4; vq = vq4; break;
  case 5: kq = kq5; vq = vq5; break;
  case 6: kq = kq6; vq = vq6; break;
  case 7: kq = kq7; vq = vq7; break;
  case 8: kq = kq8; vq = vq8; break;
  case 9: kq = kq9; vq = vq9; break;
  case 10: kq = kq10; vq = vq10; break;
  default: kq = kq11; vq = vq11; break;
}
const long qS[4] = {(long)Hq * qL * BD, (long)qL * BD, BD, 1};
const long blS[3] = {(long)qL * KB, KB, 1};
const long kqS[4] = {0, cap * BD, BD, 1};
const long vqS[4] = {0, cap * BD, BD, 1};
pacc += (long)bb * Hq * qL * NSPLIT * BD;
pml += (long)bb * Hq * qL * NSPLIT * 2;
