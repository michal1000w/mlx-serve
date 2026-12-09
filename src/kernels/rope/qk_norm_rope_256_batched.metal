// Fused per-head RMSNorm + partial RoPE for batched decode (B >= 1, S = 1, HD = 256).
// 2D grid ((HQ + HK) * 64, B, 1) avoids per-batch pipeline compiles and writes contiguous [B, H, 1, 256].
constexpr uint HD = 256;
constexpr uint half_rd = uint(RD) / 2;
uint head_row = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint simd_lane = thread_index_in_simdgroup;
uint simd_group = simdgroup_index_in_threadgroup;
bool is_q = head_row < uint(HQ);
uint head = is_q ? head_row : (head_row - uint(HQ));
size_t off = is_q ? (size_t(b) * uint(HQ) + head) * HD : (size_t(b) * uint(HK) + head) * HD;
const device T* src = is_q ? (q + off) : (k + off);
const device T* w = is_q ? qw : kw;
device T* dst = is_q ? (oq + off) : (ok + off);
uint base = tid * 4;
threadgroup float local_sums[32];
threadgroup float local_inv[1];
threadgroup T nrm[HD];
float acc = 0.0f;
for (uint i = 0; i < 4; ++i) {
    float v = float(src[base + i]);
    acc += v * v;
}
acc = simd_sum(acc);
if (simd_group == 0) {
    local_sums[simd_lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_lane == 0) {
    local_sums[simd_group] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group == 0) {
    acc = simd_sum(local_sums[simd_lane]);
    if (simd_lane == 0) {
        local_inv[0] = metal::precise::rsqrt(acc / float(HD) + float(eps));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = local_inv[0];
for (uint i = 0; i < 4; ++i) {
    nrm[base + i] = NORM ? T(w[base + i] * T(float(src[base + i]) * inv)) : src[base + i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const device float* arow = angles + size_t(b) * uint(RD);
for (uint i = 0; i < 4; ++i) {
    uint j = base + i;
    T r;
    if (j >= uint(RD)) {
        r = nrm[j];
    } else if (j < half_rd) {
        r = T(float(nrm[j]) * arow[j] - float(nrm[j + half_rd]) * arow[half_rd + j]);
    } else {
        r = T(float(nrm[j - half_rd]) * arow[j] + float(nrm[j]) * arow[j - half_rd]);
    }
    dst[j] = r;
}
