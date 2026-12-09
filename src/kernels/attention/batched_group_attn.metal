constexpr int NSG = 8;
constexpr int TILE_K = 16;
constexpr int ELEMS = D / 32;
constexpr int COL_CHUNK = D / 16;
constexpr int G = HQ / HKV;
constexpr int G_TILES = (G + NSG - 1) / NSG;

uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint tid = thread_position_in_threadgroup.x;
uint tg_x = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;

uint hkv = tg_x / G_TILES;
uint g_tile = tg_x % G_TILES;
uint qg = g_tile * NSG + sg;
bool active = qg < G;

int cap = params[0];
int my_init = clamp(init_len[b], 0, cap);
int g_start = params[1];
int g_end = params[2];

float q_reg[ELEMS];
if (active) {
  size_t q_base = (size_t(b) * HQ + size_t(hkv) * G + qg) * D + lane * ELEMS;
  for (int c = 0; c < ELEMS; c += 4) {
    vec<T, 4> qv = *(const device vec<T, 4>*)(q + q_base + c);
    q_reg[c + 0] = float(qv[0]);
    q_reg[c + 1] = float(qv[1]);
    q_reg[c + 2] = float(qv[2]);
    q_reg[c + 3] = float(qv[3]);
  }
} else {
  for (int i = 0; i < ELEMS; ++i) q_reg[i] = 0.0f;
}

float acc[ELEMS];
for (int i = 0; i < ELEMS; ++i) acc[i] = 0.0f;
float m = -INFINITY;
float l = 0.0f;

threadgroup vec<T, 4> tg_kv[TILE_K][D / 4];
const size_t kv_head_base = (size_t(b) * HKV + hkv) * size_t(cap) * D;
const uint load_row = tid / 16;
const uint load_col = (tid % 16) * COL_CHUNK;

// Pass 1: pre-bind tokens [0 .. my_init)
// Pass 2: post-bind dense group tokens [g_start .. g_end)
for (int pass = 0; pass < 2; ++pass) {
  int seg_start = (pass == 0) ? 0 : g_start;
  int seg_end = (pass == 0) ? my_init : g_end;
  for (int base = seg_start; base < seg_end; base += TILE_K) {
    int tile_len = min(TILE_K, seg_end - base);

    if (int(load_row) < tile_len) {
      size_t k_off = kv_head_base + size_t(base + int(load_row)) * D + load_col;
      for (int c = 0; c < COL_CHUNK; c += 4) {
        tg_kv[load_row][(load_col + c) / 4] = *(const device vec<T, 4>*)(k_buf + k_off + c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scores[TILE_K];
    if (active) {
      for (int k = 0; k < tile_len; ++k) {
        float dot = 0.0f;
        for (int c = 0; c < ELEMS; c += 4) {
          vec<T, 4> kv = tg_kv[k][(lane * ELEMS + c) / 4];
          dot += q_reg[c + 0] * float(kv[0]) + q_reg[c + 1] * float(kv[1]) +
                 q_reg[c + 2] * float(kv[2]) + q_reg[c + 3] * float(kv[3]);
        }
        scores[k] = simd_sum(dot) * scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(load_row) < tile_len) {
      size_t v_off = kv_head_base + size_t(base + int(load_row)) * D + load_col;
      for (int c = 0; c < COL_CHUNK; c += 4) {
        tg_kv[load_row][(load_col + c) / 4] = *(const device vec<T, 4>*)(v_buf + v_off + c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      float tile_m = -INFINITY;
      for (int k = 0; k < tile_len; ++k) {
        float s = scores[k];
        if (metal::isnan(s) || (!metal::isnan(tile_m) && s > tile_m)) tile_m = s;
      }
      float nm = (metal::isnan(m) || (!metal::isnan(tile_m) && m > tile_m)) ? m : tile_m;
      float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
      l *= alpha;
      for (int i = 0; i < ELEMS; ++i) acc[i] *= alpha;
      for (int k = 0; k < tile_len; ++k) {
        float p = (nm == -INFINITY) ? 0.0f : metal::exp(scores[k] - nm);
        l += p;
        for (int c = 0; c < ELEMS; c += 4) {
          vec<T, 4> vv = tg_kv[k][(lane * ELEMS + c) / 4];
          acc[c + 0] += p * float(vv[0]);
          acc[c + 1] += p * float(vv[1]);
          acc[c + 2] += p * float(vv[2]);
          acc[c + 3] += p * float(vv[3]);
        }
      }
      m = nm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (active) {
  float inv_l = 1.0f / l;
  size_t out_base = (size_t(b) * HQ + size_t(hkv) * G + qg) * D + lane * ELEMS;
  for (int c = 0; c < ELEMS; c += 4) {
    *(device vec<T, 4>*)(out + out_base + c) = vec<T, 4>(
      static_cast<T>(acc[c + 0] * inv_l),
      static_cast<T>(acc[c + 1] * inv_l),
      static_cast<T>(acc[c + 2] * inv_l),
      static_cast<T>(acc[c + 3] * inv_l));
  }
}
