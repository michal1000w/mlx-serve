//! Persistent batched KV + QSA ring/pooled-block group state for qwen4_exp.
//!
//! While a batch of N decode slots stays within the dense QSA token budget (`kv <= budget + ratio - 1`)
//! with bounded padding waste, all N slots share one `[N, kv_h, cap, hd]` K/V buffer and one circular
//! `[N, 32, 128]` QSA key ring per full-attention layer. Each tick runs O(1) MLX ops per layer (two
//! donated slice_updates + one `batched_group_attn` + one `qsa_batched_pool_rope`) instead of O(N)
//! per-slot loops. Exiting, cancelled, solo-fallback, or budget-crossing slots flush their exact
//! post-bind tokens and QSA history back into their individual `KVCache` and `SSMCacheEntry` before
//! prefix-cache commit or solo execution.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../mlx/kernel_cache.zig").KernelCfgCache;
const log = @import("../../sdk/util/log.zig");
const system = @import("../../sdk/util/system.zig");
const Trunk = @import("trunk.zig").Trunk;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const groupBatchedAttn = @import("../../sdk/blocks/attention/batched.zig").groupBatchedAttn;
const QSA_RING_ROWS = @import("qsa/history.zig").QSA_RING_ROWS;
const qsaEntrySatisfiesForward = @import("qsa/checkpoint.zig").qsaEntrySatisfiesForward;
const qsaHistoryRows = @import("qsa/checkpoint.zig").qsaHistoryRows;

pub const QSA_BATCHED_POOL_ROPE_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_batched_pool_rope.metal");

/// Minimum group width to bind persistent KV/QSA buffers (keeps B=2 proof tape untouched).
pub const MIN_GROUP_SLOTS: usize = 4;
/// Floor for dead-gap KV bytes when binding heterogeneous slots (<= 32 GiB Macs).
pub const MAX_DEAD_GAP_BYTES: u64 = 256 * 1024 * 1024;
const MAX_DEAD_GAP_CEILING_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const KV_CAP_STEP: c_int = 128;
const POOLED_CAP_STEP: c_int = 64;
const CONCAT_CHUNK_MAX: usize = 64;
const FLUSH_EVAL_BATCH: usize = 16;

/// RAM-scaled dead-gap cap (`clamp(total_ram / 128, 256 MiB, 2 GiB)`) so wide heterogeneous batches
/// (e.g. 512 slots on 512 GiB UMA) stay on persistent group KV+QSA while bounded by the 1.5x pad guard.
pub fn deadGapCapBytes(total_ram: u64) u64 {
    if (total_ram == 0) return MAX_DEAD_GAP_BYTES;
    return @max(MAX_DEAD_GAP_BYTES, @min(MAX_DEAD_GAP_CEILING_BYTES, total_ram / 128));
}

fn evalBatchStride(n: usize) usize {
    if (n >= 256) return 2;
    if (n >= 64) return 4;
    return 0;
}

fn concatAxis0Chunked(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
    if (parts.len <= CONCAT_CHUNK_MAX) {
        const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
        return out;
    }
    var chunks: [(MAX_BATCH_ROWS + CONCAT_CHUNK_MAX - 1) / CONCAT_CHUNK_MAX]mlx.mlx_array = undefined;
    var n_chunks: usize = 0;
    defer for (chunks[0..n_chunks]) |c| {
        _ = mlx.mlx_array_free(c);
    };
    var i: usize = 0;
    while (i < parts.len) : (i += CONCAT_CHUNK_MAX) {
        const end = @min(parts.len, i + CONCAT_CHUNK_MAX);
        const vec = mlx.mlx_vector_array_new_data(parts[i..end].ptr, end - i);
        defer _ = mlx.mlx_vector_array_free(vec);
        var ch = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ch);
        try mlx.check(mlx.mlx_concatenate_axis(&ch, vec, 0, s));
        chunks[n_chunks] = ch;
        n_chunks += 1;
    }
    const vec = mlx.mlx_vector_array_new_data(chunks[0..n_chunks].ptr, n_chunks);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

const PoolRopeKey = struct {
    n: c_int,
    r: c_int,
    rd: c_int,
    dt: mlx.mlx_dtype,
};

var pool_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var pool_rope_cfgs = KernelCfgCache(PoolRopeKey, 1, 16){};

/// One launch across N slots: for slots completing a QSA block (`(init_len[b] + group_ticks + 1) % R == 0`),
/// averages the last R rows of the circular `ring_buf`, RMS-norms, and partial-RoPEs into `out [N, 1, 128]`.
/// Non-completing slots preserve `pooled_prev[b]`. Bit-identical to `qsaPoolNormRopeFused`.
pub fn qsaBatchedPoolRope(
    s: mlx.mlx_stream,
    ring_buf: mlx.mlx_array,
    pooled_prev: mlx.mlx_array,
    init_len: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    cosv: mlx.mlx_array,
    sinv: mlx.mlx_array,
    ring_pos: c_int,
    group_ticks: c_int,
    ratio: c_int,
    rope_dims: c_int,
    eps: f32,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or mlx.cudaAvailable()) return null;
    if (ratio < 1 or ratio > 8 or rope_dims <= 0 or rope_dims > 128 or @rem(rope_dims, 8) != 0) return null;
    if (ring_pos < 0 or ring_pos >= QSA_RING_ROWS or group_ticks < 0) return null;
    for ([_]mlx.mlx_array{ ring_buf, pooled_prev, init_len, norm_w, cosv, sinv }) |arr|
        if (arr.ctx == null) return null;
    const rsh = mlx.getShape(ring_buf);
    if (rsh.len != 3 or rsh[1] != QSA_RING_ROWS or rsh[2] != 128) return null;
    const n = rsh[0];
    if (n < 1) return null;
    const n_u: usize = @intCast(n);
    const dt = mlx.mlx_array_dtype(ring_buf);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(pooled_prev) != dt or mlx.mlx_array_dtype(norm_w) != dt) return null;
    if (mlx.mlx_array_dtype(cosv) != dt or mlx.mlx_array_dtype(sinv) != dt) return null;
    if (mlx.mlx_array_size(pooled_prev) != n_u * 128 or mlx.mlx_array_size(norm_w) != 128) return null;
    if (mlx.mlx_array_size(cosv) != n_u * @as(usize, @intCast(rope_dims)) or mlx.mlx_array_size(sinv) != n_u * @as(usize, @intCast(rope_dims))) return null;
    if (mlx.mlx_array_ndim(init_len) != 1 or mlx.mlx_array_dtype(init_len) != .int32 or mlx.mlx_array_size(init_len) != n_u) return null;

    if (pool_rope_kernel == null) {
        const ins = [_][*:0]const u8{ "ring_buf", "pooled_prev", "init_len", "params", "norm_w", "cosv", "sinv", "eps", "inv_r" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_qsa_batched_pool_rope", iv, ov, QSA_BATCHED_POOL_ROPE_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        pool_rope_kernel = k;
    }

    const key = PoolRopeKey{ .n = n, .r = ratio, .rd = rope_dims, .dt = dt };
    const cfg = if (pool_rope_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n, 1, 128 }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "R", ratio));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RING_ROWS", QSA_RING_ROWS));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RD", rope_dims));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HALF", @divExact(rope_dims, 2)));
        pool_rope_cfgs.put(key, .{c});
        break :blk c;
    };

    const params_data = [_]i32{ ring_pos, group_ticks };
    const params_arr = mlx.mlx_array_new_data(&params_data, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params_arr);
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const inv_r_arr = mlx.mlx_array_new_float(1.0 / @as(f32, @floatFromInt(ratio)));
    defer _ = mlx.mlx_array_free(inv_r_arr);

    const ins = [_]mlx.mlx_array{ ring_buf, pooled_prev, init_len, params_arr, norm_w, cosv, sinv, eps_arr, inv_r_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, pool_rope_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const Member = struct {
    key: usize = 0,
    gen: u64 = 0,
    cache: *KVCache = undefined,
    ssm_entries: []SSMCacheEntry = &.{},
    init_len: c_int = 0,
    init_held: c_int = 0,
    init_pooled_blocks: c_int = 0,
    flushed: bool = false,
};

pub const LayerBuf = struct {
    k_buf: mlx.mlx_array = .{ .ctx = null },
    v_buf: mlx.mlx_array = .{ .ctx = null },
    ring_buf: mlx.mlx_array = .{ .ctx = null },
    pooled_pending: mlx.mlx_array = .{ .ctx = null },
    pooled_buf: mlx.mlx_array = .{ .ctx = null },
    pooled_cap: c_int = 0,
    pooled_written: c_int = 0,
    // Staged per-tick QSA updates committed atomically in `finishTick` and discarded in `abortTick`.
    tick_ring_buf: mlx.mlx_array = .{ .ctx = null },
    tick_pooled_pending: mlx.mlx_array = .{ .ctx = null },
    tick_pooled_buf: mlx.mlx_array = .{ .ctx = null },
    tick_pooled_cap: c_int = 0,
    tick_pooled_inc: bool = false,

    fn discardTick(self: *LayerBuf) void {
        inline for (.{ &self.tick_ring_buf, &self.tick_pooled_pending, &self.tick_pooled_buf }) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
            p.* = .{ .ctx = null };
        }
        self.tick_pooled_cap = 0;
        self.tick_pooled_inc = false;
    }

    fn commitTick(self: *LayerBuf) void {
        if (self.tick_ring_buf.ctx != null) {
            if (self.ring_buf.ctx != null) _ = mlx.mlx_array_free(self.ring_buf);
            self.ring_buf = self.tick_ring_buf;
            self.tick_ring_buf = .{ .ctx = null };
        }
        if (self.tick_pooled_pending.ctx != null) {
            if (self.pooled_pending.ctx != null) _ = mlx.mlx_array_free(self.pooled_pending);
            self.pooled_pending = self.tick_pooled_pending;
            self.tick_pooled_pending = .{ .ctx = null };
        }
        if (self.tick_pooled_buf.ctx != null) {
            if (self.pooled_buf.ctx != null) _ = mlx.mlx_array_free(self.pooled_buf);
            self.pooled_buf = self.tick_pooled_buf;
            self.tick_pooled_buf = .{ .ctx = null };
            if (self.tick_pooled_cap > self.pooled_cap) self.pooled_cap = self.tick_pooled_cap;
        }
        if (self.tick_pooled_inc) self.pooled_written += 1;
        self.tick_pooled_cap = 0;
        self.tick_pooled_inc = false;
    }

    fn deinit(self: *LayerBuf) void {
        self.discardTick();
        inline for (.{ &self.k_buf, &self.v_buf, &self.ring_buf, &self.pooled_pending, &self.pooled_buf }) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
            p.* = .{ .ctx = null };
        }
        self.pooled_cap = 0;
        self.pooled_written = 0;
    }

    fn bytes(self: *const LayerBuf) u64 {
        var total: u64 = 0;
        inline for (.{ self.k_buf, self.v_buf, self.ring_buf, self.pooled_pending, self.pooled_buf }) |a| {
            if (a.ctx != null) total += @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
        }
        return total;
    }
};

pub const GroupKvQsaState = struct {
    live: bool = false,
    tick_active: bool = false,
    n: usize = 0,
    n_attn: usize = 0,
    kv_h: c_int = 0,
    hd: c_int = 0,
    ratio: c_int = 0,
    rope_dims: c_int = 0,
    n_idx: c_int = 0,
    idx_hd: c_int = 0,
    dt: mlx.mlx_dtype = .bfloat16,
    cap: c_int = 0,
    group_start: c_int = 0,
    group_ticks: c_int = 0,
    init_len_arr: mlx.mlx_array = .{ .ctx = null },
    tick_any_completes: bool = false,
    tick_cos: mlx.mlx_array = .{ .ctx = null },
    tick_sin: mlx.mlx_array = .{ .ctx = null },
    members: [MAX_BATCH_ROWS]Member = undefined,
    layer_map: []?usize = &.{},
    attn_layers: []u32 = &.{},
    layers: []LayerBuf = &.{},
    allocator: ?std.mem.Allocator = null,

    pub var engaged_logged: bool = false;

    pub fn deinit(self: *GroupKvQsaState) void {
        self.clear();
        if (self.allocator) |a| {
            if (self.layer_map.len > 0) a.free(self.layer_map);
            if (self.attn_layers.len > 0) a.free(self.attn_layers);
            if (self.layers.len > 0) a.free(self.layers);
        }
        self.layer_map = &.{};
        self.attn_layers = &.{};
        self.layers = &.{};
        self.allocator = null;
    }

    pub fn clear(self: *GroupKvQsaState) void {
        for (self.layers) |*lb| lb.deinit();
        if (self.init_len_arr.ctx != null) _ = mlx.mlx_array_free(self.init_len_arr);
        if (self.tick_cos.ctx != null) _ = mlx.mlx_array_free(self.tick_cos);
        if (self.tick_sin.ctx != null) _ = mlx.mlx_array_free(self.tick_sin);
        self.init_len_arr = .{ .ctx = null };
        self.tick_cos = .{ .ctx = null };
        self.tick_sin = .{ .ctx = null };
        self.live = false;
        self.tick_active = false;
        self.n = 0;
        self.cap = 0;
        self.group_start = 0;
        self.group_ticks = 0;
        self.tick_any_completes = false;
    }

    pub fn residentBytes(self: *const GroupKvQsaState) u64 {
        if (!self.live) return 0;
        var total: u64 = 0;
        for (self.layers) |*lb| total += lb.bytes();
        return total;
    }

    fn ensureLayerMap(self: *GroupKvQsaState, trunk: *Trunk) !void {
        if (self.layer_map.len == trunk.moe_layers.len and self.layers.len > 0) return;
        const a = trunk.allocator;
        if (self.allocator) |old_a| {
            if (self.layer_map.len > 0) old_a.free(self.layer_map);
            if (self.attn_layers.len > 0) old_a.free(self.attn_layers);
            if (self.layers.len > 0) {
                for (self.layers) |*lb| lb.deinit();
                old_a.free(self.layers);
            }
            self.layer_map = &.{};
            self.attn_layers = &.{};
            self.layers = &.{};
        }
        self.allocator = a;
        var count: usize = 0;
        for (trunk.moe_layers) |*lw| {
            if (!lw.is_linear) count += 1;
        }
        self.layer_map = try a.alloc(?usize, trunk.moe_layers.len);
        self.attn_layers = try a.alloc(u32, count);
        self.layers = try a.alloc(LayerBuf, count);
        @memset(self.layer_map, null);
        for (self.layers) |*lb| lb.* = .{};
        var ai: usize = 0;
        for (trunk.moe_layers, 0..) |*lw, l| {
            if (!lw.is_linear) {
                self.layer_map[l] = ai;
                self.attn_layers[ai] = @intCast(l);
                ai += 1;
            }
        }
        self.n_attn = count;
    }

    fn firstAttnLayer(trunk: *const Trunk) ?usize {
        for (trunk.moe_layers, 0..) |*lw, l| {
            if (!lw.is_linear) return l;
        }
        return null;
    }

    pub fn eligible(trunk: *const Trunk, ctxs: []const *ForwardCtx, seq_len: c_int, capture_ssm: bool) bool {
        if (ctxs.len < MIN_GROUP_SLOTS or ctxs.len > MAX_BATCH_ROWS) return false;
        if (seq_len != 1 or capture_ssm) return false;
        if (!mlx.streamIsGpu(trunk.s) or mlx.cudaAvailable()) return false;
        if (trunk.persistent_group_state_override == false or trunk.batched_kv_append_override == false) return false;
        const cfg = &trunk.config;
        if (cfg.head_dim != 256 and cfg.head_dim != 128) return false;
        if (cfg.indexer_n_heads > 0) {
            if (cfg.indexer_head_dim != 128) return false;
            const rd: c_int = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
            if (rd <= 0 or rd > 128 or @rem(rd, 8) != 0) return false;
        }
        const ratio: c_int = @intCast(cfg.indexer_compress_ratio);
        const budget: c_int = @intCast(cfg.indexer_budget);
        if (budget > 0 and (ratio < 1 or ratio > 8)) return false;
        const first_l = firstAttnLayer(trunk) orelse return false;

        var n_attn: u64 = 0;
        for (trunk.moe_layers) |*lw| {
            if (!lw.is_linear) n_attn += 1;
        }

        var max_init: u64 = 0;
        var sum_init: u64 = 0;
        var expected_dt: ?mlx.mlx_dtype = null;
        for (ctxs) |sc| {
            if (sc.cache.config.scheme != .off) return false;
            if (sc.mrope_pos != null or sc.qsa_entry != null or sc.qsa_pos_base != 0) return false;
            const entries = sc.ssm_entries orelse return false;
            if (entries.len != trunk.moe_layers.len) return false;
            const kv_len: c_int = @intCast(sc.moe_seq_offset.*);
            if (kv_len < 0) return false;
            if (sc.cache.seqLen(@intCast(first_l)) != @as(usize, @intCast(kv_len))) return false;
            if (budget > 0 and kv_len + 1 > budget + ratio - 1) return false;
            // Verify QSA history on the first full-attention layer satisfies forward.
            if (cfg.indexer_n_heads > 0 and !qsaEntrySatisfiesForward(&entries[first_l], kv_len)) return false;
            if (kv_len > 0) {
                if (!sc.cache.entries[first_l].initialized) return false;
                const k_arr = sc.cache.entries[first_l].keys;
                if (k_arr.ctx == null) return false;
                const dt = mlx.mlx_array_dtype(k_arr);
                if (dt != .bfloat16 and dt != .float16) return false;
                if (expected_dt) |edt| {
                    if (dt != edt) return false;
                } else expected_dt = dt;
            }
            const kl_u: u64 = @intCast(kv_len);
            max_init = @max(max_init, kl_u);
            sum_init += kl_u;
        }
        const eff_dt = expected_dt orelse trunk.config.actDtype();
        if (eff_dt != .bfloat16 and eff_dt != .float16) return false;
        const n_u: u64 = ctxs.len;
        // Pad waste guard: at most 1.5x when max_init >= 64.
        if (max_init >= 64 and max_init * n_u * 2 > sum_init * 3) return false;
        // Dead-gap OOM guard: scales with host RAM (256 MiB..2 GiB) alongside the 1.5x pad guard above.
        const dead_tokens = max_init * n_u - sum_init;
        const dead_bytes = dead_tokens * n_attn * 2 * @as(u64, cfg.num_key_value_heads) * @as(u64, cfg.head_dim) * 2;
        if (dead_bytes > deadGapCapBytes(system.getTotalMemBytes())) return false;
        return true;
    }

    pub fn matches(self: *const GroupKvQsaState, trunk: *const Trunk, ctxs: []const *ForwardCtx) bool {
        if (!self.live or self.n != ctxs.len) return false;
        const budget: c_int = @intCast(trunk.config.indexer_budget);
        const ratio: c_int = @intCast(trunk.config.indexer_compress_ratio);
        for (ctxs, 0..) |sc, i| {
            const m = &self.members[i];
            if (m.flushed) return false;
            if (sc.cache.config.scheme != .off or sc.mrope_pos != null or sc.qsa_entry != null or sc.qsa_pos_base != 0) return false;
            const entries = sc.ssm_entries orelse return false;
            if (entries.len == 0) return false;
            if (m.key != @intFromPtr(entries.ptr) or m.gen != entries[0].member_gen or m.cache != sc.cache) return false;
            const cur_len = m.init_len + self.group_ticks;
            if (cur_len != @as(c_int, @intCast(sc.moe_seq_offset.*))) return false;
            if (budget > 0 and cur_len + 1 > budget + ratio - 1) return false;
        }
        return true;
    }

    /// Called at the start of `forwardMoeBatchedRows`. Returns true when the group handles KV + QSA for this tick.
    pub fn prepareTick(self: *GroupKvQsaState, trunk: *Trunk, ctxs: []const *ForwardCtx, seq_len: c_int, capture_ssm: bool) !bool {
        self.tick_active = false;
        // Check a live group match before `eligible()`: while bound, each member's own KV and QSA
        // arrays remain frozen at `init_len` until flush, so `eligible()`'s per-slot checks only apply at bind.
        if (self.live and seq_len == 1 and !capture_ssm and
            trunk.persistent_group_state_override != false and
            trunk.batched_kv_append_override != false and
            self.matches(trunk, ctxs))
        {
            try self.prepareTickCosSin(trunk);
            self.tick_active = true;
            return true;
        }
        if (self.live) try self.flushAll(trunk);
        if (!eligible(trunk, ctxs, seq_len, capture_ssm)) return false;
        try self.bind(trunk, ctxs);
        try self.prepareTickCosSin(trunk);
        self.tick_active = true;
        if (!engaged_logged) {
            engaged_logged = true;
            log.info("[batched] persistent group KV+QSA engaged (slots={d}, layers={d}, start={d}, cap={d})\n", .{ self.n, self.n_attn, self.group_start, self.cap });
        }
        return true;
    }

    fn bind(self: *GroupKvQsaState, trunk: *Trunk, ctxs: []const *ForwardCtx) !void {
        try self.ensureLayerMap(trunk);
        const cfg = &trunk.config;
        const s = trunk.s;
        const n = ctxs.len;
        const n_c: c_int = @intCast(n);
        self.n = n;
        self.kv_h = @intCast(cfg.num_key_value_heads);
        self.hd = @intCast(cfg.head_dim);
        self.ratio = @intCast(@max(cfg.indexer_compress_ratio, 1));
        self.rope_dims = @intFromFloat(@as(f32, @floatFromInt(cfg.head_dim)) * cfg.partial_rotary_factor);
        self.n_idx = @intCast(cfg.indexer_n_heads);
        self.idx_hd = @intCast(cfg.indexer_head_dim);
        self.dt = trunk.config.actDtype();
        self.group_ticks = 0;

        var max_init: c_int = 0;
        var init_buf: [MAX_BATCH_ROWS]i32 = undefined;
        for (ctxs, 0..) |sc, i| {
            const entries = sc.ssm_entries.?;
            const il: c_int = @intCast(sc.moe_seq_offset.*);
            if (il > 0 and self.attn_layers.len > 0) {
                const k0 = sc.cache.entries[self.attn_layers[0]].keys;
                if (k0.ctx != null) self.dt = mlx.mlx_array_dtype(k0);
            }
            const ih: c_int = if (self.n_idx > 0 and self.attn_layers.len > 0 and entries[self.attn_layers[0]].aux_state.ctx != null)
                @min(mlx.getShape(entries[self.attn_layers[0]].aux_state)[1], QSA_RING_ROWS)
            else
                0;
            self.members[i] = .{
                .key = @intFromPtr(entries.ptr),
                .gen = if (entries.len > 0) entries[0].member_gen else 0,
                .cache = sc.cache,
                .ssm_entries = entries,
                .init_len = il,
                .init_held = ih,
                .init_pooled_blocks = @divTrunc(il, self.ratio),
                .flushed = false,
            };
            init_buf[i] = il;
            max_init = @max(max_init, il);
        }
        self.group_start = max_init;
        self.cap = @divTrunc(max_init + KV_CAP_STEP, KV_CAP_STEP) * KV_CAP_STEP;
        self.init_len_arr = mlx.mlx_array_new_data(init_buf[0..n].ptr, &[_]c_int{n_c}, 1, .int32);
        errdefer self.clear();

        const zero_scalar = try scalarZero(self.dt, s);
        defer _ = mlx.mlx_array_free(zero_scalar);
        const pad_axis2 = [_]c_int{2};
        const pad_axis1 = [_]c_int{1};

        var k_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var v_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var r_parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;

        const eval_stride = evalBatchStride(n);
        var eval_from: usize = 0;

        for (self.attn_layers, 0..) |layer, ai| {
            const lb = &self.layers[ai];
            // Build k_buf and v_buf: [N, kv_h, cap, hd] with each slot's pre-bind KV at [0..init_len[b]).
            if (max_init == 0) {
                lb.k_buf = mlx.mlx_array_new();
                lb.v_buf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&lb.k_buf, &[_]c_int{ n_c, self.kv_h, self.cap, self.hd }, 4, self.dt, s));
                try mlx.check(mlx.mlx_zeros(&lb.v_buf, &[_]c_int{ n_c, self.kv_h, self.cap, self.hd }, 4, self.dt, s));
            } else {
                var built: usize = 0;
                defer for (0..built) |j| {
                    _ = mlx.mlx_array_free(k_parts[j]);
                    _ = mlx.mlx_array_free(v_parts[j]);
                };
                for (0..n) |i| {
                    const m = &self.members[i];
                    var kp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(kp);
                    var vp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(vp);
                    if (m.init_len == 0) {
                        try mlx.check(mlx.mlx_zeros(&kp, &[_]c_int{ 1, self.kv_h, self.cap, self.hd }, 4, self.dt, s));
                        try mlx.check(mlx.mlx_zeros(&vp, &[_]c_int{ 1, self.kv_h, self.cap, self.hd }, 4, self.dt, s));
                    } else {
                        var dv = try m.cache.denseView(layer, s);
                        defer dv.deinit();
                        const pad_hi = self.cap - m.init_len;
                        try mlx.check(mlx.mlx_pad(&kp, dv.k, &pad_axis2, 1, &[_]c_int{0}, 1, &[_]c_int{pad_hi}, 1, zero_scalar, "constant", s));
                        try mlx.check(mlx.mlx_pad(&vp, dv.v, &pad_axis2, 1, &[_]c_int{0}, 1, &[_]c_int{pad_hi}, 1, zero_scalar, "constant", s));
                    }
                    k_parts[i] = kp;
                    v_parts[i] = vp;
                    built = i + 1;
                }
                lb.k_buf = try concatAxis0Chunked(s, k_parts[0..n]);
                lb.v_buf = try concatAxis0Chunked(s, v_parts[0..n]);
            }

            // Build QSA circular ring [N, 32, 128] aligned so every slot's most recent pre-bind raw key sits at index 31.
            if (self.n_idx > 0) {
                var r_built: usize = 0;
                defer for (0..r_built) |j| {
                    _ = mlx.mlx_array_free(r_parts[j]);
                };
                for (0..n) |i| {
                    const e = &self.members[i].ssm_entries[layer];
                    var rp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(rp);
                    if (e.aux_state.ctx == null) {
                        try mlx.check(mlx.mlx_zeros(&rp, &[_]c_int{ 1, QSA_RING_ROWS, self.idx_hd }, 3, self.dt, s));
                    } else {
                        const sh = mlx.getShape(e.aux_state);
                        const rows = sh[1];
                        if (rows == QSA_RING_ROWS) {
                            _ = mlx.mlx_array_set(&rp, e.aux_state);
                        } else if (rows > QSA_RING_ROWS) {
                            try mlx.check(mlx.mlx_slice(&rp, e.aux_state, &[_]c_int{ 0, rows - QSA_RING_ROWS, 0 }, 3, &[_]c_int{ 1, rows, self.idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                        } else {
                            // Left-pad so the last raw key sits at index QSA_RING_ROWS - 1 (31).
                            const pad_lo = QSA_RING_ROWS - rows;
                            try mlx.check(mlx.mlx_pad(&rp, e.aux_state, &pad_axis1, 1, &[_]c_int{pad_lo}, 1, &[_]c_int{0}, 1, zero_scalar, "constant", s));
                        }
                    }
                    r_parts[i] = rp;
                    r_built = i + 1;
                }
                lb.ring_buf = try concatAxis0Chunked(s, r_parts[0..n]);

                lb.pooled_pending = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&lb.pooled_pending, &[_]c_int{ n_c, 1, self.idx_hd }, 3, self.dt, s));
                lb.pooled_cap = POOLED_CAP_STEP;
                lb.pooled_written = 0;
                lb.pooled_buf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&lb.pooled_buf, &[_]c_int{ n_c, lb.pooled_cap, self.idx_hd }, 3, self.dt, s));
            }
            if (eval_stride > 0 and ((ai + 1 - eval_from) >= eval_stride or ai + 1 == self.attn_layers.len)) {
                try evalLayerBufs(self.layers[eval_from .. ai + 1]);
                eval_from = ai + 1;
            }
        }
        self.live = true;
    }

    /// Precomputes `[N, rope_dims]` cos/sin once per tick for any slot completing a QSA block.
    fn prepareTickCosSin(self: *GroupKvQsaState, trunk: *Trunk) !void {
        if (self.n_idx == 0) {
            self.tick_any_completes = false;
            return;
        }
        var any = false;
        for (0..self.n) |i| {
            const h = self.members[i].init_len + self.group_ticks;
            if (@mod(h + 1, self.ratio) == 0) {
                any = true;
                break;
            }
        }
        self.tick_any_completes = any;
        if (!any) return;

        if (self.tick_cos.ctx != null) _ = mlx.mlx_array_free(self.tick_cos);
        if (self.tick_sin.ctx != null) _ = mlx.mlx_array_free(self.tick_sin);
        self.tick_cos = .{ .ctx = null };
        self.tick_sin = .{ .ctx = null };

        const rd: usize = @intCast(self.rope_dims);
        const half: usize = rd / 2;
        const a = trunk.allocator;
        var inv_freq_buf: [64]f64 = undefined;
        std.debug.assert(half <= inv_freq_buf.len);
        const inv_freq = inv_freq_buf[0..half];
        if (trunk.yarnActive()) {
            const yf = trunk.yarn_inv_freq.?;
            std.debug.assert(yf.len == half);
            @memcpy(inv_freq, yf);
        } else {
            const log_theta = @log(@as(f64, trunk.config.rope_theta));
            for (0..half) |j| {
                inv_freq[j] = @exp(-@as(f64, @floatFromInt(j)) * 2.0 * log_theta / @as(f64, @floatFromInt(rd)));
            }
        }
        const cos_f32 = try a.alloc(f32, self.n * rd);
        defer a.free(cos_f32);
        const sin_f32 = try a.alloc(f32, self.n * rd);
        defer a.free(sin_f32);
        const mscale: f64 = if (trunk.yarnActive()) @as(f64, trunk.config.yarn_attention_factor) else 1.0;

        for (0..self.n) |i| {
            const h = self.members[i].init_len + self.group_ticks;
            const blk_start: f64 = @floatFromInt(h + 1 - self.ratio);
            const row_c = cos_f32[i * rd ..][0..rd];
            const row_s = sin_f32[i * rd ..][0..rd];
            for (0..half) |j| {
                const ang = blk_start * inv_freq[j];
                const cv: f32 = @floatCast(@cos(ang) * mscale);
                const sv: f32 = @floatCast(@sin(ang) * mscale);
                row_c[j] = cv;
                row_c[half + j] = cv;
                row_s[j] = sv;
                row_s[half + j] = sv;
            }
        }
        const shape = [_]c_int{ @intCast(self.n), self.rope_dims };
        const cf = mlx.mlx_array_new_data(cos_f32.ptr, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(cf);
        const sf = mlx.mlx_array_new_data(sin_f32.ptr, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(sf);
        self.tick_cos = mlx.mlx_array_new();
        self.tick_sin = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&self.tick_cos, cf, self.dt, trunk.s));
        try mlx.check(mlx.mlx_astype(&self.tick_sin, sf, self.dt, trunk.s));
    }

    /// Updates the group's QSA raw key ring and pooled blocks for `layer` in O(1) ops.
    pub fn stepQsa(self: *GroupKvQsaState, trunk: *Trunk, layer: u32, qk: mlx.mlx_array, norm_w: mlx.mlx_array) !void {
        const ai = self.layer_map[layer] orelse return error.InvalidAttnLayer;
        const lb = &self.layers[ai];
        const s = trunk.s;
        const n_c: c_int = @intCast(self.n);

        var k_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_raw);
        try mlx.check(mlx.mlx_slice(
            &k_raw,
            qk,
            &[_]c_int{ 0, 0, self.n_idx * self.idx_hd },
            3,
            &[_]c_int{ n_c, 1, (self.n_idx + 1) * self.idx_hd },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));

        lb.discardTick();
        const ring_slot: c_int = @mod(self.group_ticks, QSA_RING_ROWS);
        lb.tick_ring_buf = try sliceUpdate3New(lb.ring_buf, k_raw, n_c, ring_slot, self.idx_hd, s);

        if (self.tick_any_completes) {
            lb.tick_pooled_pending = (try qsaBatchedPoolRope(
                s,
                lb.tick_ring_buf,
                lb.pooled_pending,
                self.init_len_arr,
                norm_w,
                self.tick_cos,
                self.tick_sin,
                ring_slot,
                self.group_ticks,
                self.ratio,
                self.rope_dims,
                trunk.config.rms_norm_eps,
            )) orelse return error.MetalKernelCompileFailed;
        }

        if (@mod(self.group_ticks + 1, self.ratio) == 0) {
            const pend_src = if (lb.tick_pooled_pending.ctx != null) lb.tick_pooled_pending else lb.pooled_pending;
            if (lb.pooled_written >= lb.pooled_cap) {
                const grown = try growPooledBufNew(lb.pooled_buf, lb.pooled_cap, n_c, self.idx_hd, self.dt, s);
                defer _ = mlx.mlx_array_free(grown.buf);
                lb.tick_pooled_buf = try sliceUpdate3New(grown.buf, pend_src, n_c, lb.pooled_written, self.idx_hd, s);
                lb.tick_pooled_cap = grown.cap;
            } else {
                lb.tick_pooled_buf = try sliceUpdate3New(lb.pooled_buf, pend_src, n_c, lb.pooled_written, self.idx_hd, s);
                lb.tick_pooled_cap = lb.pooled_cap;
            }
            lb.tick_pooled_inc = true;
        }

        for (0..self.n) |i| {
            self.members[i].ssm_entries[layer].qsa_hist_rows = self.members[i].init_len + self.group_ticks + 1;
            self.members[i].ssm_entries[layer].qsa_ratio = self.ratio;
        }
    }

    /// Appends `k_rope`/`v_t` into the group's KV buffer and runs single-dispatch `groupBatchedAttn`.
    pub fn stepAttn(self: *GroupKvQsaState, trunk: *Trunk, layer: u32, q_rope: mlx.mlx_array, k_rope: mlx.mlx_array, v_t: mlx.mlx_array, attn_scale: f32) !mlx.mlx_array {
        const ai = self.layer_map[layer] orelse return error.InvalidAttnLayer;
        const s = trunk.s;
        const n_c: c_int = @intCast(self.n);
        const write_pos = self.group_start + self.group_ticks;
        if (write_pos >= self.cap) {
            try self.growKvBuffers(s);
        }
        const lb = &self.layers[ai];
        try sliceUpdate4(&lb.k_buf, k_rope, n_c, self.kv_h, write_pos, self.hd, s);
        try sliceUpdate4(&lb.v_buf, v_t, n_c, self.kv_h, write_pos, self.hd, s);
        for (0..self.n) |i| {
            self.members[i].cache.entries[layer].offset += 1;
        }
        return (try groupBatchedAttn(
            s,
            q_rope,
            lb.k_buf,
            lb.v_buf,
            self.init_len_arr,
            self.cap,
            self.group_start,
            write_pos + 1,
            attn_scale,
        )) orelse return error.MetalKernelCompileFailed;
    }

    fn growKvBuffers(self: *GroupKvQsaState, s: mlx.mlx_stream) !void {
        const n_c: c_int = @intCast(self.n);
        const grow: c_int = @max(KV_CAP_STEP, self.cap);
        var pad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pad);
        try mlx.check(mlx.mlx_zeros(&pad, &[_]c_int{ n_c, self.kv_h, grow, self.hd }, 4, self.dt, s));
        const eval_stride: usize = if (self.n >= 64) 2 else 0;
        var eval_from: usize = 0;
        for (self.layers, 0..) |*lb, ai| {
            {
                const ks = [_]mlx.mlx_array{ lb.k_buf, pad };
                const kv_k = mlx.mlx_vector_array_new_data(&ks, 2);
                defer _ = mlx.mlx_vector_array_free(kv_k);
                var nk = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(nk);
                try mlx.check(mlx.mlx_concatenate_axis(&nk, kv_k, 2, s));

                const vs = [_]mlx.mlx_array{ lb.v_buf, pad };
                const kv_v = mlx.mlx_vector_array_new_data(&vs, 2);
                defer _ = mlx.mlx_vector_array_free(kv_v);
                var nv = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(nv);
                try mlx.check(mlx.mlx_concatenate_axis(&nv, kv_v, 2, s));

                _ = mlx.mlx_array_free(lb.k_buf);
                lb.k_buf = nk;
                _ = mlx.mlx_array_free(lb.v_buf);
                lb.v_buf = nv;
            }
            if (eval_stride > 0 and ((ai + 1 - eval_from) >= eval_stride or ai + 1 == self.layers.len)) {
                try evalLayerBufs(self.layers[eval_from .. ai + 1]);
                eval_from = ai + 1;
            }
        }
        self.cap += grow;
    }

    /// Evaluates the completed tick's staged QSA buffers + `extra` (logits) first, then atomically commits.
    /// Leaving `tick_active = true` on eval failure ensures `batched.zig`'s `errdefer abortTick` rolls back cleanly.
    pub fn finishTick(self: *GroupKvQsaState, extra: mlx.mlx_array) !void {
        if (!self.tick_active) return;
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var count: usize = 0;
        for (self.layers) |*lb| {
            const r_arr = if (lb.tick_ring_buf.ctx != null) lb.tick_ring_buf else lb.ring_buf;
            const p_arr = if (lb.tick_pooled_pending.ctx != null) lb.tick_pooled_pending else lb.pooled_pending;
            const b_arr = if (lb.tick_pooled_buf.ctx != null) lb.tick_pooled_buf else lb.pooled_buf;
            inline for (.{ r_arr, p_arr, b_arr }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
        if (extra.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, extra);
            count += 1;
        }
        if (count > 0) try mlx.check(mlx.mlx_async_eval(vec));
        for (self.layers) |*lb| lb.commitTick();
        self.group_ticks += 1;
        self.tick_active = false;
    }

    /// Roll back partial layer offsets on a mid-tick forward error and flush all members at the pre-tick boundary.
    pub fn abortTick(self: *GroupKvQsaState, trunk: *Trunk) void {
        if (!self.tick_active) return;
        self.tick_active = false;
        for (self.layers) |*lb| lb.discardTick();
        for (0..self.n) |i| {
            const m = &self.members[i];
            if (m.flushed) continue;
            const prev_len = m.init_len + self.group_ticks;
            for (self.attn_layers) |layer| {
                m.cache.entries[layer].offset = @intCast(prev_len);
                m.ssm_entries[layer].qsa_hist_rows = prev_len;
            }
        }
        self.flushAll(trunk) catch self.clear();
    }

    pub fn flushForCtx(self: *GroupKvQsaState, trunk: *Trunk, ctx: *ForwardCtx) !void {
        const entries = ctx.ssm_entries orelse return;
        try self.flushForEntries(trunk, entries);
    }

    /// Best-effort live flush: if flushing the target fails, still flush all remaining survivors before clearing.
    pub fn flushForCtxOrDrain(self: *GroupKvQsaState, trunk: *Trunk, ctx: *ForwardCtx) void {
        const entries = ctx.ssm_entries orelse return;
        self.flushForEntries(trunk, entries) catch {
            self.flushSurvivorsAndClear(trunk, @intFromPtr(entries.ptr), if (entries.len > 0) entries[0].member_gen else 0);
        };
    }

    pub fn flushForEntries(self: *GroupKvQsaState, trunk: *Trunk, entries: []SSMCacheEntry) !void {
        if (!self.live or entries.len == 0) return;
        const key = @intFromPtr(entries.ptr);
        const gen = entries[0].member_gen;
        for (0..self.n) |i| {
            if (!self.members[i].flushed and self.members[i].key == key and self.members[i].gen == gen) {
                try self.flushMember(trunk, i);
                break;
            }
        }
        self.clearIfAllFlushed();
    }

    /// Non-flushing teardown for a dying/errored slot: detaches by live `entries.ptr` address
    /// without filtering on `member_gen` so a freed slot can never remain in `members`, clearing
    /// only when no unflushed members remain.
    pub fn dropEntries(self: *GroupKvQsaState, entries: []SSMCacheEntry) void {
        if (!self.live or entries.len == 0) return;
        const key = @intFromPtr(entries.ptr);
        for (0..self.n) |i| {
            if (!self.members[i].flushed and self.members[i].key == key) {
                self.members[i].flushed = true;
                break;
            }
        }
        self.clearIfAllFlushed();
    }

    fn flushSurvivorsAndClear(self: *GroupKvQsaState, trunk: *Trunk, failed_key: usize, failed_gen: u64) void {
        if (!self.live) return;
        defer self.clear();
        for (0..self.n) |i| {
            const m = &self.members[i];
            if (m.flushed or (m.key == failed_key and m.gen == failed_gen)) continue;
            self.flushMember(trunk, i) catch {};
        }
    }

    fn clearIfAllFlushed(self: *GroupKvQsaState) void {
        for (0..self.n) |i| {
            if (!self.members[i].flushed) return;
        }
        self.clear();
    }

    fn evalStagedFlushBatch(
        self: *GroupKvQsaState,
        idxs: []const usize,
        vecs: []mlx.mlx_vector_array,
        counts: []const usize,
        first_err: *?anyerror,
    ) void {
        defer for (vecs) |v| {
            _ = mlx.mlx_vector_array_free(v);
        };
        const merged = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(merged);
        var total: usize = 0;
        for (vecs, counts) |v, c| {
            for (0..c) |k| {
                var a = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(a);
                if (mlx.mlx_vector_array_get(&a, v, k) == 0) {
                    _ = mlx.mlx_vector_array_append_value(merged, a);
                    total += 1;
                }
            }
        }
        if (total == 0) {
            for (idxs) |bi| self.members[bi].flushed = true;
            return;
        }
        if (mlx.check(mlx.mlx_eval(merged))) {
            for (idxs) |bi| self.members[bi].flushed = true;
            return;
        } else |e| {
            if (first_err.* == null) first_err.* = e;
            // Fall back per member so healthy survivors still materialize and break group-buffer aliasing.
            for (idxs, vecs, counts) |bi, v, c| {
                if (c == 0) {
                    self.members[bi].flushed = true;
                } else if (mlx.check(mlx.mlx_eval(v))) {
                    self.members[bi].flushed = true;
                } else |me| {
                    if (first_err.* == null) first_err.* = me;
                }
            }
        }
    }

    pub fn flushAll(self: *GroupKvQsaState, trunk: *Trunk) !void {
        if (!self.live) return;
        defer self.clear();
        var first_err: ?anyerror = null;
        var batch_idxs: [FLUSH_EVAL_BATCH]usize = undefined;
        var batch_vecs: [FLUSH_EVAL_BATCH]mlx.mlx_vector_array = undefined;
        var batch_counts: [FLUSH_EVAL_BATCH]usize = undefined;
        var batch_n: usize = 0;

        for (0..self.n) |i| {
            if (self.members[i].flushed) continue;
            if (self.group_ticks == 0) {
                self.members[i].flushed = true;
                continue;
            }
            const mvec = mlx.mlx_vector_array_new();
            var mcount: usize = 0;
            self.stageFlushMember(trunk, i, mvec, &mcount) catch |e| {
                _ = mlx.mlx_vector_array_free(mvec);
                if (first_err == null) first_err = e;
                continue;
            };
            batch_idxs[batch_n] = i;
            batch_vecs[batch_n] = mvec;
            batch_counts[batch_n] = mcount;
            batch_n += 1;
            if (batch_n >= FLUSH_EVAL_BATCH) {
                self.evalStagedFlushBatch(batch_idxs[0..batch_n], batch_vecs[0..batch_n], batch_counts[0..batch_n], &first_err);
                batch_n = 0;
            }
        }
        if (batch_n > 0) {
            self.evalStagedFlushBatch(batch_idxs[0..batch_n], batch_vecs[0..batch_n], batch_counts[0..batch_n], &first_err);
        }
        if (first_err) |e| return e;
    }

    fn flushMember(self: *GroupKvQsaState, trunk: *Trunk, idx: usize) !void {
        const m = &self.members[idx];
        if (m.flushed) return;
        if (self.group_ticks == 0) {
            m.flushed = true;
            return;
        }
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        var eval_count: usize = 0;
        try self.stageFlushMember(trunk, idx, eval_vec, &eval_count);
        // Materialize flushed per-slot arrays so HotPrefixCache snapshots never pin the N-slot group buffers.
        if (eval_count > 0) try mlx.check(mlx.mlx_eval(eval_vec));
        m.flushed = true;
    }

    fn stageFlushMember(self: *GroupKvQsaState, trunk: *Trunk, idx: usize, eval_vec: mlx.mlx_vector_array, eval_count: *usize) !void {
        const m = &self.members[idx];
        const s = trunk.s;
        const b_c: c_int = @intCast(idx);
        const cur_len = m.init_len + self.group_ticks;
        const cur_blocks = @divTrunc(cur_len, self.ratio);
        const new_blocks = cur_blocks - m.init_pooled_blocks;
        const strides4 = [_]c_int{ 1, 1, 1, 1 };
        const strides3 = [_]c_int{ 1, 1, 1 };

        for (self.attn_layers, 0..) |layer, ai| {
            const lb = &self.layers[ai];

            // 1. Restore individual KVCache by appending only the post-bind tokens [group_start .. group_start + group_ticks).
            var k_post = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_post);
            var v_post = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_post);
            try mlx.check(mlx.mlx_slice(
                &k_post,
                lb.k_buf,
                &[_]c_int{ b_c, 0, self.group_start, 0 },
                4,
                &[_]c_int{ b_c + 1, self.kv_h, self.group_start + self.group_ticks, self.hd },
                4,
                &strides4,
                4,
                s,
            ));
            try mlx.check(mlx.mlx_slice(
                &v_post,
                lb.v_buf,
                &[_]c_int{ b_c, 0, self.group_start, 0 },
                4,
                &[_]c_int{ b_c + 1, self.kv_h, self.group_start + self.group_ticks, self.hd },
                4,
                &strides4,
                4,
                s,
            ));
            m.cache.entries[layer].offset = @intCast(m.init_len);
            var kv_v = try m.cache.update(layer, k_post, v_post, s, 0);
            kv_v.deinit();
            inline for (.{ m.cache.entries[layer].keys, m.cache.entries[layer].values }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
                    eval_count.* += 1;
                }
            }

            // 2. Restore QSA raw key ring and newly completed pooled blocks.
            if (self.n_idx > 0) {
                const e = &m.ssm_entries[layer];
                const keep: c_int = @min(m.init_held + self.group_ticks, QSA_RING_ROWS);
                if (keep > 0) {
                    const last_slot: c_int = @mod(self.group_ticks - 1, QSA_RING_ROWS);
                    const ordered = try extractRingRows(lb.ring_buf, b_c, last_slot, keep, self.idx_hd, s);
                    defer _ = mlx.mlx_array_free(ordered);
                    try trunk.qsaInstallRing(e, ordered, s);
                }
                e.qsa_hist_rows = cur_len;
                e.qsa_ratio = self.ratio;

                if (new_blocks > 0) {
                    const main_blocks: c_int = @min(new_blocks, lb.pooled_written);
                    const has_pending = new_blocks > main_blocks;
                    var new_pooled = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(new_pooled);
                    if (main_blocks > 0 and has_pending) {
                        var main_p = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(main_p);
                        var pend_p = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(pend_p);
                        try mlx.check(mlx.mlx_slice(&main_p, lb.pooled_buf, &[_]c_int{ b_c, 0, 0 }, 3, &[_]c_int{ b_c + 1, main_blocks, self.idx_hd }, 3, &strides3, 3, s));
                        try mlx.check(mlx.mlx_slice(&pend_p, lb.pooled_pending, &[_]c_int{ b_c, 0, 0 }, 3, &[_]c_int{ b_c + 1, 1, self.idx_hd }, 3, &strides3, 3, s));
                        const parts = [_]mlx.mlx_array{ main_p, pend_p };
                        const pv = mlx.mlx_vector_array_new_data(&parts, 2);
                        defer _ = mlx.mlx_vector_array_free(pv);
                        try mlx.check(mlx.mlx_concatenate_axis(&new_pooled, pv, 1, s));
                    } else if (main_blocks > 0) {
                        try mlx.check(mlx.mlx_slice(&new_pooled, lb.pooled_buf, &[_]c_int{ b_c, 0, 0 }, 3, &[_]c_int{ b_c + 1, main_blocks, self.idx_hd }, 3, &strides3, 3, s));
                    } else {
                        try mlx.check(mlx.mlx_slice(&new_pooled, lb.pooled_pending, &[_]c_int{ b_c, 0, 0 }, 3, &[_]c_int{ b_c + 1, 1, self.idx_hd }, 3, &strides3, 3, s));
                    }
                    try trunk.qsaAppendPooled(e, new_pooled, m.init_pooled_blocks);
                }
                inline for (.{ e.aux_state, e.qsa_key_buf, e.qsa_pooled, e.qsa_pooled_buf }) |arr| {
                    if (arr.ctx != null) {
                        _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
                        eval_count.* += 1;
                    }
                }
            }
        }
    }
};

fn evalLayerBufs(bufs: []const LayerBuf) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (bufs) |*lb| {
        inline for (.{ lb.k_buf, lb.v_buf, lb.ring_buf, lb.pooled_pending, lb.pooled_buf }) |arr| {
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
                count += 1;
            }
        }
    }
    if (count > 0) try mlx.check(mlx.mlx_eval(vec));
}

fn scalarZero(dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const zf = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zf);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, zf, dt, s));
    return out;
}

fn sliceUpdate3New(dst: mlx.mlx_array, src: mlx.mlx_array, n: c_int, at: c_int, d: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const start = [_]c_int{ 0, at, 0 };
    const stop = [_]c_int{ n, at + 1, d };
    const strides = [_]c_int{ 1, 1, 1 };
    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_slice_update(&next, dst, src, &start, 3, &stop, 3, &strides, 3, s));
    return next;
}

fn sliceUpdate4(dst: *mlx.mlx_array, src: mlx.mlx_array, n: c_int, kv_h: c_int, at: c_int, d: c_int, s: mlx.mlx_stream) !void {
    const start = [_]c_int{ 0, 0, at, 0 };
    const stop = [_]c_int{ n, kv_h, at + 1, d };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_slice_update(&next, dst.*, src, &start, 4, &stop, 4, &strides, 4, s));
    _ = mlx.mlx_array_free(dst.*);
    dst.* = next;
}

fn growPooledBufNew(buf: mlx.mlx_array, cap: c_int, n: c_int, idx_hd: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !struct { buf: mlx.mlx_array, cap: c_int } {
    const grow: c_int = @max(POOLED_CAP_STEP, cap);
    var pad = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pad);
    try mlx.check(mlx.mlx_zeros(&pad, &[_]c_int{ n, grow, idx_hd }, 3, dt, s));
    const parts = [_]mlx.mlx_array{ buf, pad };
    const pv = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(pv);
    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_concatenate_axis(&next, pv, 1, s));
    return .{ .buf = next, .cap = cap + grow };
}

/// Extracts `keep` rows ending at circular index `last_slot` (inclusive) in chronological order `[1, keep, d]`.
fn extractRingRows(ring_buf: mlx.mlx_array, b: c_int, last_slot: c_int, keep: c_int, d: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const strides = [_]c_int{ 1, 1, 1 };
    const start_slot = @mod(last_slot + 1 - keep + QSA_RING_ROWS, QSA_RING_ROWS);
    if (start_slot <= last_slot) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, ring_buf, &[_]c_int{ b, start_slot, 0 }, 3, &[_]c_int{ b + 1, last_slot + 1, d }, 3, &strides, 3, s));
        return out;
    }
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&tail, ring_buf, &[_]c_int{ b, start_slot, 0 }, 3, &[_]c_int{ b + 1, QSA_RING_ROWS, d }, 3, &strides, 3, s));
    try mlx.check(mlx.mlx_slice(&head, ring_buf, &[_]c_int{ b, 0, 0 }, 3, &[_]c_int{ b + 1, last_slot + 1, d }, 3, &strides, 3, s));
    const parts = [_]mlx.mlx_array{ tail, head };
    const pv = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(pv);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, pv, 1, s));
    return out;
}

// ── tests ──

const testing = std.testing;

test "group_kv_qsa extractRingRows: unrolls circular buffer in chronological order across wrap-around" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const rr: usize = @intCast(QSA_RING_ROWS);
    const d: usize = 4;
    var host_in: [rr * d]f32 = undefined;
    for (0..rr) |r| {
        for (0..d) |c| host_in[r * d + c] = @floatFromInt(r * 10 + c);
    }
    const ring = mlx.mlx_array_new_data(&host_in, &[_]c_int{ 1, QSA_RING_ROWS, @intCast(d) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ring);

    // Case 1: full wrap-around (keep = 32, last_slot = 5 -> order is 6..31, 0..5).
    {
        const out = try extractRingRows(ring, 0, 5, QSA_RING_ROWS, @intCast(d), s);
        defer _ = mlx.mlx_array_free(out);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, out, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const ptr = mlx.mlx_array_data_float32(contig).?;
        for (0..rr) |i| {
            const expected_slot = (6 + i) % rr;
            try testing.expectEqual(@as(f32, @floatFromInt(expected_slot * 10)), ptr[i * d]);
        }
    }
    // Case 2: partial wrap-around (keep = 5, last_slot = 1 -> order is 29, 30, 31, 0, 1).
    {
        const out = try extractRingRows(ring, 0, 1, 5, @intCast(d), s);
        defer _ = mlx.mlx_array_free(out);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, out, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const ptr = mlx.mlx_array_data_float32(contig).?;
        const want = [_]usize{ 29, 30, 31, 0, 1 };
        for (want, 0..) |ws, i| {
            try testing.expectEqual(@as(f32, @floatFromInt(ws * 10)), ptr[i * d]);
        }
    }
    // Case 3: no wrap-around (keep = 4, last_slot = 10 -> order is 7, 8, 9, 10).
    {
        const out = try extractRingRows(ring, 0, 10, 4, @intCast(d), s);
        defer _ = mlx.mlx_array_free(out);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, out, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const ptr = mlx.mlx_array_data_float32(contig).?;
        for (0..4) |i| {
            try testing.expectEqual(@as(f32, @floatFromInt((7 + i) * 10)), ptr[i * d]);
        }
    }
}

test "group_kv_qsa LayerBuf: discardTick rolls back staged QSA buffers while commitTick promotes them" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var lb: LayerBuf = .{};
    defer lb.deinit();
    lb.ring_buf = mlx.mlx_array_new_float(1.0);
    lb.pooled_pending = mlx.mlx_array_new_float(2.0);
    lb.pooled_buf = mlx.mlx_array_new_float(3.0);
    lb.pooled_cap = 64;
    lb.pooled_written = 2;

    // Stage a tick and discard it (simulating mid-tick abort): committed state must stay untouched.
    lb.tick_ring_buf = mlx.mlx_array_new_float(10.0);
    lb.tick_pooled_pending = mlx.mlx_array_new_float(20.0);
    lb.tick_pooled_buf = mlx.mlx_array_new_float(30.0);
    lb.tick_pooled_cap = 128;
    lb.tick_pooled_inc = true;
    lb.discardTick();
    try testing.expectEqual(@as(c_int, 64), lb.pooled_cap);
    try testing.expectEqual(@as(c_int, 2), lb.pooled_written);
    try testing.expect(lb.tick_ring_buf.ctx == null);
    try mlx.check(mlx.mlx_array_eval(lb.ring_buf));
    try testing.expectEqual(@as(f32, 1.0), mlx.mlx_array_data_float32(lb.ring_buf).?[0]);

    // Stage again and commit: new buffers replace old and pooled_written increments once.
    lb.tick_ring_buf = mlx.mlx_array_new_float(11.0);
    lb.tick_pooled_pending = mlx.mlx_array_new_float(22.0);
    lb.tick_pooled_buf = mlx.mlx_array_new_float(33.0);
    lb.tick_pooled_cap = 128;
    lb.tick_pooled_inc = true;
    lb.commitTick();
    try testing.expectEqual(@as(c_int, 128), lb.pooled_cap);
    try testing.expectEqual(@as(c_int, 3), lb.pooled_written);
    try mlx.check(mlx.mlx_array_eval(lb.ring_buf));
    try testing.expectEqual(@as(f32, 11.0), mlx.mlx_array_data_float32(lb.ring_buf).?[0]);
}

test "group_kv_qsa dropEntries: always detaches dying address even after member_gen bump and clears only on last member" {
    var st: GroupKvQsaState = .{};
    defer st.deinit();
    var e0 = [_]SSMCacheEntry{std.mem.zeroes(SSMCacheEntry)};
    var e1 = [_]SSMCacheEntry{std.mem.zeroes(SSMCacheEntry)};
    e0[0].member_gen = 7;
    e1[0].member_gen = 9;
    st.live = true;
    st.n = 2;
    st.members[0] = .{ .key = @intFromPtr(&e0), .gen = 7, .ssm_entries = &e0, .flushed = false };
    st.members[1] = .{ .key = @intFromPtr(&e1), .gen = 9, .ssm_entries = &e1, .flushed = false };

    // A live address being destroyed must always detach even if ssm_group bumped member_gen.
    e0[0].member_gen = 8;
    st.dropEntries(&e0);
    try testing.expect(st.members[0].flushed);
    try testing.expect(!st.members[1].flushed);
    try testing.expect(st.live);

    // Dropping the last active member clears the group.
    st.dropEntries(&e1);
    try testing.expect(!st.live);
}

test "group_kv_qsa qsaBatchedPoolRope: declines out-of-bounds ring_pos, negative ticks, and 0-D init_len" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var ring = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ring);
    var prev = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev);
    var nw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nw);
    var cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs);
    try mlx.check(mlx.mlx_zeros(&ring, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&prev, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&nw, &[_]c_int{128}, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&cs, &[_]c_int{ 1, 64 }, 2, .bfloat16, s));
    const init_1d = mlx.mlx_array_new_data(&[_]i32{4}, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(init_1d);
    const init_0d = mlx.mlx_array_new_int(4);
    defer _ = mlx.mlx_array_free(init_0d);

    try testing.expect((try qsaBatchedPoolRope(s, ring, prev, init_1d, nw, cs, cs, -1, 0, 4, 64, 1e-6)) == null);
    try testing.expect((try qsaBatchedPoolRope(s, ring, prev, init_1d, nw, cs, cs, QSA_RING_ROWS, 0, 4, 64, 1e-6)) == null);
    try testing.expect((try qsaBatchedPoolRope(s, ring, prev, init_1d, nw, cs, cs, 0, -1, 4, 64, 1e-6)) == null);
    try testing.expect((try qsaBatchedPoolRope(s, ring, prev, init_0d, nw, cs, cs, 0, 0, 4, 64, 1e-6)) == null);
}

test "group_kv_qsa deadGapCapBytes: clamps to 256 MiB..2 GiB by host RAM" {
    const mib: u64 = 1024 * 1024;
    const gib: u64 = 1024 * mib;
    try testing.expectEqual(256 * mib, deadGapCapBytes(0));
    try testing.expectEqual(256 * mib, deadGapCapBytes(16 * gib));
    try testing.expectEqual(256 * mib, deadGapCapBytes(32 * gib));
    try testing.expectEqual(1 * gib, deadGapCapBytes(128 * gib));
    try testing.expectEqual(2 * gib, deadGapCapBytes(512 * gib));
}

