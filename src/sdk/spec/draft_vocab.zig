//! Draft-vocabulary subsetting + non-evictable pinned specials + 1,024-token dynamic context ring.
//! Cuts draft coarse lm_head bandwidth 5-6x (41K vs 248K/202K rows) while keeping target verification
//! 100% lossless over the full vocabulary. Pinned EOS/special tokens are never evicted; an online
//! miss-rate circuit breaker bypasses the subset automatically on CJK/out-of-subset prompts.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const log = @import("../util/log.zig");
const testing = std.testing;

pub const BASE_VOCAB: u32 = 40960;
pub const MAX_PINNED: u32 = 512;
pub const TAIL_PINNED: u32 = 256;
pub const CTX_RING_CAP: u32 = 1024;
pub const HASH_CAP: u32 = 2048;
pub const HASH_MASK: u32 = HASH_CAP - 1;
pub const MISS_MIN_COMMITS: u32 = 16;
pub const MISS_THRESHOLD: u32 = 5; // >= 5 misses in trailing 32 commits (>15%) -> bypass
pub const MIN_FULL_VOCAB: u32 = 65536;
pub const TOPK: usize = 32;

pub const MERGE_SOURCE = kernelSource("kernels/spec/draft_vocab_merge.metal");

pub const CoarseBank = struct {
    w: mlx.mlx_array = .{},
    s: mlx.mlx_array = .{},
    b: mlx.mlx_array = .{},

    pub fn deinit(self: *CoarseBank) void {
        if (self.w.ctx != null) _ = mlx.mlx_array_free(self.w);
        if (self.s.ctx != null) _ = mlx.mlx_array_free(self.s);
        if (self.b.ctx != null) _ = mlx.mlx_array_free(self.b);
        self.* = .{};
    }
};

/// Compact contiguous subset of a coarse draft lm_head: `0..BASE_VOCAB-1` plus non-evictable
/// pinned EOS/special/stop IDs, packed into one GPU matrix so one matmul covers both.
pub const DraftVocabHead = struct {
    base_q: CoarseBank = .{},
    /// GPU `[base_rows]` i32: local row -> global vocab ID.
    base_id_map: mlx.mlx_array = .{},
    /// Host sorted list of pinned IDs (>= BASE_VOCAB) for O(log n) membership tests.
    pinned_sorted: [MAX_PINNED]u32 = @splat(0),
    n_pinned: u32 = 0,
    base_vocab: u32 = BASE_VOCAB,
    base_rows: u32 = 0,
    full_vocab: u32 = 0,
    bits: u32 = 0,
    group_size: u32 = 0,
    /// Optional cached `[base_rows]` bool mask matching `cached_suppress_ctx`.
    base_suppress: mlx.mlx_array = .{},
    cached_suppress_ctx: ?*anyopaque = null,

    pub fn deinit(self: *DraftVocabHead) void {
        self.base_q.deinit();
        if (self.base_id_map.ctx != null) _ = mlx.mlx_array_free(self.base_id_map);
        if (self.base_suppress.ctx != null) _ = mlx.mlx_array_free(self.base_suppress);
        self.* = .{};
    }

    pub fn inBaseOrPinned(self: *const DraftVocabHead, tok: u32) bool {
        if (tok < self.base_vocab) return true;
        if (self.n_pinned == 0) return false;
        const slice = self.pinned_sorted[0..self.n_pinned];
        var lo: usize = 0;
        var hi: usize = slice.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (slice[mid] == tok) return true;
            if (slice[mid] < tok) lo = mid + 1 else hi = mid;
        }
        return false;
    }

    /// Build the compact subset from a full-vocab coarse head (`full_w/s/b`).
    /// Returns `null` when `full_vocab < MIN_FULL_VOCAB` (no bandwidth win).
    pub fn build(
        s: mlx.mlx_stream,
        full_w: mlx.mlx_array,
        full_s: mlx.mlx_array,
        full_b: mlx.mlx_array,
        bits: u32,
        group_size: u32,
        full_vocab: u32,
        pinned_extra: []const u32,
        suppress_mask: mlx.mlx_array,
    ) !?DraftVocabHead {
        if (full_vocab < MIN_FULL_VOCAB) return null;
        if (full_w.ctx == null or full_s.ctx == null or full_b.ctx == null) return null;
        const base_v: u32 = @min(BASE_VOCAB, full_vocab);

        var head: DraftVocabHead = .{
            .base_vocab = base_v,
            .full_vocab = full_vocab,
            .bits = bits,
            .group_size = group_size,
        };
        errdefer head.deinit();

        // Collect non-evictable pinned IDs >= base_v: caller-supplied specials/EOS + trailing special tail.
        var n_pin: usize = 0;
        const insertPin = struct {
            fn add(buf: *[MAX_PINNED]u32, cnt: *usize, id: u32, min_id: u32, max_id: u32) void {
                if (id < min_id or id >= max_id or cnt.* >= MAX_PINNED) return;
                for (buf[0..cnt.*]) |existing| if (existing == id) return;
                buf[cnt.*] = id;
                cnt.* += 1;
            }
        }.add;

        for (pinned_extra) |id| insertPin(&head.pinned_sorted, &n_pin, id, base_v, full_vocab);
        const tail_start: u32 = @max(base_v, full_vocab -| TAIL_PINNED);
        var tid: u32 = tail_start;
        while (tid < full_vocab and n_pin < MAX_PINNED) : (tid += 1) {
            insertPin(&head.pinned_sorted, &n_pin, tid, base_v, full_vocab);
        }
        std.sort.pdq(u32, head.pinned_sorted[0..n_pin], {}, std.sort.asc(u32));
        head.n_pinned = @intCast(n_pin);
        head.base_rows = base_v + head.n_pinned;

        const map_buf = try std.heap.page_allocator.alloc(i32, head.base_rows);
        defer std.heap.page_allocator.free(map_buf);
        for (0..base_v) |i| map_buf[i] = @intCast(i);
        for (0..n_pin) |i| map_buf[base_v + i] = @intCast(head.pinned_sorted[i]);

        const map_sh = [_]c_int{@intCast(head.base_rows)};
        head.base_id_map = mlx.mlx_array_new_data(@ptrCast(map_buf.ptr), &map_sh, 1, .int32);
        try mlx.check(mlx.mlx_array_eval(head.base_id_map));

        // Gather one contiguous compact weight bank `[base_rows, ...]`.
        head.base_q.w = mlx.mlx_array_new();
        head.base_q.s = mlx.mlx_array_new();
        head.base_q.b = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_take_axis(&head.base_q.w, full_w, head.base_id_map, 0, s));
        try mlx.check(mlx.mlx_take_axis(&head.base_q.s, full_s, head.base_id_map, 0, s));
        try mlx.check(mlx.mlx_take_axis(&head.base_q.b, full_b, head.base_id_map, 0, s));

        if (suppress_mask.ctx != null and mlx.mlx_array_size(suppress_mask) >= full_vocab) {
            head.base_suppress = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_take_axis(&head.base_suppress, suppress_mask, head.base_id_map, 0, s));
            head.cached_suppress_ctx = suppress_mask.ctx;
        }

        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, head.base_q.w);
        _ = mlx.mlx_vector_array_append_value(eval_vec, head.base_q.s);
        _ = mlx.mlx_vector_array_append_value(eval_vec, head.base_q.b);
        if (head.base_suppress.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, head.base_suppress);
        try mlx.check(mlx.mlx_eval(eval_vec));

        const total_b = @as(u64, mlx.mlx_array_size(head.base_q.w)) * mlx.mlx_array_itemsize(head.base_q.w) +
            @as(u64, mlx.mlx_array_size(head.base_q.s)) * mlx.mlx_array_itemsize(head.base_q.s) +
            @as(u64, mlx.mlx_array_size(head.base_q.b)) * mlx.mlx_array_itemsize(head.base_q.b);
        const mb = @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0);
        log.info("[draft-vocab] {d}-bit subset head built: {d} base + {d} pinned = {d}/{d} rows ({d:.1} MB)\n", .{
            bits, base_v, head.n_pinned, head.base_rows, full_vocab, mb,
        });
        return head;
    }

    /// Resolve `[base_rows]` bool mask for `suppress_mask`, reusing the cached slice when its handle matches.
    pub fn suppressFor(self: *const DraftVocabHead, suppress_mask: mlx.mlx_array, s: mlx.mlx_stream, owned_out: *bool) !mlx.mlx_array {
        owned_out.* = false;
        if (suppress_mask.ctx == null) return .{};
        if (self.base_suppress.ctx != null and self.cached_suppress_ctx == suppress_mask.ctx) {
            return self.base_suppress;
        }
        var gathered = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gathered);
        try mlx.check(mlx.mlx_take_axis(&gathered, suppress_mask, self.base_id_map, 0, s));
        owned_out.* = true;
        return gathered;
    }
};

/// Per-request dynamic context ring of unseen token IDs outside `(base U pinned)` plus an online
/// miss-rate circuit breaker. Owns cached GPU gathered rows (`ctx_q`) refreshed lazily on change.
pub const DraftCtxRing = struct {
    ids: [CTX_RING_CAP]i32 = @splat(-1),
    /// Open-addressed hash table storing `slot_index + 1` (0 = empty) for O(1) dedup.
    table: [HASH_CAP]u16 = @splat(0),
    len: u32 = 0,
    head: u32 = 0,
    generation: u64 = 0,
    cached_gen: u64 = 0,
    cached_suppress_ctx: ?*anyopaque = null,
    ctx_q: ?CoarseBank = null,
    ctx_ids_gpu: mlx.mlx_array = .{},
    ctx_suppress_gpu: mlx.mlx_array = .{},
    /// Trailing 32-commit miss bitmask (1 = committed token fell outside base U pinned U ring).
    miss_bits: u32 = 0,
    seen_commits: u32 = 0,
    bypass: bool = false,

    pub fn deinit(self: *DraftCtxRing) void {
        self.clearGpu();
        self.* = .{};
    }

    pub fn clearGpu(self: *DraftCtxRing) void {
        if (self.ctx_q) |*q| q.deinit();
        self.ctx_q = null;
        if (self.ctx_ids_gpu.ctx != null) _ = mlx.mlx_array_free(self.ctx_ids_gpu);
        self.ctx_ids_gpu = .{};
        if (self.ctx_suppress_gpu.ctx != null) _ = mlx.mlx_array_free(self.ctx_suppress_gpu);
        self.ctx_suppress_gpu = .{};
        self.cached_gen = 0;
        self.cached_suppress_ctx = null;
    }

    pub fn reset(self: *DraftCtxRing) void {
        self.clearGpu();
        self.ids = @splat(-1);
        self.table = @splat(0);
        self.len = 0;
        self.head = 0;
        self.generation +%= 1;
        self.miss_bits = 0;
        self.seen_commits = 0;
        self.bypass = false;
    }

    fn hashId(id: u32) u32 {
        return (id *% 2654435761) & HASH_MASK;
    }

    fn rebuildTable(self: *DraftCtxRing) void {
        self.table = @splat(0);
        for (0..self.len) |i| {
            const id: u32 = @intCast(self.ids[i]);
            var h = hashId(id);
            while (self.table[h] != 0) h = (h + 1) & HASH_MASK;
            self.table[h] = @intCast(i + 1);
        }
    }

    pub fn contains(self: *const DraftCtxRing, tok: u32) bool {
        if (self.len == 0) return false;
        var h = hashId(tok);
        while (self.table[h] != 0) {
            const idx = self.table[h] - 1;
            if (self.ids[idx] == @as(i32, @intCast(tok))) return true;
            h = (h + 1) & HASH_MASK;
        }
        return false;
    }

    fn insert(self: *DraftCtxRing, tok: u32) void {
        if (self.contains(tok)) return;
        const id_i32: i32 = @intCast(tok);
        if (self.len < CTX_RING_CAP) {
            const slot = self.len;
            self.ids[slot] = id_i32;
            self.len += 1;
            var h = hashId(tok);
            while (self.table[h] != 0) h = (h + 1) & HASH_MASK;
            self.table[h] = @intCast(slot + 1);
        } else {
            const slot = self.head;
            self.ids[slot] = id_i32;
            self.head = (self.head + 1) % CTX_RING_CAP;
            self.rebuildTable();
        }
        self.generation +%= 1;
    }

    /// Seed the ring from the tail (up to 8,192 tokens) of a prompt. Safe on repeated calls / hot-cache restore.
    pub fn seedPrompt(self: *DraftCtxRing, prompt_ids: []const u32, head: *const DraftVocabHead) void {
        self.reset();
        const start: usize = if (prompt_ids.len > 8192) prompt_ids.len - 8192 else 0;
        for (prompt_ids[start..]) |tok| {
            if (tok >= head.full_vocab or head.inBaseOrPinned(tok)) continue;
            self.insert(tok);
        }
    }

    /// Record a committed token: updates miss-rate circuit breaker BEFORE inserting into the ring.
    pub fn noteToken(self: *DraftCtxRing, tok: u32, head: *const DraftVocabHead) void {
        if (tok >= head.full_vocab) return;
        const hit = head.inBaseOrPinned(tok) or self.contains(tok);
        self.miss_bits = (self.miss_bits << 1) | @as(u32, if (hit) 0 else 1);
        self.seen_commits +|= 1;
        if (self.seen_commits >= MISS_MIN_COMMITS and @popCount(self.miss_bits) >= MISS_THRESHOLD) {
            self.bypass = true;
        }
        if (!hit) self.insert(tok);
    }

    /// Lazily refresh GPU gathered rows `[len, ...]` + `ctx_suppress_gpu` when dirty.
    pub fn ensureGpu(
        self: *DraftCtxRing,
        s: mlx.mlx_stream,
        full_w: mlx.mlx_array,
        full_s: mlx.mlx_array,
        full_b: mlx.mlx_array,
        suppress_mask: mlx.mlx_array,
    ) !bool {
        if (self.len == 0) return false;
        const sup_ctx: ?*anyopaque = if (suppress_mask.ctx != null) suppress_mask.ctx else null;
        if (self.ctx_q != null and self.cached_gen == self.generation and self.cached_suppress_ctx == sup_ctx) {
            return true;
        }
        self.clearGpu();
        const sh = [_]c_int{@intCast(self.len)};
        self.ctx_ids_gpu = mlx.mlx_array_new_data(@ptrCast(self.ids[0..self.len].ptr), &sh, 1, .int32);
        errdefer self.clearGpu();

        var bank: CoarseBank = .{
            .w = mlx.mlx_array_new(),
            .s = mlx.mlx_array_new(),
            .b = mlx.mlx_array_new(),
        };
        errdefer bank.deinit();
        try mlx.check(mlx.mlx_take_axis(&bank.w, full_w, self.ctx_ids_gpu, 0, s));
        try mlx.check(mlx.mlx_take_axis(&bank.s, full_s, self.ctx_ids_gpu, 0, s));
        try mlx.check(mlx.mlx_take_axis(&bank.b, full_b, self.ctx_ids_gpu, 0, s));

        if (suppress_mask.ctx != null) {
            var sup_bool = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sup_bool);
            try mlx.check(mlx.mlx_take_axis(&sup_bool, suppress_mask, self.ctx_ids_gpu, 0, s));
            self.ctx_suppress_gpu = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&self.ctx_suppress_gpu, sup_bool, .uint8, s));
        } else {
            self.ctx_suppress_gpu = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&self.ctx_suppress_gpu, &sh, 1, .uint8, s));
        }
        self.ctx_q = bank;
        self.cached_gen = self.generation;
        self.cached_suppress_ctx = sup_ctx;
        return true;
    }
};

// ── Zero-sync GPU merge kernel dispatch ──

var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;
const MergeKey = struct { m: c_int, dt: mlx.mlx_dtype };
var merge_cfgs: std.AutoHashMapUnmanaged(MergeKey, mlx.mlx_fast_metal_kernel_config) = .{};

/// Merge base top-32 `(base_idx, base_val)` + `base_id_map` with `ctx_logits [M, R]` (`1 <= R <= 1024`)
/// on GPU in one 256-thread TG per row, returning exact top-32 global vocab IDs `[M, 32]` (i32).
pub fn mergeApply(
    base_idx: mlx.mlx_array,
    base_val: mlx.mlx_array,
    base_id_map: mlx.mlx_array,
    ctx_logits: mlx.mlx_array,
    ctx_ids: mlx.mlx_array,
    ctx_suppress: mlx.mlx_array,
    m: usize,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m == 0) return error.InvalidDraftVocabRing;
    const cl_sh = mlx.getShape(ctx_logits);
    if (cl_sh.len != 2 or cl_sh[0] != @as(c_int, @intCast(m)) or cl_sh[1] < 1 or cl_sh[1] > @as(c_int, @intCast(CTX_RING_CAP))) {
        return error.InvalidDraftVocabRing;
    }
    if (merge_kernel == null) {
        const ins = [_][*:0]const u8{ "base_idx", "base_val", "base_id_map", "ctx_logits", "ctx_ids", "ctx_suppress" };
        const outs = [_][*:0]const u8{"out_ids"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_draft_vocab_merge", iv, ov, MERGE_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        merge_kernel = k;
    }
    const dt = mlx.mlx_array_dtype(ctx_logits);
    const key: MergeKey = .{ .m = @intCast(m), .dt = dt };
    const cfg = merge_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ key.m, @intCast(TOPK) }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.m * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try merge_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ base_idx, base_val, base_id_map, ctx_logits, ctx_ids, ctx_suppress };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, merge_kernel.?, iv, cfg, s));
    var out_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_ids);
    try mlx.check(mlx.mlx_vector_array_get(&out_ids, outs, 0));
    return out_ids;
}

// ── Tests ──

test "DraftVocabHead & DraftCtxRing: pinned EOS never evicted, dedup/wrap, and CJK miss circuit breaker" {
    var head: DraftVocabHead = .{
        .base_vocab = 40960,
        .full_vocab = 248320,
        .n_pinned = 2,
    };
    head.pinned_sorted[0] = 200008;
    head.pinned_sorted[1] = 248044;

    // Pinned EOS IDs are always in base/pinned even when absent from prompt.
    try testing.expect(head.inBaseOrPinned(0));
    try testing.expect(head.inBaseOrPinned(40959));
    try testing.expect(!head.inBaseOrPinned(40960));
    try testing.expect(head.inBaseOrPinned(200008));
    try testing.expect(head.inBaseOrPinned(248044));

    var ring: DraftCtxRing = .{};
    defer ring.deinit();

    // Seed with unseen tokens + duplicates + pinned EOS.
    const prompt = [_]u32{ 10, 50000, 50001, 50000, 248044, 60000 };
    ring.seedPrompt(&prompt, &head);
    try testing.expectEqual(@as(u32, 3), ring.len);
    try testing.expect(ring.contains(50000));
    try testing.expect(ring.contains(50001));
    try testing.expect(ring.contains(60000));
    try testing.expect(!ring.contains(248044)); // pinned, not duplicated in ring

    // Wrap-around eviction past CTX_RING_CAP keeps table consistent.
    for (0..CTX_RING_CAP + 10) |i| {
        ring.insert(@intCast(70000 + i));
    }
    try testing.expectEqual(CTX_RING_CAP, ring.len);
    try testing.expect(!ring.contains(50000));
    try testing.expect(ring.contains(70000 + CTX_RING_CAP + 9));

    // Online miss circuit breaker trips on >15% CJK/high-ID misses.
    ring.reset();
    for (0..12) |i| ring.noteToken(@intCast(100 + i), &head); // 12 base hits
    try testing.expect(!ring.bypass);
    for (0..5) |i| ring.noteToken(@intCast(180000 + i), &head); // 5 unseen misses (17 total, 5/17 > 15%)
    try testing.expect(ring.bypass);
}

test "msv_draft_vocab_merge: GPU merge matches exact full top-32 with suppress_mask, NaN, and tie-break" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const M: usize = 2;
    const BASE_ROWS: usize = 64;
    const R: usize = 40;

    var base_id_map_host: [BASE_ROWS]i32 = undefined;
    for (0..BASE_ROWS) |i| base_id_map_host[i] = @intCast(i * 3);
    base_id_map_host[63] = 248044; // pinned EOS

    var base_idx_host: [M * TOPK]i32 = undefined;
    var base_val_host: [M * TOPK]f32 = undefined;
    for (0..M) |m| {
        for (0..TOPK) |k| {
            base_idx_host[m * TOPK + k] = @intCast(k + m);
            base_val_host[m * TOPK + k] = @as(f32, @floatFromInt(100 - k));
        }
        // Plant pinned EOS as best base token on row 1 and NaN in last slot on row 0.
        if (m == 0) base_val_host[TOPK - 1] = std.math.nan(f32);
        if (m == 1) {
            base_idx_host[m * TOPK + 0] = 63;
            base_val_host[m * TOPK + 0] = 150.0;
        }
    }

    var ctx_ids_host: [R]i32 = undefined;
    var ctx_sup_host: [R]u8 = @splat(0);
    var ctx_logits_host: [M * R]f32 = undefined;
    for (0..R) |j| ctx_ids_host[j] = @intCast(50000 + j);
    ctx_sup_host[5] = 1; // suppressed giant logit must be ignored!

    for (0..M) |m| {
        for (0..R) |j| {
            ctx_logits_host[m * R + j] = @as(f32, @floatFromInt(j)) * 1.5;
        }
        ctx_logits_host[m * R + 5] = 9999.0; // masked out
        ctx_logits_host[m * R + 7] = 120.0; // beats all base on row 0, #2 on row 1
        ctx_logits_host[m * R + 8] = 100.0; // ties base_val[0]=100.0 -> base ID (< 50008) must win tie!
        ctx_logits_host[m * R + 9] = std.math.nan(f32); // NaN loses
    }

    const base_idx = mlx.mlx_array_new_data(@ptrCast(&base_idx_host), &[_]c_int{ M, TOPK }, 2, .int32);
    defer _ = mlx.mlx_array_free(base_idx);
    const base_val = mlx.mlx_array_new_data(@ptrCast(&base_val_host), &[_]c_int{ M, TOPK }, 2, .float32);
    defer _ = mlx.mlx_array_free(base_val);
    const base_map = mlx.mlx_array_new_data(@ptrCast(&base_id_map_host), &[_]c_int{BASE_ROWS}, 1, .int32);
    defer _ = mlx.mlx_array_free(base_map);
    const ctx_l = mlx.mlx_array_new_data(@ptrCast(&ctx_logits_host), &[_]c_int{ M, R }, 2, .float32);
    defer _ = mlx.mlx_array_free(ctx_l);
    const ctx_i = mlx.mlx_array_new_data(@ptrCast(&ctx_ids_host), &[_]c_int{R}, 1, .int32);
    defer _ = mlx.mlx_array_free(ctx_i);
    const ctx_sup = mlx.mlx_array_new_data(@ptrCast(&ctx_sup_host), &[_]c_int{R}, 1, .uint8);
    defer _ = mlx.mlx_array_free(ctx_sup);

    const out = try mergeApply(base_idx, base_val, base_map, ctx_l, ctx_i, ctx_sup, M, s);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_int32(out).?[0 .. M * TOPK];

    // Row 0: top-1 must be 50007 (120.0), top-2 must be base_id_map[0]=0 (100.0, wins tie vs 50008), top-3 must be 50008 (100.0).
    // Suppressed 50005 (9999.0) must NOT appear anywhere in top-32.
    try testing.expectEqual(@as(i32, 50007), got[0]);
    try testing.expectEqual(@as(i32, 0), got[1]);
    try testing.expectEqual(@as(i32, 50008), got[2]);
    for (got[0..TOPK]) |id| try testing.expect(id != 50005);

    // Row 1: top-1 must be pinned EOS 248044 (150.0), top-2 must be 50007 (120.0).
    try testing.expectEqual(@as(i32, 248044), got[TOPK + 0]);
    try testing.expectEqual(@as(i32, 50007), got[TOPK + 1]);
    for (got[TOPK .. 2 * TOPK]) |id| try testing.expect(id != 50005);
}
