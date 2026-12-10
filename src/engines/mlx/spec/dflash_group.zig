//! Batched multi-slot DFlash2 speculative decode for pure-KV models (`muse_spark`):
//! each slot runs its lightweight 4-bit/41K DFlash2 sidecar draft (`batch == 1`),
//! then all `N` slots share ONE `forwardBatchedVerifyCaptures` trunk verify (`[N, W]`),
//! exact per-slot accept (greedy with `VheadBitplane` when `N*W <= 16`, or exact Leviathan),
//! KV truncate, and per-slot DFlash2 capture slice into `dctx`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dflash_mod = @import("dflash/dflash.zig");
const plugin_driver = @import("../plugin/driver.zig");
const Generator = @import("../generate/generator.zig").Generator;
const transformer_mod = @import("../transformer.zig");
const Transformer = transformer_mod.Transformer;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const finishSlot = @import("../finish.zig").finishSlot;
const runSingleDecodeTick = @import("../decode.zig").runSingleDecodeTick;
const loopGuardTick = @import("../loop_stop.zig").loopGuardTick;
const publishSpeculativeBlock = @import("wiring.zig").publishSpeculativeBlock;
const slotSpecMode = @import("wiring.zig").slotSpecMode;
const CommittedArgmax = @import("verify.zig").CommittedArgmax;
const verifyArgmax = @import("verify.zig").verifyArgmax;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const probsAllPositions = @import("../sampling/spec_sampling.zig").probsAllPositions;
const mtpBatchedAcceptGraph = @import("mtp/batched_graph.zig").mtpBatchedAcceptGraph;
const MtpBatchedGraph = @import("mtp/batched_graph.zig").MtpBatchedGraph;
const mtp_acceptance = @import("../../../sdk/spec/mtp_acceptance.zig");
const testing = std.testing;

pub const MAX_SLOTS: usize = 32;
pub const MAX_VERIFY_ROWS: usize = 192;
const VHEAD_MAX_TOTAL_ROWS: usize = 16;

/// Exponential-backoff online controller comparing batched DFlash2 `ms/tok` vs plain batched `ms/tok`.
pub const DflashGroupController = struct {
    ewma_spec_ms_per_tok: f64 = 0,
    ewma_plain_ms_per_tok: f64 = 0,
    spec_samples: u32 = 0,
    plain_samples: u32 = 0,
    cooldown_left: u32 = 0,
    cooldown_len: u32 = 32,

    pub fn shouldDraft(self: *DflashGroupController) bool {
        if (self.cooldown_left > 0) {
            self.cooldown_left -= 1;
            return false;
        }
        return true;
    }

    pub fn observePlain(self: *DflashGroupController, wall_ms: f64, tokens: usize) void {
        if (tokens == 0 or wall_ms <= 0) return;
        const rate = wall_ms / @as(f64, @floatFromInt(tokens));
        self.ewma_plain_ms_per_tok = if (self.plain_samples == 0) rate else 0.7 * self.ewma_plain_ms_per_tok + 0.3 * rate;
        self.plain_samples += 1;
    }

    pub fn observeSpec(self: *DflashGroupController, wall_ms: f64, tokens: usize) void {
        if (tokens == 0 or wall_ms <= 0) return;
        const rate = wall_ms / @as(f64, @floatFromInt(tokens));
        self.ewma_spec_ms_per_tok = if (self.spec_samples == 0) rate else 0.7 * self.ewma_spec_ms_per_tok + 0.3 * rate;
        self.spec_samples += 1;
        if (self.spec_samples >= 3 and self.plain_samples >= 2) {
            if (self.ewma_spec_ms_per_tok > self.ewma_plain_ms_per_tok * 1.08) {
                self.cooldown_left = self.cooldown_len;
                self.cooldown_len = @min(self.cooldown_len * 2, 256);
                self.spec_samples = 0;
            } else if (self.ewma_spec_ms_per_tok < self.ewma_plain_ms_per_tok * 0.95) {
                self.cooldown_len = 32;
            }
        }
    }
};

/// Scoped to pure-KV `muse_spark` (which supports `batched_rows > 1` + `capture_layers` with zero SSM rollback).
pub fn groupable(xfm: *const Transformer) bool {
    const b = xfm.plugin orelse return false;
    return std.mem.eql(u8, b.table.name.slice(), "muse_spark");
}

pub fn slotGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    if (gen.spec_disabled_runtime or slotSpecMode(slot, gen) != .dflash) return false;
    if (gen.dflash == null or gen.dflash_ctx == null) return false;
    if (slot.sampling.constraint != null or slot.logprobs_n > 0 or slot.sampling.penalized() or slot.ctx.adapter_id != 0) return false;
    if (slot.sampling.thinking_temperature != null and slot.sampling.thinking_temperature.? != slot.sampling.temperature) return false;
    return groupable(slot.model.transformer orelse return false);
}

/// Resync `dctx` when a slot returns from plain batched ticks (e.g. crowd fallback `N > 32`)
/// where `dctx.absLen() != anchor_pos`, preventing an `absLen()` assertion failure.
pub fn resyncDflashCtx(gen: *Generator, dctx: *dflash_mod.DflashCtx, anchor_pos: usize, s: mlx.mlx_stream) !void {
    if (dctx.absLen() == anchor_pos) return;
    try dctx.cache.truncate(0, s);
    dctx.base_pos = anchor_pos;
    if (dctx.anchor.ctx != null) {
        _ = mlx.mlx_array_free(dctx.anchor);
        dctx.anchor = .{ .ctx = null };
    }
    for (gen.dflash_pending.items) |a| _ = mlx.mlx_array_free(a);
    gen.dflash_pending.clearRetainingCapacity();
    gen.dflash_pending_rounds = 0;
    gen.dflash_pending_rows = 0;
}

pub fn runDflashGroups(
    sch: *Scheduler,
    slots: []*Slot,
    plain_out: []*Slot,
    plain_n: *usize,
) !void {
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        const xfm = slots[start].model.transformer.?;
        if (end - start >= 2 and !xfm.dflash_group_ctrl.shouldDraft() and plain_n.* + (end - start) <= plain_out.len) {
            for (slots[start..end]) |slot| {
                const gen = &slot.legacy_gen.?;
                if (try loopGuardTick(sch, slot, gen)) continue;
                plain_out[plain_n.*] = slot;
                plain_n.* += 1;
            }
            start = end;
            continue;
        }
        var g0 = start;
        while (g0 < end) {
            const sub = slots[g0..@min(end, g0 + MAX_SLOTS)];
            if (sub.len == 1) try runSingleDecodeTick(sch, sub[0]) else try runGroupTick(sch, sub);
            g0 += sub.len;
        }
        start = end;
    }
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runGroupTickInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] DFlash2 group round aborted: MLX failure mid-generation ({s}) — failing these requests, the server keeps serving\n", .{@errorName(mlx_err)});
        for (group) |slot| slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

const Entry = union(enum) { ready, emitted: u32, done };

fn enter(gen: *Generator, allocator: std.mem.Allocator) !Entry {
    if (gen.done) return .done;
    if (specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return error.SpecDecodeUnsupported;
    if (gen.has_pending_logits or gen.has_pending_token) switch (try gen.drainPipelineForSpec(allocator)) {
        .drained => |tok| return .{ .emitted = tok },
        .stopped => return .done,
        .already_clean, .stay_disabled => return error.PipelineHalfState,
    };
    if (try gen.checkStop()) return .done;
    if (gen.max_tokens -| gen.completion_tokens == 1) {
        const tok = gen.next_token_id;
        try gen.generated_ids.append(allocator, tok);
        gen.advanceStepDeferredClear(1);
        gen.unforwarded_tail = 1;
        gen.done = true;
        gen.finish_reason = "length";
        return .{ .emitted = tok };
    }
    return .ready;
}

fn runGroupTickInner(sch: *Scheduler, group: []*Slot) !void {
    const watch = io_util.Stopwatch.init(sch.io);
    var live: [MAX_SLOTS]*Slot = undefined;
    var gens: [MAX_SLOTS]*Generator = undefined;
    var n: usize = 0;
    for (group) |slot| {
        const gen = &slot.legacy_gen.?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        const entry = enter(gen, slot.allocator) catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        switch (entry) {
            .ready => {
                live[n] = slot;
                gens[n] = gen;
                n += 1;
            },
            .emitted => |tok| publishSpeculativeBlock(sch, slot, gen, &.{tok}),
            .done => finishSlot(sch, slot, gen.finish_reason),
        }
    }
    if (n == 0) return;
    if (n == 1) return runSingleDecodeTick(sch, live[0]);

    const xfm = gens[0].xfm;
    const s = xfm.s;
    const model = gens[0].dflash.?;
    const a = sch.allocator;

    const max_w_budget: u32 = @max(@as(u32, 2), @as(u32, @intCast(MAX_VERIFY_ROWS / n)));
    var min_bs: u32 = model.config.block_size;
    for (gens[0..n]) |g| min_bs = @min(min_bs, g.dflash_block_size);
    const block_cap: u32 = @max(@as(u32, 2), @min(min_bs, 17));
    const w: u32 = @min(block_cap, max_w_budget);
    const m: u32 = w - 1;

    var anchor_pos: [MAX_SLOTS]usize = undefined;
    var rope_offsets: [MAX_SLOTS]u32 = undefined;
    var ctxs: [MAX_SLOTS]*ForwardCtx = undefined;
    var draft_arrs: [MAX_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null });
    var row_arrs: [MAX_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null });
    var stochastic: [MAX_SLOTS]bool = @splat(false);
    defer {
        for (draft_arrs[0..n]) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        for (row_arrs[0..n]) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
    }

    // 1. Per-slot DFlash2 sidecar draft (batch == 1, using 4-bit sidecar + 41K draft_vocab + rerank_coarse).
    var all_greedy = true;
    const mask0 = gens[0].sampling.suppress_mask;
    var same_mask = true;
    for (gens[0..n], 0..) |gen, k| {
        const dctx = &gen.dflash_ctx.?;
        anchor_pos[k] = gen.ctx.cache.step;
        rope_offsets[k] = @intCast(anchor_pos[k]);
        ctxs[k] = &gen.ctx;
        try resyncDflashCtx(gen, dctx, anchor_pos[k], s);
        stochastic[k] = gen.sampling.temperature > 0.01;
        if (stochastic[k]) all_greedy = false;
        const mk = gen.sampling.suppress_mask;
        if ((mk == null) != (mask0 == null) or (mk != null and mk.?.ctx != mask0.?.ctx)) same_mask = false;

        const t1 = gen.next_token_id;
        const noise_rows: u32 = m + 1;
        const noise_ids = try a.alloc(i32, noise_rows);
        defer a.free(noise_ids);
        noise_ids[0] = @intCast(t1);
        for (noise_ids[1..]) |*v| v.* = @intCast(model.config.mask_token_id);
        const noise_in = mlx.mlx_array_new_data(noise_ids.ptr, &[_]c_int{ 1, @intCast(noise_rows) }, 2, .int32);
        defer _ = mlx.mlx_array_free(noise_in);
        const noise_emb = try xfm.rawEmbedding(noise_in);
        defer _ = mlx.mlx_array_free(noise_emb);

        const blk_h = try dflash_mod.forwardBlock(model, dctx, noise_emb, anchor_pos[k]);
        defer _ = mlx.mlx_array_free(blk_h);

        const d_ids: mlx.mlx_array = if (model.selector != null and model.rerank_coarse != null and mlx.streamIsGpu(s))
            try dflash_mod.selectPathLazyRerank(model, xfm, blk_h, m, t1, &dctx.ctx_ring, s)
        else blk: {
            const bsh = mlx.getShape(blk_h);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, blk_h, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, @intCast(1 + m), bsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const dl = try model.draftLogits(xfm, sl);
            defer _ = mlx.mlx_array_free(dl);
            var am = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(am);
            try mlx.check(mlx.mlx_argmax_axis(&am, dl, 2, false, s));
            var am_i32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(am_i32);
            try mlx.check(mlx.mlx_astype(&am_i32, am, .int32, s));
            break :blk am_i32;
        };
        draft_arrs[k] = d_ids;

        const t1_i32: i32 = @intCast(t1);
        const t1_arr = mlx.mlx_array_new_data(&t1_i32, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(t1_arr);
        var row = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(row);
        const rv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ t1_arr, d_ids }, 2);
        defer _ = mlx.mlx_vector_array_free(rv);
        try mlx.check(mlx.mlx_concatenate_axis(&row, rv, 1, s));
        row_arrs[k] = row;
    }

    // 2. ONE batched verify forward with capture_layers across all N slots ([N, W]).
    var token_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(token_arr);
    {
        const tv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(tv);
        for (row_arrs[0..n]) |r| _ = mlx.mlx_vector_array_append_value(tv, r);
        try mlx.check(mlx.mlx_concatenate_axis(&token_arr, tv, 0, s));
    }

    const cap_ids = model.config.captureIds();
    const captured = try a.alloc(mlx.mlx_array, cap_ids.len);
    defer {
        for (captured) |c| if (c.ctx != null) {
            _ = mlx.mlx_array_free(c);
        };
        a.free(captured);
    }
    @memset(captured, .{ .ctx = null });

    const total_rows = n * w;
    const use_vhead = all_greedy and same_mask and total_rows <= VHEAD_MAX_TOTAL_ROWS and xfm.vheadEligible(1, mask0);
    const verify_out = try plugin_driver.forwardBatchedVerifyCaptures(
        xfm,
        xfm.plugin.?,
        token_arr,
        ctxs[0..n],
        rope_offsets[0..n],
        cap_ids,
        captured,
        use_vhead,
    );
    defer _ = mlx.mlx_array_free(verify_out);

    // 3. Build accept / argmax graphs and dispatch ONE batched async_eval.
    var committed_k: usize = 0;
    errdefer {
        for (committed_k..n) |uk| {
            gens[uk].ctx.cache.truncate(anchor_pos[uk], s) catch {};
            gens[uk].ctx.moe_seq_offset.* = anchor_pos[uk];
        }
    }
    var vhead_chunks: [2]transformer_mod.VheadLazyArgmax = .{ .{}, .{} };
    var vhead_chunk_valid: [2]bool = .{ false, false };
    var vhead_chunk_rows: [2]usize = .{ 0, 0 };
    var vhead_n_chunks: usize = 0;
    defer for (vhead_chunks[0..vhead_n_chunks]) |*vc| vc.deinit();

    var greedy_am: [MAX_SLOTS]CommittedArgmax = @splat(.{});
    defer for (greedy_am[0..n]) |*am| am.deinit();
    var stoch_bg: [MAX_SLOTS]?MtpBatchedGraph = @splat(null);
    defer for (stoch_bg[0..n]) |*bg| if (bg.*) |*b| b.deinit();

    if (use_vhead) {
        const hsh = mlx.getShape(verify_out);
        var flat_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_h);
        try mlx.check(mlx.mlx_reshape(&flat_h, verify_out, &[_]c_int{ @intCast(total_rows), hsh[2] }, 2, s));
        var off: usize = 0;
        while (off < total_rows) {
            const cnt = @min(transformer_mod.vhead_bitplane_mod.MAX_ROWS, total_rows - off);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, flat_h, &[_]c_int{ @intCast(off), 0 }, 2, &[_]c_int{ @intCast(off + cnt), hsh[2] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            if (try xfm.vhead_bitplane.?.argmaxLazy(sl, mask0, s)) |vr| {
                vhead_chunks[vhead_n_chunks] = vr;
                vhead_chunk_valid[vhead_n_chunks] = true;
            }
            vhead_chunk_rows[vhead_n_chunks] = cnt;
            vhead_n_chunks += 1;
            off += cnt;
        }
    } else {
        const lsh = mlx.getShape(verify_out);
        for (gens[0..n], 0..) |gen, k| {
            var slot_l = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(slot_l);
            const kc: c_int = @intCast(k);
            try mlx.check(mlx.mlx_slice(&slot_l, verify_out, &[_]c_int{ kc, 0, 0 }, 3, &[_]c_int{ kc + 1, lsh[1], lsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            if (stochastic[k]) {
                const probs_all = try probsAllPositions(slot_l, gen.sampling, s);
                defer _ = mlx.mlx_array_free(probs_all);
                var d_slices: [16]mlx.mlx_array = undefined;
                var d_n: usize = 0;
                defer for (d_slices[0..d_n]) |arr| {
                    _ = mlx.mlx_array_free(arr);
                };
                var d_flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(d_flat);
                try mlx.check(mlx.mlx_reshape(&d_flat, draft_arrs[k], &[_]c_int{@intCast(m)}, 1, s));
                for (0..m) |idx| {
                    d_slices[idx] = mlx.mlx_array_new();
                    d_n = idx + 1;
                    const ic: c_int = @intCast(idx);
                    try mlx.check(mlx.mlx_slice(&d_slices[idx], d_flat, &[_]c_int{ic}, 1, &[_]c_int{ic + 1}, 1, &[_]c_int{1}, 1, s));
                }
                stoch_bg[k] = try mtpBatchedAcceptGraph(probs_all, d_slices[0..m], null, m, gen.nextDraw(), s);
            } else {
                greedy_am[k] = try verifyArgmax(slot_l, gen.sampling.suppress_mask, s);
            }
        }
    }

    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (draft_arrs[0..n]) |d| _ = mlx.mlx_vector_array_append_value(ev, d);
        for (captured) |c| _ = mlx.mlx_vector_array_append_value(ev, c);
        if (use_vhead) {
            for (vhead_chunks[0..vhead_n_chunks], vhead_chunk_valid[0..vhead_n_chunks]) |*vc, valid| {
                if (!valid) continue;
                _ = mlx.mlx_vector_array_append_value(ev, vc.ids);
                _ = mlx.mlx_vector_array_append_value(ev, vc.overflow);
            }
        } else {
            for (0..n) |k| {
                if (stoch_bg[k]) |*bg| {
                    _ = mlx.mlx_vector_array_append_value(ev, bg.accept_p);
                    _ = mlx.mlx_vector_array_append_value(ev, bg.corr_samples);
                } else {
                    _ = mlx.mlx_vector_array_append_value(ev, greedy_am[k].lazy());
                }
            }
        }
        try mlx.check(mlx.mlx_async_eval(ev));
    }

    var vhead_all_ids: [VHEAD_MAX_TOTAL_ROWS]i32 = undefined;
    if (use_vhead) {
        const hsh = mlx.getShape(verify_out);
        var flat_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_h);
        try mlx.check(mlx.mlx_reshape(&flat_h, verify_out, &[_]c_int{ @intCast(total_rows), hsh[2] }, 2, s));
        var base: usize = 0;
        for (vhead_chunks[0..vhead_n_chunks], vhead_chunk_valid[0..vhead_n_chunks], vhead_chunk_rows[0..vhead_n_chunks]) |*vc, valid, cnt| {
            if (!valid) {
                for (0..cnt) |j| {
                    var row_h = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(row_h);
                    const rc: c_int = @intCast(base + j);
                    try mlx.check(mlx.mlx_slice(&row_h, flat_h, &[_]c_int{ rc, 0 }, 2, &[_]c_int{ rc + 1, hsh[2] }, 2, &[_]c_int{ 1, 1 }, 2, s));
                    vhead_all_ids[base + j] = try xfm.vheadExactFallback(row_h, mask0);
                }
                base += cnt;
                continue;
            }
            try mlx.check(mlx.mlx_array_eval(vc.ids));
            try mlx.check(mlx.mlx_array_eval(vc.overflow));
            const raw_ids = mlx.mlx_array_data_int32(vc.ids) orelse return error.MlxArrayDataNull;
            const raw_ovf = mlx.mlx_array_data_uint32(vc.overflow) orelse return error.MlxArrayDataNull;
            for (0..cnt) |j| {
                if (raw_ovf[j] == 0) {
                    vhead_all_ids[base + j] = raw_ids[j];
                } else {
                    var row_h = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(row_h);
                    const rc: c_int = @intCast(base + j);
                    try mlx.check(mlx.mlx_slice(&row_h, flat_h, &[_]c_int{ rc, 0 }, 2, &[_]c_int{ rc + 1, hsh[2] }, 2, &[_]c_int{ 1, 1 }, 2, s));
                    vhead_all_ids[base + j] = try xfm.vheadExactFallback(row_h, mask0);
                }
            }
            base += cnt;
        }
    }

    // 4. Per-slot exact accept, KV truncate, capture slice into dctx, and publish.
    var total_emitted: usize = 0;
    const slot_caps = try a.alloc(mlx.mlx_array, cap_ids.len);
    defer a.free(slot_caps);
    for (live[0..n], gens[0..n], 0..) |slot, gen, k| {
        try mlx.check(mlx.mlx_array_eval(draft_arrs[k]));
        const d_ptr = mlx.mlx_array_data_int32(draft_arrs[k]) orelse return error.MlxArrayDataNull;
        var drafts_buf: [16]u32 = undefined;
        for (0..m) |j| drafts_buf[j] = @intCast(d_ptr[j]);

        var accepted: u32 = 0;
        var next_pending: u32 = 0;
        if (stoch_bg[k]) |*bg| {
            try mlx.check(mlx.mlx_array_eval(bg.accept_p));
            const p_ptr = mlx.mlx_array_data_float32(bg.accept_p) orelse return error.MlxArrayDataNull;
            accepted = mtp_acceptance.exactPrefix(p_ptr[0..m], null, null, &gen.prng);
            accepted = capAcceptedForTokenBudget(accepted, gen.completion_tokens, gen.max_tokens);
            try mlx.check(mlx.mlx_array_eval(bg.corr_samples));
            const c_ptr = mlx.mlx_array_data_int32(bg.corr_samples) orelse return error.MlxArrayDataNull;
            next_pending = @intCast(c_ptr[accepted]);
        } else {
            const am_slice: []const i32 = if (use_vhead)
                vhead_all_ids[k * w .. (k + 1) * w]
            else blk: {
                try mlx.check(mlx.mlx_array_eval(greedy_am[k].lazy()));
                break :blk try greedy_am[k].ids(w);
            };
            while (accepted < m and @as(u32, @intCast(am_slice[accepted])) == drafts_buf[accepted]) accepted += 1;
            accepted = capAcceptedForTokenBudget(accepted, gen.completion_tokens, gen.max_tokens);
            next_pending = @intCast(am_slice[accepted]);
        }

        const n_commit: usize = 1 + @as(usize, accepted);
        if (accepted < m) {
            try gen.ctx.cache.truncate(anchor_pos[k] + n_commit, s);
            gen.ctx.moe_seq_offset.* = anchor_pos[k] + n_commit;
        }
        // Slice slot k's committed captures [1, n_commit, H] and append into dctx.
        var made_c: usize = 0;
        defer for (slot_caps[0..made_c]) |sc| {
            _ = mlx.mlx_array_free(sc);
        };
        const kc: c_int = @intCast(k);
        for (captured, 0..) |cap_all, ci| {
            const csh = mlx.getShape(cap_all);
            slot_caps[ci] = mlx.mlx_array_new();
            made_c = ci + 1;
            try mlx.check(mlx.mlx_slice(&slot_caps[ci], cap_all, &[_]c_int{ kc, 0, 0 }, 3, &[_]c_int{ kc + 1, @intCast(n_commit), csh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        }
        const dctx = &gen.dflash_ctx.?;
        try dflash_mod.appendContext(model, dctx, slot_caps[0..cap_ids.len], anchor_pos[k]);

        var emit_buf: [17]u32 = undefined;
        emit_buf[0] = gen.next_token_id;
        for (0..accepted) |j| emit_buf[1 + j] = drafts_buf[j];
        for (emit_buf[0..n_commit]) |tok| {
            if (model.draft_vocab) |*dv| dctx.ctx_ring.noteToken(tok, dv);
            try gen.generated_ids.append(slot.allocator, tok);
        }
        gen.advanceStepDeferredClear(@intCast(n_commit));
        gen.next_token_id = next_pending;
        gen.dflash_attempted += 1;
        gen.dflash_accepted_tokens += accepted;
        total_emitted += n_commit;
        committed_k = k + 1;
        publishSpeculativeBlock(sch, slot, gen, emit_buf[0..n_commit]);
    }

    const wall_ms = @as(f64, @floatFromInt(watch.read())) / @as(f64, std.time.ns_per_ms);
    xfm.dflash_group_ctrl.observeSpec(wall_ms, total_emitted);
    if (total_emitted > 0) _ = mlx.mlx_clear_cache();
}

// ── Tests ──

test "DflashGroupController: exponential backoff cooldown on slow spec and reset on win" {
    var ctrl: DflashGroupController = .{};
    try testing.expect(ctrl.shouldDraft());
    // Establish plain baseline: 2.0 ms/tok.
    ctrl.observePlain(16.0, 8);
    ctrl.observePlain(16.0, 8);
    // 3 slow spec rounds (3.0 ms/tok > 1.08 * 2.0): must trip 32-tick cooldown and double cooldown_len to 64.
    ctrl.observeSpec(24.0, 8);
    ctrl.observeSpec(24.0, 8);
    ctrl.observeSpec(24.0, 8);
    try testing.expectEqual(@as(u32, 32), ctrl.cooldown_left);
    try testing.expectEqual(@as(u32, 64), ctrl.cooldown_len);
    for (0..32) |_| try testing.expect(!ctrl.shouldDraft());
    // Resumes probing on tick 33.
    try testing.expect(ctrl.shouldDraft());
    // 3 fast spec rounds (1.2 ms/tok < 0.95 * 2.0): resets cooldown_len back to 32.
    ctrl.observeSpec(12.0, 10);
    ctrl.observeSpec(12.0, 10);
    ctrl.observeSpec(12.0, 10);
    try testing.expectEqual(@as(u32, 32), ctrl.cooldown_len);
}

test "dflash_group: resyncDflashCtx resets stale cache and base_pos after crowd fallback" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const KVCache = @import("../../../sdk/kv/cache.zig").KVCache;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var dctx: dflash_mod.DflashCtx = .{
        .cache = try KVCache.init(a, 1),
        .base_pos = 10,
    };
    defer dctx.deinit();
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    var v0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v0);
    try mlx.check(mlx.mlx_zeros(&k0, &[_]c_int{ 1, 2, 4, 64 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v0, &[_]c_int{ 1, 2, 4, 64 }, 4, .bfloat16, s));
    var vw = try dctx.cache.update(0, k0, v0, s, 0);
    vw.deinit();
    try testing.expectEqual(@as(usize, 14), dctx.absLen());

    // Simulate crowd plain ticks advancing anchor_pos from 14 -> 22 without updating dctx.
    var dummy_gen: Generator = undefined;
    dummy_gen.dflash_pending = .empty;
    dummy_gen.dflash_pending_rounds = 0;
    dummy_gen.dflash_pending_rows = 0;
    try resyncDflashCtx(&dummy_gen, &dctx, 22, s);
    try testing.expectEqual(@as(usize, 22), dctx.absLen());
    try testing.expectEqual(@as(usize, 0), dctx.cache.step);
    try testing.expectEqual(@as(usize, 22), dctx.base_pos);
}
