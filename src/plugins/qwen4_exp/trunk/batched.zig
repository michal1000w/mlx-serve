//! The trunk's batched ticks: one decode row (or one verify block) per slot through ONE forward, every slot's GDN
//! state and PLE window merged into a batch-N entry (kept merged across ticks by the persistent group) and each
//! slot's QSA keys read from its own cache.
//! copied_from: engines/mlx/batched/{layered,caps}.zig, engines/mlx/ssm/group.zig (the qwen4_exp arm).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const env = @import("../../../env.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const concatAxis0 = @import("../../../mlx/array.zig").concatAxis0;
const materializedOwnedCopy = @import("../../../mlx/array.zig").materializedOwnedCopy;
const gdn_decode = @import("../../../sdk/blocks/gdn/decode.zig");
const gdnDecodeRecurEnabled = @import("../../../sdk/blocks/gdn/decode_fused.zig").gdnDecodeRecurEnabled;
const qwen4Standin = @import("../../../sdk/diag/standin.zig").qwen4Standin;
const profileFwdOn = @import("../prof.zig").profileFwdOn;
const Trunk = @import("../trunk.zig").Trunk;
const WideVerifyGdnLayer = @import("../trunk.zig").WideVerifyGdnLayer;
const WideVerifyStash = @import("../trunk.zig").WideVerifyStash;
const ple = @import("../ple.zig");
const ForwardCtx = @import("../../../engines/mlx/forward_ctx.zig").ForwardCtx;
const SSMCacheEntry = @import("../../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const splitSpecCaptures = @import("../../../engines/mlx/ssm/entry.zig").splitSpecCaptures;
const ssmFreeSpecCapture = @import("../../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const group = @import("../../../engines/mlx/ssm/group.zig");
const MAX_BATCH_ROWS = @import("../../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const sliceBatchRows = @import("../../../engines/mlx/batched/layered.zig").sliceBatchRows;

var decode_logged = false;
var verify_rows_logged: c_int = 0;
var wide_verify_logged = false;
var qwen4_stream_f32_env: ?bool = null;

/// Every slot's next token `[N, 1]` in one forward; N logits `[1, 1, V]` (and, with `hidden_rows`, each slot's
/// pre-mixer stream row) the caller owns.
pub fn forwardMoeBatchedDecode(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]mlx.mlx_array) ![]mlx.mlx_array {
    std.debug.assert(next_tokens.len == ctxs.len);
    if (!decode_logged) {
        decode_logged = true;
        log.info("[batched] gdn batched decode engaged (slots={d})\n", .{next_tokens.len});
    }
    const token_buf = try self.allocator.alloc(i32, next_tokens.len);
    defer self.allocator.free(token_buf);
    for (next_tokens, 0..) |t, i| token_buf[i] = @intCast(t);
    const token_arr = mlx.mlx_array_new_data(token_buf.ptr, &[_]c_int{ @intCast(next_tokens.len), 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(token_arr);
    var hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden);
    const logits = try self.forwardMoeBatchedRows(token_arr, ctxs, rope_offsets, false, if (hidden_rows != null) &hidden else null, null);
    defer _ = mlx.mlx_array_free(logits);
    if (hidden_rows) |out| out.* = try sliceBatchRows(self.allocator, self.s, hidden, next_tokens.len);
    return sliceBatchRows(self.allocator, self.s, logits, next_tokens.len);
}

/// A batched spec verify: `[N, S]` rows (every slot's `[t1, drafts…]`) with each recurrent row's state captured for
/// the slot's own rollback; logits `[N, S, V]`, the stream at the last row and at every row.
pub fn forwardMoeBatchedVerify(self: *Trunk, token_arr: mlx.mlx_array, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_last: *mlx.mlx_array, hidden_all: *mlx.mlx_array) !mlx.mlx_array {
    const width = mlx.getShape(token_arr)[1];
    const rows = @as(c_int, @intCast(ctxs.len)) * width;
    if (rows > verify_rows_logged) {
        verify_rows_logged = rows;
        log.info("[batched] gdn batched verify engaged (slots={d}, width={d})\n", .{ ctxs.len, width });
    }
    return self.forwardMoeBatchedRows(token_arr, ctxs, rope_offsets, true, hidden_last, hidden_all);
}

pub fn forwardMoeBatchedRows(self: *Trunk, token_arr: mlx.mlx_array, ctxs: []const *ForwardCtx, rope_offsets: []const u32, capture_ssm: bool, hidden_last: ?*mlx.mlx_array, hidden_all: ?*mlx.mlx_array) !mlx.mlx_array {
    self.abortWideVerify();
    if (!capture_ssm and !decode_logged) {
        decode_logged = true;
        log.info("[batched] gdn batched decode engaged (slots={d})\n", .{ctxs.len});
    }
    self.fwd_gen +%= 1;
    const N: c_int = @intCast(ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers;

    // Per-slot RoPE offsets, each already carrying its own M-RoPE delta.
    const off_buf = try self.allocator.alloc(i32, rope_offsets.len);
    defer self.allocator.free(off_buf);
    for (rope_offsets, 0..) |o, i| {
        const d: i32 = if (ctxs[i].mrope_pos != null) ctxs[i].mrope_delta else 0;
        off_buf[i] = @as(i32, @intCast(o)) + d;
    }
    const rope_offset_arr = mlx.mlx_array_new_data(off_buf.ptr, &[_]c_int{N}, 1, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);

    // Each linear (and PLE) layer's per-slot state merged into one batch-N entry; `batchedGdnReady` gates on every
    // slot carrying it.
    const persist = self.persistent_group_state_override orelse true;
    self.ssm_group.allocator = self.allocator;
    const stable = persist and self.ssm_group.live and self.ssm_group.matches(ctxs);
    var kinds_buf: []group.SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const group.SsmMergeKind = if (stable) self.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(group.SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const seq_len = mlx.getShape(token_arr)[1];
    // Flush a non-matching persistent KV+QSA group before `ssmBindTickState` so a membership repack
    // failure cannot leave a leaver unflushed with a bumped `member_gen`.
    if (self.group_kv_qsa.live and (seq_len != 1 or capture_ssm or !self.group_kv_qsa.matches(self, ctxs))) {
        try self.group_kv_qsa.flushAll(self);
    }
    const bind = try group.ssmBindTickState(self.allocator, self.s, &self.ssm_group, ctxs, kinds, persist);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| group.ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };

    // `cache` and `moe_seq_offset` are never read on this path (attention reaches each slot's cache through
    // `batch_slots`, rope through the offsets array); slot 0's stand in for the non-optional fields.
    var scratch_offset: usize = rope_offsets[0];
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = hidden_last,
        .capture_hidden_all = hidden_all,
        .capture_ssm_seq = capture_ssm,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        .ple_defer = true,
    };
    // A verify's captures live on the merged entries until split below.
    defer if (capture_ssm) {
        for (merged) |*m| ssmFreeSpecCapture(m);
    };
    const group_kv = try self.group_kv_qsa.prepareTick(self, ctxs, seq_len, capture_ssm);
    const logits = self.forwardQwen4With(&bctx, token_arr) catch |e| {
        if (group_kv) self.group_kv_qsa.abortTick(self);
        ple.discardDeferredPle(self, &bctx);
        return e;
    };
    errdefer {
        if (group_kv) self.group_kv_qsa.abortTick(self);
        ple.discardDeferredPle(self, &bctx);
        _ = mlx.mlx_array_free(logits);
    }
    try ple.flushDeferredPle(self, &bctx);
    if (group_kv) {
        try self.group_kv_qsa.finishTick(logits);
    } else {
        try asyncEvalQsaHistory(self, ctxs, logits);
    }

    if (persist) {
        if (capture_ssm) {
            for (merged, 0..) |*m, li| {
                if (!kinds[li].linear and !kinds[li].ple) continue;
                for (ctxs, 0..) |c, i| try splitSpecCaptures(self.s, m, &c.ssm_entries.?[li], i);
            }
        }
        if (!stable) group.ssmBindSlotRefs(&self.ssm_group, ctxs);
    } else {
        try group.ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    return logits;
}

/// Schedule evaluation of the per-slot QSA key ring and pooled-block updates created during
/// `forwardQwen4With`. While `kv <= budget + ratio - 1`, `qsaMaskBatched` returns a null mask so
/// `logits` has no dependency on these arrays; without an explicit eval they chain lazy graphs
/// across batched decode steps until Metal hits its 499k resource limit.
pub fn asyncEvalQsaHistory(self: *const Trunk, ctxs: []const *ForwardCtx, extra: mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (self.moe_layers, 0..) |*lw, li| {
        // Skip linear (GDN) and PLE layers: only full-attention (QSA) layers own QSA history
        // (`qsa_key_buf`, `qsa_pooled*`); PLE layers store their conv window in `entry.aux_state`,
        // which `ssm_group` merges and evaluates on its own path.
        if (lw.is_linear or lw.ple != null) continue;
        for (ctxs) |sc| {
            const entries = sc.ssm_entries orelse continue;
            if (li >= entries.len) continue;
            const e = &entries[li];
            inline for (.{ e.qsa_key_buf, e.aux_state, e.qsa_pooled_buf, e.qsa_pooled }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
    }
    if (extra.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, extra);
        count += 1;
    }
    if (count == 0) return;
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// Can these slots take one batched tick? Every slot must carry live state on every linear layer and its PLE
/// window and token history (true after any prefill).
pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
    const ml = self.moe_layers;
    for (ctxs) |c| {
        const entries = c.ssm_entries orelse return false;
        if (entries.len != ml.len) return false;
        for (ml, 0..) |*lw, i| {
            if (lw.ple != null and (entries[i].aux_state.ctx == null or !entries[i].ple_prev_valid)) return false;
            if (!lw.is_linear) continue;
            if (!entries[i].initialized) return false;
            if (entries[i].conv_state.ctx == null or entries[i].ssm_state.ctx == null) return false;
        }
    }
    return true;
}

/// Model-level preconditions for unified `[N, S]` read-only wide verify over persistent `ssm_group`.
/// Shared by `qwen4WideVerifyEligible` and `wideMtpMaxRows` so RAM billing and runtime eligibility cannot drift.
pub fn wideVerifyModelEligible(self: *const Trunk) bool {
    if (self.qwen4 == null or self.outside != null or self.dist_tp != null or self.dist_peer != null) return false;
    if (!mlx.streamIsGpu(self.s) or mlx.cudaAvailable()) return false;
    if (!(self.persistent_group_state_override orelse true)) return false;
    if (!gdnDecodeRecurEnabled()) return false;
    if (self.qwen4_stream_f32 or env.onCached(&qwen4_stream_f32_env, .QWEN4_STREAM_F32)) return false;
    if (Trunk.qwen4_trace != null or profileFwdOn()) return false;
    const si = qwen4Standin();
    if (si.gdn or si.attn or si.mlp or si.gdn_recur or si.gdn_proj or si.attn_qsa or si.attn_sdpa or si.hc or si.moe_shared or si.moe_router or si.moe_gateup or si.moe_down) return false;

    const cfg = &self.config;
    if (cfg.linear_conv_kernel_dim != 4 or cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128) return false;
    if (cfg.linear_num_key_heads == 0 or cfg.linear_num_value_heads == 0) return false;
    if (cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0 or cfg.linear_num_value_heads % 2 != 0) return false;
    const act_dt = self.actDtype();
    if (act_dt != .bfloat16 and act_dt != .float16) return false;
    const st_dt = self.ssmStateDtype();
    if (st_dt != .float32 and st_dt != .float16 and st_dt != .bfloat16) return false;
    for (self.moe_layers) |*lw| switch (lw.attn) {
        .linear => |la| if (la.combined_proj) return false,
        .full => {},
    };
    return true;
}

/// Eligibility for unified `[N, S]` wide-batched MTP verify over persistent `ssm_group`:
/// checks every GDN/PLE/forward precondition upfront so the read-only GDN verify never declines mid-forward.
pub fn qwen4WideVerifyEligible(self: *const Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    if (token_rows.len < 5 or token_rows.len > MAX_BATCH_ROWS or token_rows.len != ctxs.len) return false;
    const sh0 = mlx.getShape(token_rows[0]);
    if (sh0.len != 2 or sh0[0] != 1 or sh0[1] < 2 or sh0[1] > 8) return false;
    const width = sh0[1];
    for (token_rows[1..]) |row| {
        const sh = mlx.getShape(row);
        if (sh.len != 2 or sh[0] != 1 or sh[1] != width) return false;
    }
    if (!self.wideVerifyModelEligible()) return false;
    if (!self.batchedGdnReady(ctxs)) return false;
    for (ctxs) |ctx| {
        if (ctx.mrope_pos != null or ctx.vision_embeddings != null or ctx.skip_lm_head or
            ctx.capture_hidden != null or ctx.capture_hidden_all != null or ctx.capture_stream_all != null or
            ctx.capture_layers != null or ctx.batch_slots != null or ctx.stream_in != null or
            ctx.step_embeds != null or ctx.tree != null or ctx.prefill_mask_add != null or
            ctx.head_place != null or ctx.ablation != null or ctx.adapter_id != 0 or ctx.ple_pending != null)
        {
            return false;
        }
    }
    return true;
}

/// Unified `[N, S]` wide-batched MTP verify over persistent `ssm_group`: runs ONE `forwardQwen4With` pass
/// with read-only GDN (`batchedVerifyReadOnly`), stashing compact per-layer prework for atomic `commitWideVerify`.
pub fn forwardQwen4WideVerify(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    out_logits: []mlx.mlx_array,
    out_last: []mlx.mlx_array,
    out_all: []mlx.mlx_array,
) !void {
    self.abortWideVerify();
    self.fwd_gen +%= 1;
    const n = token_rows.len;
    const width: c_int = mlx.getShape(token_rows[0])[1];
    std.debug.assert(n == ctxs.len and n >= 2 and width >= 2 and width <= 8);
    if (!wide_verify_logged) {
        wide_verify_logged = true;
        log.info("[batched] wide mtp verify engaged (slots={d}, width={d})\n", .{ n, width });
    }

    const token_arr = try concatAxis0(self.s, token_rows);
    defer _ = mlx.mlx_array_free(token_arr);

    var off_buf: [MAX_BATCH_ROWS]i32 = undefined;
    for (ctxs, 0..) |c, i| off_buf[i] = @intCast(c.moe_seq_offset.*);
    const rope_offset_arr = mlx.mlx_array_new_data(&off_buf, &[_]c_int{@intCast(n)}, 1, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);

    const ml = self.moe_layers;
    self.ssm_group.allocator = self.allocator;
    const stable = self.ssm_group.live and self.ssm_group.matches(ctxs);
    var kinds_buf: []group.SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const group.SsmMergeKind = if (stable) self.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(group.SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    if (self.group_kv_qsa.live) try self.group_kv_qsa.flushAll(self);
    const bind = try group.ssmBindTickState(self.allocator, self.s, &self.ssm_group, ctxs, kinds, true);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| group.ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };

    var ple_layer: ?usize = null;
    for (ml, 0..) |*lw, li| {
        if (lw.ple != null) {
            ple_layer = li;
            break;
        }
    }
    const stash_layers = try self.allocator.alloc(WideVerifyGdnLayer, ml.len);
    @memset(stash_layers, .{});
    var stash = WideVerifyStash{
        .n = n,
        .seq_len = width,
        .layers = stash_layers,
        .ple_layer = ple_layer,
        .ple_state_len = if (ple_layer != null) (@as(c_int, @intCast(self.config.ple_conv_kernel)) - 1) * @as(c_int, @intCast(self.config.ngram_size)) else 0,
    };
    {
        errdefer stash.deinit(self.allocator);
        if (ple_layer) |pl| {
            if (merged[pl].aux_state.ctx != null) {
                stash.saved_ple_aux = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&stash.saved_ple_aux, merged[pl].aux_state));
            }
        }
    }
    self.wide_verify = stash;
    errdefer self.abortWideVerify();

    var scratch_offset: usize = ctxs[0].moe_seq_offset.*;
    var hidden_last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_last);
    var hidden_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_all);
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = &hidden_last,
        .capture_hidden_all = &hidden_all,
        .capture_ssm_seq = true,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        .ple_defer = true,
    };
    var lap = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    self.wide_verify_active = true;
    const logits = blk: {
        defer self.wide_verify_active = false;
        break :blk self.forwardQwen4With(&bctx, token_arr) catch |e| {
            ple.discardDeferredPle(self, &bctx);
            return e;
        };
    };
    defer _ = mlx.mlx_array_free(logits);
    self.verify_laps.build_ns += lap.read();
    lap.reset();

    if (ple_layer) |pl| {
        if (merged[pl].spec_ple_input.ctx != null) {
            self.wide_verify.?.ple_spec_input = merged[pl].spec_ple_input;
            merged[pl].spec_ple_input = .{ .ctx = null };
        }
        merged[pl].spec_ple_len = 0;
    }

    ple.flushDeferredPle(self, &bctx) catch |e| {
        ple.discardDeferredPle(self, &bctx);
        return e;
    };
    self.verify_laps.ple_ns += lap.read();

    const lsh = mlx.getShape(logits);
    const vocab = lsh[2];
    const hsh = mlx.getShape(hidden_all);
    const stream_dim = hsh[2];
    if (self.verify_joined_logits.ctx != null) {
        _ = mlx.mlx_array_free(self.verify_joined_logits);
        self.verify_joined_logits = .{ .ctx = null };
    }
    self.verify_joined_logits = mlx.mlx_array_new();
    errdefer {
        if (self.verify_joined_logits.ctx != null) {
            _ = mlx.mlx_array_free(self.verify_joined_logits);
            self.verify_joined_logits = .{ .ctx = null };
        }
    }
    try mlx.check(mlx.mlx_reshape(&self.verify_joined_logits, logits, &[_]c_int{ 1, @as(c_int, @intCast(n)) * width, vocab }, 3, self.s));

    var built: usize = 0;
    errdefer for (0..built) |i| {
        _ = mlx.mlx_array_free(out_logits[i]);
        _ = mlx.mlx_array_free(out_last[i]);
        _ = mlx.mlx_array_free(out_all[i]);
    };
    for (0..n) |i| {
        const ic: c_int = @intCast(i);
        out_logits[i] = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_logits[i]);
        try mlx.check(mlx.mlx_slice(&out_logits[i], logits, &[_]c_int{ ic, 0, 0 }, 3, &[_]c_int{ ic + 1, width, vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));

        out_last[i] = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_last[i]);
        try mlx.check(mlx.mlx_slice(&out_last[i], hidden_last, &[_]c_int{ ic, 0, 0 }, 3, &[_]c_int{ ic + 1, 1, stream_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));

        out_all[i] = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_all[i]);
        try mlx.check(mlx.mlx_slice(&out_all[i], hidden_all, &[_]c_int{ ic, 0, 0 }, 3, &[_]c_int{ ic + 1, width, stream_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
        built = i + 1;
    }

    if (!stable) group.ssmBindSlotRefs(&self.ssm_group, ctxs);
    for (ctxs) |c| c.moe_seq_offset.* += @intCast(width);
}

/// Atomically advances persistent `ssm_group` GDN & PLE states by each slot's accepted `steps[i]` (`0..S`),
/// staging all new layer outputs before mutating `ssm_group` so any error leaves pre-verify state intact,
/// then fires ONE `mlx_async_eval` across all committed states and live QSA histories.
pub fn commitWideVerify(self: *Trunk, steps: []const i32) !void {
    var stash = self.wide_verify orelse return;
    self.wide_verify = null;
    defer stash.deinit(self.allocator);
    var committed = false;
    errdefer if (!committed) {
        if (stash.ple_layer) |pl| {
            if (self.ssm_group.live and pl < self.ssm_group.layers.len and stash.saved_ple_aux.ctx != null) {
                const m = &self.ssm_group.layers[pl];
                if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
                m.aux_state = stash.saved_ple_aux;
                stash.saved_ple_aux = .{ .ctx = null };
            }
        }
    };
    if (steps.len != stash.n or !self.ssm_group.live or self.ssm_group.n != stash.n) {
        return error.WideVerifyCommitMismatch;
    }

    const n = stash.n;
    const width = stash.seq_len;
    const steps_arr = mlx.mlx_array_new_data(steps.ptr, &[_]c_int{@intCast(n)}, 1, .int32);
    defer _ = mlx.mlx_array_free(steps_arr);
    const tl_val = [_]i32{width};
    const tl_arr = mlx.mlx_array_new_data(&tl_val, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(tl_arr);

    const cfg = &self.config;
    const geo = gdn_decode.Geometry{
        .hk = @intCast(cfg.linear_num_key_heads),
        .hv = @intCast(cfg.linear_num_value_heads),
        .dk = @intCast(cfg.linear_key_head_dim),
        .dv = @intCast(cfg.linear_value_head_dim),
    };

    const StagedGdn = struct { ssm_state: mlx.mlx_array = .{ .ctx = null }, conv_state: mlx.mlx_array = .{ .ctx = null } };
    const staged_gdn = try self.allocator.alloc(StagedGdn, self.moe_layers.len);
    @memset(staged_gdn, .{});
    defer {
        for (staged_gdn) |st| {
            if (st.ssm_state.ctx != null) _ = mlx.mlx_array_free(st.ssm_state);
            if (st.conv_state.ctx != null) _ = mlx.mlx_array_free(st.conv_state);
        }
        self.allocator.free(staged_gdn);
    }

    for (self.moe_layers, 0..) |*lw, li| {
        if (!lw.is_linear) continue;
        const gl = &stash.layers[li];
        const m = &self.ssm_group.layers[li];
        const r = (try gdn_decode.batchedCommit(geo, .{
            .state_in = m.ssm_state,
            .pk = gl.pk,
            .pv = gl.pv,
            .pg = gl.pg,
            .conv_in = gl.conv_in,
            .steps = steps_arr,
            .tl_arr = tl_arr,
            .batch = @intCast(n),
            .tl = width,
        }, self.s)) orelse return error.WideVerifyCommitDeclined;
        staged_gdn[li] = .{ .ssm_state = r.ssm_state, .conv_state = r.conv_state };
    }

    var staged_ple_aux: mlx.mlx_array = .{ .ctx = null };
    defer if (staged_ple_aux.ctx != null) {
        _ = mlx.mlx_array_free(staged_ple_aux);
    };
    var replace_ple_aux = false;
    if (stash.ple_layer != null) {
        var all_full = true;
        var all_zero = true;
        for (steps) |st| {
            if (st != width) all_full = false;
            if (st != 0) all_zero = false;
        }
        if (all_full) {
            // `pleForward` already stored the full-accept window in `m.aux_state`.
        } else if (all_zero) {
            if (stash.saved_ple_aux.ctx != null) {
                staged_ple_aux = stash.saved_ple_aux;
                stash.saved_ple_aux = .{ .ctx = null };
                replace_ple_aux = true;
            }
        } else if (stash.ple_spec_input.ctx != null) {
            const spec_in = stash.ple_spec_input;
            const sh = mlx.getShape(spec_in);
            var rows: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (rows[0..n]) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            for (steps, 0..) |st, i| {
                const ic: c_int = @intCast(i);
                const cstart: c_int = std.math.clamp(st, 0, width);
                rows[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&rows[i], spec_in, &[_]c_int{ ic, cstart, 0 }, 3, &[_]c_int{ ic + 1, cstart + stash.ple_state_len, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
            }
            const cat = try concatAxis0(self.s, rows[0..n]);
            defer _ = mlx.mlx_array_free(cat);
            staged_ple_aux = try materializedOwnedCopy(self.s, cat);
            replace_ple_aux = true;
        } else {
            return error.WideVerifyCommitDeclined;
        }
    }

    // All fallible staging succeeded: swap every layer atomically, then async-eval.
    committed = true;
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    var eval_count: usize = 0;

    for (self.moe_layers, 0..) |*lw, li| {
        if (!lw.is_linear) continue;
        const m = &self.ssm_group.layers[li];
        _ = mlx.mlx_array_free(m.ssm_state);
        _ = mlx.mlx_array_free(m.conv_state);
        m.ssm_state = staged_gdn[li].ssm_state;
        m.conv_state = staged_gdn[li].conv_state;
        staged_gdn[li] = .{};
        _ = mlx.mlx_vector_array_append_value(eval_vec, m.ssm_state);
        _ = mlx.mlx_vector_array_append_value(eval_vec, m.conv_state);
        eval_count += 2;
    }

    if (stash.ple_layer) |pl| {
        const m = &self.ssm_group.layers[pl];
        if (replace_ple_aux) {
            if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
            m.aux_state = staged_ple_aux;
            staged_ple_aux = .{ .ctx = null };
        }
        if (m.aux_state.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(eval_vec, m.aux_state);
            eval_count += 1;
        }
    }

    for (self.moe_layers, 0..) |*lw, li| {
        if (lw.is_linear or lw.ple != null) continue;
        for (self.ssm_group.member_entries) |entries| {
            if (li >= entries.len) continue;
            const e = &entries[li];
            inline for (.{ e.qsa_key_buf, e.aux_state, e.qsa_pooled_buf, e.qsa_pooled }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
                    eval_count += 1;
                }
            }
        }
    }
    if (eval_count > 0) try mlx.check(mlx.mlx_async_eval(eval_vec));
}

/// Discards an uncommitted wide-verify stash and restores `ssm_group`'s pre-verify PLE window.
pub fn abortWideVerify(self: *Trunk) void {
    var stash = self.wide_verify orelse return;
    self.wide_verify = null;
    defer stash.deinit(self.allocator);
    if (stash.ple_layer) |pl| {
        if (self.ssm_group.live and pl < self.ssm_group.layers.len) {
            const m = &self.ssm_group.layers[pl];
            if (m.spec_ple_input.ctx != null) {
                _ = mlx.mlx_array_free(m.spec_ple_input);
                m.spec_ple_input = .{ .ctx = null };
            }
            m.spec_ple_len = 0;
            if (stash.saved_ple_aux.ctx != null) {
                if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
                m.aux_state = stash.saved_ple_aux;
                stash.saved_ple_aux = .{ .ctx = null };
            }
        }
    }
}

/// At the entry of every non-group forward: a member's live row goes back to its own entries first.
pub fn ssmGroupRelease(self: *Trunk, ctx: *ForwardCtx) !void {
    self.abortWideVerify();
    try self.group_kv_qsa.flushForCtx(self, ctx);
    try group.ssmGroupReleaseCtx(&self.ssm_group, self.s, ctx);
}

pub fn ssmGroupDrop(self: *Trunk, entries: []SSMCacheEntry) void {
    self.abortWideVerify();
    self.group_kv_qsa.dropEntries(entries);
    group.ssmGroupDropMember(&self.ssm_group, self.s, entries) catch {
        // `ssmGroupDropMember`'s fallback exports survivors and bumps their `member_gen`: flush KV+QSA
        // immediately so no surviving member is left with a stale `member_gen`.
        self.group_kv_qsa.flushAll(self) catch self.group_kv_qsa.clear();
    };
}

/// One layer's per-slot recurrent state merged into a batch-N entry.
/// copied_from: engines/mlx/ssm/group.zig (`mergeSsmAcrossSlots`).
pub fn mergeSsmAcrossSlots(self: *Trunk, ctxs: []const *ForwardCtx, layer: usize) !SSMCacheEntry {
    const lw = &self.moe_layers[layer];
    return group.ssmMergeLayer(self.s, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}

/// Writes the batch-N entry `m` back to each slot's own entry at `layer`.
/// copied_from: engines/mlx/ssm/group.zig (`splitSsmToSlots`).
pub fn splitSsmToSlots(self: *Trunk, m: *const SSMCacheEntry, ctxs: []const *ForwardCtx, layer: usize) !void {
    const lw = &self.moe_layers[layer];
    try group.ssmSplitLayer(self.s, m, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}
