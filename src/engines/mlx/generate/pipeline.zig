//! The pipelined serial step: SSM lag, pending-token resolution, drains, forced-token commits.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const log = @import("../../../sdk/util/log.zig");
const SSMCacheEntrySnapshot = transformer_mod.SSMCacheEntrySnapshot;
const ssmSnapshot = transformer_mod.ssmSnapshot;
const ssmSnapshotDeinit = transformer_mod.ssmSnapshotDeinit;
const ssmRestore = transformer_mod.ssmRestore;
const Generator = @import("generator.zig").Generator;
const applyPenalties = @import("../sampling/filters.zig").applyPenalties;
const sampleTokenLazy = @import("../sampling/lazy.zig").sampleTokenLazy;
const sampleTokenLazySplit = @import("../sampling/lazy.zig").sampleTokenLazySplit;

/// One pipelined step's recurrent state: the position it describes and a refcount snapshot per layer.
pub const SsmLag = struct {
    pos: usize = 0,
    snaps: []SSMCacheEntrySnapshot = &.{},

    pub fn deinit(self: *SsmLag, allocator: std.mem.Allocator) void {
        for (self.snaps) |*s| ssmSnapshotDeinit(s);
        allocator.free(self.snaps);
        self.* = .{};
    }
};

/// Legacy→batched transition (scheduler.runBatchedDecodeTick): consume
/// the lazy pipeline state so the slot can join a batched tick. The
/// legacy pipelined decode keeps a lookahead token ALREADY FORWARDED
/// into the KV cache (`pending_token` / `next_token_id`) plus
/// `pending_logits` for the position after it. Dropping that state and
/// re-forwarding `next_token_id` would append a duplicate position to
/// the cache and re-emit an already-emitted token — corrupting every
/// stream whose slot enters a batch mid-generation
/// (tests/test_batched_transition.sh).
///
/// Returns the token to emit this step (the pipelined lookahead), or
/// null when generation stopped (`checkStop`: EOS / pad-run /
/// max_tokens / timeout — `finish_reason` is set). On return:
/// `next_token_id` is sampled but NOT in the cache and pending state is
/// empty — exactly the batched-tick entry invariant.
pub fn drainPipelineForBatch(self: *Generator, allocator: std.mem.Allocator) !?u32 {
    // The batched tick hashes against this slot's history: settle the pipelined step's owed advance first.
    try self.xfm.flushDeferredPle(&self.ctx);
    const vhead_ovf = try self.resolvePendingTokenCheckingVhead();
    if (vhead_ovf) {
        if (self.xfm.vhead_bitplane) |*vh| vh.notePipelinedOverflow();
        try self.ctx.cache.truncate(self.prompt_tokens + self.completion_tokens, self.xfm.s);
        self.ctx.moe_seq_offset.* = self.prompt_tokens + self.completion_tokens;
        if (self.has_pending_logits) {
            _ = mlx.mlx_array_free(self.pending_logits);
            self.has_pending_logits = false;
            self.pending_logits_is_vhead = false;
        }
        if (try self.checkStop()) return null;
        const tok_i32: i32 = @intCast(self.next_token_id);
        const tok_input = mlx.mlx_array_new_data(&tok_i32, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(tok_input);
        self.pending_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
        self.has_pending_logits = true;
        self.pending_logits_is_vhead = false;
    } else if (try self.checkStop()) {
        if (self.has_pending_logits) {
            _ = mlx.mlx_array_free(self.pending_logits);
            self.has_pending_logits = false;
            self.pending_logits_is_vhead = false;
        }
        return null;
    }
    if (!self.has_pending_logits) return error.MissingPendingLogits;

    const token = self.next_token_id;
    self.advanceStep(1);
    try self.generated_ids.append(allocator, token);
    self.syncThinkingTemperatureCommitted();

    const step_logits = self.pending_logits;
    const is_vhead = self.pending_logits_is_vhead;
    self.has_pending_logits = false;
    self.pending_logits_is_vhead = false;
    if (is_vhead) {
        self.next_token_id = try self.samplePendingVheadExact(step_logits);
    } else {
        const lazy = self.sampleLazy(step_logits);
        _ = mlx.mlx_array_free(step_logits);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        _ = mlx.mlx_array_free(lazy);
        self.next_token_id = @intCast(val);
    }
    return token;
}

/// Resolve the deferred pending token: eval the lazy array and extract the u32 value.
/// This is called at the START of each iteration, giving the GPU maximum time
/// to compute since the async_eval at the END of the previous iteration.
/// The ONE lazy sampler for a slot's own draws: advances the seed draw index.
pub fn sampleLazy(self: *Generator, logits: mlx.mlx_array) mlx.mlx_array {
    defer self.sampling.draw +%= 1;
    var pen: mlx.mlx_array = .{ .ctx = null };
    defer if (pen.ctx != null) {
        _ = mlx.mlx_array_free(pen);
    };
    const effective = if (self.sampling.penalized() and self.generated_ids.items.len > 0) blk: {
        pen = mlx.mlx_array_new();
        if (applyPenalties(&pen, logits, self.generated_ids.items, self.sampling, self.xfm.s)) |_| {
            break :blk pen;
        } else |err| {
            _ = mlx.mlx_array_free(pen);
            pen = .{ .ctx = null };
            log.warn("[sampling] repeat penalty failed ({s}); this draw is unpenalized\n", .{@errorName(err)});
            break :blk logits;
        }
    } else logits;
    if (self.has_pending_token) if (self.pipelinedPhaseSplit()) |split| {
        return sampleTokenLazySplit(effective, self.sampling, split.alt_temp, self.pending_token, split.trigger_id, self.xfm.s);
    };
    return sampleTokenLazy(effective, self.sampling, self.xfm.s);
}

/// The token the next publish emits; a pipelined one is resolved now (one sync).
pub fn upcomingToken(self: *Generator) !u32 {
    try self.resolvePendingToken();
    return self.next_token_id;
}

pub fn resolvePendingToken(self: *Generator) !void {
    const ovf = try self.resolvePendingTokenCheckingVhead();
    if (ovf) {
        try self.ctx.cache.truncate(self.prompt_tokens + self.completion_tokens, self.xfm.s);
        self.ctx.moe_seq_offset.* = self.prompt_tokens + self.completion_tokens;
        if (self.has_pending_logits) {
            _ = mlx.mlx_array_free(self.pending_logits);
            self.has_pending_logits = false;
            self.pending_logits_is_vhead = false;
        }
    }
}

/// Resolves `pending_token` and, if it came from `VheadBitplane`, checks its overflow flag.
/// Returns `true` when overflow triggered (caller must truncate any speculative KV appended for the bad token).
pub fn resolvePendingTokenCheckingVhead(self: *Generator) !bool {
    if (!self.has_pending_token) return false;
    try mlx.check(mlx.mlx_array_eval(self.pending_token));
    var val: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&val, self.pending_token));
    _ = mlx.mlx_array_free(self.pending_token);
    self.has_pending_token = false;
    if (self.has_pending_vhead) {
        defer {
            if (self.pending_vhead_ovf.ctx != null) _ = mlx.mlx_array_free(self.pending_vhead_ovf);
            if (self.pending_vhead_hidden.ctx != null) _ = mlx.mlx_array_free(self.pending_vhead_hidden);
            self.pending_vhead_ovf = .{};
            self.pending_vhead_hidden = .{};
            self.has_pending_vhead = false;
        }
        try mlx.check(mlx.mlx_array_eval(self.pending_vhead_ovf));
        const ovf = mlx.mlx_array_data_uint32(self.pending_vhead_ovf) orelse return error.MlxArrayDataNull;
        if (ovf[0] != 0) {
            const exact = try self.xfm.vheadExactFallback(self.pending_vhead_hidden, self.sampling.suppress_mask);
            self.next_token_id = @intCast(exact);
            return true;
        }
    }
    self.next_token_id = @intCast(val);
    return false;
}

/// Evaluates an exact greedy token from a `[1, 1, H]` hidden row via `VheadBitplane` (consuming `step_hidden`).
pub fn samplePendingVheadExact(self: *Generator, step_hidden: mlx.mlx_array) !u32 {
    defer _ = mlx.mlx_array_free(step_hidden);
    if (try self.xfm.vhead_bitplane.?.argmaxLazy(step_hidden, self.sampling.suppress_mask, self.xfm.s)) |vr_val| {
        var vr = vr_val;
        defer vr.deinit();
        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ vr.ids, vr.overflow }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        const ovf = mlx.mlx_array_data_uint32(vr.overflow) orelse return error.MlxArrayDataNull;
        if (ovf[0] == 0) {
            const ids = mlx.mlx_array_data_int32(vr.ids) orelse return error.MlxArrayDataNull;
            return @intCast(ids[0]);
        }
    }
    const exact = try self.xfm.vheadExactFallback(step_hidden, self.sampling.suppress_mask);
    return @intCast(exact);
}

pub const DrainResult = union(enum) {
    /// No pending pipeline state — the spec entry invariant already holds.
    already_clean,
    /// One token was emitted while draining; caller returns it this step.
    drained: u32,
    /// The drained token hit a stop condition — generation is over.
    stopped,
    /// Unexpected half-state; do not re-enable speculation.
    stay_disabled,
};

/// Transition from the pipelined `next()` state back to the spec-decode
/// entry invariant (next_token_id known but NOT in cache, no pending
/// state). The pipeline holds `pending_token` (lazy, its forward already
/// in the cache) and `pending_logits` (logits for the position after it):
/// resolving the token, emitting it, and sampling its successor from
/// `pending_logits` WITHOUT forwarding lands exactly on the invariant.
/// One sync. Also handles the shim-seeded state (`pending_logits` only).
pub fn drainPipelineForSpec(self: *Generator, allocator: std.mem.Allocator) !DrainResult {
    // The spec rounds roll the n-gram history back and forth: settle the pipelined step's owed advance first.
    try self.xfm.flushDeferredPle(&self.ctx);
    if (!self.has_pending_logits) {
        if (!self.has_pending_token) return .already_clean;
        // pending_token without pending_logits never occurs in the
        // pipelined state machine; bail rather than risk the invariant.
        return .stay_disabled;
    }
    const vhead_ovf = try self.resolvePendingTokenCheckingVhead();
    if (vhead_ovf) {
        if (self.xfm.vhead_bitplane) |*vh| vh.notePipelinedOverflow();
        try self.ctx.cache.truncate(self.prompt_tokens + self.completion_tokens, self.xfm.s);
        self.ctx.moe_seq_offset.* = self.prompt_tokens + self.completion_tokens;
        if (self.has_pending_logits) {
            _ = mlx.mlx_array_free(self.pending_logits);
            self.has_pending_logits = false;
            self.pending_logits_is_vhead = false;
        }
        if (try self.checkStop()) return .stopped;
        const tok_i32: i32 = @intCast(self.next_token_id);
        const tok_input = mlx.mlx_array_new_data(&tok_i32, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(tok_input);
        self.pending_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
        self.has_pending_logits = true;
        self.pending_logits_is_vhead = false;
    } else if (try self.checkStop()) {
        if (self.has_pending_logits) {
            _ = mlx.mlx_array_free(self.pending_logits);
            self.has_pending_logits = false;
            self.pending_logits_is_vhead = false;
        }
        return .stopped;
    }
    const token = self.next_token_id;
    self.advanceStep(1);
    try self.generated_ids.append(allocator, token);
    self.syncThinkingTemperatureCommitted();

    const step_logits = self.pending_logits;
    const is_vhead = self.pending_logits_is_vhead;
    self.has_pending_logits = false;
    self.pending_logits_is_vhead = false;
    if (is_vhead) {
        self.next_token_id = try self.samplePendingVheadExact(step_logits);
        return .{ .drained = token };
    }
    // With the latch these checks return instead of ending the process, so the handle needs an owner.
    const val: i32 = blk: {
        const lazy = self.sampleLazy(step_logits);
        _ = mlx.mlx_array_free(step_logits);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
        break :blk v;
    };
    self.next_token_id = @intCast(val);
    return .{ .drained = token };
}

pub const ForcedCommit = struct {
    /// Tokens emitted by this call: any pending token plus every forced
    /// token but the last, which stays as `next_token_id` for the next
    /// regular tick to publish.
    emitted: []const u32,
    stopped: bool,
    /// The forward's DFlash taps joined the assistant context: DFlash may keep drafting.
    dflash_synced: bool = false,
};

/// Commit `forced` through the model as ONE multi-token forward, from any
/// of the three inter-tick states (pipelined, spec exit, shim-seeded), and
/// leave the generator in the shim-seeded state a regular `next()` reads.
/// A bound DFlash drafter's taps for the span are parked (`ForcedCommit.dflash_synced`).
pub fn commitForcedTokens(self: *Generator, allocator: std.mem.Allocator, forced: []const u32) !ForcedCommit {
    std.debug.assert(forced.len > 0);
    var emitted = std.ArrayList(u32).empty;
    errdefer emitted.deinit(allocator);
    var input = std.ArrayList(u32).empty;
    defer input.deinit(allocator);

    if (self.has_pending_token or self.has_pending_logits) {
        // Pipelined or shim-seeded: `next_token_id` is in the cache, unpublished (unless vhead overflow rolled it back).
        const vhead_ovf = try self.resolvePendingTokenCheckingVhead();
        if (vhead_ovf) {
            try self.ctx.cache.truncate(self.prompt_tokens + self.completion_tokens, self.xfm.s);
            self.ctx.moe_seq_offset.* = self.prompt_tokens + self.completion_tokens;
            if (self.has_pending_logits) {
                _ = mlx.mlx_array_free(self.pending_logits);
                self.has_pending_logits = false;
                self.pending_logits_is_vhead = false;
            }
            if (try self.checkStop()) return .{ .emitted = try emitted.toOwnedSlice(allocator), .stopped = true };
            try input.append(allocator, self.next_token_id);
            try self.generated_ids.append(allocator, self.next_token_id);
            try emitted.append(allocator, self.next_token_id);
            self.advanceStep(1);
        } else {
            if (try self.checkStop()) return .{ .emitted = try emitted.toOwnedSlice(allocator), .stopped = true };
            try self.generated_ids.append(allocator, self.next_token_id);
            try emitted.append(allocator, self.next_token_id);
            self.advanceStep(1);
            if (self.has_pending_logits) {
                _ = mlx.mlx_array_free(self.pending_logits);
                self.has_pending_logits = false;
                self.pending_logits_is_vhead = false;
            }
        }
    } else {
        // Spec exit: `next_token_id` is decided but not in the cache.
        try input.append(allocator, self.next_token_id);
        try self.generated_ids.append(allocator, self.next_token_id);
        try emitted.append(allocator, self.next_token_id);
        self.advanceStep(1);
    }
    try input.appendSlice(allocator, forced);
    for (forced[0 .. forced.len - 1]) |f| {
        try self.generated_ids.append(allocator, f);
        try emitted.append(allocator, f);
    }
    self.advanceStep(@intCast(forced.len - 1));
    self.consecutive_pad = 0;
    self.loop_guard_start = self.generated_ids.items.len;

    const ids_i32 = try allocator.alloc(i32, input.items.len);
    defer allocator.free(ids_i32);
    for (input.items, 0..) |t, i| ids_i32[i] = @intCast(t);
    const shape = [_]c_int{ 1, @intCast(input.items.len) };
    const tok_input = mlx.mlx_array_new_data(ids_i32.ptr, &shape, 2, .int32);
    defer _ = mlx.mlx_array_free(tok_input);
    const dflash_live = self.dflash != null and self.dflash_ctx != null and !self.spec_disabled_runtime;
    const caps = try allocator.alloc(mlx.mlx_array, if (dflash_live) self.dflash.?.config.target_layer_ids.len else 0);
    defer {
        for (caps) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps);
    }
    for (caps) |*a| a.* = mlx.mlx_array_new();
    var cl = transformer_mod.CaptureLayers{ .ids = if (dflash_live) self.dflash.?.config.captureIds() else &.{}, .out = caps };
    if (dflash_live) {
        self.ctx.capture_layers = &cl;
        self.ctx.capture_ssm_seq = false; // a forced span never rolls back
    }
    const forward = self.xfm.forwardWith(&self.ctx, tok_input);
    self.ctx.capture_layers = null;
    const all_logits = try forward;
    defer _ = mlx.mlx_array_free(all_logits);
    const shp = mlx.getShape(all_logits);
    var logits = mlx.mlx_array_new();
    const start = [_]c_int{ 0, shp[1] - 1, 0 };
    const stop = [_]c_int{ shp[0], shp[1], shp[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&logits, all_logits, &start, 3, &stop, 3, &strides, 3, self.xfm.s));
    const arr = [_]mlx.mlx_array{logits};
    const vec = mlx.mlx_vector_array_new_data(&arr, 1);
    for (caps) |c| _ = mlx.mlx_vector_array_append_value(vec, c);
    _ = mlx.mlx_async_eval(vec);
    _ = mlx.mlx_vector_array_free(vec);
    self.pending_logits = logits;
    self.has_pending_logits = true;
    self.next_token_id = forced[forced.len - 1];
    self.mtp_hidden_stale = true;
    if (dflash_live) try self.dflashPark(allocator, caps, @intCast(input.items.len));
    return .{ .emitted = try emitted.toOwnedSlice(allocator), .stopped = false, .dflash_synced = dflash_live };
}

/// The ONE place a partial accept rolls recurrent state back from the verify capture:
/// the loop and the `partial_rounds` count travel together, so a caller cannot take the
/// rollback without being counted.
pub fn rollbackSsmFromCapture(self: *Generator, entries: []transformer_mod.SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    self.partial_rounds += 1;
    for (entries) |*entry| {
        try transformer_mod.ssmRollbackFromCapture(entry, accepted, verify_len, s);
    }
}

pub fn rollbackSsmQsaOnly(self: *Generator, entries: []transformer_mod.SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    self.partial_rounds += 1;
    for (entries) |*entry| {
        try transformer_mod.ssmRollbackQsaOnly(entry, accepted, verify_len, s);
    }
}

/// Keep the recurrent state this pipelined step starts from, dropping the oldest. Solo slots
/// only: a live batched group's states are copies, and a model that writes its state in place keeps none.
pub fn pushSsmLag(self: *Generator) void {
    const entries = self.ctx.ssm_entries orelse return;
    if (ssmWrittenInPlace(self)) return;
    for (entries) |*e| if (e.group) |g| if (g.live) return;
    var oldest = self.ssm_lag[0];
    self.ssm_lag[0] = self.ssm_lag[1];
    self.ssm_lag[1] = .{};
    for (oldest.snaps) |*s| ssmSnapshotDeinit(s);
    if (oldest.snaps.len != entries.len) {
        self.xfm.allocator.free(oldest.snaps);
        oldest.snaps = self.xfm.allocator.alloc(SSMCacheEntrySnapshot, entries.len) catch return;
    }
    for (entries, oldest.snaps) |*e, *s| s.* = ssmSnapshot(e);
    oldest.pos = self.ctx.moe_seq_offset.*;
    self.ssm_lag[1] = oldest;
}

/// What a stop's forwarded lookahead is chosen with: the post-stop token and the stop ids, in the sample's dtype,
/// built once per request (`Generator.stop_look`).
pub const StopLook = struct {
    post: mlx.mlx_array,
    eos: mlx.mlx_array,
    dtype: mlx.mlx_dtype,

    pub fn init(eos_ids: []const u32, post: u32, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !StopLook {
        const post_i = mlx.mlx_array_new_int(@intCast(post));
        defer _ = mlx.mlx_array_free(post_i);
        const ids = mlx.mlx_array_new_data(eos_ids.ptr, &[_]c_int{@intCast(eos_ids.len)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        var out: StopLook = .{ .post = mlx.mlx_array_new(), .eos = mlx.mlx_array_new(), .dtype = dtype };
        errdefer out.deinit();
        try mlx.check(mlx.mlx_astype(&out.post, post_i, dtype, s));
        try mlx.check(mlx.mlx_astype(&out.eos, ids, dtype, s));
        return out;
    }

    pub fn deinit(self: *StopLook) void {
        _ = mlx.mlx_array_free(self.post);
        _ = mlx.mlx_array_free(self.eos);
    }

    /// `sampled`, or the post-stop token where `pending` (the token it follows) is a stop: a stop's forwarded
    /// lookahead is the token the next turn's re-render writes after it, not a sample. Consumes `sampled`, on error too.
    pub fn apply(self: *const StopLook, pending: mlx.mlx_array, sampled: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        errdefer _ = mlx.mlx_array_free(sampled);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_equal(&eq, pending, self.eos, s));
        var hit = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hit);
        try mlx.check(mlx.mlx_any_axes(&hit, eq, &[_]c_int{-1}, 1, false, s));
        var out = mlx.mlx_array_new();
        mlx.check(mlx.mlx_where(&out, hit, self.post, sampled, s)) catch |err| {
            _ = mlx.mlx_array_free(out);
            return err;
        };
        _ = mlx.mlx_array_free(sampled);
        return out;
    }
};

/// The lookahead this step forwards: canonical after a stop where the commit keeps it (`forwarded_stop`).
pub fn canonicalLookahead(self: *Generator, sampled: mlx.mlx_array) !mlx.mlx_array {
    const post = self.post_stop orelse return sampled;
    if (!self.has_pending_token or self.eos_token_ids.len == 0) return sampled;
    if (!ssmWrittenInPlace(self) and !self.xfm.ownsModuleDecodeState()) return sampled;
    const dtype = mlx.mlx_array_dtype(sampled);
    if (self.stop_look) |*sl| if (sl.dtype != dtype) {
        sl.deinit();
        self.stop_look = null;
    };
    if (self.stop_look == null) self.stop_look = StopLook.init(self.eos_token_ids, post, dtype, self.xfm.s) catch |err| {
        _ = mlx.mlx_array_free(sampled);
        return err;
    };
    return self.stop_look.?.apply(self.pending_token, sampled, self.xfm.s);
}

pub fn ssmWrittenInPlace(self: *const Generator) bool {
    if (self.ctx.ssm_entries == null) return false;
    const b = self.xfm.config.plugin orelse return false;
    return b.parsed.cache.ssm_state.snapshot_policy == .in_place;
}

/// Restore the recurrent state a pipelined step started from at `pos` (the committed length), so
/// the finishing slot's live state is exactly what it commits. False when no kept step is there.
pub fn rollbackSsmTo(self: *Generator, pos: usize) bool {
    const entries = self.ctx.ssm_entries orelse return false;
    for (&self.ssm_lag) |*lag| {
        if (lag.snaps.len != entries.len or lag.pos != pos) continue;
        for (entries, lag.snaps) |*e, *s| ssmRestore(e, s) catch return false;
        self.ctx.moe_seq_offset.* = pos;
        return true;
    }
    return false;
}

test "StopLook: after a stop the forwarded lookahead is the post-stop token, else the sample" {
    const s = mlx.gpuStream();
    const eos = [_]u32{ 99, 100 };
    var look = try StopLook.init(&eos, 198, .int32, s);
    defer look.deinit();
    for ([_][2]i32{ .{ 99, 198 }, .{ 100, 198 }, .{ 7, 5 } }) |case| {
        const pending = mlx.mlx_array_new_data(&case[0], &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(pending);
        const five: i32 = 5;
        const sampled = mlx.mlx_array_new_data(&five, &[_]c_int{1}, 1, .int32);
        const out = try look.apply(pending, sampled, s);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, out));
        try std.testing.expectEqual(case[1], v);
        try std.testing.expectEqual(mlx.mlx_dtype.int32, mlx.mlx_array_dtype(out));
    }
}

test "Generator.sampleLazy: scripted think block samples first answer token at answer temperature while pipelined" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{CLOSE};
    var tb = @import("../../../sdk/request/forced.zig").ThinkBound{
        .budget = std.math.maxInt(u32),
        .opener_id = OPEN,
        .closer_id = CLOSE,
        .forced = &forced,
        .in_think = true,
    };
    var xfm: transformer_mod.Transformer = undefined;
    xfm.s = s;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.sampling = .{ .temperature = 2.0, .thinking_temperature = 2.0, .think_bound = &tb, .seed = 41 };
    gen.answer_temperature = 0.0;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.has_pending_token = true;
    gen.next_token_id = 0;

    var logv: [32]f32 = @splat(1.9);
    logv[0] = 2.0;
    const logits = mlx.mlx_array_new_data(&logv, &[_]c_int{ 1, 1, 32 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    // Scripted think tokens [5, 6, 7] followed by lazy pending_token = </think>:
    // while still inside thinking, draws spread across the vocab at T=2.0; on the tick where
    // `pending_token` is lazy `</think>`, the first answer token switches to greedy T=0.0 and picks 0.
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 5, 6 });
    const tok_think: u32 = 7;
    gen.pending_token = mlx.mlx_array_new_data(&tok_think, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(gen.pending_token);
    gen.syncThinkingTemperature();
    var non_zero_think: u32 = 0;
    for (0..48) |_| {
        const arr = gen.sampleLazy(logits);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        var v: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&v, arr));
        if (v != 0) non_zero_think += 1;
    }
    try testing.expect(non_zero_think > 15);

    // Now `pending_token` holds `</think>` lazily on the GPU (unresolved on host):
    // `sampleLazy` must sample the very first answer token at `answer_temperature` (0.0 -> token 0).
    try gen.generated_ids.append(testing.allocator, tok_think);
    const close_pending = mlx.mlx_array_new_data(&CLOSE, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(close_pending);
    const saved = gen.pending_token;
    gen.pending_token = close_pending;
    defer gen.pending_token = saved;
    gen.syncThinkingTemperature();
    for (0..48) |_| {
        const arr = gen.sampleLazy(logits);
        defer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        var v: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&v, arr));
        try testing.expectEqual(@as(i32, 0), v);
    }
}
