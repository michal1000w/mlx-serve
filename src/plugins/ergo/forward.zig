const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const block = @import("../../sdk/bases/block.zig");
const config = @import("config.zig");
const attention = @import("attention.zig");
const math = @import("math.zig");
const w8 = @import("w8.zig");
const cvq = @import("cvq.zig");
const weights_mod = @import("weights.zig");

const Array = ops.Array;
const Graph = ops.Graph;

pub fn tableForward(cfg: *const config.Config, weights: *const weights_mod.Weights, s: mlx.mlx_stream, f: *const abi.Forward, out: *abi.ForwardOut) abi.Verdict {
    if (!abi.declaresMode(.{}, f.mode) or f.rowCounts().len > 1 or f.tree.table.ctx != null or
        f.embeds.ctx != null or f.media.ctx != null or f.mrope.ctx != null or f.key_mask.ctx != null)
        return abi.Verdict.refuse(.unsupported, "ergo: expected single-sequence text forward");
    if (f.rows == 0 or f.positions.len != 1 or f.caches.len != 1 or f.cache_ops == null or
        (f.mode == .decode and f.rows != 1))
        return abi.Verdict.refuse(.failed, "ergo: rows, positions and caches disagree");
    const end = @as(u64, f.positions.slice()[0]) + f.rows;
    if (end > cfg.max_position_embeddings or end > std.math.maxInt(c_int))
        return abi.Verdict.refuse(.failed, "ergo: position out of range");
    if (f.rowCounts().len == 1 and f.rowCounts()[0] != f.rows)
        return abi.Verdict.refuse(.failed, "ergo: prefill row count mismatch");
    if (f.mask_add.ctx != null) {
        const shape = ops.shape(.{ .ctx = f.mask_add.ctx });
        if (shape.len != 4 or shape[0] != 1 or shape[1] != 1 or shape[2] != f.rows or shape[3] != end)
            return abi.Verdict.refuse(.failed, "ergo: invalid attention mask shape");
    }
    const ids = f.capture_layers.slice();
    if (ids.len != 0 and out.captured == null)
        return abi.Verdict.refuse(.failed, "ergo: missing capture buffer");
    for (ids) |id| {
        if (id >= weights.layers.len)
            return abi.Verdict.refuse(.failed, "ergo: capture layer out of range");
    }

    runForward(cfg, weights, s, f, out) catch |err| return .{
        .code = .failed,
        .why = abi.Str.of(@errorName(err)),
    };
    return .ok;
}

fn tokenIds(g: *Graph, cfg: *const config.Config, f: *const abi.Forward) !Array {
    const rows: c_int = @intCast(f.rows);
    if (f.ids.ctx != null) {
        const ids: Array = .{ .ctx = f.ids.ctx };
        const shape = ops.shape(ids);
        if (!((shape.len == 2 and shape[0] == 1 and shape[1] == rows) or
            (shape.len == 1 and shape[0] == rows))) return error.InvalidErgoIdsShape;
        if (ops.dtype(ids) != .int32 and ops.dtype(ids) != .uint32) return error.InvalidErgoIdsDtype;
        return g.reshape(ids, &.{ 1, rows });
    }
    const tokens = f.tokens.slice();
    if (tokens.len != f.rows) return error.InvalidErgoTokenCount;
    for (tokens) |token| {
        if (token >= cfg.vocab_size) return error.InvalidErgoToken;
    }
    return g.fromSlice(u32, tokens, &.{ 1, rows });
}

pub fn project(g: *Graph, x: Array, weight: weights_mod.W8) !Array {
    if (weight.scale.ctx == null) return g.linear(x, weight.q, null);
    if (weight.input_major) return w8.inputMajor(g, x, weight.q, weight.scale);
    return w8.linear(g, x, weight.q, weight.scale);
}

fn readout(g: *Graph, x: Array, head: weights_mod.W8) !Array {
    if (head.scale.ctx == null) return w8.denseF32(g, x, head.q);
    return w8.linearF32(g, x, head.q, head.scale);
}

fn dense(g: *Graph, x: Array, ff: weights_mod.Dense) !Array {
    return project(g, try math.reluSquared(g, try project(g, x, ff.up)), ff.down);
}

fn normBf16(g: *Graph, x: Array, gain: Array, eps: f32) !Array {
    return g.astype(try g.rmsNorm(x, try g.astype(gain, .float32), eps), .bfloat16);
}

fn runForward(cfg: *const config.Config, weights: *const weights_mod.Weights, s: mlx.mlx_stream, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const eps: f32 = @floatCast(cfg.rms_norm_eps);
    const rows: c_int = @intCast(f.rows);
    const capture_ids = f.capture_layers.slice();
    const captured = try g.a.alloc(Array, capture_ids.len);
    defer g.a.free(captured);

    var shared = block.Shared.init(eps, eps);
    defer shared.deinit();
    var memo: block.Memo = .{ .g = &g };
    var ctx: block.Ctx = .{
        .g = &g,
        .mode = f.mode,
        .rows = rows,
        .positions = f.positions.slice(),
        .caches = f.caches.slice(),
        .cache_ops = f.cache_ops,
        .shared = &shared,
        .memo = &memo,
        .mask_add = .{ .ctx = f.mask_add.ctx },
        .mask_add_global_only = f.maskAddGlobalOnly(),
    };
    const ids = try tokenIds(&g, cfg, f);
    const embed = try g.take(weights.embed, ids, 0);
    var residual = try g.astype(embed, .float32);
    g.drop(embed);

    for (weights.layers, 0..) |layer, li| {
        var scope = g.scope();
        defer scope.deinit();
        const lg = &scope;
        ctx.g = lg;
        ctx.layer = @intCast(li);

        const attn_in = try normBf16(lg, residual, layer.attn_norm, eps);
        const qkv = try project(lg, attn_in, layer.qkv);
        const attended = try attention.attend(&ctx, cfg, qkv, layer.q_norm, layer.k_norm);
        const attn_out = try project(lg, attended, layer.out);
        const after_attn = try math.residual(lg, residual, attn_out, layer.post_attn, layer.attn_gate, eps);
        const ffn_in = try normBf16(lg, after_attn, layer.ffn_norm, eps);
        const ffn_out = switch (layer.ffn) {
            .dense => |ff| try dense(lg, ffn_in, ff),
            .moe => |moe| blk: {
                const route = try math.route(lg, ffn_in, moe.gate, moe.bias, @intCast(cfg.num_experts_per_tok), @floatCast(cfg.moe_routed_scaling_factor), f.mode == .verify);
                const flat = try lg.reshape(ffn_in, &.{ rows, @intCast(cfg.hidden_size) });
                const ciru = moe.up.slabs.ctx != null;
                const expert_rows = if (ciru)
                    try cvq.experts(lg, flat, route.indices, weights.lut, moe.up, moe.down)
                else
                    try @import("native.zig").experts(lg, flat, route.indices, moe.up, moe.down);
                const shared_rows = try dense(lg, ffn_in, moe.shared);
                const restore: ?math.CiruRestore = if (!ciru) null else if (moe.ciru_factors) |factors|
                    .{ .factors = factors }
                else
                    .{ .post_norm = layer.post_ffn };
                break :blk try math.mixExperts(lg, expert_rows, route.indices, route.weights, moe.norm, shared_rows, moe.shared_norm, eps, restore);
            },
        };
        const after_ffn = try math.residual(lg, after_attn, ffn_out, layer.post_ffn, layer.ffn_gate, eps);
        g.drop(residual);
        residual = try g.keep(after_ffn);

        var tap: ?Array = null;
        for (capture_ids, captured) |id, *dst| {
            if (id != li) continue;
            if (tap == null) tap = try g.astype(residual, .bfloat16);
            dst.* = tap.?;
        }
        const done = li + 1;
        if (f.eval_every > 0 and (done % f.eval_every == 0 or done == weights.layers.len)) {
            try ops.eval(residual);
        } else if (f.pipeline_every > 0 and done % f.pipeline_every == 0 and done < weights.layers.len) {
            try ops.asyncMany(&.{residual});
        }
    }

    const hidden = if (f.want_hidden or f.logits != .none) try normBf16(&g, residual, weights.norm, eps) else Array{};
    const logits = switch (f.logits) {
        .none => Array{},
        .last_row => try g.reshape(try readout(&g, try g.sliceAxis(hidden, 1, rows - 1, rows), weights.head), &.{ 1, @intCast(cfg.vocab_size) }),
        .all_rows => try g.reshape(try readout(&g, hidden, weights.head), &.{ rows, @intCast(cfg.vocab_size) }),
    };

    if (out.captured) |dst| {
        for (captured, 0..) |tap, i| dst[i] = .{ .ctx = g.escape(tap).ctx };
    }
    out.hidden = if (f.want_hidden) .{ .ctx = g.escape(hidden).ctx } else .{};
    out.logits = if (logits.ctx != null) .{ .ctx = g.escape(logits).ctx } else .{};
}

test "Ergo forward publishes physical residual taps and dense logits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const cache = @import("../../sdk/testing/cache_ops.zig");
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var cfg = try config.Config.parse(a, @import("model_config.zig").checkpoint_config);
    cfg.hidden_size = 2;
    cfg.head_dim = 2;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.vocab_size = 2;
    cfg.num_hidden_layers = 2;
    cfg.local_attention_window = 2;
    const unit = try g.fromSlice(f32, &.{ 1, 1 }, &.{2});
    const zero = try g.fromSlice(f32, &.{ 0, 0 }, &.{2});
    const identity: weights_mod.W8 = .{ .q = try g.astype(try g.fromSlice(i32, &.{ 1, 0, 0, 1 }, &.{ 2, 2 }), .int8), .scale = unit };
    const head_scale = try g.fromSlice(f32, &.{ 1.001, 1 }, &.{2});
    const qkv: weights_mod.W8 = .{
        .q = try g.astype(try g.fromSlice(i32, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1 }, &.{ 6, 2 }), .int8),
        .scale = try g.fromSlice(f32, &.{ 1, 1, 1, 1, 1, 1 }, &.{6}),
    };
    const layer: weights_mod.Layer = .{
        .attn_norm = unit,
        .qkv = qkv,
        .q_norm = unit,
        .k_norm = unit,
        .out = identity,
        .post_attn = unit,
        .attn_gate = zero,
        .ffn_norm = unit,
        .ffn = .{ .dense = .{ .up = identity, .down = identity } },
        .post_ffn = unit,
        .ffn_gate = zero,
    };
    const weights: weights_mod.Weights = .{
        .embed = try g.astype(try g.fromSlice(f32, &.{ 1, 0, 0, 1 }, &.{ 2, 2 }), .bfloat16),
        .lut = .{},
        .norm = unit,
        .head = .{ .q = identity.q, .scale = head_scale },
        .layers = &.{ layer, layer },
    };
    var slot = try cache.TestCache.init(a, 2);
    defer slot.deinit();
    var taps: [2]abi.Array = @splat(.{});
    var out: abi.ForwardOut = .{ .captured = &taps };
    var f: abi.Forward = .{
        .mode = .prefill,
        .rows = 2,
        .tokens = .of(&.{ 0, 0 }),
        .positions = .of(&.{0}),
        .caches = .of(&.{slot.handle()}),
        .cache_ops = &cache.ops,
        .capture_layers = .of(&.{ 1, 0 }),
        .logits = .all_rows,
        .want_hidden = true,
    };
    f.capture_layers = .of(&.{2});
    try std.testing.expectEqual(.failed, tableForward(&cfg, &weights, s, &f, &out).code);
    f.capture_layers = .of(&.{ 1, 0 });
    try std.testing.expectEqual(.ok, tableForward(&cfg, &weights, s, &f, &out).code);
    const logits = try g.adopt(.{ .ctx = out.logits.ctx });
    const hidden = try g.adopt(.{ .ctx = out.hidden.ctx });
    const tap1 = try g.adopt(.{ .ctx = taps[0].ctx });
    const tap0 = try g.adopt(.{ .ctx = taps[1].ctx });
    try std.testing.expectEqualSlices(c_int, &.{ 2, 2 }, ops.shape(logits));
    try std.testing.expectEqual(.float32, ops.dtype(logits));
    try ops.eval(logits);
    const logits_f32 = mlx.mlx_array_data_float32(logits).?;
    const expected_logit: f32 = 1.4140625 * 1.001;
    try std.testing.expectApproxEqAbs(expected_logit, logits_f32[0], 0.000001);
    try std.testing.expectApproxEqAbs(expected_logit, logits_f32[2], 0.000001);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 2, 2 }, ops.shape(hidden));
    // With only one active coordinate, every branch's post-norm is sqrt(2).
    const retention = @sqrt(@as(f32, 0.75));
    const injection = @sqrt(@as(f32, 0.5));
    const post0 = retention * (retention + injection) + injection;
    const post1 = retention * (retention * post0 + injection) + injection;
    for ([_]ops.Array{ tap0, tap1, hidden }, [_]f32{ post0, post1, @sqrt(@as(f32, 2)) }) |arr, expected| {
        try std.testing.expectEqual(.bfloat16, ops.dtype(arr));
        try std.testing.expectEqualSlices(c_int, &.{ 1, 2, 2 }, ops.shape(arr));
        const values = try g.contiguous(try g.astype(arr, .float32));
        try ops.eval(values);
        for (mlx.mlx_array_data_float32(values).?[0..4], 0..) |got, i|
            try std.testing.expectApproxEqAbs(if (i % 2 == 0) expected else 0, got, 0.008);
    }

    f.mode = .verify;
    f.positions = .of(&.{2});
    f.tokens = .{};
    f.ids = .{ .ctx = (try g.fromSlice(i32, &.{ 1, 1 }, &.{ 1, 2 })).ctx };
    f.capture_layers = .{};
    f.want_hidden = false;
    f.logits = .last_row;
    const blocked = -std.math.inf(f32);
    f.mask_add = .{ .ctx = (try g.fromSlice(f32, &.{
        blocked, blocked, 0,       blocked,
        blocked, blocked, blocked, 0,
    }, &.{ 1, 1, 2, 4 })).ctx };
    out = .{};
    try std.testing.expectEqual(.ok, tableForward(&cfg, &weights, s, &f, &out).code);
    const last = try g.adopt(.{ .ctx = out.logits.ctx });
    try std.testing.expectEqualSlices(c_int, &.{ 1, 2 }, ops.shape(last));
    try ops.eval(last);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1.4140625 }, mlx.mlx_array_data_float32(last).?[0..2]);
    try std.testing.expect(out.hidden.ctx == null);

    f.mode = .decode;
    f.rows = 1;
    f.positions = .of(&.{4});
    f.tokens = .of(&.{0});
    f.ids = .{};
    f.mask_add = .{};
    f.logits = .none;
    out = .{};
    try std.testing.expectEqual(.ok, tableForward(&cfg, &weights, s, &f, &out).code);
    try std.testing.expect(out.hidden.ctx == null and out.logits.ctx == null);
}

test {
    _ = @import("forward_proof_test.zig");
}

test "Ergo native dense projections keep canonical output rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const x = try g.astype(try g.fromSlice(f32, &.{ 1, 2, 3 }, &.{ 1, 1, 3 }), .bfloat16);
    const up: weights_mod.W8 = .{ .q = try g.astype(try g.fromSlice(f32, &.{ 0, 2, 0, -1, 0, 0 }, &.{ 2, 3 }), .bfloat16), .scale = .{} };
    const down: weights_mod.W8 = .{ .q = try g.astype(try g.fromSlice(f32, &.{ 3, 2, 1, 4, 0, 5 }, &.{ 3, 2 }), .bfloat16), .scale = .{} };
    const y = try dense(&g, x, .{ .up = up, .down = down });
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, ops.dtype(y));
    const z = try g.astype(y, .float32);
    try ops.eval(z);
    try std.testing.expectEqualSlices(f32, &.{ 48, 16, 0 }, mlx.mlx_array_data_float32(z).?[0..3]);
}

test "Ergo native FP32 vocabulary readout keeps sub-BF16 differences" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const hidden = try g.astype(try g.fromSlice(f32, &.{ 1, 1, 1, 2 }, &.{ 1, 2, 2 }), .bfloat16);
    const head: weights_mod.W8 = .{ .q = try g.astype(try g.fromSlice(f32, &.{ 1, 0, 1, 0.001953125 }, &.{ 2, 2 }), .bfloat16), .scale = .{} };
    const logits = try readout(&g, hidden, head);
    try std.testing.expectEqual(mlx.mlx_dtype.float32, ops.dtype(logits));
    try ops.eval(logits);
    try std.testing.expectEqualSlices(f32, &.{ 1, 1.001953125, 1, 1.00390625 }, mlx.mlx_array_data_float32(logits).?[0..4]);
}
