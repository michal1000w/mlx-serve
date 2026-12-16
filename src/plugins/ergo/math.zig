const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Array = mlx.mlx_array;
const Graph = ops.Graph;

pub const Route = struct { indices: Array, weights: Array };

/// Normalize the BF16 branch and mix it into the FP32 residual stream.
pub fn residual(g: *Graph, residual_f32: Array, branch_bf16: Array, post_norm: Array, raw_gate: Array, eps: f32) !Array {
    var c = g.scope();
    defer c.deinit();
    const branch = try c.rmsNorm(try c.astype(branch_bf16, .float32), try c.astype(post_norm, .float32), eps);
    const gate = try c.astype(raw_gate, .float32);
    const branch_coeff = try c.sigmoid(gate);
    const softplus = try c.call(mlx.mlx_logaddexp, .{ try c.scalar(0, .float32), gate });
    const residual_coeff = try c.mul(
        try c.sqrt(try c.addScalar(branch_coeff, 1)),
        try c.exp(try c.mulScalar(softplus, -0.5)),
    );
    return g.keep(try c.add(try c.mul(branch_coeff, branch), try c.mul(residual_coeff, residual_f32)));
}

/// Return [tokens, k] expert indices in descending corrected-score order and FP32 weights rounded through BF16.
pub fn route(g: *Graph, normalized_bf16: Array, gate_kernel: Array, bias_f32: Array, k: c_int, scaling: f32, serial: bool) !Route {
    var c = g.scope();
    defer c.deinit();
    const kernel_shape = ops.shape(gate_kernel);
    if (kernel_shape.len != 2 or k < 1 or k > kernel_shape[1]) return error.InvalidErgoRouterShape;
    const tokens = try c.reshape(normalized_bf16, &.{ -1, kernel_shape[0] });
    // The operands enter in BF16, and the router consumes the FP32 dot product.
    const inputs = try c.astype(tokens, .float32);
    const gate = try c.astype(gate_kernel, .float32);
    const rows = ops.shape(inputs)[0];
    const logits = if (serial and rows > 1) blk: {
        const products = try c.a.alloc(Array, @intCast(rows));
        defer c.a.free(products);
        for (products, 0..) |*product, index| {
            const row: c_int = @intCast(index);
            product.* = try c.matmul(try c.sliceAxis(inputs, 0, row, row + 1), gate);
        }
        break :blk try c.concat(products, 0);
    } else try c.matmul(inputs, gate);
    const scores = try c.sigmoid(logits);
    const corrected = try c.add(scores, bias_f32);
    const order = try c.argsort(try c.neg(corrected), -1);
    const ids = try c.sliceAxis(order, 1, 0, k);
    const scores_selected = try c.takeAlong(scores, ids, -1);
    const total = try c.addScalar(try c.sum(scores_selected, -1, true), 1e-20);
    const scaled = try c.mulScalar(try c.div(scores_selected, total), scaling);
    return .{
        .indices = try g.keep(ids),
        .weights = try g.keep(try c.astype(try c.astype(scaled, .bfloat16), .float32)),
    };
}

pub fn reluSquared(g: *Graph, x: Array) !Array {
    var c = g.scope();
    defer c.deinit();
    return g.keep(try c.square(try c.maximum(x, try c.scalarLike(x, 0))));
}

/// Undo Ciru's output scaling on the native channels returned by inverse H1024.
pub fn ciruRestoreFactors(g: *Graph, gains: Array, post_ffn_norm: Array) !Array {
    const product = try g.mul(gains, try g.astype(post_ffn_norm, .float32));
    const mean_square = try g.mean(try g.square(product), -1, true);
    const zero = try g.equal(mean_square, try g.scalar(0, .float32));
    const one = try g.scalar(1, .float32);
    const rms = try g.sqrt(try g.where(zero, one, mean_square));
    const ratio = try g.where(zero, one, try g.div(try g.abs(product), rms));
    // Clip the squared scale to [.25², 4²]. A row of zero gain products uses scale 1.
    const clipped = try g.call(mlx.mlx_clip, .{ ratio, try g.scalar(0.0625, .float32), try g.scalar(16, .float32) });
    return g.rsqrt(clipped);
}

fn restoreCiruOutput(g: *Graph, rows: Array, gains: Array, post_ffn_norm: Array) !Array {
    return g.mul(rows, try ciruRestoreFactors(g, gains, post_ffn_norm));
}

pub const CiruRestore = union(enum) { post_norm: Array, factors: Array };

/// Normalize and combine selected expert rows [tokens, k, H] and shared rows [..., H].
/// CVQ passes its post-FFN gain to restore the routed rows before their expert RMS.
pub fn mixExperts(g: *Graph, unnorm_experts: Array, selected_ids: Array, weights: Array, expert_output_norm: Array, shared: Array, shared_norm: Array, eps: f32, ciru_restore: ?CiruRestore) !Array {
    var c = g.scope();
    defer c.deinit();
    const gains = try c.astype(try c.take(expert_output_norm, selected_ids, 0), .float32);
    const raw = try c.astype(unnorm_experts, .float32);
    const rows = if (ciru_restore) |restore| switch (restore) {
        .post_norm => |post| try restoreCiruOutput(&c, raw, gains, post),
        .factors => |factors| try c.mul(raw, try c.take(factors, selected_ids, 0)),
    } else raw;
    const variance = try c.mean(try c.square(rows), -1, true);
    const normalized = try c.mul(rows, try c.rsqrt(try c.addScalar(variance, eps)));
    const expert_bf16 = try c.astype(try c.mul(normalized, gains), .bfloat16);
    const weighted = try c.mul(try c.astype(expert_bf16, .float32), try c.expandDims(weights, -1));
    const routed = try c.astype(try c.sum(weighted, -2, false), .bfloat16);
    const shared_f32 = try c.rmsNorm(try c.astype(shared, .float32), try c.astype(shared_norm, .float32), eps);
    const shared_bf16 = try c.astype(shared_f32, .bfloat16);
    return g.keep(try c.add(try c.reshape(routed, ops.shape(shared)), shared_bf16));
}

fn checkF32(g: *Graph, expected: Array, actual: Array, tol: f32) !void {
    const std = @import("std");
    const a = try g.contiguous(try g.astype(actual, .float32));
    try ops.eval(a);
    try ops.eval(expected);
    try std.testing.expectEqualSlices(c_int, ops.shape(expected), ops.shape(a));
    const n = mlx.mlx_array_size(a);
    for (mlx.mlx_array_data_float32(expected).?[0..n], mlx.mlx_array_data_float32(a).?[0..n]) |want, got|
        try std.testing.expectApproxEqAbs(want, got, tol);
}

test "Ergo math matches Amazon oracle on Metal" {
    const std = @import("std");
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = Graph.init(std.testing.allocator, stream);
    defer g.deinit();

    const x = try g.astype(try g.fromSlice(f32, &.{ 2.0, -3.0, -1.0, 0.46000000834465027 }, &.{ 2, 2 }), .bfloat16);
    const kernel = try g.astype(try g.fromSlice(f32, &.{ 0.25, 0.5, 0.75, 0.25 }, &.{ 2, 2 }), .bfloat16);
    const bias = try g.fromSlice(f32, &.{ 0.0, 0.3100000023841858 }, &.{2});
    const route_gold = try g.fromSlice(f32, &.{ 1.1171875, 0.294921875, 0.6171875, 0.796875 }, &.{ 2, 2 });
    const ids_gold = try g.fromSlice(f32, &.{ 1.0, 0.0, 1.0, 0.0 }, &.{ 2, 2 });
    const expert = try g.astype(try g.fromSlice(f32, &.{ -45.0, -63.0, 4.0, 2.0, -1.0, 0.0, 1.0625, 2.078125 }, &.{ 2, 2, 2 }), .bfloat16);
    const expert_norm = try g.fromSlice(f32, &.{ 1.0, 2.0, 3.0, 4.0 }, &.{ 2, 2 });
    const shared = try g.astype(try g.fromSlice(f32, &.{ 4.0, 2.0, 1.0625, 2.078125 }, &.{ 2, 2 }), .bfloat16);
    const shared_norm = try g.fromSlice(f32, &.{ 0.8500000238418579, 1.600000023841858 }, &.{2});
    const moe_gold = try g.fromSlice(f32, &.{ -1.3125, -3.734375, -1.5625, 4.0 }, &.{ 2, 2 });
    const branch = try g.astype(try g.fromSlice(f32, &.{ 2.0, -3.0, -1.0, 0.46000000834465027 }, &.{ 2, 2 }), .bfloat16);
    const res = try g.fromSlice(f32, &.{ 1.0, 5.0 }, &.{2});
    const gate = try g.fromSlice(f32, &.{ 0.0, 0.6100000143051147 }, &.{2});
    const post_norm = try g.fromSlice(f32, &.{ 0.8500000238418579, 1.600000023841858 }, &.{2});
    const res_gold = try g.fromSlice(f32, &.{ 1.199422836303711, 2.5885653495788574, 0.3201800584793091, 4.422184467315674 }, &.{ 2, 2 });
    const relu_gold = try g.fromSlice(f32, &.{ 4.0, 0.0, 0.0, 0.212890625 }, &.{ 2, 2 });

    const routed = try route(&g, x, kernel, bias, 2, 1.4142135623730951, false);
    try std.testing.expectEqual(.float32, ops.dtype(routed.weights));
    try checkF32(&g, ids_gold, routed.indices, 0);
    try checkF32(&g, route_gold, routed.weights, 0);
    const mixed = try mixExperts(&g, expert, routed.indices, routed.weights, expert_norm, shared, shared_norm, 1e-12, null);
    try std.testing.expectEqual(.bfloat16, ops.dtype(mixed));
    try checkF32(&g, moe_gold, mixed, 0);
    const activated = try reluSquared(&g, x);
    try std.testing.expectEqual(.bfloat16, ops.dtype(activated));
    try checkF32(&g, relu_gold, activated, 0);
    const h = try residual(&g, res, branch, post_norm, gate, 1e-12);
    try std.testing.expectEqual(.float32, ops.dtype(h));
    try checkF32(&g, res_gold, h, 2e-6);
}

fn oracleRestoreCiruRow(dst: []f64, src: []const f32, expert_gain: []const f32, post_gain: []const f32) void {
    var squared_sum: f64 = 0;
    for (expert_gain, post_gain) |expert, post| {
        const product = @as(f64, expert) * post;
        squared_sum += product * product;
    }
    const rms = @sqrt(squared_sum / @as(f64, @floatFromInt(src.len)));
    for (dst, src, expert_gain, post_gain) |*out, row, expert, post| {
        const scale = if (rms == 0) 1 else @import("std").math.clamp(@sqrt(@abs(@as(f64, expert) * post) / rms), 0.25, 4);
        out.* = @as(f64, row) / scale;
    }
}

test "Ergo Ciru output scale follows signed gains, native channels, both clamps and selected expert order" {
    const t = @import("std").testing;
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = Graph.init(t.allocator, stream);
    defer g.deinit();

    const h = 512;
    const id_values = [_]u32{ 1, 0, 2, 1 };
    var gain_values: [3 * h]f32 = @splat(0);
    var post_values: [h]f32 = undefined;
    for (gain_values[0..h], &post_values, 0..) |*gain, *post, i| {
        gain.* = if (i % 3 == 0) -0.5 else @as(f32, @floatFromInt(i % 11 + 1)) / 4;
        post.* = ([_]f32{ -2, 0.25, 1.5, 0.75 })[i % 4];
    }
    gain_values[h + 137] = -250;
    gain_values[h + 17] = 0.001;
    var row_values: [4 * h]f32 = undefined;
    for (&row_values, 0..) |*row, i| row.* = (@as(f32, @floatFromInt((i * 11 + 3) % 53)) - 26) / 8;
    row_values[137] = -1.75;

    var expected: [4 * h]f32 = undefined;
    for (id_values, 0..) |id, i| {
        var oracle: [h]f64 = undefined;
        oracleRestoreCiruRow(&oracle, row_values[i * h ..][0..h], gain_values[id * h ..][0..h], &post_values);
        for (expected[i * h ..][0..h], oracle) |*out, v| out.* = @floatCast(v);
    }
    try t.expectEqual(row_values[17] * 4, expected[17]);
    try t.expectEqual(row_values[137] / 4, expected[137]);
    try t.expectEqualSlices(f32, row_values[2 * h ..][0..h], expected[2 * h ..][0..h]);

    const rows = try g.fromSlice(f32, &row_values, &.{ 2, 2, h });
    const ids = try g.fromSlice(u32, &id_values, &.{ 2, 2 });
    const gains = try g.take(try g.fromSlice(f32, &gain_values, &.{ 3, h }), ids, 0);
    const post = try g.fromSlice(f32, &post_values, &.{h});
    const restored = try restoreCiruOutput(&g, rows, gains, post);
    try checkF32(&g, try g.fromSlice(f32, &expected, &.{ 2, 2, h }), restored, 3e-6);

    const all_zero_post = try g.zeros(&.{h}, .float32);
    const unchanged = try restoreCiruOutput(&g, rows, gains, all_zero_post);
    try checkF32(&g, rows, unchanged, 0);
}

test "Ergo Ciru restoration precedes expert RMS and the native mix stays unscaled" {
    const t = @import("std").testing;
    const roundTo = @import("../../sdk/testing/kernel_contract/spec.zig").roundTo;
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = Graph.init(t.allocator, stream);
    defer g.deinit();

    const h = 4;
    const eps = 1e-12;
    const ids_values = [_]u32{ 1, 0, 0, 1 };
    const routing_values = [_]f32{ 0.75, 0.25, 0.375, 0.625 };
    const gain_values = [_]f32{ 0.125, -2, 4, 1, -3, 0.25, 1, -2 };
    const post_values = [_]f32{ -2, 0.75, 1.5, 0.5 };
    const row_values = [_]f32{ 1, -1, 2, 4, 1, 2, -3, 1, 0, 0, 0, 0, -2, -1, 0.5, 3 };
    const ids = try g.fromSlice(u32, &ids_values, &.{ 2, 2 });
    const routing = try g.fromSlice(f32, &routing_values, &.{ 2, 2 });
    const rows = try g.fromSlice(f32, &row_values, &.{ 2, 2, h });
    const gains = try g.fromSlice(f32, &gain_values, &.{ 2, h });
    const post = try g.fromSlice(f32, &post_values, &.{h});
    const shared = try g.zeros(&.{ 1, 2, h }, .bfloat16);
    const shared_norm = try g.zeros(&.{h}, .float32);

    for ([_]bool{ true, false }) |apply_ciru| {
        var expected: [2 * h]f32 = undefined;
        for (0..2) |token| {
            var sum: [h]f64 = @splat(0);
            for (0..2) |k| {
                const i = token * 2 + k;
                const expert_gain = gain_values[ids_values[i] * h ..][0..h];
                const src = row_values[i * h ..][0..h];
                var restored: [h]f64 = undefined;
                if (apply_ciru) {
                    oracleRestoreCiruRow(&restored, src, expert_gain, &post_values);
                } else {
                    for (&restored, src) |*out, v| out.* = v;
                }
                var squares: f64 = 0;
                for (restored) |v| squares += v * v;
                const rms = @sqrt(squares / h + eps);
                for (&sum, restored, expert_gain) |*out, v, gain|
                    out.* += roundTo(.bf16, v / rms * gain) * routing_values[i];
            }
            for (expected[token * h ..][0..h], sum) |*out, v| out.* = @floatCast(roundTo(.bf16, v));
        }
        const mixed = try mixExperts(&g, rows, ids, routing, gains, shared, shared_norm, eps, if (apply_ciru) .{ .post_norm = post } else null);
        try t.expectEqual(.bfloat16, ops.dtype(mixed));
        try checkF32(&g, try g.fromSlice(f32, &expected, &.{ 1, 2, h }), mixed, 0);
    }
}

test "Ergo Ciru precomputed factors reproduce exact FP32 restoration across widths" {
    const std = @import("std");
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = Graph.init(std.testing.allocator, stream);
    defer g.deinit();
    const h = 8192;
    const experts = 17;
    var prng = std.Random.DefaultPrng.init(37);
    const rng = prng.random();
    const gains = try g.a.alloc(f32, experts * h);
    defer g.a.free(gains);
    for (gains) |*x| x.* = rng.float(f32) * 2 - 1;
    @memset(gains[0..h], 0);
    gains[h + 15] = 100;
    const gain_bank = try g.fromSlice(f32, gains, &.{ experts, h });
    var post: [h]f32 = undefined;
    for (&post) |*x| x.* = rng.float(f32) * 1.5;
    const post_gain = try g.fromSlice(f32, &post, &.{h});
    const factors = try ciruRestoreFactors(&g, gain_bank, post_gain);
    try ops.eval(factors);
    for ([_]c_int{ 1, 9 }) |n| {
        var sc = g.scope();
        defer sc.deinit();
        const slots: usize = @intCast(n * 8);
        var ids: [72]u32 = undefined;
        for (ids[0..slots]) |*x| x.* = rng.uintLessThan(u32, experts);
        ids[0] = 0;
        ids[1] = 1;
        const selected_ids = try sc.fromSlice(u32, ids[0..slots], &.{ n, 8 });
        const rows = try sc.full(&.{ n, 8, h }, try sc.scalar(-0.219, .float32), .float32);
        const selected_gains = try sc.take(gain_bank, selected_ids, 0);
        const want = try restoreCiruOutput(&sc, rows, selected_gains, post_gain);
        const got = try sc.mul(rows, try sc.take(factors, selected_ids, 0));
        try ops.evalMany(&.{ want, got });
        try std.testing.expectEqualSlices(u32, @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(want).?))[0 .. slots * h], @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(got).?))[0 .. slots * h]);
    }
}

test "Ergo verify routing preserves serial expert IDs and weights at nine rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const std = @import("std");
    const t = std.testing;
    const metal = @import("../../sdk/testing/kernel_contract/metal.zig");
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var g = Graph.init(t.allocator, rig.stream());
    defer g.deinit();
    const rows = 9;
    const width = 8192;
    const experts = 256;
    const top_k = 8;
    const router = try t.allocator.alloc(f32, width * experts);
    defer t.allocator.free(router);
    const input = try t.allocator.alloc(f32, rows * width);
    defer t.allocator.free(input);
    var bias: [experts]f32 = undefined;
    // This seed puts the M3 Ultra's second row near a BF16 weight boundary.
    var prng = std.Random.DefaultPrng.init(0x4552474f + 2884);
    const rng = prng.random();
    for (router) |*v| v.* = (rng.float(f32) + rng.float(f32) + rng.float(f32) - 1.5) * 0.024;
    for (input) |*v| v.* = (rng.float(f32) + rng.float(f32) + rng.float(f32) - 1.5) * 2;
    for (&bias) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    const x = try g.astype(try g.fromSlice(f32, input, &.{ rows, width }), .bfloat16);
    const gate = try g.astype(try g.fromSlice(f32, router, &.{ width, experts }), .bfloat16);
    const b = try g.fromSlice(f32, &bias, &.{experts});
    const batched = try route(&g, x, gate, b, top_k, @sqrt(8.0), true);
    var serial_ids: [rows]Array = undefined;
    var serial_weights: [rows]Array = undefined;
    for (&serial_ids, &serial_weights, 0..) |*ids, *weights, i| {
        const row: c_int = @intCast(i);
        const single = try route(&g, try g.sliceAxis(x, 0, row, row + 1), gate, b, top_k, @sqrt(8.0), false);
        ids.* = single.indices;
        weights.* = single.weights;
    }
    const expected = try t.allocator.dupe(u8, try rig.bytesOf(&.{
        try g.concat(&serial_ids, 0), try g.concat(&serial_weights, 0),
    }));
    defer t.allocator.free(expected);
    try t.expectEqualSlices(u8, expected, try rig.bytesOf(&.{ batched.indices, batched.weights }));
}
