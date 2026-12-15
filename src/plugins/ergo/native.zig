const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Bank = @import("weights.zig").CVQ;
const Graph = ops.Graph;
const Array = ops.Array;

pub fn experts(g: *Graph, x: Array, ids: Array, up: Bank, down: Bank) !Array {
    var c = g.scope();
    defer c.deinit();
    const rows = ops.shape(x)[0];
    const k = ops.shape(ids)[1];
    const input_ids = try c.repeat(try c.arange(0, @floatFromInt(rows), 1, .uint32), k, 0);
    const routes = try c.reshape(ids, &.{rows * k});
    const projected = try gather(&c, try c.expandDims(x, 1), up, input_ids, routes);
    const squared = try @import("math.zig").reluSquared(&c, projected);
    const y = try gather(&c, squared, down, .{}, routes);
    return g.keep(try c.reshape(y, &.{ rows, k, ops.shape(x)[1] }));
}

fn gather(g: *Graph, x: Array, bank: Bank, lhs: Array, rhs: Array) !Array {
    const quant = bank.scale.ctx != null;
    const bits: u32 = if (quant and ops.shape(bank.codes)[2] == @divExact(ops.shape(x)[2], 8)) 4 else 8;
    const input = if (quant) try activation(g, x) else x;
    var y = mlx.mlx_array_new();
    @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm(&y, input, bank.codes, bank.scale, .{}, lhs, rhs, bits, 32, if (bits == 4) .mxfp4 else .mxfp8, false, g.s) catch |err| {
        _ = mlx.mlx_array_free(y);
        return err;
    };
    return g.adopt(y);
}

// Both native MX banks receive dynamic MXFP8 activation groups.
fn activation(g: *Graph, x: Array) !Array {
    var pair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pair);
    const gs = mlx.mlx_optional_int.some(32);
    const bits = mlx.mlx_optional_int.some(8);
    try mlx.check(mlx.mlx_quantize(&pair, x, gs, bits, "mxfp8", .{}, g.s));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var scales = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scales);
    try mlx.check(mlx.mlx_vector_array_get(&q, pair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&scales, pair, 1));
    return g.call(mlx.mlx_dequantize, .{ q, scales, Array{}, gs, bits, "mxfp8", Array{}, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true } });
}

test "Ergo native MX activation quantizes groups independently" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    var values: [96]f32 = @splat(0);
    values[0] = 448;
    values[1] = -1.09375;
    values[32] = 7;
    values[33] = 0.01611328125;
    const x = try g.astype(try g.fromSlice(f32, &values, &.{ 1, 1, 96 }), .bfloat16);
    const y = try g.astype(try activation(&g, x), .float32);
    try ops.eval(y);
    values[1] = -1.125;
    values[33] = 0.015625;
    try std.testing.expectEqualSlices(f32, &values, mlx.mlx_array_data_float32(y).?[0..96]);
}

test "Ergo native routed banks preserve input and expert orientation across verify widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    for ([_]u32{ 0, 4, 8 }) |bits| {
        const up = try fixtureBank(&g, bits, 128, 64, true);
        const down = try fixtureBank(&g, bits, 64, 128, false);
        for ([_]c_int{ 1, 2, 4, 8, 9, 32 }) |rows| {
            var c = g.scope();
            defer c.deinit();
            var data: [32 * 128]f32 = @splat(0);
            var ids: [32 * 2]u32 = undefined;
            for (0..@intCast(rows)) |i| {
                data[i * 128 + 7] = @floatFromInt(@as(i32, @intCast(i % 5)) - 1);
                ids[i * 2] = @intCast(i % 2);
                ids[i * 2 + 1] = 1 - ids[i * 2];
            }
            const x = try c.astype(try c.fromSlice(f32, data[0..@intCast(rows * 128)], &.{ rows, 128 }), .bfloat16);
            const indices = try c.fromSlice(u32, ids[0..@intCast(rows * 2)], &.{ rows, 2 });
            const y = try experts(&c, x, indices, up, down);
            try std.testing.expectEqualSlices(c_int, &.{ rows, 2, 128 }, ops.shape(y));
            try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, ops.dtype(y));
            const z = try c.astype(y, .float32);
            try ops.eval(z);
            const result = mlx.mlx_array_data_float32(z).?;
            for (ids[0..@intCast(rows * 2)], 0..) |id, slot| {
                const v = @max(data[slot / 2 * 128 + 7], 0);
                const gain: f32 = if (id == 0) 1 else 2;
                for (0..128) |j| try std.testing.expectEqual(if (j == 17) v * v * gain * gain else @as(f32, 0), result[slot * 128 + j]);
            }
        }
    }
}

fn fixtureBank(g: *Graph, bits: u32, k: usize, n: usize, up: bool) !Bank {
    const row: usize = if (up) 7 else 11;
    const col: usize = if (up) 11 else 17;
    if (bits == 0) {
        var values: [2 * 128 * 64]f32 = @splat(0);
        values[row * n + col] = 1;
        values[k * n + row * n + col] = if (up) 2 else 1;
        const x = try g.fromSlice(f32, &values, &.{ 2, @intCast(k), @intCast(n) });
        return .{ .codes = try g.astype(x, .bfloat16), .scale = .{}, .slabs = .{} };
    }
    const pack = 32 / bits;
    const stride = k / pack;
    var words: [2 * 128 * 64 / 4]u32 = @splat(0);
    var scales: [2 * 128 * 64 / 32]u32 = @splat(127);
    for (0..2) |e| {
        const code: u32 = if (bits == 4) 2 else 0x38;
        words[(e * n + col) * stride + row / pack] = code << @intCast(row % pack * bits);
        if (e == 1 and up) scales[(e * n + col) * (k / 32) + row / 32] = 128;
    }
    return .{ .codes = try g.fromSlice(u32, words[0 .. 2 * n * stride], &.{ 2, @intCast(n), @intCast(stride) }), .scale = try g.astype(try g.fromSlice(u32, &scales, &.{ 2, @intCast(n), @intCast(k / 32) }), .uint8), .slabs = .{} };
}
