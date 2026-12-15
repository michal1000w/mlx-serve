const ops = @import("../../mlx/ops.zig");
const CVQ = @import("weights.zig").CVQ;
const Array = ops.Array;

const hadamard = @import("hadamard.zig");

pub fn experts(g: *ops.Graph, x: Array, ids: Array, lut: Array, up: CVQ, down: CVQ) !Array {
    var c = g.scope();
    defer c.deinit();
    const rotated = try hadamard.transform(&c, try c.astype(x, .float32));
    const activations = try @import("cvq_up.zig").project(&c, rotated, ids, lut, up);
    const projected = try @import("cvq_down.zig").project(&c, activations, ids, lut, down);
    return hadamard.transform(g, projected);
}

test "Ergo CVQ combines two Walsh transforms, scaled dots and exact ReLU zeros" {
    const std = @import("std");
    const mlx = @import("../../mlx/ffi.zig");
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = ops.Graph.init(std.testing.allocator, stream);
    defer g.deinit();
    var input: [16384]f32 = @splat(0);
    input[0] = 1;
    input[8192 + 2048] = -1;
    const x = try g.astype(try g.fromSlice(f32, &input, &.{ 2, 8192 }), .bfloat16);
    const ids = try g.fromSlice(u32, &.{ 7, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7 }, &.{ 2, 8 });
    const lut = try g.astype(try g.fromSlice(i32, &@as([256]i32, @splat(1)), &.{256}), .int8);
    const scales = try std.testing.allocator.alloc(f32, 256 * 4096);
    defer std.testing.allocator.free(scales);
    for (scales, 0..) |*s, i| s.* = @as(f32, @floatFromInt(i / 4096 + 1)) / 32;
    const slabs: [8192][4]u32 = @splat(.{ 0, 0, 5, 0 });
    const up = CVQ{
        .codes = try g.zeros(&.{ 5, 65536 }, .uint8),
        .slabs = try g.fromSlice(u32, @as([*]const u32, @ptrCast(&slabs))[0..32768], &.{ 256, 32, 4 }),
        .scale = try g.fromSlice(f32, scales, &.{ 256, 4096 }),
    };
    var down = up;
    @memset(scales, 1.0 / 4096.0);
    down.scale = try g.fromSlice(f32, scales, &.{ 256, 4096 });
    const out = try experts(&g, x, ids, lut, up, down);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 8, 8192 }, ops.shape(out));
    try std.testing.expectEqual(.float32, ops.dtype(out));
    try ops.eval(out);
    for (mlx.mlx_array_data_float32(out).?[0 .. 16 * 8192], 0..) |v, i| {
        const gain: f32 = @floatFromInt((i / 8192 + 7) % 8 + 1);
        const expected = if (i < 8 * 8192 and i % 1024 == 0) 32 * gain * gain else 0;
        try std.testing.expectEqual(expected, v);
    }
}
