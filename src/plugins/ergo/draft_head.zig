const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Linear = @import("../../sdk/bases/blocks/linear.zig").Linear;

const group_size = 128;

pub fn residentBytes(vocab: u32, hidden: u32) u64 {
    const elements = @as(u64, vocab) * hidden;
    return elements + (elements / group_size) * 2 * @sizeOf(f32);
}

/// The packed codes replace the signed target buffer, so only scales and biases stay incremental.
pub fn additionalResidentBytes(vocab: u32, hidden: u32) u64 {
    return residentBytes(vocab, hidden) - @as(u64, vocab) * hidden;
}

/// Replace the target's owned signed codes with a byte view of the evaluated affine bank.
pub fn shareCodes(g: *ops.Graph, target: *ops.Array, packed_codes: ops.Array) !void {
    const canonical = try g.call(mlx.mlx_view, .{ packed_codes, mlx.mlx_dtype.uint8 });
    errdefer g.drop(canonical);
    try ops.eval(canonical);
    if (!std.mem.eql(c_int, mlx.getShape(canonical), mlx.getShape(target.*))) return error.InvalidDraftHead;
    const original = target.*;
    target.* = canonical;
    g.drop(original);
}

pub fn conversionBytes(vocab: u32, hidden: u32) u64 {
    // The expanded bias reads a temporary F32 bias per row, and XOR reads a scalar.
    return residentBytes(vocab, hidden) + @as(u64, vocab) * @sizeOf(f32) + @sizeOf(u32) + @sizeOf(f32);
}

/// Adapt the checkpoint's row-scaled, signed W8 head to the borrowed MLX
/// affine layout. The returned arrays belong to g.
pub fn convert(g: *ops.Graph, q: ops.Array, scale: ops.Array) !Linear {
    if (q.ctx == null or scale.ctx == null) return error.InvalidDraftHead;
    const q_shape = mlx.getShape(q);
    const s_shape = mlx.getShape(scale);
    if (q_shape.len != 2 or s_shape.len != 1 or
        q_shape[0] <= 0 or q_shape[1] <= 0 or s_shape[0] != q_shape[0] or
        @mod(q_shape[1], group_size) != 0 or
        mlx.mlx_array_dtype(q) != .int8 or mlx.mlx_array_dtype(scale) != .float32)
        return error.InvalidDraftHead;

    var tmp = g.scope();
    defer tmp.deinit();
    // A row-contiguous checkpoint weight needs only a view and one output
    // buffer. XOR flips the sign bit of each little-endian byte in
    // the packed representation, without widening the individual codes.
    const words = try tmp.call(mlx.mlx_view, .{ q, .uint32 });
    const sign_bits = try tmp.fromSlice(u32, &.{0x80808080}, &.{});
    const w = try tmp.call(mlx.mlx_bitwise_xor, .{ words, sign_bits });

    // Keep the original F32 row scale and expand on device. The bias restores
    // the signed zero point. Contiguity lets every draft reuse the expansion.
    const row_scale = try tmp.reshape(scale, &.{ q_shape[0], 1 });
    const shape = [_]c_int{ q_shape[0], @divExact(q_shape[1], group_size) };
    const s = try tmp.call(mlx.mlx_contiguous, .{ try tmp.broadcast(row_scale, &shape), false });
    const row_bias = try tmp.mulScalar(row_scale, -128);
    const b = try tmp.call(mlx.mlx_contiguous, .{ try tmp.broadcast(row_bias, &shape), false });
    try ops.evalMany(&.{ w, s, b });
    const owned_w = try g.keep(w);
    errdefer g.drop(owned_w);
    const owned_s = try g.keep(s);
    errdefer g.drop(owned_s);
    return .{ .w = owned_w, .s = owned_s, .b = try g.keep(b), .bits = 8, .group_size = group_size };
}

test "Ergo draft head preserves signed W8 logits at eight-row draft width on Metal" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const h = 8192;
    const v = 4096;
    const rows = 8;
    var prng = std.Random.DefaultPrng.init(314159);
    const rng = prng.random();
    const codes = try a.alloc(i8, v * h);
    defer a.free(codes);
    for (codes) |*q| q.* = rng.int(i8);
    @memcpy(codes[0..4], &[_]i8{ -128, -1, 0, 127 });
    var scales: [v]f32 = undefined;
    for (&scales) |*s| s.* = 0.00007913 + 0.00172933 * rng.float(f32);

    var input = g.scope();
    defer input.deinit();
    const q = try input.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ v, h }, 2, .int8));
    const s = try input.fromSlice(f32, &scales, &.{v});
    try t.expectError(error.InvalidDraftHead, convert(&g, q, q));
    try t.expectError(error.InvalidDraftHead, convert(&g, q, try input.reshape(s, &.{ v, 1 })));
    const head = try convert(&g, q, s);
    input.drop(q);
    input.drop(s);

    try t.expectEqual(@as(u32, 8), head.bits);
    try t.expectEqual(@as(u32, 128), head.group_size);
    try t.expectEqual(.uint32, mlx.mlx_array_dtype(head.w));
    try t.expectEqual(.float32, mlx.mlx_array_dtype(head.s));
    try t.expectEqual(.float32, mlx.mlx_array_dtype(head.b));
    try t.expectEqualSlices(c_int, &.{ v, h / 4 }, mlx.getShape(head.w));
    try t.expectEqualSlices(c_int, &.{ v, h / 128 }, mlx.getShape(head.s));
    try t.expectEqualSlices(c_int, &.{ v, h / 128 }, mlx.getShape(head.b));
    try t.expectEqual(@as(u32, 0xff807f00), mlx.mlx_array_data_uint32(head.w).?[0]);
    const sc = mlx.mlx_array_data_float32(head.s).?;
    const bias = mlx.mlx_array_data_float32(head.b).?;
    for (scales, 0..) |s_row, i| {
        for (0..h / 128) |j| {
            const idx = i * (h / 128) + j;
            try t.expectEqual(s_row, sc[idx]);
            try t.expectEqual(-128 * s_row, bias[idx]);
        }
    }

    const values = try a.alloc(f32, rows * h);
    defer a.free(values);
    // Multiples of 1/32 pass through BF16 exactly.
    for (values) |*x| x.* = @as(f32, @floatFromInt(rng.int(i8))) / 32;
    const x = try g.astype(try g.fromSlice(f32, values, &.{ 1, rows, h }), .bfloat16);
    const y = try head.forward(&g, x);
    try t.expectEqual(.float32, mlx.mlx_array_dtype(y));
    try t.expectEqualSlices(c_int, &.{ 1, rows, v }, mlx.getShape(y));
    try ops.eval(y);
    const got = mlx.mlx_array_data_float32(y).?;
    for (0..rows) |row| {
        var want_top: usize = 0;
        var got_top: usize = 0;
        var want_top_value: f64 = -std.math.inf(f64);
        for (0..v) |col| {
            var dot: f64 = 0;
            for (values[row * h ..][0..h], codes[col * h ..][0..h]) |x_elem, w_elem|
                dot += @as(f64, x_elem) * @as(f64, @floatFromInt(w_elem));
            const want = dot * scales[col];
            const actual: f64 = got[row * v + col];
            try t.expectApproxEqAbs(want, actual, 0.0002);
            if (want > want_top_value) {
                want_top = col;
                want_top_value = want;
            }
            if (actual > got[row * v + got_top]) got_top = col;
        }
        try t.expectEqual(want_top, got_top);
    }
}
