const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const CVQ = @import("weights.zig").CVQ;
const Array = ops.Array;

pub const source = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_down.metal");
pub const header = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_down_header.metal");
pub const name = "msv_ergo_cvq_down";
pub const inputs: []const [*:0]const u8 = &.{ "x", "ids", "lut", "codes", "slabs", "scale" };
pub const outputs: []const [*:0]const u8 = &.{"y"};
const threads = 64;
const columns_per_thread = 16;
pub const shared_bytes = 128 * @sizeOf(f32) + 4 * @sizeOf(u32);
pub const slab_count = 32;
pub const width = 8192;

var cached_kernel: ?mlx.mlx_fast_metal_kernel = null;

// Keep the FP32 accumulation order fixed as the request's verify width changes.
pub const parts = 4;

pub fn launchThreads(columns: c_int, slots: c_int) c_int {
    return if (columns == width and slots == 8) 128 else threads;
}

pub fn gridX(columns: c_int, group_threads: c_int) c_int {
    return @intCast(std.mem.alignForward(usize, @intCast(@divExact(columns, columns_per_thread)), @intCast(group_threads)));
}

/// Sparse CVQ down projection in the H1024 domain. Each slot identifies one selected expert.
pub fn project(g: *ops.Graph, x: Array, ids: Array, lut: Array, w: CVQ) !Array {
    const xs = ops.shape(x);
    if (xs.len != 3 or xs[0] < 1 or xs[1] != 8 or xs[2] != 4096 or
        !std.mem.eql(c_int, ops.shape(ids), xs[0..2]) or
        !std.mem.eql(c_int, ops.shape(lut), &.{256})) return error.InvalidErgoDownShape;
    const ws = ops.shape(w.scale);
    const cs = ops.shape(w.codes);
    if (ws.len != 2 or ws[0] < 1 or ws[0] > 256 or ws[1] != 4096 or (cs.len != 1 and cs.len != 2) or
        !std.mem.eql(c_int, ops.shape(w.slabs), &.{ ws[0], slab_count, 4 })) return error.InvalidErgoDownShape;
    if (ops.dtype(x) != .float32 or ops.dtype(ids) != .uint32 or ops.dtype(lut) != .int8 or
        ops.dtype(w.scale) != .float32 or ops.dtype(w.codes) != .uint8 or
        ops.dtype(w.slabs) != .uint32) return error.InvalidErgoDownDtype;
    if (!mlx.streamIsGpu(g.s) or mlx.cudaAvailable() or !mlx.metalKernelsAvailable())
        return error.ErgoDownMetalUnavailable;

    const tokens = xs[0];
    const slots = std.math.mul(c_int, tokens, 8) catch return error.InvalidErgoDownShape;
    const kernel = cached_kernel orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        cached_kernel = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const group_threads = launchThreads(width, slots);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gridX(width, group_threads), slots, parts));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIDTH", width));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SLABS_PER_SPLIT", slab_count / parts));
    const shape = [_]c_int{ parts, tokens, 8, width };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .float32));

    const args = [_]Array{ x, ids, lut, w.codes, w.slabs, w.scale };
    const iv = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, g.s));
    var result = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&result, ov, 0)) catch |err| {
        _ = mlx.mlx_array_free(result);
        return err;
    };
    var sc = g.scope();
    defer sc.deinit();
    const partials = try sc.adopt(result);
    return g.keep(try sc.sum(partials, 0, false));
}

test "Ergo CVQ down wrapper handles every rate and skips zero activations" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const activations = try a.alloc(f32, 8 * 4096);
    defer a.free(activations);
    @memset(activations, 0);
    const slabs = try a.alloc(u32, 2 * 32 * 4);
    defer a.free(slabs);
    @memset(slabs, 0);
    const scales = try a.alloc(f32, 2 * 4096);
    defer a.free(scales);
    @memset(scales, std.math.nan(f32));
    const max_code_bytes = 128 * 512 * (4 + 5 + 6 + 7 + 8);
    const codes = try a.alloc(u8, max_code_bytes);
    defer a.free(codes);
    var prng = std.Random.DefaultPrng.init(37);
    prng.random().bytes(codes);
    var offset: usize = 0;
    for (4..9, 0..) |rate, i| {
        // The middle selected expert changes slabs at each of the five rates.
        const neuron = i * 128 + i * 3;
        activations[4096 + neuron] = @floatFromInt(i + 1);
        scales[4096 + neuron] = 0.125;
        slabs[(32 + i) * 4 ..][0..4].* = .{ @intCast(offset), 0, @intCast(rate), 0 };
        offset += 128 * 512 * rate;
    }
    // A nonzero activation with an invalid slab must not address the codes.
    activations[2 * 4096 + 128] = 1;
    slabs[4..8].* = .{ @intCast(max_code_bytes), 0, 4, 0 };
    const x = try g.fromSlice(f32, activations, &.{ 1, 8, 4096 });
    const ids = try g.fromSlice(u32, &.{ 0, 1, 0, 0, 1, 1, 1, 1 }, &.{ 1, 8 });
    var lut: [256]i8 = undefined;
    for (&lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) - 128);
    const table = try g.adopt(mlx.mlx_array_new_data(&lut, &.{256}, 1, .int8));
    const weights: CVQ = .{
        .codes = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{max_code_bytes}, 1, .uint8)),
        .slabs = try g.fromSlice(u32, slabs, &.{ 2, 32, 4 }),
        .scale = try g.fromSlice(f32, scales, &.{ 2, 4096 }),
    };
    const out = try project(&g, x, ids, table, weights);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 8, 8192 }, ops.shape(out));
    try std.testing.expectEqual(.float32, ops.dtype(out));
    try ops.eval(out);
    const actual = mlx.mlx_array_data_float32(out).?[0 .. 8 * 8192];
    for (0..4096) |pair| {
        var want: [2]f32 = .{ 0, 0 };
        offset = 0;
        for (4..9, 0..) |rate, i| {
            const row_bytes = 512 * rate;
            const row = codes[offset + i * 3 * row_bytes ..][0..row_bytes];
            const q = testPair(row, &lut, rate, pair);
            const gain = @as(f32, @floatFromInt(i + 1)) * 0.125;
            for (0..2) |j| want[j] += @as(f32, @floatFromInt(q[j])) * gain;
            offset += 128 * row_bytes;
        }
        try std.testing.expectEqualSlices(f32, &want, actual[8192 + pair * 2 ..][0..2]);
    }
    for (actual[0..8192]) |v| try std.testing.expectEqual(@as(f32, 0), v);
    for (actual[2 * 8192 .. 3 * 8192]) |v| try std.testing.expect(std.math.isNan(v));
    for ([_]c_int{ 2, 9 }) |tokens| {
        const repeated_x = try g.broadcast(x, &.{ tokens, 8, 4096 });
        const repeated_ids = try g.broadcast(ids, &.{ tokens, 8 });
        const batched = try project(&g, repeated_x, repeated_ids, table, weights);
        try ops.eval(batched);
        const values = mlx.mlx_array_data_float32(batched).?;
        for (0..@intCast(tokens)) |token| {
            const start = (token * 8 + 1) * 8192;
            try std.testing.expectEqualSlices(f32, actual[8192..16384], values[start..][0..8192]);
        }
    }
}

test "Ergo CVQ down wrapper preserves FP32 accumulation across token widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var activations: [8 * 4096]f32 = @splat(0);
    activations[0] = 1;
    activations[128] = 1;
    activations[129] = 1;
    var scales: [4096]f32 = @splat(1);
    scales[0] = -16777216;
    scales[128] = 16777216;
    const slab_bytes = 128 * 512 * 4;
    const codes = try a.alloc(u8, 2 * slab_bytes);
    defer a.free(codes);
    @memset(codes, 0);
    var slabs: [32][4]u32 = @splat(.{ 0, 0, 0, 0 });
    slabs[0] = .{ 0, 0, 4, 0 };
    slabs[1] = .{ slab_bytes, 0, 4, 0 };
    const lut: [256]i8 = @splat(1);
    const table = try g.adopt(mlx.mlx_array_new_data(&lut, &.{256}, 1, .int8));
    const weights: CVQ = .{
        .codes = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{2 * slab_bytes}, 1, .uint8)),
        .slabs = try g.fromSlice(u32, std.mem.bytesAsSlice(u32, std.mem.asBytes(&slabs)), &.{ 1, 32, 4 }),
        .scale = try g.fromSlice(f32, &scales, &.{ 1, 4096 }),
    };
    const x = try g.fromSlice(f32, &activations, &.{ 1, 8, 4096 });
    const ids = try g.fromSlice(u32, &(@as([8]u32, @splat(0))), &.{ 1, 8 });
    const serial = try project(&g, x, ids, table, weights);
    try ops.eval(serial);
    const serial_values = mlx.mlx_array_data_float32(serial).?[0..width];
    for ([_]c_int{ 2, 4, 8, 9, 32 }) |tokens| {
        var sc = g.scope();
        defer sc.deinit();
        const repeated_x = try sc.broadcast(x, &.{ tokens, 8, 4096 });
        const repeated_ids = try sc.broadcast(ids, &.{ tokens, 8 });
        const batched = try project(&sc, repeated_x, repeated_ids, table, weights);
        try ops.eval(batched);
        const values = mlx.mlx_array_data_float32(batched).?;
        for (0..@intCast(tokens)) |token| {
            const first = token * 8 * width;
            try std.testing.expectEqualSlices(f32, serial_values, values[first..][0..width]);
        }
    }
    for (serial_values) |value| try std.testing.expectEqual(@as(f32, 1), value);
}

// Independent bit-at-a-time oracle used by the wrapper test.
fn testPair(row: []const u8, lut: *const [256]i8, rate: usize, pair: usize) [2]i8 {
    var state: u32 = 0;
    for (0..15) |j| {
        const pos = (pair + 1) * rate + j;
        if (pos < 15) continue;
        const bit = pos - 15;
        state |= @as(u32, (row[bit / 8] >> @as(u3, @truncate(bit))) & 1) << @as(u5, @intCast(j));
    }
    const hash = state *% 0x9E3779B1;
    return .{ lut[hash >> 24], lut[(hash >> 16) & 255] };
}
