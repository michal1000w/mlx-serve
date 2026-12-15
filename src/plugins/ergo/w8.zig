//! Ciru shared W8 scales inputs before the FP32 dot. Other W8 layers scale the result. The native BF16 head
//! uses the same FP32 reduction without scales or an expanded weight copy.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const metal_device = @import("../../mlx/device.zig");
const Graph = @import("../../mlx/ops.zig").Graph;

pub const source = @import("../../mlx/kernels.zig").source("plugins/ergo/w8.metal");
pub const header = @import("../../mlx/kernels.zig").source("plugins/ergo/w8_header.metal");
pub const name = "msv_ergo_w8";
pub const inputs: []const [*:0]const u8 = &.{ "x", "q", "scale" };
pub const outputs: []const [*:0]const u8 = &.{"y"};
pub const threads = 128;
pub const lanes = 32;

pub fn rowTile(rows: c_int, k: c_int, dense: bool) c_int {
    if (rows == 9 and k == 8192 and !dense) return 5;
    return if (rows >= 4) 4 else 1;
}

pub fn rowGroups(rows: c_int, tile: c_int) c_int {
    return @divTrunc(rows - 1, tile) + 1;
}

pub fn lastRows(rows: c_int, tile: c_int) c_int {
    return @mod(rows - 1, tile) + 1;
}

var w8_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn gridX(n: usize) ?c_int {
    if (n == 0 or n > std.math.maxInt(c_int) / lanes) return null;
    return std.math.cast(c_int, std.mem.alignForward(usize, n * lanes, threads));
}

/// Projects BF16 [...,K] into BF16 [...,N]. The returned handle belongs to g.
pub fn linear(g: *Graph, x: mlx.mlx_array, w: mlx.mlx_array, scale: mlx.mlx_array) !mlx.mlx_array {
    return project(g, x, w, scale, .bfloat16);
}

pub fn linearF32(g: *Graph, x: mlx.mlx_array, w: mlx.mlx_array, scale: mlx.mlx_array) !mlx.mlx_array {
    return project(g, x, w, scale, .float32);
}

/// Projects BF16 [...,K] with a BF16 [N,K] head, retaining the FP32 dot.
pub fn denseF32(g: *Graph, x: mlx.mlx_array, w: mlx.mlx_array) !mlx.mlx_array {
    return project(g, x, w, null, .float32);
}

fn project(g: *Graph, x: mlx.mlx_array, w: mlx.mlx_array, scale: ?mlx.mlx_array, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const x_shape = mlx.getShape(x);
    const w_shape = mlx.getShape(w);
    if (x_shape.len == 0 or w_shape.len != 2) return error.InvalidW8Shape;
    const n = w_shape[0];
    const k = w_shape[1];
    if (n <= 0 or k <= 0 or x_shape[x_shape.len - 1] != k) return error.InvalidW8Shape;
    const dtype = mlx.mlx_array_dtype(w);
    const valid_w = if (scale == null) dtype == .bfloat16 else dtype == .int8 or (dtype == .uint8 and out_dtype == .float32);
    if (mlx.mlx_array_dtype(x) != .bfloat16 or !valid_w) return error.InvalidW8Dtype;
    if (scale) |sc| {
        if (!std.mem.eql(c_int, mlx.getShape(sc), &.{n})) return error.InvalidW8Shape;
        switch (mlx.mlx_array_dtype(sc)) {
            .float16, .bfloat16, .float32 => {},
            else => return error.InvalidW8Dtype,
        }
    }

    const grid_x = gridX(@intCast(n)) orelse return error.InvalidW8Shape;
    const rows = std.math.cast(c_int, mlx.mlx_array_size(x) / @as(usize, @intCast(k))) orelse return error.InvalidW8Shape;
    if (rows <= 0) return error.InvalidW8Shape;
    if (!mlx.streamIsGpu(g.s) or mlx.cudaAvailable() or !mlx.metalKernelsAvailable()) return error.W8MetalUnavailable;

    var sc = g.scope();
    defer sc.deinit();
    // The dense specialization reuses the activation handle as its unused third argument.
    const scale_f32 = if (scale) |value| try sc.astype(value, .float32) else x;
    const kernel = w8_kernel orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const h = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
        if (h.ctx == null) return error.MetalKernelCompileFailed;
        w8_kernel = h;
        break :blk h;
    };

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const tile = rowTile(rows, k, scale == null);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, rowGroups(rows, tile), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TAIL", lastRows(rows, tile)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", tile));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "DENSE", scale == null));

    const out_shape = try g.a.dupe(c_int, x_shape);
    defer g.a.free(out_shape);
    out_shape[out_shape.len - 1] = n;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));
    const args = [_]mlx.mlx_array{ x, w, scale_f32 };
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
    return g.adopt(result);
}

pub const major_source = @import("../../mlx/kernels.zig").source("plugins/ergo/w8_input_major.metal");
pub const major_header = "#include <metal_simdgroup_matrix>\n" ++ header;
pub const major_name = "msv_ergo_w8_input_major";
pub const major_sum_source = @import("../../mlx/kernels.zig").source("plugins/ergo/w8_input_major_sum.metal");
pub const major_sum_name = "msv_ergo_w8_input_major_sum";
pub const major_sum_inputs: []const [*:0]const u8 = &.{"x"};
pub const major_slice_k = 256;
pub const major_max_split_rows = 64;
pub const major_threads = 128;

var major_kernel: ?mlx.mlx_fast_metal_kernel = null;
var major_sum_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn majorParts(k: c_int) c_int {
    return @divTrunc(k - 1, major_slice_k) + 1;
}

pub fn majorTileN(rows: c_int) c_int {
    return if (rows <= 8) 32 else 64;
}

pub fn majorDirect(rows: c_int, k: c_int) bool {
    return rows > major_max_split_rows or majorParts(k) == 1;
}

pub const MajorMode = enum { standard, single, nine };

pub const MajorGeometry = struct {
    grid: [3]c_int,
    threads: c_int = major_threads,
    tile_n: c_int,
    row_tiles: c_int = 1,
    single: bool = false,
};

pub fn majorMode(rows: c_int, k: c_int, n: c_int, hardware: metal_device.Device) MajorMode {
    return if (k == 8192 and n == 8192) switch (rows) {
        // The scalar path was measured on the dual-die M3 Ultra.
        1 => if (hardware.gen == 15 and hardware.dies == 2) .single else .standard,
        9 => .nine,
        else => .standard,
    } else .standard;
}

pub fn majorGeometry(rows: c_int, k: c_int, n: c_int, direct: bool, mode: MajorMode) ?MajorGeometry {
    switch (mode) {
        .single => {
            if (direct or @rem(k, major_slice_k) != 0 or @rem(n, 4) != 0) return null;
            const single_threads = 64;
            return .{
                .grid = .{ (@divTrunc(@divExact(n, 4) - 1, single_threads) + 1) * single_threads, rows, majorParts(k) },
                .threads = single_threads,
                .tile_n = 32,
                .single = true,
            };
        },
        .nine => {
            if (direct) return null;
            const tile_n = 32;
            return .{
                .grid = .{ (@divTrunc(n - 1, tile_n) + 1) * major_threads, @divTrunc(rows - 1, 16) + 1, majorParts(k) },
                .tile_n = tile_n,
                .row_tiles = 2,
            };
        },
        .standard => {
            const tile_n = majorTileN(rows);
            return .{
                .grid = .{
                    (@divTrunc(n - 1, tile_n) + 1) * major_threads,
                    @divTrunc(rows - 1, 8) + 1,
                    if (direct) 1 else majorParts(k),
                },
                .tile_n = tile_n,
            };
        },
    }
}

/// Projects BF16 [T,K] or [1,T,K] through an input-major int8 [K,N] matrix.
/// Scales map to input channels and are applied in FP32 before accumulation.
pub fn inputMajor(g: *Graph, x: mlx.mlx_array, q: mlx.mlx_array, scale: mlx.mlx_array) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const qs = mlx.getShape(q);
    if ((xs.len != 2 and (xs.len != 3 or xs[0] != 1)) or qs.len != 2) return error.InvalidW8Shape;
    const rows = xs[xs.len - 2];
    const k = xs[xs.len - 1];
    const n = qs[1];
    if (rows <= 0 or k <= 0 or n <= 0 or qs[0] != k or
        !std.mem.eql(c_int, mlx.getShape(scale), &.{k}) or
        @as(i64, n) * rows > std.math.maxInt(c_int) - major_threads or
        n > @divTrunc(std.math.maxInt(c_int) - major_threads, 4))
        return error.InvalidW8Shape;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(q) != .int8 or
        mlx.mlx_array_dtype(scale) != .float32)
        return error.InvalidW8Dtype;
    if (!mlx.streamIsGpu(g.s) or mlx.cudaAvailable() or !mlx.metalKernelsAvailable()) return error.W8MetalUnavailable;

    const direct = majorDirect(rows, k);
    const hardware = if (rows == 1 and k == 8192 and n == 8192) metal_device.device() else metal_device.Device{};
    const geometry = majorGeometry(rows, k, n, direct, majorMode(rows, k, n, hardware)) orelse return error.InvalidW8Shape;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, geometry.grid[0], geometry.grid[1], geometry.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, geometry.threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE_N", geometry.tile_n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SLICE_K", major_slice_k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "DIRECT", direct));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SINGLE", geometry.single));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MR", geometry.row_tiles));

    const partial_shape = [_]c_int{ majorParts(k), rows, n };
    const output_shape = [_]c_int{ 1, rows, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(
        cfg,
        if (direct) output_shape[3 - xs.len ..].ptr else &partial_shape,
        if (direct) xs.len else partial_shape.len,
        if (direct) .bfloat16 else .float32,
    ));

    var sc = g.scope();
    defer sc.deinit();
    const kernel = try cachedMajor(&major_kernel, major_name, inputs, major_source, major_header);
    const result = try sc.adopt(try dispatchMajor(g, kernel, cfg, &.{ x, q, scale }));
    if (direct) return g.keep(result);

    const cfg_sum = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg_sum);
    const flat = rows * n;
    const flat_grid = (@divTrunc(flat - 1, major_threads) + 1) * major_threads;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg_sum, flat_grid, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg_sum, major_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(
        cfg_sum,
        output_shape[3 - xs.len ..].ptr,
        xs.len,
        .bfloat16,
    ));
    const sum_kernel = try cachedMajor(&major_sum_kernel, major_sum_name, major_sum_inputs, major_sum_source, "");
    return g.adopt(try dispatchMajor(g, sum_kernel, cfg_sum, &.{result}));
}

fn cachedMajor(
    slot: *?mlx.mlx_fast_metal_kernel,
    kernel_name: [*:0]const u8,
    names: []const [*:0]const u8,
    body: [*:0]const u8,
    preamble: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |kernel| return kernel;
    const iv = mlx.mlx_vector_string_new_data(names.ptr, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kernel = mlx.mlx_fast_metal_kernel_new(kernel_name, iv, ov, body, preamble, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

fn dispatchMajor(
    g: *Graph,
    kernel: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    args: []const mlx.mlx_array,
) !mlx.mlx_array {
    const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, g.s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, ov, 0));
    return result;
}

test "Ergo W8 reuses each 8192-wide weight row across five then four inputs" {
    const t = std.testing;
    const tile = rowTile(9, 8192, false);
    try t.expectEqual(@as(c_int, 2), rowGroups(9, tile));
    try t.expectEqual(@as(c_int, 4), lastRows(9, tile));
    try t.expectEqual(@as(c_int, 4), rowTile(9, 4096, false));
    try t.expectEqual(@as(c_int, 4), rowTile(9, 8192, true));
    try t.expectEqual(@as(c_int, 4), rowTile(8, 8192, false));
    try t.expectEqual(@as(c_int, 4), rowTile(32, 8192, false));
    try t.expectEqual(@as(c_int, 1), rowTile(1, 8192, false));
}

test "Ergo logits keep FP32 precision across a signed W8 dot" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const t = std.testing;
    var g = Graph.init(t.allocator, mlx.gpuStream());
    defer g.deinit();
    const x = try g.astype(try g.fromSlice(f32, &.{ 1, 2, 3, 4 }, &.{ 1, 4 }), .bfloat16);
    const q = try g.adopt(mlx.mlx_array_new_data(&[_]i8{ -1, 0, 0, 2 }, &.{ 1, 4 }, 2, .int8));
    const s = try g.fromSlice(f32, &.{0.12345}, &.{1});
    const y = try linearF32(&g, x, q, s);
    try mlx.check(mlx.mlx_array_eval(y));
    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
    try t.expectEqual(@as(f32, 7) * @as(f32, 0.12345), mlx.mlx_array_data_float32(y).?[0]);
}

test "Ergo dense BF16 head preserves close FP32 logits across the row tiling boundary" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const t = std.testing;
    var g = Graph.init(t.allocator, mlx.gpuStream());
    defer g.deinit();

    const rows = 9;
    const width = 8192;
    const activations = try t.allocator.alloc(f32, rows * width);
    defer t.allocator.free(activations);
    @memset(activations, 0);
    for (0..rows) |row| {
        activations[row * width] = 1 + @as(f32, @floatFromInt(row)) / 16;
        activations[(row + 1) * width - 1] = 1;
    }
    const weights = try t.allocator.alloc(f32, 2 * width);
    defer t.allocator.free(weights);
    @memset(weights, 0);
    weights[0] = 1;
    weights[width] = 1;
    const gap: f32 = 1.0 / 512.0;
    weights[2 * width - 1] = gap;
    const x = try g.astype(try g.fromSlice(f32, activations, &.{ 1, rows, width }), .bfloat16);
    const q = try g.astype(try g.fromSlice(f32, weights, &.{ 2, width }), .bfloat16);
    const all = try denseF32(&g, x, q);
    const last = try denseF32(&g, try g.sliceAxis(x, 1, rows - 1, rows), q);
    try t.expectEqualSlices(c_int, &.{ 1, rows, 2 }, mlx.getShape(all));
    try t.expectEqualSlices(c_int, &.{ 1, 1, 2 }, mlx.getShape(last));
    try t.expectEqual(.float32, mlx.mlx_array_dtype(all));
    try t.expectEqual(.float32, mlx.mlx_array_dtype(last));
    try @import("../../mlx/ops.zig").evalMany(&.{ all, last });
    const actual = mlx.mlx_array_data_float32(all) orelse return error.MissingDenseHeadLogits;
    for (0..rows) |row| {
        const base = activations[row * width];
        try t.expectEqualSlices(f32, &.{ base, base + gap }, actual[row * 2 ..][0..2]);
    }
    try t.expectEqualSlices(f32, actual[(rows - 1) * 2 ..][0..2], mlx.mlx_array_data_float32(last).?[0..2]);
}

test "Ergo canonical unsigned head preserves target logits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const K = 8192;
    const N = 64;
    const codes = try a.alloc(i8, N * K);
    defer a.free(codes);
    var prng = std.Random.DefaultPrng.init(934);
    const rng = prng.random();
    for (codes) |*q| q.* = rng.int(i8);
    var gains: [N]f32 = undefined;
    for (&gains) |*x| x.* = 0.0007 + 0.007 * rng.float(f32);
    var source_scope = g.scope();
    defer source_scope.deinit();
    const q = try source_scope.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ N, K }, 2, .int8));
    const s = try g.fromSlice(f32, &gains, &.{N});
    const converted = try @import("draft_head.zig").convert(&g, q, s);
    var canonical = try g.keep(q);
    try @import("draft_head.zig").shareCodes(&g, &canonical, converted.w);
    try t.expectEqual(@intFromPtr(mlx.mlx_array_data_uint32(converted.w).?), @intFromPtr(mlx.mlx_array_data_uint8(canonical).?));
    const data = try a.alloc(f32, 9 * K);
    defer a.free(data);
    for (data) |*x| x.* = rng.float(f32) * 2 - 1;
    const all = try g.astype(try g.fromSlice(f32, data, &.{ 9, K }), .bfloat16);
    for ([_]usize{ 1, 5, 9 }) |rows| {
        const x = try g.sliceAxis(all, 0, 0, @intCast(rows));
        const signed = try linearF32(&g, x, q, s);
        const shared = try linearF32(&g, x, canonical, s);
        try @import("../../mlx/ops.zig").evalMany(&.{ signed, shared });
        const n = rows * N;
        const got = mlx.mlx_array_data_float32(shared).?[0..n];
        const want = mlx.mlx_array_data_float32(signed).?[0..n];
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    }
    const draft_before = try converted.forward(&g, all);
    try @import("../../mlx/ops.zig").eval(draft_before);
    try mlx.check(mlx.mlx_synchronize(g.s));
    var before: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&before));
    source_scope.drop(q);
    var after: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&after));
    try t.expectEqual(@as(usize, N * K), before -| after);
    const draft_after = try converted.forward(&g, all);
    try @import("../../mlx/ops.zig").eval(draft_after);
    const size = mlx.mlx_array_size(draft_before);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(draft_before).?[0..size]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(draft_after).?[0..size]));
}

test "Ergo shared CVQ releases split and direct projection buffers" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const q = try g.zeros(&.{ 512, 512 }, .int8);
    const scale = try g.zeros(&.{512}, .float32);
    for ([_]c_int{ 32, 65 }) |rows| {
        const x = try g.zeros(&.{ rows, 512 }, .bfloat16);
        var before: usize = 0;
        var after: usize = 0;
        for (0..10) |i| {
            if (i == 2) try mlx.check(mlx.mlx_get_active_memory(&before));
            var sc = g.scope();
            defer sc.deinit();
            try @import("../../mlx/ops.zig").eval(try inputMajor(&sc, x, q, scale));
        }
        try mlx.check(mlx.mlx_get_active_memory(&after));
        try std.testing.expect(after <= before + 16384);
    }
}

test "Ergo 8192-wide W8 restricts single-row scalar dispatch to the M3 Ultra" {
    const t = std.testing;
    const width = 8192;
    const m3_ultra = metal_device.deviceFrom(.{ .arch = "applegpu_g15d", .os_ver = "" });
    const m3_max = metal_device.deviceFrom(.{ .arch = "applegpu_g15s", .os_ver = "" });
    const m2_ultra = metal_device.deviceFrom(.{ .arch = "applegpu_g14d", .os_ver = "" });
    const m5_ultra = metal_device.deviceFrom(.{ .arch = "applegpu_g17d", .os_ver = "" });
    const unknown = metal_device.deviceFrom(.{ .arch = "air64_v27", .os_ver = "" });

    const single = majorGeometry(1, width, width, false, majorMode(1, width, width, m3_ultra)).?;
    try t.expect(single.single);
    try t.expectEqual(@as(c_int, 64), single.threads);
    try t.expectEqual([3]c_int{ 2048, 1, 32 }, single.grid);
    for ([_]metal_device.Device{ m3_max, m2_ultra, m5_ultra, unknown }) |hardware| {
        const fallback = majorGeometry(1, width, width, false, majorMode(1, width, width, hardware)).?;
        try t.expect(!fallback.single);
        try t.expectEqual(@as(c_int, 128), fallback.threads);
        try t.expectEqual([3]c_int{ 32768, 1, 32 }, fallback.grid);
    }
    for ([_]metal_device.Device{ m3_ultra, m3_max, m2_ultra, m5_ultra, unknown }) |hardware| {
        const nine = majorGeometry(9, width, width, false, majorMode(9, width, width, hardware)).?;
        try t.expectEqual(@as(c_int, 2), nine.row_tiles);
        try t.expectEqual([3]c_int{ 32768, 1, 32 }, nine.grid);
    }
    for ([_]c_int{ 2, 5, 8, 32, 96 }) |rows| {
        try t.expectEqual(MajorMode.standard, majorMode(rows, width, width, m3_ultra));
    }
    try t.expectEqual(MajorMode.standard, majorMode(1, width, width - 1, m3_ultra));
    try t.expectEqual(MajorMode.standard, majorMode(9, width - 1, width, m3_ultra));
}
