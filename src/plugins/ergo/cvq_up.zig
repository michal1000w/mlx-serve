const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const CVQ = @import("weights.zig").CVQ;
const Array = ops.Array;
const Graph = ops.Graph;

pub const source = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up.metal");
pub const header = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up_header.metal");
pub const name = "msv_ergo_cvq_up";
pub const inputs: []const [*:0]const u8 = &.{ "x", "ids", "lut", "codes", "slabs", "scale" };
pub const outputs: []const [*:0]const u8 = &.{"y"};
pub const input_width = 8192;
pub const output_width = 4096;
pub const top_k = 8;
pub const slab_rows = 128;
pub const threads = 128;

var kernel_cache: ?mlx.mlx_fast_metal_kernel = null;

pub fn grid(rows: c_int) ?[3]c_int {
    if (rows <= 0 or rows > std.math.maxInt(c_int) / (top_k * output_width)) return null;
    return .{ output_width * 32, rows * top_k, 1 };
}

/// Projects rotated FP32 activations into selected expert rows and applies ReLU².
pub fn project(g: *Graph, x: Array, ids: Array, lut: Array, w: CVQ) !Array {
    if (x.ctx == null) return error.InvalidErgoCvqUpShape;
    const x_shape = ops.shape(x);
    if (x_shape.len != 2 or x_shape[1] != input_width) return error.InvalidErgoCvqUpShape;
    const rows = x_shape[0];
    const dispatch = grid(rows) orelse return error.InvalidErgoCvqUpShape;
    if (ids.ctx == null or lut.ctx == null or w.codes.ctx == null or w.slabs.ctx == null or w.scale.ctx == null)
        return error.InvalidErgoCvqUpShape;

    const scale_shape = ops.shape(w.scale);
    if (scale_shape.len != 2 or scale_shape[0] <= 0 or scale_shape[0] > 256 or scale_shape[1] != output_width)
        return error.InvalidErgoCvqUpShape;
    const experts = scale_shape[0];
    const codes_shape = ops.shape(w.codes);
    if ((codes_shape.len != 1 and codes_shape.len != 2) or mlx.mlx_array_size(w.codes) < 5 * 65536 or
        !std.mem.eql(c_int, ops.shape(ids), &.{ rows, top_k }) or
        !std.mem.eql(c_int, ops.shape(lut), &.{256}) or
        !std.mem.eql(c_int, ops.shape(w.slabs), &.{ experts, output_width / slab_rows, 4 }))
        return error.InvalidErgoCvqUpShape;
    if (ops.dtype(x) != .float32 or ops.dtype(ids) != .uint32 or ops.dtype(lut) != .int8 or
        ops.dtype(w.codes) != .uint8 or ops.dtype(w.slabs) != .uint32 or ops.dtype(w.scale) != .float32)
        return error.InvalidErgoCvqUpDtype;
    if (!mlx.streamIsGpu(g.s) or mlx.cudaAvailable() or !mlx.metalKernelsAvailable())
        return error.ErgoCvqUpMetalUnavailable;

    const kernel = kernel_cache orelse blk: {
        const names = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(names);
        const outs = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new(name, names, outs, source, header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel_cache = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dispatch[0], dispatch[1], dispatch[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, top_k, output_width }, 3, .float32));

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
    return g.adopt(result);
}

test "Ergo CVQ up rejects incorrect activation geometry before Metal launch" {
    var g = Graph.init(std.testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer g.deinit();
    const x = try g.fromSlice(f32, &.{0}, &.{ 1, 1 });
    try std.testing.expectError(error.InvalidErgoCvqUpShape, project(&g, x, .{}, .{}, .{ .codes = .{}, .slabs = .{}, .scale = .{} }));
}
