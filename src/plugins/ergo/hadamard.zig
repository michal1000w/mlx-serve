const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");

pub const block_size: usize = 1024;

pub const threads = 128;
pub const name = "ergo_h1024";
pub const source = @embedFile("hadamard.metal");
pub const inputs: []const [*:0]const u8 = &.{"x"};
pub const outputs: []const [*:0]const u8 = &.{"y"};

var kernel_cache: ?mlx.mlx_fast_metal_kernel = null;

pub fn gridX(elements: usize) ?c_int {
    if (elements == 0 or elements % block_size != 0) return null;
    return std.math.cast(c_int, elements / block_size * threads);
}

/// Applies orthonormal H1024 to consecutive stripes of the last FP32 axis.
pub fn transform(g: *ops.Graph, x: ops.Array) !ops.Array {
    const shape = ops.shape(x);
    if (shape.len == 0 or shape[shape.len - 1] <= 0 or @rem(shape[shape.len - 1], @as(c_int, block_size)) != 0)
        return error.InvalidErgoHadamardShape;
    if (ops.dtype(x) != .float32) return error.InvalidErgoHadamardDtype;
    const grid_x = gridX(mlx.mlx_array_size(x)) orelse return error.InvalidErgoHadamardShape;
    if (!mlx.streamIsGpu(g.s) or mlx.cudaAvailable() or !mlx.metalKernelsAvailable())
        return error.ErgoHadamardMetalUnavailable;

    const kernel = kernel_cache orelse blk: {
        const ins = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new(name, ins, outs, source, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel_cache = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, .float32));

    const args = mlx.mlx_vector_array_new_data(&[_]ops.Array{x}, 1);
    defer _ = mlx.mlx_vector_array_free(args);
    var result = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(result);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&result, kernel, args, cfg, g.s));
    var output = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&output, result, 0)) catch |err| {
        _ = mlx.mlx_array_free(output);
        return err;
    };
    return g.adopt(output);
}

test "Ergo H1024 matches all natural-order Walsh coordinates" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const a = g.a;
    const values = try a.alloc(f32, 2 * block_size);
    defer a.free(values);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (values) |*x| x.* = rng.float(f32) * 2 - 1;
    const input = try g.fromSlice(f32, values, &.{ 1, 1, 2048 });
    const output = try transform(&g, input);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 1, 2048 }, ops.shape(output));
    try std.testing.expectEqual(.float32, ops.dtype(output));
    try ops.eval(output);
    const actual = mlx.mlx_array_data_float32(output).?[0..values.len];
    for (0..values.len / block_size) |block| {
        for (0..block_size) |i| {
            var want: f64 = 0;
            for (values[block * block_size ..][0..block_size], 0..) |v, j| {
                want += if (@popCount(i & j) % 2 == 0) v else -@as(f64, v);
            }
            try std.testing.expectApproxEqAbs(want / 32, actual[block * block_size + i], 0.000002);
        }
    }
}
