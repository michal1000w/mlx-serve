//! sdk/blocks/moe/gather_rows.
//! Owns gatherRows: an affine expert bank over routes sorted by expert, each packed weight read once for up to four
//! routes of its expert (`kernels/moe/gather_rows.metal`). A decode batch of many rows has a few routes an expert,
//! where `gather_qmm` reads an expert once a route (unsorted) or pads each expert's rows to a 16-row tile (sorted).

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const testing = std.testing;

pub const SOURCE = kernelSource("kernels/moe/gather_rows.metal");
pub const HEADER = kernelSource("kernels/moe/gather_rows_header.metal");

var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Whether `gatherRows` serves a bank of `bits`-bit affine codes at group `gs`, `n` outputs over `k` inputs.
pub fn serves(bits: u32, gs: u32, n: usize, k: usize) bool {
    const bits_ok = switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
    return bits_ok and (gs == 32 or gs == 64 or gs == 128) and k % 256 == 0 and k % gs == 0 and n % 32 == 0;
}

/// `y [R, N]`: route r's row `xrow[r]` of `x [*, K]` through expert `eid[r]` of the affine bank `w [E, N, K*bits/32]`
/// (`scales`/`biases` `[E, N, K/gs]`), `eid` sorted ascending (uint32, as `xrow`). Null where `serves` declines or off
/// the GPU.
pub fn gatherRows(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, scales: mlx.mlx_array, biases: mlx.mlx_array, eid: mlx.mlx_array, xrow: mlx.mlx_array, bits: u32, gs: u32) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or biases.ctx == null) return null;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(x);
    if (ws.len != 3 or xs.len != 2) return null;
    const n: usize = @intCast(ws[1]);
    const k: usize = @intCast(xs[1]);
    if (!serves(bits, gs, n, k) or @as(usize, @intCast(ws[2])) * 32 != k * bits) return null;
    const routes = mlx.getShape(eid)[0];
    const kern = kernel orelse blk: {
        const ins = [_][*:0]const u8{ "x", "w", "scales", "biases", "eid", "xrow" };
        const outs = [_][*:0]const u8{"y"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const value = mlx.mlx_fast_metal_kernel_new("msv_moe_gather_rows", iv, ov, SOURCE, HEADER, true, false);
        if (value.ctx == null) return error.MetalKernelCompileFailed;
        kernel = value;
        break :blk value;
    };
    const dt = mlx.mlx_array_dtype(x);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ routes, @intCast(n) }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 64, @intCast(n / 32), routes));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{ .{ "BITS", bits }, .{ "GS", gs }, .{ "K", k }, .{ "N", n } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], @intCast(kv[1])));
    const values = [_]mlx.mlx_array{ x, w, scales, biases, eid, xrow };
    const iv = mlx.mlx_vector_array_new_data(&values, values.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn hostF32(s: mlx.mlx_stream, a: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    return testing.allocator.dupe(f32, (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..n]);
}

// Bar: every route equals `gather_qmm`'s row for it (MLX's own affine kernel), to bf16 rounding, at every width
// and group, with runs of one, four and five routes an expert.
test "gatherRows equals gather_qmm on sorted routes at every affine width and group" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const E = 6;
    const N = 64;
    const K = 512;
    const T = 5;
    const eids = [_]u32{ 0, 0, 0, 0, 0, 1, 3, 3, 4, 4, 4 };
    const rows = [_]u32{ 4, 0, 2, 2, 1, 3, 0, 4, 1, 2, 3 };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 3));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ E, N, K }, 3, .bfloat16, 0, 0.05, key, s));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ T, K }, 2, .bfloat16, 0, 1, key, s));
    const eid = mlx.mlx_array_new_data(&eids, &[_]c_int{eids.len}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid);
    const xrow = mlx.mlx_array_new_data(&rows, &[_]c_int{rows.len}, 1, .uint32);
    defer _ = mlx.mlx_array_free(xrow);
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ T, 1, K }, 3, s));
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]u32{ 32, 64, 128 }) |gs| {
        var q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q);
        try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, q, i));
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_gather_qmm(&ref, x3, t[0], t[1], t[2], xrow, eid, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, false, s));
        const got_a = (try gatherRows(s, x, t[0], t[1], t[2], eid, xrow, bits, gs)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_a);
        const want = try hostF32(s, ref);
        defer testing.allocator.free(want);
        const got = try hostF32(s, got_a);
        defer testing.allocator.free(got);
        try testing.expectEqual(want.len, got.len);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        for (want, got) |a, b| if (@abs(a - b) > 1e-2 * peak) {
            std.debug.print("bits {d} gs {d}: {d} vs {d} (peak {d})\n", .{ bits, gs, b, a, peak });
            return error.TestUnexpectedResult;
        };
    };
}
