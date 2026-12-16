const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const up = @import("cvq_up.zig");
const CVQ = @import("weights.zig").CVQ;
const Array = ops.Array;
const Graph = ops.Graph;

const block_rows = 32;
const warp_lanes: c_int = 32;
pub const plan_source = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up_plan.metal");
pub const grouped_source = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up_grouped.metal");
pub const grouped_header = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up_grouped_header.metal");
var plan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var lanes_kernel: ?mlx.mlx_fast_metal_kernel = null;
var lanes_grouped_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const plan_name = "msv_ergo_cvq_up_plan";
pub const plan_inputs: []const [*:0]const u8 = &.{ "ids", "scale" };
pub const lanes_name = "msv_ergo_cvq_up_lanes";
pub const lanes_inputs: []const [*:0]const u8 = &.{"x"};
pub const lanes_source = @import("../../mlx/kernels.zig").source("plugins/ergo/cvq_up_lanes.metal");
pub const grouped_name = "msv_ergo_cvq_up_grouped";
pub const grouped_lanes_name = "msv_ergo_cvq_up_grouped_lanes";
pub const grouped_inputs: []const [*:0]const u8 = &.{ "x", "ids", "lut", "codes", "slabs", "scale", "groups" };

pub fn planThreads(experts: c_int) c_int {
    return @divTrunc(experts + warp_lanes, warp_lanes) * warp_lanes;
}

pub fn planBlocks(rows: c_int) c_int {
    return @divTrunc(rows + block_rows - 1, block_rows);
}

pub fn planWidth(rows: c_int, experts: c_int, tile: c_int) c_int {
    return 1 + maxGroups(@min(rows, block_rows) * up.top_k, experts + 1, tile) * tile;
}

pub fn bytesPerRow(rows: c_int, experts: c_int, lanes: bool) u64 {
    const row_count: u64 = @intCast(rows);
    const plan_bytes = @as(u64, @intCast(planBlocks(rows) * planWidth(rows, experts, 2))) * @sizeOf(u32);
    const lane_bytes = if (lanes) row_count * up.input_width * @sizeOf(f32) else 0;
    return (plan_bytes + lane_bytes + row_count - 1) / row_count;
}

pub fn groupedGrid(rows: c_int, experts: c_int, tile: c_int) [3]c_int {
    return .{ up.output_width * warp_lanes, @divExact(planWidth(rows, experts, tile) - 1, tile), planBlocks(rows) };
}

pub fn lanesGrid(rows: c_int) [3]c_int {
    return .{ up.input_width / 2, rows, 1 };
}

pub fn maxGroups(routes: c_int, buckets: c_int, tile: c_int) c_int {
    // At most one partial tile per nonempty expert bucket.
    return @divTrunc(routes + (tile - 1) * @min(routes, buckets), tile);
}

fn launch(
    g: *Graph,
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
    inputs: []const [*:0]const u8,
    args: []const Array,
    grid: [3]c_int,
    threads: c_int,
    tile: c_int,
    lanes: ?bool,
    shape: []const c_int,
    dtype: mlx.mlx_dtype,
) !Array {
    const kernel = slot.* orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const outs = mlx.mlx_vector_string_new_data(up.outputs.ptr, up.outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new(name, iv, outs, source, header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        slot.* = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    if (tile != 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE", tile));
    if (lanes) |enabled| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "LANE_LAYOUT", enabled));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, @intCast(shape.len), dtype));
    const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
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

pub fn plan(g: *Graph, ids: Array, scale: Array, rows: c_int, experts: c_int, tile: c_int) !Array {
    const threads = planThreads(experts);
    const blocks = planBlocks(rows);
    return launch(
        g,
        &plan_kernel,
        plan_name,
        plan_source,
        "",
        plan_inputs,
        &.{ ids, scale },
        .{ threads, blocks, 1 },
        threads,
        tile,
        null,
        &.{ blocks, planWidth(rows, experts, tile) },
        .uint32,
    );
}

pub fn project(g: *Graph, x: Array, ids: Array, lut: Array, w: CVQ, rows: c_int, experts: c_int, tile: c_int, lanes: bool) !Array {
    var sc = g.scope();
    defer sc.deinit();
    const groups = try plan(&sc, ids, w.scale, rows, experts, tile);
    const grid = groupedGrid(rows, experts, tile);
    const slot, const name = if (lanes)
        .{ &lanes_grouped_kernel, grouped_lanes_name }
    else
        .{ &grouped_kernel, grouped_name };
    const activation = if (lanes) try laneActivations(&sc, x, rows) else x;
    return launch(
        g,
        slot,
        name,
        grouped_source,
        grouped_header,
        grouped_inputs,
        &.{ activation, ids, lut, w.codes, w.slabs, w.scale, groups },
        grid,
        up.threads,
        tile,
        lanes,
        &.{ rows, up.top_k, up.output_width },
        .float32,
    );
}

pub fn laneActivations(g: *Graph, x: Array, rows: c_int) !Array {
    return launch(g, &lanes_kernel, lanes_name, lanes_source, "", lanes_inputs, &.{x}, lanesGrid(rows), up.threads, 0, null, &.{ rows, up.input_width }, .float32);
}
