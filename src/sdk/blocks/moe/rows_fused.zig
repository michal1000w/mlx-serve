//! sdk/blocks/moe/rows_fused.
//! Coalesced tile-scanned fused Gate+Up+SwiGLU and Down kernels for sorted affine MoE routes on non-NAX Apple GPUs.
//! Eliminates x_rep duplication, intermediate gate/up buffers, dead threadgroups, and misaligned 3/5-bit loads;
//! mlx_compile-safe (static worst-case grid + device tile_count, zero host eval).

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const mlx = @import("../../../mlx/ffi.zig");
const gather_rows = @import("gather_rows.zig");
const testing = std.testing;

pub const TILES_SOURCE = kernelSource("kernels/moe/rows_tiles.metal");
pub const HEADER_SOURCE = kernelSource("kernels/moe/rows_fused_header.metal");
pub const GU_SOURCE = kernelSource("kernels/moe/rows_fused_gu.metal");
pub const DN_SOURCE = kernelSource("kernels/moe/rows_fused_dn.metal");
pub const QMV_GU_SOURCE = kernelSource("kernels/moe/rows_qmv_gu.metal");
pub const QMV_DN_SOURCE = kernelSource("kernels/moe/rows_qmv_dn.metal");

pub const MAX_EXPERTS: usize = 2048;
pub const TILE_BM: c_int = 16;
pub const WIDE_BM: c_int = 32;
pub const QMV_BM: c_int = 4;

pub const WidePlan = struct {
    bm: c_int,
    wk: c_int = 4,
    wm: c_int = 1,
    wn: c_int = 1,
    tn: c_int = 4,
};

/// Select wide `BM = 32` (`WK=1, WM=2, WN=2, TN=2`, `BN=32`) for dense MoE workloads where M3 Ultra microbenchmarks
/// show barrier removal + intra-core L1 sharing beats `BM = 16 WK = 4` (`avg >= 24` for `n_gu <= 1024`, `avg >= 32`
/// for wider intermediates, requiring `k >= 512` and `n_gu >= 512` so both GU and Down have >= 4 BK=128 steps).
pub fn selectWideTile(
    total_routes: usize,
    num_experts: usize,
    k: usize,
    n_gu: usize,
    n_dn: usize,
    default_bm: c_int,
    default_tn: c_int,
) WidePlan {
    if (num_experts > 0 and k >= 512 and n_gu >= 512 and n_dn >= 32 and n_gu % 32 == 0 and n_dn % 32 == 0) {
        const min_avg: usize = if (n_gu <= 1024) 24 else 32;
        if (total_routes / num_experts >= min_avg) {
            return .{ .bm = WIDE_BM, .wk = 1, .wm = 2, .wn = 2, .tn = 2 };
        }
    }
    return .{ .bm = default_bm, .wk = 4, .wm = 1, .wn = 1, .tn = default_tn };
}

var tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gu_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dn_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qmv_gu_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qmv_dn_kernel: ?mlx.mlx_fast_metal_kernel = null;

const TilesCfgKey = struct { max_t: usize, bm: c_int };
const GuCfgKey = struct { routes: c_int, max_t: usize, dt: mlx.mlx_dtype, bits: u32, gs: u32, k: usize, n: usize, wk: c_int, wm: c_int, wn: c_int, tn: c_int, max_tm: c_int, joined: bool, clamp: bool, wts: bool, gsc: bool, usc: bool };
const DnCfgKey = struct { routes: c_int, max_t: usize, dt: mlx.mlx_dtype, bits: u32, gs: u32, k: usize, n: usize, wk: c_int, wm: c_int, wn: c_int, tn: c_int, max_tm: c_int };
const QmvGuCfgKey = struct { routes: c_int, max_t: usize, dt: mlx.mlx_dtype, bits: u32, gs: u32, k: usize, n: usize, joined: bool, clamp: bool, wts: bool, gsc: bool, usc: bool };
const QmvDnCfgKey = struct { routes: c_int, max_t: usize, dt: mlx.mlx_dtype, bits: u32, gs: u32, k: usize, n: usize };

var tiles_cfgs = KernelCfgCache(TilesCfgKey, 1, 16){};
var gu_cfgs = KernelCfgCache(GuCfgKey, 1, 16){};
var dn_cfgs = KernelCfgCache(DnCfgKey, 1, 16){};
var qmv_gu_cfgs = KernelCfgCache(QmvGuCfgKey, 1, 16){};
var qmv_dn_cfgs = KernelCfgCache(QmvDnCfgKey, 1, 16){};

pub const Bank = struct {
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array,
    bits: u32,
    gs: u32,
    expert_scale: mlx.mlx_array = .{ .ctx = null },
    /// Optional 1-expert views bound to Metal in place of the full bank so MLX's command-buffer billing
    /// does not force a commit per MoE layer (`moe_affine4.bindViews`).
    v_w: mlx.mlx_array = .{ .ctx = null },
    v_s: mlx.mlx_array = .{ .ctx = null },
    v_b: mlx.mlx_array = .{ .ctx = null },
};

pub const Tiles = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,
    max_tiles: usize,
    bm: c_int,

    pub fn deinit(self: *Tiles) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
    }
};

pub fn serves(bits: u32, gs: u32, n: usize, k: usize, experts: usize) bool {
    const bits_ok = switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
    return bits_ok and (gs == 32 or gs == 64 or gs == 128) and k >= 128 and k % 128 == 0 and k % gs == 0 and n >= 32 and n % 32 == 0 and experts > 0 and experts <= MAX_EXPERTS;
}

pub fn qmvServes(bits: u32, gs: u32, n: usize, k: usize, experts: usize) bool {
    // At K == 128 half the simdgroup stays idle on the tail pass; real models have K >= 256 (e.g. 640).
    return k >= 256 and serves(bits, gs, n, k, experts);
}

pub fn maxTiles(routes: usize, experts: usize, bm: usize) usize {
    return @min(routes, (routes + bm - 1) / bm + experts);
}

fn compile(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const v = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
    if (v.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = v;
    return v;
}

/// Builds static-capacity tile descriptors for sorted uint32 `eid` [R] over `experts` experts.
pub fn buildTiles(s: mlx.mlx_stream, eid: mlx.mlx_array, experts: usize, bm: c_int) !Tiles {
    const es = mlx.getShape(eid);
    if (es.len != 1 or mlx.mlx_array_dtype(eid) != .uint32 or es[0] <= 0 or experts == 0 or experts > MAX_EXPERTS or bm <= 0)
        return error.InvalidShape;
    const routes: usize = @intCast(es[0]);
    const max_t = maxTiles(routes, experts, @intCast(bm));
    const tk = try compile(&tiles_kernel, "msv_moe_rows_tiles", &.{ "eid", "params" }, &.{ "tiles", "tile_count" }, TILES_SOURCE, "");
    const params_h = [_]i32{ @intCast(routes), @intCast(experts), @intCast(max_t) };
    const params = mlx.mlx_array_new_data(&params_h, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const tkey = TilesCfgKey{ .max_t = max_t, .bm = bm };
    const cfg = if (tiles_cfgs.get(tkey)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(max_t * 4)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{1}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAXE", @intCast(MAX_EXPERTS)));
        tiles_cfgs.put(tkey, .{c});
        break :blk c;
    };
    const values = [_]mlx.mlx_array{ eid, params };
    const iv = mlx.mlx_vector_array_new_data(&values, values.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, tk, iv, cfg, s));
    var tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiles);
    var count = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(count);
    try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&count, ov, 1));
    return .{ .tiles = tiles, .count = count, .max_tiles = max_t, .bm = bm };
}

pub const GuOpts = struct {
    joined: bool = false,
    clamp_limit: f32 = 0,
    wts: mlx.mlx_array = .{ .ctx = null },
    wk: c_int = 4,
    wm: c_int = 1,
    wn: c_int = 1,
    tn: c_int = 4,
};

pub const DnOpts = struct {
    wk: c_int = 4,
    wm: c_int = 1,
    wn: c_int = 1,
    tn: c_int = 4,
};

/// Fused Gate+Up+SwiGLU over sorted tiles: returns `[R, inter]` in `x`'s dtype.
/// For joined `[E, 2*inter, K_w]` bank (DeepSeek-V4.1), set `opts.joined = true` and pass the same bank for `gate` and `up`.
pub fn fusedGateUp(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, xrow: mlx.mlx_array, t: Tiles, opts: GuOpts) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or gate.b.ctx == null or up.b.ctx == null or t.max_tiles == 0) return null;
    if (opts.wk < 1 or opts.wm < 1 or opts.wn < 1 or opts.tn < 1) return null;
    if (opts.wk > 1 and (opts.wm != 1 or opts.wn != 1)) return null;
    const n_sgs: c_int = opts.wk * opts.wm * opts.wn;
    if (n_sgs < 1 or n_sgs > 32) return null;
    if (@rem(t.bm, 8 * opts.wm) != 0) return null;
    const max_tm: c_int = @divExact(t.bm, 8 * opts.wm);
    if (max_tm != 1 and max_tm != 2) return null;
    if (gate.bits != up.bits or gate.gs != up.gs) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(gate.w) != .uint32 or mlx.mlx_array_dtype(gate.s) != dt or mlx.mlx_array_dtype(gate.b) != dt) return null;
    if (mlx.mlx_array_dtype(up.w) != .uint32 or mlx.mlx_array_dtype(up.s) != dt or mlx.mlx_array_dtype(up.b) != dt) return null;
    if (mlx.mlx_array_dtype(t.tiles) != .uint32 or mlx.mlx_array_dtype(t.count) != .uint32 or mlx.mlx_array_dtype(xrow) != .uint32) return null;
    const ws = mlx.getShape(gate.w);
    const uws = mlx.getShape(up.w);
    const xs = mlx.getShape(x);
    const xrs = mlx.getShape(xrow);
    if (ws.len != 3 or uws.len != 3 or xs.len != 2 or xrs.len != 1 or xrs[0] <= 0) return null;
    if (opts.joined) {
        if (@rem(ws[1], 2) != 0) return null;
    } else if (!std.mem.eql(c_int, ws, uws)) return null;
    const e: usize = @intCast(ws[0]);
    const n: usize = if (opts.joined) @as(usize, @intCast(ws[1])) / 2 else @intCast(ws[1]);
    const k: usize = @intCast(xs[1]);
    const bn: usize = @intCast(8 * opts.tn * opts.wn);
    if (!serves(gate.bits, gate.gs, n, k, e) or n % bn != 0 or @as(usize, @intCast(ws[2])) * 32 != k * gate.bits) return null;
    const routes: c_int = xrs[0];

    const kern = try compile(
        &gu_kernel,
        "msv_moe_rows_fused_gu",
        &.{ "x", "gw", "gs", "gb", "uw", "us", "ub", "xrow", "tiles", "tile_count", "wts", "gscale", "uscale", "lim_arr" },
        &.{"y"},
        GU_SOURCE,
        HEADER_SOURCE,
    );
    const lim_v = [_]f32{opts.clamp_limit};
    const lim_arr = mlx.mlx_array_new_data(&lim_v, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_arr);

    const has_wts = opts.wts.ctx != null;
    const has_gs = gate.expert_scale.ctx != null;
    const has_us = up.expert_scale.ctx != null;
    var wts_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wts_f);
    if (has_wts) try mlx.check(mlx.mlx_astype(&wts_f, opts.wts, .float32, s)) else _ = mlx.mlx_array_set(&wts_f, lim_arr);
    var gs_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gs_f);
    if (has_gs) try mlx.check(mlx.mlx_astype(&gs_f, gate.expert_scale, .float32, s)) else _ = mlx.mlx_array_set(&gs_f, lim_arr);
    var us_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(us_f);
    if (has_us) try mlx.check(mlx.mlx_astype(&us_f, up.expert_scale, .float32, s)) else _ = mlx.mlx_array_set(&us_f, lim_arr);

    const tg_x: c_int = 32 * n_sgs;
    const gkey = GuCfgKey{
        .routes = routes,
        .max_t = t.max_tiles,
        .dt = dt,
        .bits = gate.bits,
        .gs = gate.gs,
        .k = k,
        .n = n,
        .wk = opts.wk,
        .wm = opts.wm,
        .wn = opts.wn,
        .tn = opts.tn,
        .max_tm = max_tm,
        .joined = opts.joined,
        .clamp = opts.clamp_limit > 0,
        .wts = has_wts,
        .gsc = has_gs,
        .usc = has_us,
    };
    const cfg = if (gu_cfgs.get(gkey)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ routes, @intCast(n) }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(t.max_tiles * @as(usize, @intCast(tg_x))), @intCast(n / bn), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{
            .{ "BITS", @as(c_int, @intCast(gate.bits)) },
            .{ "GS", @as(c_int, @intCast(gate.gs)) },
            .{ "K", @as(c_int, @intCast(k)) },
            .{ "N", @as(c_int, @intCast(n)) },
            .{ "WK", opts.wk },
            .{ "WM", opts.wm },
            .{ "WN", opts.wn },
            .{ "TN", opts.tn },
            .{ "MAX_TM", max_tm },
            .{ "JOINED", @as(c_int, @intFromBool(opts.joined)) },
            .{ "HAS_CLAMP", @as(c_int, @intFromBool(opts.clamp_limit > 0)) },
            .{ "HAS_WTS", @as(c_int, @intFromBool(has_wts)) },
            .{ "HAS_GSCALE", @as(c_int, @intFromBool(has_gs)) },
            .{ "HAS_USCALE", @as(c_int, @intFromBool(has_us)) },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        gu_cfgs.put(gkey, .{c});
        break :blk c;
    };

    const values = [_]mlx.mlx_array{
        x,
        if (gate.v_w.ctx != null) gate.v_w else gate.w,
        if (gate.v_s.ctx != null) gate.v_s else gate.s,
        if (gate.v_b.ctx != null) gate.v_b else gate.b,
        if (up.v_w.ctx != null) up.v_w else up.w,
        if (up.v_s.ctx != null) up.v_s else up.s,
        if (up.v_b.ctx != null) up.v_b else up.b,
        xrow,
        t.tiles,
        t.count,
        wts_f,
        gs_f,
        us_f,
        lim_arr,
    };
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

/// Fast register-direct QMV-MMA Down projection over sorted tiles: `x` `[R, K]` -> `[R, N]`.
pub fn fusedDown(s: mlx.mlx_stream, x: mlx.mlx_array, down: Bank, t: Tiles, wk: c_int, tn: c_int) !?mlx.mlx_array {
    return fusedDownOpts(s, x, down, t, .{ .wk = wk, .tn = tn });
}

pub fn fusedDownOpts(s: mlx.mlx_stream, x: mlx.mlx_array, down: Bank, t: Tiles, opts: DnOpts) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or down.b.ctx == null or t.max_tiles == 0) return null;
    if (opts.wk < 1 or opts.wm < 1 or opts.wn < 1 or opts.tn < 1) return null;
    if (opts.wk > 1 and (opts.wm != 1 or opts.wn != 1)) return null;
    const n_sgs: c_int = opts.wk * opts.wm * opts.wn;
    if (n_sgs < 1 or n_sgs > 32) return null;
    if (@rem(t.bm, 8 * opts.wm) != 0) return null;
    const max_tm: c_int = @divExact(t.bm, 8 * opts.wm);
    if (max_tm != 1 and max_tm != 2) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(down.w) != .uint32 or mlx.mlx_array_dtype(down.s) != dt or mlx.mlx_array_dtype(down.b) != dt) return null;
    if (mlx.mlx_array_dtype(t.tiles) != .uint32 or mlx.mlx_array_dtype(t.count) != .uint32) return null;
    const ws = mlx.getShape(down.w);
    const xs = mlx.getShape(x);
    if (ws.len != 3 or xs.len != 2 or xs[0] <= 0) return null;
    const e: usize = @intCast(ws[0]);
    const n: usize = @intCast(ws[1]);
    const k: usize = @intCast(xs[1]);
    const bn: usize = @intCast(8 * opts.tn * opts.wn);
    if (!serves(down.bits, down.gs, n, k, e) or n % bn != 0 or @as(usize, @intCast(ws[2])) * 32 != k * down.bits) return null;
    const routes: c_int = xs[0];

    const kern = try compile(
        &dn_kernel,
        "msv_moe_rows_fused_dn",
        &.{ "x", "w", "scales", "biases", "tiles", "tile_count" },
        &.{"y"},
        DN_SOURCE,
        HEADER_SOURCE,
    );
    const tg_x: c_int = 32 * n_sgs;
    const dkey = DnCfgKey{ .routes = routes, .max_t = t.max_tiles, .dt = dt, .bits = down.bits, .gs = down.gs, .k = k, .n = n, .wk = opts.wk, .wm = opts.wm, .wn = opts.wn, .tn = opts.tn, .max_tm = max_tm };
    const cfg = if (dn_cfgs.get(dkey)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ routes, @intCast(n) }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(t.max_tiles * @as(usize, @intCast(tg_x))), @intCast(n / bn), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{
            .{ "BITS", @as(c_int, @intCast(down.bits)) },
            .{ "GS", @as(c_int, @intCast(down.gs)) },
            .{ "K", @as(c_int, @intCast(k)) },
            .{ "N", @as(c_int, @intCast(n)) },
            .{ "WK", opts.wk },
            .{ "WM", opts.wm },
            .{ "WN", opts.wn },
            .{ "TN", opts.tn },
            .{ "MAX_TM", max_tm },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        dn_cfgs.put(dkey, .{c});
        break :blk c;
    };

    const values = [_]mlx.mlx_array{
        x,
        if (down.v_w.ctx != null) down.v_w else down.w,
        if (down.v_s.ctx != null) down.v_s else down.s,
        if (down.v_b.ctx != null) down.v_b else down.b,
        t.tiles,
        t.count,
    };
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

/// Coalesced multi-row affine QMV fused Gate+Up+SwiGLU over sorted `QMV_BM`-row tiles (sparse batches, `K % 128 == 0`).
pub fn qmvGateUp(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, xrow: mlx.mlx_array, t: Tiles, opts: GuOpts) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or gate.b.ctx == null or up.b.ctx == null or t.bm != QMV_BM or t.max_tiles == 0) return null;
    if (gate.bits != up.bits or gate.gs != up.gs) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(gate.w) != .uint32 or mlx.mlx_array_dtype(gate.s) != dt or mlx.mlx_array_dtype(gate.b) != dt) return null;
    if (mlx.mlx_array_dtype(up.w) != .uint32 or mlx.mlx_array_dtype(up.s) != dt or mlx.mlx_array_dtype(up.b) != dt) return null;
    if (mlx.mlx_array_dtype(t.tiles) != .uint32 or mlx.mlx_array_dtype(t.count) != .uint32 or mlx.mlx_array_dtype(xrow) != .uint32) return null;
    const ws = mlx.getShape(gate.w);
    const uws = mlx.getShape(up.w);
    const xs = mlx.getShape(x);
    const xrs = mlx.getShape(xrow);
    if (ws.len != 3 or uws.len != 3 or xs.len != 2 or xrs.len != 1 or xrs[0] <= 0) return null;
    if (opts.joined) {
        if (@rem(ws[1], 2) != 0) return null;
    } else if (!std.mem.eql(c_int, ws, uws)) return null;
    const e: usize = @intCast(ws[0]);
    const n: usize = if (opts.joined) @as(usize, @intCast(ws[1])) / 2 else @intCast(ws[1]);
    const k: usize = @intCast(xs[1]);
    if (!qmvServes(gate.bits, gate.gs, n, k, e) or @as(usize, @intCast(ws[2])) * 32 != k * gate.bits) return null;
    const routes: c_int = xrs[0];

    const kern = try compile(
        &qmv_gu_kernel,
        "msv_moe_rows_qmv_gu",
        &.{ "x", "gw", "gs", "gb", "uw", "us", "ub", "xrow", "tiles", "tile_count", "wts", "gscale", "uscale", "lim_arr" },
        &.{"y"},
        QMV_GU_SOURCE,
        HEADER_SOURCE,
    );
    const lim_v = [_]f32{opts.clamp_limit};
    const lim_arr = mlx.mlx_array_new_data(&lim_v, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_arr);

    const has_wts = opts.wts.ctx != null;
    const has_gs = gate.expert_scale.ctx != null;
    const has_us = up.expert_scale.ctx != null;
    var wts_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wts_f);
    if (has_wts) try mlx.check(mlx.mlx_astype(&wts_f, opts.wts, .float32, s)) else _ = mlx.mlx_array_set(&wts_f, lim_arr);
    var gs_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gs_f);
    if (has_gs) try mlx.check(mlx.mlx_astype(&gs_f, gate.expert_scale, .float32, s)) else _ = mlx.mlx_array_set(&gs_f, lim_arr);
    var us_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(us_f);
    if (has_us) try mlx.check(mlx.mlx_astype(&us_f, up.expert_scale, .float32, s)) else _ = mlx.mlx_array_set(&us_f, lim_arr);

    const qgkey = QmvGuCfgKey{
        .routes = routes,
        .max_t = t.max_tiles,
        .dt = dt,
        .bits = gate.bits,
        .gs = gate.gs,
        .k = k,
        .n = n,
        .joined = opts.joined,
        .clamp = opts.clamp_limit > 0,
        .wts = has_wts,
        .gsc = has_gs,
        .usc = has_us,
    };
    const cfg = if (qmv_gu_cfgs.get(qgkey)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ routes, @intCast(n) }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(t.max_tiles * 128), @intCast(n / 16), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{
            .{ "BITS", @as(c_int, @intCast(gate.bits)) },
            .{ "GS", @as(c_int, @intCast(gate.gs)) },
            .{ "K", @as(c_int, @intCast(k)) },
            .{ "N", @as(c_int, @intCast(n)) },
            .{ "JOINED", @as(c_int, @intFromBool(opts.joined)) },
            .{ "HAS_CLAMP", @as(c_int, @intFromBool(opts.clamp_limit > 0)) },
            .{ "HAS_WTS", @as(c_int, @intFromBool(has_wts)) },
            .{ "HAS_GSCALE", @as(c_int, @intFromBool(has_gs)) },
            .{ "HAS_USCALE", @as(c_int, @intFromBool(has_us)) },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        qmv_gu_cfgs.put(qgkey, .{c});
        break :blk c;
    };

    const values = [_]mlx.mlx_array{
        x,
        if (gate.v_w.ctx != null) gate.v_w else gate.w,
        if (gate.v_s.ctx != null) gate.v_s else gate.s,
        if (gate.v_b.ctx != null) gate.v_b else gate.b,
        if (up.v_w.ctx != null) up.v_w else up.w,
        if (up.v_s.ctx != null) up.v_s else up.s,
        if (up.v_b.ctx != null) up.v_b else up.b,
        xrow,
        t.tiles,
        t.count,
        wts_f,
        gs_f,
        us_f,
        lim_arr,
    };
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

/// Coalesced multi-row affine QMV Down projection over sorted `QMV_BM`-row tiles (sparse batches, `K % 128 == 0`).
pub fn qmvDown(s: mlx.mlx_stream, x: mlx.mlx_array, down: Bank, t: Tiles) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or down.b.ctx == null or t.bm != QMV_BM or t.max_tiles == 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(down.w) != .uint32 or mlx.mlx_array_dtype(down.s) != dt or mlx.mlx_array_dtype(down.b) != dt) return null;
    if (mlx.mlx_array_dtype(t.tiles) != .uint32 or mlx.mlx_array_dtype(t.count) != .uint32) return null;
    const ws = mlx.getShape(down.w);
    const xs = mlx.getShape(x);
    if (ws.len != 3 or xs.len != 2 or xs[0] <= 0) return null;
    const e: usize = @intCast(ws[0]);
    const n: usize = @intCast(ws[1]);
    const k: usize = @intCast(xs[1]);
    if (!qmvServes(down.bits, down.gs, n, k, e) or @as(usize, @intCast(ws[2])) * 32 != k * down.bits) return null;
    const routes: c_int = xs[0];

    const kern = try compile(
        &qmv_dn_kernel,
        "msv_moe_rows_qmv_dn",
        &.{ "x", "w", "scales", "biases", "tiles", "tile_count" },
        &.{"y"},
        QMV_DN_SOURCE,
        HEADER_SOURCE,
    );
    const qdkey = QmvDnCfgKey{ .routes = routes, .max_t = t.max_tiles, .dt = dt, .bits = down.bits, .gs = down.gs, .k = k, .n = n };
    const cfg = if (qmv_dn_cfgs.get(qdkey)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ routes, @intCast(n) }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(t.max_tiles * 128), @intCast(n / 16), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        inline for (.{
            .{ "BITS", @as(c_int, @intCast(down.bits)) },
            .{ "GS", @as(c_int, @intCast(down.gs)) },
            .{ "K", @as(c_int, @intCast(k)) },
            .{ "N", @as(c_int, @intCast(n)) },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        qmv_dn_cfgs.put(qdkey, .{c});
        break :blk c;
    };

    const values = [_]mlx.mlx_array{
        x,
        if (down.v_w.ctx != null) down.v_w else down.w,
        if (down.v_s.ctx != null) down.v_s else down.s,
        if (down.v_b.ctx != null) down.v_b else down.b,
        t.tiles,
        t.count,
    };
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

// ── tests ──

fn hostF32(s: mlx.mlx_stream, a: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    return testing.allocator.dupe(f32, (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..n]);
}

// Bar: fusedGateUp + fusedDown equal gatherRows + f32 SwiGLU across all 6 bit widths, 3 group sizes,
// separate and joined gu banks, clamped and unclamped, with and without route weights, for runs of 1..25 routes.
test "rowsFused equals gatherRows reference across widths, groups, joined/clamped/wts" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const E = 6;
    const K = 256;
    const INTER = 256;
    const runs = [_]u32{ 1, 7, 8, 9, 16, 25 };
    var eid_h: [66]u32 = undefined;
    var xrow_h: [66]u32 = undefined;
    var wts_h: [66]f32 = undefined;
    var R: usize = 0;
    for (runs, 0..) |len, e| for (0..len) |_| {
        eid_h[R] = @intCast(e);
        xrow_h[R] = @intCast((R * 5) % 13);
        wts_h[R] = 0.1 + 0.05 * @as(f32, @floatFromInt(R % 7));
        R += 1;
    };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 11));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 13, K }, 2, .bfloat16, 0, 1, key, s));
    var wf_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_g);
    try mlx.check(mlx.mlx_random_normal(&wf_g, &[_]c_int{ E, INTER, K }, 3, .bfloat16, 0, 0.2, key, s));
    var wf_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_u);
    try mlx.check(mlx.mlx_random_normal(&wf_u, &[_]c_int{ E, INTER, K }, 3, .bfloat16, 0, 0.2, key, s));
    var wf_d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_d);
    try mlx.check(mlx.mlx_random_normal(&wf_d, &[_]c_int{ E, K, INTER }, 3, .bfloat16, 0, 0.1, key, s));
    const eid = mlx.mlx_array_new_data(&eid_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid);
    const xrow = mlx.mlx_array_new_data(&xrow_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(xrow);
    const wts = mlx.mlx_array_new_data(&wts_h, &[_]c_int{@intCast(R)}, 1, .float32);
    defer _ = mlx.mlx_array_free(wts);

    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]u32{ 32, 64, 128 }) |gs| {
        var qg = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qg);
        try mlx.check(mlx.mlx_quantize(&qg, wf_g, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var qu = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qu);
        try mlx.check(mlx.mlx_quantize(&qu, wf_u, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var g_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        var u_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (g_t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        defer for (u_t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&g_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qg, i));
        for (&u_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qu, i));

        const ref_g = (try gather_rows.gatherRows(s, x, g_t[0], g_t[1], g_t[2], eid, xrow, bits, gs)).?;
        defer _ = mlx.mlx_array_free(ref_g);
        const ref_u = (try gather_rows.gatherRows(s, x, u_t[0], u_t[1], u_t[2], eid, xrow, bits, gs)).?;
        defer _ = mlx.mlx_array_free(ref_u);
        const rg = try hostF32(s, ref_g);
        defer testing.allocator.free(rg);
        const ru = try hostF32(s, ref_u);
        defer testing.allocator.free(ru);

        var tiles = try buildTiles(s, eid, E, TILE_BM);
        defer tiles.deinit();
        const gb: Bank = .{ .w = g_t[0], .s = g_t[1], .b = g_t[2], .bits = bits, .gs = gs };
        const ub: Bank = .{ .w = u_t[0], .s = u_t[1], .b = u_t[2], .bits = bits, .gs = gs };
        const got_a = (try fusedGateUp(s, x, gb, ub, xrow, tiles, .{ .clamp_limit = 10.0, .wts = wts })).?;
        defer _ = mlx.mlx_array_free(got_a);
        const got = try hostF32(s, got_a);
        defer testing.allocator.free(got);
        var peak: f32 = 0;
        var err: f32 = 0;
        for (0..R) |r| for (0..INTER) |c| {
            const idx = r * INTER + c;
            var gv = rg[idx];
            var uv = ru[idx];
            if (gv > 10.0) gv = 10.0;
            if (uv > 10.0) uv = 10.0 else if (uv < -10.0) uv = -10.0;
            const want = (gv / (1.0 + @exp(-gv))) * uv * wts_h[r];
            peak = @max(peak, @abs(want));
            err = @max(err, @abs(want - got[idx]));
        };
        try testing.expect(err <= 0.03 * peak);

        // Also test fusedDown against gatherRows on the produced activations.
        var qd = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qd);
        try mlx.check(mlx.mlx_quantize(&qd, wf_d, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var d_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (d_t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&d_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qd, i));
        var own_h: [66]u32 = undefined;
        for (0..R) |i| own_h[i] = @intCast(i);
        const own = mlx.mlx_array_new_data(&own_h, &[_]c_int{@intCast(R)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(own);
        const ref_d = (try gather_rows.gatherRows(s, got_a, d_t[0], d_t[1], d_t[2], eid, own, bits, gs)).?;
        defer _ = mlx.mlx_array_free(ref_d);
        const db: Bank = .{ .w = d_t[0], .s = d_t[1], .b = d_t[2], .bits = bits, .gs = gs };
        const got_da = (try fusedDown(s, got_a, db, tiles, 4, 4)).?;
        defer _ = mlx.mlx_array_free(got_da);
        const rd = try hostF32(s, ref_d);
        defer testing.allocator.free(rd);
        const gd = try hostF32(s, got_da);
        defer testing.allocator.free(gd);
        var dpeak: f32 = 0;
        var derr: f32 = 0;
        for (rd, gd) |a, b| {
            dpeak = @max(dpeak, @abs(a));
            derr = @max(derr, @abs(a - b));
        }
        try testing.expect(derr <= 0.03 * dpeak);

        // Also test qmvGateUp + qmvDown (BM=4) against the same gatherRows reference.
        var qtiles = try buildTiles(s, eid, E, QMV_BM);
        defer qtiles.deinit();
        const qgot_a = (try qmvGateUp(s, x, gb, ub, xrow, qtiles, .{ .clamp_limit = 10.0, .wts = wts })).?;
        defer _ = mlx.mlx_array_free(qgot_a);
        const qgot = try hostF32(s, qgot_a);
        defer testing.allocator.free(qgot);
        var qerr: f32 = 0;
        for (0..R) |r| for (0..INTER) |c| {
            const idx = r * INTER + c;
            var gv = rg[idx];
            var uv = ru[idx];
            if (gv > 10.0) gv = 10.0;
            if (uv > 10.0) uv = 10.0 else if (uv < -10.0) uv = -10.0;
            const want = (gv / (1.0 + @exp(-gv))) * uv * wts_h[r];
            qerr = @max(qerr, @abs(want - qgot[idx]));
        };
        try testing.expect(qerr <= 0.03 * peak);
        const qgot_da = (try qmvDown(s, got_a, db, qtiles)).?;
        defer _ = mlx.mlx_array_free(qgot_da);
        const qgd = try hostF32(s, qgot_da);
        defer testing.allocator.free(qgd);
        var qderr: f32 = 0;
        for (rd, qgd) |a, b| qderr = @max(qderr, @abs(a - b));
        try testing.expect(qderr <= 0.03 * dpeak);
    };
}

// Bar: joined [E, 2*inter, K_w] bank, expert_scale, float16, BM=8, and skipped-expert gaps match gatherRows + f32 SwiGLU.
test "rowsFused joined bank, expert_scale, float16, BM=8, and route pack/reduce match reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const vk = @import("verify_kernels.zig");
    const s = mlx.gpuStream();
    const E = 8;
    const K = 256;
    const INTER = 128;
    // Includes gaps (experts 1, 4, 6 have 0 routes) and runs of 1, 8, 9, 17.
    const runs = [_]u32{ 1, 0, 8, 9, 0, 17, 0, 3 };
    var eid_h: [38]u32 = undefined;
    var xrow_h: [38]u32 = undefined;
    var R: usize = 0;
    for (runs, 0..) |len, e| for (0..len) |_| {
        eid_h[R] = @intCast(e);
        xrow_h[R] = @intCast((R * 3) % 11);
        R += 1;
    };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 19));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 11, K }, 2, .float16, 0, 1, key, s));
    var wf_gu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_gu);
    try mlx.check(mlx.mlx_random_normal(&wf_gu, &[_]c_int{ E, 2 * INTER, K }, 3, .float16, 0, 0.2, key, s));
    var qgu = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qgu);
    try mlx.check(mlx.mlx_quantize(&qgu, wf_gu, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(3), "affine", .{}, s));
    var gu_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (gu_t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&gu_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qgu, i));
    const eid = mlx.mlx_array_new_data(&eid_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid);
    const xrow = mlx.mlx_array_new_data(&xrow_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(xrow);
    const gsc_h = [_]f32{ 0.7, 0.8, 1.1, 0.9, 1.0, 1.2, 0.5, 0.6 };
    const usc_h = [_]f32{ 1.3, 0.9, 0.8, 1.1, 1.0, 0.7, 1.4, 1.2 };
    const gsc = mlx.mlx_array_new_data(&gsc_h, &[_]c_int{E}, 1, .float32);
    defer _ = mlx.mlx_array_free(gsc);
    const usc = mlx.mlx_array_new_data(&usc_h, &[_]c_int{E}, 1, .float32);
    defer _ = mlx.mlx_array_free(usc);

    const ref_gu = (try gather_rows.gatherRows(s, x, gu_t[0], gu_t[1], gu_t[2], eid, xrow, 3, 64)).?;
    defer _ = mlx.mlx_array_free(ref_gu);
    const rgu = try hostF32(s, ref_gu);
    defer testing.allocator.free(rgu);

    for ([_]c_int{ 4, 8, 16 }) |bm| {
        var tiles = try buildTiles(s, eid, E, bm);
        defer tiles.deinit();
        const gb: Bank = .{ .w = gu_t[0], .s = gu_t[1], .b = gu_t[2], .bits = 3, .gs = 64, .expert_scale = gsc };
        const ub: Bank = .{ .w = gu_t[0], .s = gu_t[1], .b = gu_t[2], .bits = 3, .gs = 64, .expert_scale = usc };
        const got_a = (if (bm == QMV_BM) try qmvGateUp(s, x, gb, ub, xrow, tiles, .{ .joined = true }) else try fusedGateUp(s, x, gb, ub, xrow, tiles, .{ .joined = true })).?;
        defer _ = mlx.mlx_array_free(got_a);
        const got = try hostF32(s, got_a);
        defer testing.allocator.free(got);
        var peak: f32 = 0;
        var err: f32 = 0;
        for (0..R) |r| {
            const e_id = eid_h[r];
            for (0..INTER) |c| {
                const gv = rgu[r * 2 * INTER + c] * gsc_h[e_id];
                const uv = rgu[r * 2 * INTER + INTER + c] * usc_h[e_id];
                const want = (gv / (1.0 + @exp(-gv))) * uv;
                peak = @max(peak, @abs(want));
                err = @max(err, @abs(want - got[r * INTER + c]));
            }
        }
        try testing.expect(err <= 0.02 * peak);
    }

    // Verify moeRoutePackOrder + expertReduceF32 against direct gather + f32 sum (L=36, topk=6, H=128).
    const L_r = 36;
    const K_r = 6;
    const R_r = L_r * K_r;
    var ids_r: [R_r]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    for (&ids_r) |*v| v.* = prng.random().uintLessThan(u32, E);
    const ids_a = mlx.mlx_array_new_data(&ids_r, &[_]c_int{R_r}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids_a);
    var pack = (try vk.moeRoutePackOrder(s, ids_a, K_r, E)).?;
    defer pack.deinit();
    var dn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn);
    try mlx.check(mlx.mlx_random_normal(&dn, &[_]c_int{ R_r, INTER }, 2, .bfloat16, 0, 1, key, s));
    const red = (try vk.expertReduceF32(s, dn, pack.inverse, L_r, K_r)).?;
    defer _ = mlx.mlx_array_free(red);
    const dn_h = try hostF32(s, dn);
    defer testing.allocator.free(dn_h);
    const red_h = try hostF32(s, red);
    defer testing.allocator.free(red_h);
    try mlx.check(mlx.mlx_array_eval(pack.inverse));
    try mlx.check(mlx.mlx_array_eval(pack.order));
    try mlx.check(mlx.mlx_array_eval(pack.sorted));
    const inv_p = mlx.mlx_array_data_uint32(pack.inverse).?;
    const ord_p = mlx.mlx_array_data_uint32(pack.order).?;
    const srt_p = mlx.mlx_array_data_uint32(pack.sorted).?;
    for (0..R_r) |i| {
        try testing.expectEqual(@as(u32, @intCast(i)), ord_p[inv_p[i]]);
        try testing.expectEqual(ids_r[ord_p[i]], srt_p[i]);
    }
    for (0..L_r) |t| for (0..INTER) |h| {
        var acc: f32 = 0;
        for (0..K_r) |j| acc += dn_h[inv_p[t * K_r + j] * INTER + h];
        try testing.expectApproxEqAbs(acc, red_h[t * INTER + h], 1e-4);
    };
}

// Bar: rows_qmv declines K=128 and handles K >= 256, K % 128 == 0 odd-128 tails (384, 640) accurately across widths and group sizes.
test "rowsQmv odd-128 K tails (384, 640) match fusedGateUp/fusedDown reference and decline K=128" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const E = 4;
    const runs = [_]u32{ 1, 4, 5, 2 };
    var eid_h: [12]u32 = undefined;
    var xrow_h: [12]u32 = undefined;
    var R: usize = 0;
    for (runs, 0..) |len, e| for (0..len) |_| {
        eid_h[R] = @intCast(e);
        xrow_h[R] = @intCast(R % 7);
        R += 1;
    };
    const eid = mlx.mlx_array_new_data(&eid_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid);
    const xrow = mlx.mlx_array_new_data(&xrow_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(xrow);
    var mtiles = try buildTiles(s, eid, E, TILE_BM);
    defer mtiles.deinit();
    var qtiles = try buildTiles(s, eid, E, QMV_BM);
    defer qtiles.deinit();

    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 73));

    for ([_]usize{ 128, 384, 640 }) |K_dim| {
        const N_dim: usize = 128;
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 7, @intCast(K_dim) }, 2, .bfloat16, 0, 1, key, s));
        var wf_g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf_g);
        try mlx.check(mlx.mlx_random_normal(&wf_g, &[_]c_int{ E, N_dim, @intCast(K_dim) }, 3, .bfloat16, 0, 0.2, key, s));
        var wf_u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf_u);
        try mlx.check(mlx.mlx_random_normal(&wf_u, &[_]c_int{ E, N_dim, @intCast(K_dim) }, 3, .bfloat16, 0, 0.2, key, s));
        var wf_d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf_d);
        try mlx.check(mlx.mlx_random_normal(&wf_d, &[_]c_int{ E, N_dim, @intCast(K_dim) }, 3, .bfloat16, 0, 0.2, key, s));
        var x_dn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_dn);
        try mlx.check(mlx.mlx_random_normal(&x_dn, &[_]c_int{ @intCast(R), @intCast(K_dim) }, 2, .bfloat16, 0, 1, key, s));

        for ([_][2]u32{ .{ 4, 64 }, .{ 3, 64 }, .{ 8, 32 }, .{ 6, 128 } }) |bg| {
            const bits = bg[0];
            const gs = bg[1];
            var qg = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qg);
            try mlx.check(mlx.mlx_quantize(&qg, wf_g, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
            var qu = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qu);
            try mlx.check(mlx.mlx_quantize(&qu, wf_u, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
            var qd = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qd);
            try mlx.check(mlx.mlx_quantize(&qd, wf_d, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
            var g_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            var u_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            var d_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            defer for (g_t) |a| {
                _ = mlx.mlx_array_free(a);
            };
            defer for (u_t) |a| {
                _ = mlx.mlx_array_free(a);
            };
            defer for (d_t) |a| {
                _ = mlx.mlx_array_free(a);
            };
            for (&g_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qg, i));
            for (&u_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qu, i));
            for (&d_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qd, i));

            const gb: Bank = .{ .w = g_t[0], .s = g_t[1], .b = g_t[2], .bits = bits, .gs = gs };
            const ub: Bank = .{ .w = u_t[0], .s = u_t[1], .b = u_t[2], .bits = bits, .gs = gs };
            const db: Bank = .{ .w = d_t[0], .s = d_t[1], .b = d_t[2], .bits = bits, .gs = gs };
            if (K_dim < 256) {
                try testing.expect((try qmvGateUp(s, x, gb, ub, xrow, qtiles, .{})) == null);
                try testing.expect((try qmvDown(s, x_dn, db, qtiles)) == null);
                continue;
            }
            const ref_gu = (try fusedGateUp(s, x, gb, ub, xrow, mtiles, .{})).?;
            defer _ = mlx.mlx_array_free(ref_gu);
            const rgu = try hostF32(s, ref_gu);
            defer testing.allocator.free(rgu);
            const got_gu = (try qmvGateUp(s, x, gb, ub, xrow, qtiles, .{})).?;
            defer _ = mlx.mlx_array_free(got_gu);
            const ggu = try hostF32(s, got_gu);
            defer testing.allocator.free(ggu);
            var peak: f32 = 0;
            var err: f32 = 0;
            for (rgu, ggu) |a, b| {
                peak = @max(peak, @abs(a));
                err = @max(err, @abs(a - b));
            }
            try testing.expect(err <= 0.03 * peak);

            const ref_d = (try fusedDown(s, x_dn, db, mtiles, 4, 4)).?;
            defer _ = mlx.mlx_array_free(ref_d);
            const rd = try hostF32(s, ref_d);
            defer testing.allocator.free(rd);
            const got_dn = (try qmvDown(s, x_dn, db, qtiles)).?;
            defer _ = mlx.mlx_array_free(got_dn);
            const gdn = try hostF32(s, got_dn);
            defer testing.allocator.free(gdn);
            var dpeak: f32 = 0;
            var derr: f32 = 0;
            for (rd, gdn) |a, b| {
                dpeak = @max(dpeak, @abs(a));
                derr = @max(derr, @abs(a - b));
            }
            try testing.expect(derr <= 0.03 * dpeak);
        }
    }
}

// Bar: WK=1 multi-SG (WM/WN) configs at BM=16 and BM=32 match WK=4 reference across partial and full tiles.
test "rowsFused WK=1 WM/WN configs (BM=16, BM=32) match WK=4 reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const E = 4;
    const runs = [_]u32{ 3, 11, 27, 16 };
    var eid_h: [57]u32 = undefined;
    var xrow_h: [57]u32 = undefined;
    var R: usize = 0;
    for (runs, 0..) |len, e| for (0..len) |_| {
        eid_h[R] = @intCast(e);
        xrow_h[R] = @intCast(R % 19);
        R += 1;
    };
    const eid = mlx.mlx_array_new_data(&eid_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid);
    const xrow = mlx.mlx_array_new_data(&xrow_h, &[_]c_int{@intCast(R)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(xrow);

    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 91));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 19, 256 }, 2, .bfloat16, 0, 1, key, s));
    var wf_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_g);
    try mlx.check(mlx.mlx_random_normal(&wf_g, &[_]c_int{ E, 128, 256 }, 3, .bfloat16, 0, 0.2, key, s));
    var wf_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_u);
    try mlx.check(mlx.mlx_random_normal(&wf_u, &[_]c_int{ E, 128, 256 }, 3, .bfloat16, 0, 0.2, key, s));
    var wf_d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf_d);
    try mlx.check(mlx.mlx_random_normal(&wf_d, &[_]c_int{ E, 256, 128 }, 3, .bfloat16, 0, 0.2, key, s));

    var qg = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qg);
    var qu = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qu);
    var qd = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qd);
    try mlx.check(mlx.mlx_quantize(&qg, wf_g, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    try mlx.check(mlx.mlx_quantize(&qu, wf_u, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    try mlx.check(mlx.mlx_quantize(&qd, wf_d, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var g_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    var u_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    var d_t: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (g_t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer for (u_t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer for (d_t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&g_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qg, i));
    for (&u_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qu, i));
    for (&d_t, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qd, i));

    const gb: Bank = .{ .w = g_t[0], .s = g_t[1], .b = g_t[2], .bits = 4, .gs = 64 };
    const ub: Bank = .{ .w = u_t[0], .s = u_t[1], .b = u_t[2], .bits = 4, .gs = 64 };
    const db: Bank = .{ .w = d_t[0], .s = d_t[1], .b = d_t[2], .bits = 4, .gs = 64 };
    var ref_tiles = try buildTiles(s, eid, E, 16);
    defer ref_tiles.deinit();
    const ref_gu = (try fusedGateUp(s, x, gb, ub, xrow, ref_tiles, .{})).?;
    defer _ = mlx.mlx_array_free(ref_gu);
    const ref_dn = (try fusedDown(s, ref_gu, db, ref_tiles, 4, 4)).?;
    defer _ = mlx.mlx_array_free(ref_dn);
    const rgu = try hostF32(s, ref_gu);
    defer testing.allocator.free(rgu);
    const rdn = try hostF32(s, ref_dn);
    defer testing.allocator.free(rdn);

    const Cfgs = [_]struct { bm: c_int, wm: c_int, wn: c_int, tn: c_int }{
        .{ .bm = 16, .wm = 2, .wn = 2, .tn = 2 },
        .{ .bm = 16, .wm = 2, .wn = 1, .tn = 4 },
        .{ .bm = 32, .wm = 2, .wn = 2, .tn = 2 },
        .{ .bm = 32, .wm = 4, .wn = 1, .tn = 4 },
        .{ .bm = 8, .wm = 1, .wn = 2, .tn = 2 },
    };
    for (Cfgs) |c| {
        var tiles = try buildTiles(s, eid, E, c.bm);
        defer tiles.deinit();
        const got_gu = (try fusedGateUp(s, x, gb, ub, xrow, tiles, .{ .wk = 1, .wm = c.wm, .wn = c.wn, .tn = c.tn })).?;
        defer _ = mlx.mlx_array_free(got_gu);
        const got_dn = (try fusedDownOpts(s, ref_gu, db, tiles, .{ .wk = 1, .wm = c.wm, .wn = c.wn, .tn = c.tn })).?;
        defer _ = mlx.mlx_array_free(got_dn);
        const ggu = try hostF32(s, got_gu);
        defer testing.allocator.free(ggu);
        const gdn = try hostF32(s, got_dn);
        defer testing.allocator.free(gdn);
        var peak: f32 = 0;
        var err: f32 = 0;
        for (rgu, ggu) |a, b| {
            peak = @max(peak, @abs(a));
            err = @max(err, @abs(a - b));
        }
        try testing.expect(err <= 0.02 * peak);
        var dpeak: f32 = 0;
        var derr: f32 = 0;
        for (rdn, gdn) |a, b| {
            dpeak = @max(dpeak, @abs(a));
            derr = @max(derr, @abs(a - b));
        }
        try testing.expect(derr <= 0.02 * dpeak);
    }
}

test "rows_fused: selectWideTile picks BM=32 WK=1 WM=2 WN=2 TN=2 only at dense calibrated thresholds" {
    // Qwen4 (E=256, K=2048, I=512): avg < 24 stays on default, avg >= 24 promotes to BM=32 w22 t2.
    const q4_lo = selectWideTile(256 * 16, 256, 2048, 512, 2048, 16, 4);
    try testing.expectEqual(@as(c_int, 16), q4_lo.bm);
    try testing.expectEqual(@as(c_int, 4), q4_lo.wk);
    const q4_hi = selectWideTile(256 * 24, 256, 2048, 512, 2048, 16, 4);
    try testing.expectEqual(WIDE_BM, q4_hi.bm);
    try testing.expectEqual(@as(c_int, 1), q4_hi.wk);
    try testing.expectEqual(@as(c_int, 2), q4_hi.wm);
    try testing.expectEqual(@as(c_int, 2), q4_hi.wn);
    try testing.expectEqual(@as(c_int, 2), q4_hi.tn);

    // Wide intermediate (Muse-Spark E=256, K=4096, I=4096): avg=24 stays default (tn=2), avg=32 promotes.
    const ms_24 = selectWideTile(256 * 24, 256, 4096, 4096, 4096, 16, 2);
    try testing.expectEqual(@as(c_int, 16), ms_24.bm);
    try testing.expectEqual(@as(c_int, 2), ms_24.tn);
    const ms_32 = selectWideTile(256 * 32, 256, 4096, 4096, 4096, 16, 2);
    try testing.expectEqual(WIDE_BM, ms_32.bm);
    try testing.expectEqual(@as(c_int, 2), ms_32.tn);

    // Narrow n_gu < 512 stays on default so fusedDown keeps >= 4 BK=128 steps under WK=1.
    const small_n = selectWideTile(64 * 64, 64, 2048, 256, 2048, 16, 4);
    try testing.expectEqual(@as(c_int, 16), small_n.bm);
}
