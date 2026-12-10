//! plugins/deepseek_v41/batched_slots.
//! Batched multi-slot decode attention (`attn_dec_slots*.metal`, 16-head MQA simdgroup_matrix single-pass) and
//! multi-slot indexer scoring (`idx_score_slots.metal`) for DeepSeek-V4.1-Flash.

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const testing = std.testing;

pub const IDX_SLOTS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_score_slots.metal");
pub const IDX_TILE_SLOTS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_tile_slots.metal");
pub const IDX_TILE_KT: usize = 64;
pub const ATTN_SLOTS_HEADER = kernelSource("plugins/deepseek_v41/kernels/attn_dec_slots_header.metal");
pub const ATTN_SLOTS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_dec_slots.metal");
pub const ATTN_SLOTS_COMP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_dec_slots_comp.metal");

pub const IDX_SLOTS_MAX: usize = 22;
pub const ATTN_WIN_SLOTS_MAX: usize = 22;
pub const ATTN_COMP_SLOTS_MAX: usize = 11;

pub const IDX_INS = [_][*:0]const u8{
    "q",   "w",   "meta", "wsc",
    "k0",  "k1",  "k2",   "k3",  "k4",  "k5",  "k6",  "k7",  "k8",  "k9",  "k10",
    "k11", "k12", "k13",  "k14", "k15", "k16", "k17", "k18", "k19", "k20", "k21",
};

pub const ATTN_WIN_INS = [_][*:0]const u8{
    "q",   "sink", "meta", "scal", "periods",
    "r0",  "r1",   "r2",   "r3",   "r4",   "r5",   "r6",   "r7",   "r8",   "r9",   "r10",
    "r11", "r12",  "r13",  "r14",  "r15",  "r16",  "r17",  "r18",  "r19",  "r20",  "r21",
};

pub const ATTN_COMP_INS = [_][*:0]const u8{
    "q",  "topk", "sink", "meta", "scal", "periods",
    "r0", "r1",   "r2",   "r3",   "r4",   "r5",  "r6",  "r7",  "r8",  "r9",  "r10",
    "c0", "c1",   "c2",   "c3",   "c4",   "c5",  "c6",  "c7",  "c8",  "c9",  "c10",
};

var idx_slots_kernel: ?mlx.mlx_fast_metal_kernel = null;
var idx_tile_slots_kernel: ?mlx.mlx_fast_metal_kernel = null;
var attn_win_kernel: ?mlx.mlx_fast_metal_kernel = null;
var attn_comp_kernel: ?mlx.mlx_fast_metal_kernel = null;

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

/// Whether `(ih, ihd)` satisfies the tiled simdgroup_matrix multi-slot indexer's geometry and TG memory limits.
pub fn idxTileDimsOk(ih_in: c_int, ihd_in: c_int) bool {
    if (ih_in <= 0 or ihd_in <= 0) return false;
    const ih: usize = @intCast(ih_in);
    const ihd: usize = @intCast(ihd_in);
    return ih <= 128 and ih % 8 == 0 and ihd % 8 == 0 and
        IDX_TILE_KT * ihd * 2 + ih * 4 + 1024 <= 32768;
}

/// Whether the tiled simdgroup_matrix multi-slot indexer serves this chunk's dtypes and shape.
pub fn idxTileSlotsServes(q: mlx.mlx_array, key0: mlx.mlx_array) bool {
    const qdt = mlx.mlx_array_dtype(q);
    const kdt = mlx.mlx_array_dtype(key0);
    if ((kdt != .bfloat16 and kdt != .float16) or qdt != kdt) return false;
    const qs = mlx.getShape(q);
    if (qs.len != 3) return false;
    return idxTileDimsOk(qs[1], qs[2]);
}

/// Scores a chunk of up to `IDX_SLOTS_MAX` slots' index keys against `q` [N, IH, IHD] and `w` [N, IH].
/// Takes the tiled simdgroup_matrix kernel when `q` matches bf16/f16 keys with 8-aligned dims; falls back to scalar f32.
/// Returns `[G, max_nb]` float32 (`-inf` past each slot's `seens[s]`).
pub fn scoreIdxChunk(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    w: mlx.mlx_array,
    wscale: f32,
    keys: []const mlx.mlx_array,
    seens: []const i32,
    row_globals: []const i32,
    max_nb: usize,
) !mlx.mlx_array {
    const g = keys.len;
    std.debug.assert(g > 0 and g <= IDX_SLOTS_MAX and seens.len == g and row_globals.len == g and max_nb > 0);
    const qsh = mlx.getShape(q);
    const ih = qsh[1];
    const ihd = qsh[2];
    const tiled = idxTileSlotsServes(q, keys[0]);
    if (!tiled) {
        std.debug.assert((@as(usize, @intCast(ih)) * @as(usize, @intCast(ihd)) + @as(usize, @intCast(ih))) * 4 <= 32768);
    }

    var meta_h: [1 + IDX_SLOTS_MAX * 2]i32 = @splat(0);
    meta_h[0] = @intCast(max_nb);
    for (0..g) |i| {
        meta_h[1 + i * 2] = seens[i];
        meta_h[2 + i * 2] = row_globals[i];
    }
    const meta_len: c_int = if (tiled) @intCast(meta_h.len) else @intCast(1 + g * 2);
    const meta = mlx.mlx_array_new_data(&meta_h, &[_]c_int{meta_len}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const wsc_v = [_]f32{wscale};
    const wsc = mlx.mlx_array_new_data(&wsc_v, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(wsc);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ @intCast(g), @intCast(max_nb) }, 2, .float32));
    const kern = if (tiled) blk: {
        const k = try compile(&idx_tile_slots_kernel, "dsv41_idx_tile_slots", &IDX_INS, &.{"scores"}, IDX_TILE_SLOTS_SOURCE, "");
        const grid_x: c_int = @intCast(((max_nb + IDX_TILE_KT - 1) / IDX_TILE_KT) * 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, @intCast(g), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(keys[0])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "WT", mlx.mlx_array_dtype(w)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ih));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ihd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KT_TILE", @intCast(IDX_TILE_KT)));
        break :blk k;
    } else blk: {
        const k = try compile(&idx_slots_kernel, "dsv41_idx_score_slots", &IDX_INS, &.{"scores"}, IDX_SLOTS_SOURCE, "");
        const grid_x: c_int = @intCast(((max_nb + 63) / 64) * 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, @intCast(g), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(keys[0])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "WT", mlx.mlx_array_dtype(w)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ih));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ihd));
        break :blk k;
    };

    var vals: [IDX_INS.len]mlx.mlx_array = undefined;
    vals[0] = q;
    vals[1] = w;
    vals[2] = meta;
    vals[3] = wsc;
    for (0..IDX_SLOTS_MAX) |i| vals[4 + i] = if (i < g) keys[i] else keys[0];
    const iv = mlx.mlx_vector_array_new_data(&vals, vals.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const AttnSlotMeta = struct {
    p0: i32,
    cap: i32,
    k_count: i32,
    nc: i32,
    row_global: i32,
};

pub fn attnSlotsServes(q: mlx.mlx_array, ring0: mlx.mlx_array) bool {
    const qdt = mlx.mlx_array_dtype(q);
    const kdt = mlx.mlx_array_dtype(ring0);
    if ((qdt != .bfloat16 and qdt != .float16) or (kdt != .bfloat16 and kdt != .float16)) return false;
    const qs = mlx.getShape(q);
    if (qs.len != 3) return false;
    const h: usize = @intCast(qs[1]);
    const d: usize = @intCast(qs[2]);
    return h >= 16 and h % 16 == 0 and d >= 128 and d % 128 == 0;
}

/// Runs single-pass 16-head MQA decode attention for a chunk of slots (up to 22 window-only or 11 with comp).
/// Returns `[G, H, D]` in `q`'s dtype, inverse-roped when `rd > 0`.
pub fn attnDecChunk(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    sink: mlx.mlx_array,
    scale: f32,
    periods: mlx.mlx_array,
    rd: c_int,
    window: i32,
    rings: []const mlx.mlx_array,
    comps: ?[]const mlx.mlx_array,
    topk: ?mlx.mlx_array,
    slots: []const AttnSlotMeta,
) !mlx.mlx_array {
    const has_comp = comps != null;
    const g = rings.len;
    const g_max = if (has_comp) ATTN_COMP_SLOTS_MAX else ATTN_WIN_SLOTS_MAX;
    std.debug.assert(g > 0 and g <= g_max and slots.len == g);
    const qsh = mlx.getShape(q);
    const h = qsh[1];
    const d = qsh[2];
    const qdt = mlx.mlx_array_dtype(q);
    const kdt = mlx.mlx_array_dtype(rings[0]);

    const k_stride: i32 = if (has_comp) mlx.getShape(topk.?)[1] else 0;
    var meta_h: [ATTN_WIN_SLOTS_MAX * 7]i32 = @splat(0);
    for (slots, 0..) |sl, i| {
        meta_h[i * 7 + 0] = sl.p0;
        meta_h[i * 7 + 1] = window;
        meta_h[i * 7 + 2] = sl.cap;
        meta_h[i * 7 + 3] = if (has_comp) sl.k_count else 0;
        meta_h[i * 7 + 4] = if (has_comp) sl.nc else 0;
        meta_h[i * 7 + 5] = sl.row_global;
        meta_h[i * 7 + 6] = k_stride;
    }
    const meta = mlx.mlx_array_new_data(&meta_h, &[_]c_int{@intCast(g * 7)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const scal_v = [_]f32{scale};
    const scal = mlx.mlx_array_new_data(&scal_v, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scal);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ @intCast(g), h, d }, 3, qdt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(h, 16) * 256, @intCast(g), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "QT", qdt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", kdt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", qdt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", rd));

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);

    if (!has_comp) {
        const kern = try compile(&attn_win_kernel, "dsv41_attn_dec_slots", &ATTN_WIN_INS, &.{"out"}, ATTN_SLOTS_SOURCE, ATTN_SLOTS_HEADER);
        var vals: [ATTN_WIN_INS.len]mlx.mlx_array = undefined;
        vals[0] = q;
        vals[1] = sink;
        vals[2] = meta;
        vals[3] = scal;
        vals[4] = periods;
        for (0..ATTN_WIN_SLOTS_MAX) |i| vals[5 + i] = if (i < g) rings[i] else rings[0];
        const iv = mlx.mlx_vector_array_new_data(&vals, vals.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    } else {
        const tk = topk.?;
        const kern = try compile(&attn_comp_kernel, "dsv41_attn_dec_slots_comp", &ATTN_COMP_INS, &.{"out"}, ATTN_SLOTS_COMP_SOURCE, ATTN_SLOTS_HEADER);
        const cs = comps.?;
        var vals: [ATTN_COMP_INS.len]mlx.mlx_array = undefined;
        vals[0] = q;
        vals[1] = tk;
        vals[2] = sink;
        vals[3] = meta;
        vals[4] = scal;
        vals[5] = periods;
        for (0..ATTN_COMP_SLOTS_MAX) |i| vals[6 + i] = if (i < g) rings[i] else rings[0];
        for (0..ATTN_COMP_SLOTS_MAX) |i| vals[6 + ATTN_COMP_SLOTS_MAX + i] = if (i < g) cs[i] else cs[0];
        const iv = mlx.mlx_vector_array_new_data(&vals, vals.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    }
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

// Bar: batched slot decode attention (window-only and window+comp, with inverse RoPE tail and mixed p0/clen)
// matches exact f64 reference across multiple slots, heads=64, D=512, RD=64.
test "dsv41 batched_slots: attnDecChunk and scoreIdxChunk match f64 reference across mixed slots" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const G = 4;
    const H = 64;
    const D = 512;
    const RD = 64;
    const WIN = 128;
    const CAP = 140;
    const K_STRIDE = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));

    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 77));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_random_normal(&q, &[_]c_int{ G, H, D }, 3, .bfloat16, 0, 0.5, key, s));
    var sink = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sink);
    try mlx.check(mlx.mlx_random_normal(&sink, &[_]c_int{H}, 1, .float32, -1, 0.5, key, s));
    var per_h: [RD / 2]f32 = undefined;
    for (&per_h, 0..) |*p, i| p.* = std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, RD));
    const periods = mlx.mlx_array_new_data(&per_h, &[_]c_int{RD / 2}, 1, .float32);
    defer _ = mlx.mlx_array_free(periods);

    var rings: [G]mlx.mlx_array = undefined;
    var comps: [G]mlx.mlx_array = undefined;
    const p0s = [_]i32{ 5, 135, 200, 310 };
    const ncs = [_]i32{ 0, 20, 48, 80 };
    for (0..G) |i| {
        rings[i] = mlx.mlx_array_new();
        comps[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&rings[i], &[_]c_int{ CAP, D }, 2, .bfloat16, 0, 0.4, key, s));
        try mlx.check(mlx.mlx_random_normal(&comps[i], &[_]c_int{ 96, D }, 2, .bfloat16, 0, 0.4, key, s));
    }
    defer for (0..G) |i| {
        _ = mlx.mlx_array_free(rings[i]);
        _ = mlx.mlx_array_free(comps[i]);
    };

    var tk_h: [G * K_STRIDE]i32 = @splat(-1);
    for (0..G) |i| {
        for (0..K_STRIDE) |k| {
            if (k < @as(usize, @intCast(ncs[i]))) tk_h[i * K_STRIDE + k] = @intCast((k * 3) % @as(usize, @intCast(ncs[i])));
        }
    }
    const topk = mlx.mlx_array_new_data(&tk_h, &[_]c_int{ G, K_STRIDE }, 2, .int32);
    defer _ = mlx.mlx_array_free(topk);

    var metas: [G]AttnSlotMeta = undefined;
    for (0..G) |i| metas[i] = .{ .p0 = p0s[i], .cap = CAP, .k_count = if (ncs[i] > 0) K_STRIDE else 0, .nc = ncs[i], .row_global = @intCast(i) };

    const out_comp = try attnDecChunk(s, q, sink, scale, periods, RD, WIN, &rings, &comps, topk, &metas);
    defer _ = mlx.mlx_array_free(out_comp);
    const got = try hostF32(s, out_comp);
    defer testing.allocator.free(got);
    const q_h = try hostF32(s, q);
    defer testing.allocator.free(q_h);
    const sink_h = try hostF32(s, sink);
    defer testing.allocator.free(sink_h);

    for (0..G) |si| {
        const r_h = try hostF32(s, rings[si]);
        defer testing.allocator.free(r_h);
        const c_h = try hostF32(s, comps[si]);
        defer testing.allocator.free(c_h);
        const p0: usize = @intCast(p0s[si]);
        const lo: usize = if (p0 + 1 > WIN) p0 + 1 - WIN else 0;
        const nw = p0 - lo + 1;
        const k_cnt: usize = @intCast(metas[si].k_count);
        for ([_]usize{ 0, 15, 16, 47, 63 }) |h| {
            var acc: [D]f64 = @splat(0);
            var mx: f64 = sink_h[h];
            var scores_buf: [WIN + K_STRIDE]f64 = undefined;
            var valid_buf: [WIN + K_STRIDE]bool = undefined;
            for (0..nw + k_cnt) |t| {
                var row: []const f32 = undefined;
                if (t < nw) {
                    row = r_h[((lo + t) % CAP) * D ..][0..D];
                    valid_buf[t] = true;
                } else {
                    const cid = tk_h[si * K_STRIDE + (t - nw)];
                    if (cid < 0 or cid >= ncs[si]) {
                        valid_buf[t] = false;
                        continue;
                    }
                    row = c_h[@as(usize, @intCast(cid)) * D ..][0..D];
                    valid_buf[t] = true;
                }
                var dot: f64 = 0;
                for (0..D) |d| dot += @as(f64, q_h[(si * H + h) * D + d]) * @as(f64, row[d]);
                scores_buf[t] = dot * scale;
                mx = @max(mx, scores_buf[t]);
            }
            var den: f64 = @exp(@as(f64, sink_h[h]) - mx);
            for (0..nw + k_cnt) |t| {
                if (!valid_buf[t]) continue;
                const p = @exp(scores_buf[t] - mx);
                den += p;
                const row = if (t < nw) r_h[((lo + t) % CAP) * D ..][0..D] else c_h[@as(usize, @intCast(tk_h[si * K_STRIDE + (t - nw)])) * D ..][0..D];
                for (0..D) |d| acc[d] += p * @as(f64, row[d]);
            }
            for (0..D) |d| acc[d] /= den;
            // Apply inverse RoPE on tail [D - RD .. D).
            var d: usize = D - RD;
            while (d < D) : (d += 2) {
                const theta = @as(f64, @floatFromInt(p0)) * (1.0 / @as(f64, per_h[(d - (D - RD)) / 2]));
                const cs = @cos(theta);
                const sn = @sin(theta);
                const a = acc[d];
                const b = acc[d + 1];
                acc[d] = a * cs - b * sn;
                acc[d + 1] = a * sn + b * cs;
            }
            var peak: f64 = 0;
            var max_e: f64 = 0;
            for (0..D) |dj| {
                const wv = acc[dj];
                peak = @max(peak, @abs(wv));
                max_e = @max(max_e, @abs(wv - @as(f64, got[(si * H + h) * D + dj])));
            }
            try testing.expect(max_e <= 0.025 * @max(peak, 1e-3));
        }
    }

    // Verify scoreIdxChunk at release indexer dimensions (IH=32, IHD=128) against exact f64 dot + ReLU + weighted sum.
    const IH = 32;
    const IHD = 128;
    const MAX_NB = 48;
    var iq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iq);
    try mlx.check(mlx.mlx_random_normal(&iq, &[_]c_int{ G, IH, IHD }, 3, .float32, 0, 1, key, s));
    var iw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iw);
    try mlx.check(mlx.mlx_random_normal(&iw, &[_]c_int{ G, IH }, 2, .bfloat16, 0, 1, key, s));
    var iks: [G]mlx.mlx_array = undefined;
    for (0..G) |i| {
        iks[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&iks[i], &[_]c_int{ 64, IHD }, 2, .bfloat16, 0, 1, key, s));
    }
    defer for (0..G) |i| {
        _ = mlx.mlx_array_free(iks[i]);
    };
    const seens = [_]i32{ 7, 19, 33, 48 };
    const rgs = [_]i32{ 0, 1, 2, 3 };
    const wsc: f32 = 1.0 / 16.0;
    const sc_a = try scoreIdxChunk(s, iq, iw, wsc, &iks, &seens, &rgs, MAX_NB);
    defer _ = mlx.mlx_array_free(sc_a);
    const sc_got = try hostF32(s, sc_a);
    defer testing.allocator.free(sc_got);
    const iq_h = try hostF32(s, iq);
    defer testing.allocator.free(iq_h);
    const iw_h = try hostF32(s, iw);
    defer testing.allocator.free(iw_h);
    for (0..G) |si| {
        const k_h = try hostF32(s, iks[si]);
        defer testing.allocator.free(k_h);
        for (0..MAX_NB) |n| {
            const gval = sc_got[si * MAX_NB + n];
            if (n >= @as(usize, @intCast(seens[si]))) {
                try testing.expect(std.math.isNegativeInf(gval));
            } else {
                var sum: f64 = 0;
                for (0..IH) |h| {
                    var dot: f64 = 0;
                    for (0..IHD) |j| dot += @as(f64, iq_h[(si * IH + h) * IHD + j]) * @as(f64, k_h[n * IHD + j]);
                    sum += (@as(f64, iw_h[si * IH + h]) * wsc) * @max(dot, 0.0);
                }
                try testing.expectApproxEqAbs(@as(f32, @floatCast(sum)), gval, 1e-3);
            }
        }
    }
}

// Bar: tiled simdgroup_matrix multi-slot indexer matches f64 reference with bf16 q and tight per-slot
// key buffers (`k_i.shape[0] == seen_i < max_nb`, including `seen == 0` bound to a 1-row dummy buffer).
test "dsv41 batched_slots: tiled scoreIdxChunk matches f64 reference with tight per-slot buffers and seen=0" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const G = 4;
    const IH = 32;
    const IHD = 128;
    const MAX_NB = 135;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0x51a7_711e));

    var iq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iq);
    try mlx.check(mlx.mlx_random_normal(&iq, &[_]c_int{ G, IH, IHD }, 3, .bfloat16, 0, 1, key, s));
    var iw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iw);
    try mlx.check(mlx.mlx_random_normal(&iw, &[_]c_int{ G, IH }, 2, .bfloat16, 0, 1, key, s));
    const seens = [_]i32{ 0, 7, 65, MAX_NB };
    const rgs = [_]i32{ 0, 1, 2, 3 };
    var iks: [G]mlx.mlx_array = undefined;
    for (0..G) |i| {
        iks[i] = mlx.mlx_array_new();
        const rows_k: c_int = @max(@as(c_int, 1), seens[i]);
        try mlx.check(mlx.mlx_random_normal(&iks[i], &[_]c_int{ rows_k, IHD }, 2, .bfloat16, 0, 1, key, s));
    }
    defer for (0..G) |i| {
        _ = mlx.mlx_array_free(iks[i]);
    };
    try testing.expect(idxTileSlotsServes(iq, iks[0]));
    const wsc: f32 = 1.0 / 64.0;
    const sc_a = try scoreIdxChunk(s, iq, iw, wsc, &iks, &seens, &rgs, MAX_NB);
    defer _ = mlx.mlx_array_free(sc_a);
    const sc_got = try hostF32(s, sc_a);
    defer testing.allocator.free(sc_got);
    const iq_h = try hostF32(s, iq);
    defer testing.allocator.free(iq_h);
    const iw_h = try hostF32(s, iw);
    defer testing.allocator.free(iw_h);
    for (0..G) |si| {
        const k_h = try hostF32(s, iks[si]);
        defer testing.allocator.free(k_h);
        for (0..MAX_NB) |n| {
            const gval = sc_got[si * MAX_NB + n];
            if (n >= @as(usize, @intCast(seens[si]))) {
                try testing.expect(std.math.isNegativeInf(gval));
            } else {
                var sum: f64 = 0;
                for (0..IH) |h| {
                    var dot: f64 = 0;
                    for (0..IHD) |j| dot += @as(f64, iq_h[(si * IH + h) * IHD + j]) * @as(f64, k_h[n * IHD + j]);
                    sum += (@as(f64, iw_h[si * IH + h]) * wsc) * @max(dot, 0.0);
                }
                try testing.expectApproxEqAbs(@as(f32, @floatCast(sum)), gval, 1e-3);
            }
        }
    }
}
