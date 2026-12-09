//! MoE decode over 4-bit AFFINE expert banks (Qwen3.8-Flash-Next's routed experts), read in
//! place: one dispatch for gate+up+SwiGLU across the top-k experts, one for down and the
//! score-weighted sum. The shape is `moe_fp4`'s: a simdgroup owns ROWS output rows and keeps
//! its 16 values of x in registers across them, loads are 8 bytes a lane, no threadgroup
//! memory, and the down kernel accumulates every expert of a token in registers. The affine
//! bias rides a per-group sum of x: `sum((s*q + b) * x) = s * dot(q, x) + b * sum(x)`.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");

/// Two output rows per simdgroup, four simdgroups per threadgroup: reuses x/act loads across pairs
/// of rows while keeping register state small (16 | hidden and 16 | inter guarantees 8 | both).
pub const ROWS: c_int = 2;
pub const SGS: c_int = 4;

/// Test/benchmark seam to force downred KL (8 or 32); null uses `downRedKl`.
pub var downred_kl_override: ?c_int = null;

/// Sub-simdgroup lane count for downred: 8 lanes (4 rows/SG) avoids the 75% idle tail when
/// `I % 512 != 0` and `128 | I` (e.g. Qwen3.8 `I = 640`).
pub fn downRedKl(inter: c_int, hidden: c_int, si: c_int, nax_on: bool) c_int {
    if (downred_kl_override) |ov| {
        if (ov == 8 and inter >= 128 and @rem(inter, 128) == 0 and
            (si == 0 or @rem(si, 128) == 0) and @rem(hidden, ROWS * 4 * SGS) == 0)
            return 8;
        if (ov == 32) return 32;
    }
    if (!nax_on and inter >= 128 and @rem(inter, 512) != 0 and @rem(inter, 128) == 0 and
        (si == 0 or @rem(si, 128) == 0) and @rem(hidden, ROWS * 4 * SGS) == 0)
    {
        return 8;
    }
    return 32;
}

pub const DOT16 = kernelSource("kernels/moe/moe_affine4_dot16.metal");

// grid (32, N/ROWS, TOPK + SE) for TOKS == 1 or (32, N/ROWS, TOKS * TOPK) for TOKS > 1,
// threadgroup (32, SGS, 1): slot e = the token's e-th expert; when TOKS == 1, slots past TOPK
// are N-row slices of the ungated shared expert (`sg_*`/`su_*`, SE = its rows / N).
// GS >= 16 and 16 | GS, so a lane's 16 values share one scale and bias.
pub const GATEUP_SOURCE = kernelSource("kernels/moe/moe_affine4_gateup.metal");

// grid (32, H/ROWS, TOKS), threadgroup (32, SGS, 1): every expert's down row, weighted by its
// routing score, accumulated in the same registers. SHARED: the gated shared expert's output
// (`sdown`, gate logit `glog`) is added in the epilogue. SI > 0 (TOKS == 1): the ungated shared
// expert's down row (`sd_*`, SI inputs after the routed activations) joins the sum at weight 1.
pub const DOWNRED_SOURCE = kernelSource("kernels/moe/moe_affine4_downred.metal");

var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_kernel: ?mlx.mlx_fast_metal_kernel = null;
const GuCfgKey = struct { k: c_int, n: c_int, gs: c_int, topk: c_int, se: c_int, toks: c_int, bits: c_int, sh_bits: c_int, sh_gs: c_int, dt: mlx.mlx_dtype };
const DrCfgKey = struct { i: c_int, h: c_int, gs: c_int, topk: c_int, toks: c_int, out_2d: bool, shared: bool, si: c_int, bits: c_int, sh_bits: c_int, sh_gs: c_int, sh_gated: bool, kl: c_int, dt: mlx.mlx_dtype };
var gateup_cfgs = KernelCfgCache(GuCfgKey, 1, 32){};
var downred_cfgs = KernelCfgCache(DrCfgKey, 1, 32){};
var engaged = false;
var engaged_rows = false;
fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, DOT16, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn runCfg(kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, inputs: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const v = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, kernel, v, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    return y;
}

fn buildCfg(out_shape: []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, tmpl: []const struct { [*:0]const u8, c_int }) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, SGS, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", ROWS));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
    return c;
}

pub const Bank = struct { w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array };

/// The affine widths the kernels read: a lane's 16 codes are whole words (2/4/8) or BITS ushorts (3/5/6).
pub fn servesBits(bits: c_int) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

/// One-expert views of a layer's banks, bound in place of them: MLX bills a command buffer for the
/// `data_size` of every array a kernel binds, and a whole bank (419 MB) forced a commit per kernel.
/// The kernels address experts from the buffer pointer, so the view only changes the billing.
pub const Views = struct { gate: Bank, up: Bank, down: Bank };

fn oneExpert(a: mlx.mlx_array, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    if (sh.len != 3) return a;
    var v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try owned.append(allocator, v);
    return v;
}

/// Views for quantized banks (null for dense ones); fp banks carry no biases and their views none.
/// The caller keeps `owned` alive as long as the banks.
pub fn bindViews(gate: Bank, up: Bank, down: Bank, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !?Views {
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null) return null;
    }
    var out: Views = undefined;
    inline for (.{ "gate", "up", "down" }, .{ gate, up, down }) |name, bk| {
        @field(out, name) = .{ .w = try oneExpert(bk.w, owned, allocator, s), .s = try oneExpert(bk.s, owned, allocator, s), .b = if (bk.b.ctx == null) bk.b else try oneExpert(bk.b, owned, allocator, s) };
    }
    return out;
}

/// The shared expert's down output [hidden] and its gate logit [1], both in x's dtype: the down
/// kernel adds `sigmoid(logit) * down` to the routed sum.
pub const Shared = struct { down: mlx.mlx_array, logit: mlx.mlx_array };

/// An UNGATED shared expert (Flint): 2-D affine-4 weights at the routed banks' group size, run
/// as extra gate+up slices and joined to the down sum at weight 1. Its rows are a multiple of N.
pub const Ungated = struct { gate: Bank, up: Bank, down: Bank };

/// A shared expert fused directly into both gate+up and down+reduce dispatches (1..8 tokens,
/// independent bit-width and group size from the routed banks, gated when `logit` is set).
pub const FusedShared = struct {
    gate: Bank,
    up: Bank,
    down: Bank,
    group_size: u32,
    logit: ?mlx.mlx_array = null,
};

/// Pure pre-flight check on routed bank shapes, dtypes, and quantization geometry.
/// Callers can invoke this before preparing optional shared-expert inputs or SwiGLU tables.
pub fn banksEligible(dt: mlx.mlx_dtype, gate: Bank, up: Bank, down: Bank, group_size: u32) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (group_size < 16 or group_size % 16 != 0 or group_size > std.math.maxInt(c_int)) return false;
    inline for (.{ gate, up, down }) |bk| {
        if (bk.w.ctx == null or bk.s.ctx == null or bk.b.ctx == null) return false;
        if (mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return false;
    }
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    if (gsh.len != 3 or dsh.len != 3 or gsh[0] <= 0 or gsh[0] != dsh[0] or !std.mem.eql(c_int, gsh, mlx.getShape(up.w))) return false;
    const experts = gsh[0];
    const inter = gsh[1];
    const hidden = dsh[1];
    const gs: c_int = @intCast(group_size);
    if (hidden <= 0 or inter <= 0 or @rem(gsh[2] * 32, hidden) != 0) return false;
    const bits: c_int = @divExact(gsh[2] * 32, hidden);
    if (!servesBits(bits) or dsh[2] * 32 != inter * bits) return false;
    if (@rem(hidden, gs) != 0 or @rem(inter, gs) != 0 or @rem(inter, ROWS * SGS) != 0 or @rem(hidden, ROWS * SGS) != 0) return false;
    if (@rem(hidden, 16) != 0 or @rem(inter, 16) != 0) return false;
    const want_gu_sb = [_]c_int{ experts, inter, @divExact(hidden, gs) };
    const want_dn_sb = [_]c_int{ experts, hidden, @divExact(inter, gs) };
    if (!std.mem.eql(c_int, mlx.getShape(gate.s), &want_gu_sb) or !std.mem.eql(c_int, mlx.getShape(gate.b), &want_gu_sb)) return false;
    if (!std.mem.eql(c_int, mlx.getShape(up.s), &want_gu_sb) or !std.mem.eql(c_int, mlx.getShape(up.b), &want_gu_sb)) return false;
    if (!std.mem.eql(c_int, mlx.getShape(down.s), &want_dn_sb) or !std.mem.eql(c_int, mlx.getShape(down.b), &want_dn_sb)) return false;
    return true;
}

/// y [hidden] = sum_k scores[k] * down_k(silu(gate_k(x)) * up_k(x)) for ONE token. `x` [hidden]
/// bf16/f16, banks [E, out, in/8] u32 with scales and biases [E, out, in/GS] in x's dtype,
/// `inds` [TOPK] u32, `scores` [TOPK] in x's dtype, `sigtab` the SwiGLU table. Null outside
/// the kernels' set (caller keeps its path). `views` (of the same banks) are what the kernels bind.
pub fn decode(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, ungated: ?Ungated, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    const fused: ?FusedShared = if (ungated) |u| blk: {
        // Legacy `Ungated` requires matching bit-width with routed banks (use `decodeFused` for mixed widths).
        const gsh = mlx.getShape(gate.w);
        const ush = mlx.getShape(u.gate.w);
        if (gsh.len != 3 or ush.len != 2 or gsh[2] != ush[1]) return null;
        break :blk .{ .gate = u.gate, .up = u.up, .down = u.down, .group_size = group_size, .logit = null };
    } else null;
    return decodeImpl(s, x, gate, up, down, views, shared, fused, inds, scores, sigtab, group_size, 1, false);
}

/// Multi-row twin of `decode` for 1..8 tokens (MTP verify / small-batch decode): `x` [R, hidden],
/// `inds` [R, TOPK], `scores` [R, TOPK], optional gated `shared` (`down` [R, hidden], `logit` [R]).
/// Returns `[R, hidden]` in x's dtype, or null outside the kernels' envelope.
pub fn decodeRows(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len != 2 or xsh[0] < 1 or xsh[0] > 8) return null;
    return decodeImpl(s, x, gate, up, down, views, shared, null, inds, scores, sigtab, group_size, xsh[0], true);
}

/// Fused routed + shared expert decode for 1 token (`x` [H]) or 1..8 tokens (`x` [R, H]).
/// Eliminates standalone shared-expert gate/up/SwiGLU/down/sigmoid dispatches.
pub fn decodeFused(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, fused: FusedShared, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len == 1) {
        return decodeImpl(s, x, gate, up, down, views, null, fused, inds, scores, sigtab, group_size, 1, false);
    }
    if (xsh.len == 2 and xsh[0] >= 1 and xsh[0] <= 8) {
        return decodeImpl(s, x, gate, up, down, views, null, fused, inds, scores, sigtab, group_size, xsh[0], true);
    }
    return null;
}

fn decodeImpl(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, fused: ?FusedShared, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32, toks: c_int, out_2d: bool) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or toks < 1 or toks > 8) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!banksEligible(dt, gate, up, down, group_size)) return null;
    if (mlx.mlx_array_dtype(inds) != .uint32 or mlx.mlx_array_dtype(scores) != dt) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != dt or mlx.mlx_array_size(sigtab) != 65536) return null;
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    const inter = gsh[1];
    const hidden = dsh[1];
    const gs: c_int = @intCast(group_size);
    const bits: c_int = @divExact(gsh[2] * 32, hidden);
    const xsh = mlx.getShape(x);
    const ish = mlx.getShape(inds);
    var topk: c_int = undefined;
    if (!out_2d) {
        if (toks != 1 or xsh.len != 1 or xsh[0] != hidden) return null;
        if (ish.len != 1 or !std.mem.eql(c_int, ish, mlx.getShape(scores))) return null;
        topk = ish[0];
    } else {
        if (xsh.len != 2 or xsh[0] != toks or xsh[1] != hidden) return null;
        if (ish.len != 2 or ish[0] != toks or !std.mem.eql(c_int, ish, mlx.getShape(scores))) return null;
        topk = ish[1];
    }
    if (topk <= 0) return null;
    if (shared) |sh| {
        if (fused != null) return null;
        if (sh.down.ctx == null or sh.logit.ctx == null) return null;
        if (mlx.mlx_array_dtype(sh.down) != dt or mlx.mlx_array_dtype(sh.logit) != dt) return null;
        if (mlx.mlx_array_size(sh.logit) != @as(usize, @intCast(toks))) return null;
        if (mlx.mlx_array_size(sh.down) != @as(usize, @intCast(toks)) * @as(usize, @intCast(hidden))) return null;
    }
    var si: c_int = 0;
    var sh_bits: c_int = bits;
    var sh_gs: c_int = gs;
    var sh_gated: bool = false;
    if (fused) |u| {
        if (shared != null) return null;
        if (u.group_size < 16 or u.group_size % 16 != 0 or u.group_size > std.math.maxInt(c_int)) return null;
        sh_gs = @intCast(u.group_size);
        inline for (.{ u.gate, u.up, u.down }) |bk| {
            if (bk.w.ctx == null or bk.s.ctx == null or bk.b.ctx == null) return null;
            if (mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
        }
        const ush = mlx.getShape(u.gate.w);
        const udsh = mlx.getShape(u.down.w);
        if (ush.len != 2 or udsh.len != 2 or !std.mem.eql(c_int, ush, mlx.getShape(u.up.w))) return null;
        si = ush[0];
        if (si <= 0 or @rem(ush[1] * 32, hidden) != 0) return null;
        sh_bits = @divExact(ush[1] * 32, hidden);
        if (!servesBits(sh_bits) or udsh[0] != hidden or udsh[1] * 32 != si * sh_bits) return null;
        if (@rem(si, inter) != 0 or @rem(si, sh_gs) != 0 or @rem(hidden, sh_gs) != 0 or @rem(si, 16) != 0) return null;
        const want_sgu_sb = [_]c_int{ si, @divExact(hidden, sh_gs) };
        const want_sdn_sb = [_]c_int{ hidden, @divExact(si, sh_gs) };
        if (!std.mem.eql(c_int, mlx.getShape(u.gate.s), &want_sgu_sb) or !std.mem.eql(c_int, mlx.getShape(u.gate.b), &want_sgu_sb)) return null;
        if (!std.mem.eql(c_int, mlx.getShape(u.up.s), &want_sgu_sb) or !std.mem.eql(c_int, mlx.getShape(u.up.b), &want_sgu_sb)) return null;
        if (!std.mem.eql(c_int, mlx.getShape(u.down.s), &want_sdn_sb) or !std.mem.eql(c_int, mlx.getShape(u.down.b), &want_sdn_sb)) return null;
        if (u.logit) |gl| {
            if (gl.ctx == null or mlx.mlx_array_dtype(gl) != dt) return null;
            if (mlx.mlx_array_size(gl) != @as(usize, @intCast(toks))) return null;
            sh_gated = true;
        }
    }

    if (gateup_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" };
        gateup_kernel = try makeKernel("mlxserve_moe_a4_gateup", &ins, GATEUP_SOURCE);
    }
    if (downred_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "scores", "sdown", "glog", "sd_q", "sd_scales", "sd_biases" };
        downred_kernel = try makeKernel("mlxserve_moe_a4_downred", &ins, DOWNRED_SOURCE);
    }
    const bound = views orelse Views{ .gate = gate, .up = up, .down = down };
    // Without a fused shared expert its operands are never read; any array of the right type binds.
    const fs_gate = if (fused) |u| u.gate else bound.gate;
    const fs_up = if (fused) |u| u.up else bound.up;
    const fs_down = if (fused) |u| u.down else bound.down;
    const se = @divExact(si, inter);
    const gu_z = toks * (topk + se);
    const gkey = GuCfgKey{ .k = hidden, .n = inter, .gs = gs, .topk = topk, .se = se, .toks = toks, .bits = bits, .sh_bits = sh_bits, .sh_gs = sh_gs, .dt = dt };
    const gu_cfg = if (gateup_cfgs.get(gkey)) |hit| hit[0] else blk: {
        const c = try buildCfg(&.{ gu_z, inter }, dt, .{ 32, @divExact(inter, ROWS), gu_z }, &.{ .{ "K", hidden }, .{ "N", inter }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "SE", se }, .{ "TOKS", toks }, .{ "BITS", bits }, .{ "SH_BITS", sh_bits }, .{ "SH_GS", sh_gs } });
        gateup_cfgs.put(gkey, .{c});
        break :blk c;
    };
    const act = try runCfg(gateup_kernel.?, gu_cfg, &.{ x, bound.gate.w, bound.gate.s, bound.gate.b, bound.up.w, bound.up.s, bound.up.b, inds, sigtab, fs_gate.w, fs_gate.s, fs_gate.b, fs_up.w, fs_up.s, fs_up.b }, s);
    defer _ = mlx.mlx_array_free(act);
    const sdown_arr = if (shared) |sh| sh.down else scores;
    const glog_arr = if (fused) |u| (u.logit orelse scores) else if (shared) |sh| sh.logit else scores;
    const kl = downRedKl(inter, hidden, si, device.naxAvailable());
    const groups = @divExact(@as(c_int, 32), kl);
    const dkey = DrCfgKey{ .i = inter, .h = hidden, .gs = gs, .topk = topk, .toks = toks, .out_2d = out_2d, .shared = shared != null, .si = si, .bits = bits, .sh_bits = sh_bits, .sh_gs = sh_gs, .sh_gated = sh_gated, .kl = kl, .dt = dt };
    const dr_cfg = if (downred_cfgs.get(dkey)) |hit| hit[0] else blk: {
        const out_sh: []const c_int = if (!out_2d) &.{hidden} else &.{ toks, hidden };
        const c = try buildCfg(out_sh, dt, .{ 32, @divExact(hidden, ROWS * groups), toks }, &.{ .{ "I", inter }, .{ "H", hidden }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "TOKS", toks }, .{ "SHARED", @intFromBool(shared != null) }, .{ "SI", si }, .{ "BITS", bits }, .{ "SH_BITS", sh_bits }, .{ "SH_GS", sh_gs }, .{ "SH_GATED", @intFromBool(sh_gated) }, .{ "KL", kl } });
        downred_cfgs.put(dkey, .{c});
        break :blk c;
    };
    const y = try runCfg(downred_kernel.?, dr_cfg, &.{ act, bound.down.w, bound.down.s, bound.down.b, inds, scores, sdown_arr, glog_arr, fs_down.w, fs_down.s, fs_down.b }, s);
    if (out_2d) {
        if (!engaged_rows) {
            engaged_rows = true;
            log.info("[moe] affine-{d} multi-row decode kernels engaged: toks={d} topk={d} inter={d} hidden={d} gs={d} kl={d} shared={} fused_shared={d}(b{d}/g{d}/gated={})\n", .{ bits, toks, topk, inter, hidden, gs, kl, shared != null, si, sh_bits, sh_gs, sh_gated });
        }
    } else if (!engaged) {
        engaged = true;
        log.info("[moe] affine-{d} decode kernels engaged: topk={d} inter={d} hidden={d} gs={d} kl={d} fused_shared={d}(b{d}/g{d}/gated={})\n", .{ bits, topk, inter, hidden, gs, kl, si, sh_bits, sh_gs, sh_gated });
    }
    return y;
}

const testing = std.testing;

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0 * scale;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

const QuantResult = struct { b: Bank, deq: mlx.mlx_array };

fn quantGs(w: mlx.mlx_array, bits: c_int, gs: c_int, s: mlx.mlx_stream) !QuantResult {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var b: Bank = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
    try mlx.check(mlx.mlx_vector_array_get(&b.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&b.b, triple, 2));
    var deq = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(&deq, b.w, b.s, b.b, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    return .{ .b = b, .deq = deq };
}

fn quant(w: mlx.mlx_array, bits: c_int, s: mlx.mlx_stream) !QuantResult {
    return quantGs(w, bits, 64, s);
}

fn freeBank(b: Bank) void {
    _ = mlx.mlx_array_free(b.w);
    _ = mlx.mlx_array_free(b.s);
    _ = mlx.mlx_array_free(b.b);
}

fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try testing.allocator.alloc(f32, n);
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.Unreadable)[0..n]);
    return out;
}

test "moe affine-4 decode: no worse than the per-slot gather kernels against the f32 truth (Flash Next geometry, K not a whole block)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try routedDecodeCase(4, 64, 2560, 640, 10);
    try routedDecodeCase(3, 64, 2048, 768, 8);
    try routedDecodeCase(3, 32, 2048, 768, 8);
}

test "moe affine decode: 2/5/6/8-bit banks are no worse than the per-slot gather kernels against the f32 truth" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try routedDecodeCase(8, 64, 2048, 512, 8);
    try routedDecodeCase(8, 32, 2048, 512, 8);
    try routedDecodeCase(6, 64, 2048, 512, 8);
    try routedDecodeCase(5, 64, 2048, 512, 8);
    try routedDecodeCase(2, 64, 2048, 512, 8);
}

fn routedDecodeCase(comptime bits: u32, comptime group_size: u32, comptime H: c_int, comptime I: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const gather_qmv_vars = @import("gather_qmv.zig");
    const down_reduce_vars = @import("down_reduce.zig");
    var prng = std.Random.DefaultPrng.init(0xA4E0 + bits + group_size);
    const rnd = prng.random();
    gather_qmv_vars.gqmv_gateup_override = true;
    defer gather_qmv_vars.gqmv_gateup_override = null;
    down_reduce_vars.downred_override = true;
    defer down_reduce_vars.downred_override = null;

    const E: c_int = 16;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quantGs(gw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quantGs(uw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quantGs(dw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const all_idx = [10]u32{ 3, 15, 0, 7, 9, 1, 12, 5, 14, 2 };
    const all_scf = [10]f32{ 0.3, 0.2, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.03, 0.02 };
    const idx = all_idx[0..@intCast(TOPK)].*;
    const scf = all_scf[0..@intCast(TOPK)].*;
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const ours = (try decode(s, x, g.b, u.b, d.b, null, null, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(ours);
    // The shipped per-slot kernels on the same inputs.
    const act = (try gather_qmv_vars.gatherQmvGateUp(s, x, g.b.w, g.b.s, g.b.b, u.b.w, u.b.s, u.b.b, inds, bits, group_size, .affine, 0)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(act);
    const stock = (try down_reduce_vars.gatherQmvDownReduce(s, act, d.b.w, d.b.s, d.b.b, inds, scores, bits, group_size, .affine)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);

    // f32 truth over the dequantized experts.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const gd = try readF32(g.deq, s);
    defer testing.allocator.free(gd);
    const ud = try readF32(u.deq, s);
    defer testing.allocator.free(ud);
    const dd = try readF32(d.deq, s);
    defer testing.allocator.free(dd);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const act_e = try testing.allocator.alloc(f64, @intCast(I));
    defer testing.allocator.free(act_e);
    for (idx, scf) |e, w| {
        for (0..@intCast(I)) |n| {
            var gs: f64 = 0;
            var us: f64 = 0;
            for (0..@intCast(H)) |k| {
                const base = (e * @as(usize, @intCast(I)) + n) * @as(usize, @intCast(H)) + k;
                gs += @as(f64, gd[base]) * xh[k];
                us += @as(f64, ud[base]) * xh[k];
            }
            act_e[n] = gs / (1.0 + @exp(-gs)) * us;
        }
        for (0..@intCast(H)) |h| {
            var acc: f64 = 0;
            for (0..@intCast(I)) |n| acc += @as(f64, dd[(e * @as(usize, @intCast(H)) + h) * @as(usize, @intCast(I)) + n]) * act_e[n];
            truth[h] += w * acc;
        }
    }
    const ho = try readF32(ours, s);
    defer testing.allocator.free(ho);
    const hs = try readF32(stock, s);
    defer testing.allocator.free(hs);
    var se_o: f64 = 0;
    var se_s: f64 = 0;
    for (ho, hs, truth) |o, st, tr| {
        try testing.expect(std.math.isFinite(o));
        se_o += (o - tr) * (o - tr);
        se_s += (st - tr) * (st - tr);
    }
    const rms_o = @sqrt(se_o / @as(f64, @floatFromInt(H)));
    const rms_s = @sqrt(se_s / @as(f64, @floatFromInt(H)));
    testing.expect(rms_o <= rms_s * 1.15 + 1e-6) catch |e| {
        std.debug.print("\n[moe-a4] ours_rms={e:.4} per-slot_rms={e:.4}\n", .{ rms_o, rms_s });
        return e;
    };

    // The shared-expert epilogue is the chain's own rounding: sigmoid, product and sum each in bf16.
    const sd = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(sd);
    const logit = try randBf16(rnd, &.{1}, 4.0, s);
    defer _ = mlx.mlx_array_free(logit);
    const joined = (try decode(s, x, g.b, u.b, d.b, null, .{ .down = sd, .logit = logit }, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(joined);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, logit, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, sig, sd, s));
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_add(&want, ours, gated, s));
    const hj = try readF32(joined, s);
    defer testing.allocator.free(hj);
    const hw = try readF32(want, s);
    defer testing.allocator.free(hw);
    try testing.expectEqualSlices(f32, hw, hj);

    // The views production binds: one expert wide, the banks' own buffers, the same bits out.
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(testing.allocator);
    }
    const views = (try bindViews(g.b, u.b, d.b, &owned, testing.allocator, s)) orelse return error.NoViews;
    for (owned.items) |a| try mlx.check(mlx.mlx_array_eval(a));
    inline for (.{ .{ views.gate, g.b }, .{ views.up, u.b }, .{ views.down, d.b } }) |pair| {
        inline for (.{ "w", "s", "b" }) |f| {
            const v = @field(pair[0], f);
            const bank = @field(pair[1], f);
            try testing.expectEqual(mlx.mlx_array_size(bank) / @as(usize, @intCast(E)), mlx.mlx_array_size(v));
            try testing.expectEqual(@intFromPtr(mlx.mlx_array_data_uint32(bank)), @intFromPtr(mlx.mlx_array_data_uint32(v)));
        }
    }
    const viewed = (try decode(s, x, g.b, u.b, d.b, views, null, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(viewed);
    const hv = try readF32(viewed, s);
    defer testing.allocator.free(hv);
    try testing.expectEqualSlices(f32, ho, hv);
}

test "moe affine-4 decode: an ungated shared expert folded into both kernels is no worse than the separate chain against the f32 truth (Flint, Kolibri-1, Hunyuan 3 geometries)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try ungatedFoldCase(4, 2048, 512, 1024, 6);
    try ungatedFoldCase(4, 2560, 512, 512, 6);
    try ungatedFoldCase(4, 4096, 1536, 1536, 8);
    try ungatedFoldCase(3, 2048, 512, 1024, 6);
}

fn ungatedFoldCase(comptime bits: c_int, comptime H: c_int, comptime I: c_int, comptime SI: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const xfm = @import("../mlp/fused_activations.zig");
    var prng = std.Random.DefaultPrng.init(0xF117 + @as(u64, @intCast(H + bits)));
    const rnd = prng.random();
    const E: c_int = TOPK + 2;
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var banks: [3]Q = undefined;
    var shared: [3]Q = undefined;
    for (&banks, [_][3]c_int{ .{ E, I, H }, .{ E, I, H }, .{ E, H, I } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, bits, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    for (&shared, [_][2]c_int{ .{ SI, H }, .{ SI, H }, .{ H, SI } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, bits, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    defer for (banks ++ shared) |bk| {
        freeBank(bk.b);
        _ = mlx.mlx_array_free(bk.deq);
    };
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    // The top-k experts, out of order, and scores summing to 1.
    var idx: [TOPK]u32 = undefined;
    var scf: [TOPK]f32 = undefined;
    for (&idx, &scf, 0..) |*e, *w, i| {
        e.* = @intCast((i * 3 + 1) % @as(usize, @intCast(E)));
        w.* = @as(f32, @floatFromInt(TOPK - i)) / @as(f32, @floatFromInt(TOPK * (TOPK + 1) / 2));
    }
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const folded = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, .{ .gate = shared[0].b, .up = shared[1].b, .down = shared[2].b }, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(folded);
    // Today's arm: the routed kernels, then the shared expert as MLX's quantized matmuls in bf16.
    const routed = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(routed);
    var gu: [2]mlx.mlx_array = undefined;
    for (&gu, shared[0..2]) |*o, bk| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(o, x, bk.b.w, bk.b.s, bk.b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(bits), "affine", s));
    }
    defer for (gu) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gu[0], s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, gu[0], sig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, gu[1], s));
    var sdown = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sdown);
    try mlx.check(mlx.mlx_quantized_matmul(&sdown, act, shared[2].b.w, shared[2].b.s, shared[2].b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(bits), "affine", s));
    var chain = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_add(&chain, routed, sdown, s));

    // f32 truth over the dequantized weights: routed experts weighted by score, plus the shared one.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const Mlp = struct {
        fn add(out: []f64, xv: []const f32, g: []const f32, u: []const f32, d: []const f32, e: usize, n_in: usize, n_mid: usize, w: f64) !void {
            const a = try testing.allocator.alloc(f64, n_mid);
            defer testing.allocator.free(a);
            for (0..n_mid) |n| {
                var gs: f64 = 0;
                var us: f64 = 0;
                const base = (e * n_mid + n) * n_in;
                for (0..n_in) |k| {
                    gs += @as(f64, g[base + k]) * xv[k];
                    us += @as(f64, u[base + k]) * xv[k];
                }
                a[n] = gs / (1.0 + @exp(-gs)) * us;
            }
            for (0..n_in) |h| {
                var acc: f64 = 0;
                for (0..n_mid) |n| acc += @as(f64, d[(e * n_in + h) * n_mid + n]) * a[n];
                out[h] += w * acc;
            }
        }
    };
    var deq: [6][]f32 = undefined;
    for (&deq, banks ++ shared) |*o, bk| o.* = try readF32(bk.deq, s);
    defer for (deq) |d| testing.allocator.free(d);
    for (idx, scf) |e, w| try Mlp.add(truth, xh, deq[0], deq[1], deq[2], e, @intCast(H), @intCast(I), w);
    try Mlp.add(truth, xh, deq[3], deq[4], deq[5], 0, @intCast(H), @intCast(SI), 1.0);

    const hf = try readF32(folded, s);
    defer testing.allocator.free(hf);
    const hc = try readF32(chain, s);
    defer testing.allocator.free(hc);
    var se_f: f64 = 0;
    var se_c: f64 = 0;
    for (hf, hc, truth) |f, c, t| {
        try testing.expect(std.math.isFinite(f));
        se_f += (f - t) * (f - t);
        se_c += (c - t) * (c - t);
    }
    const rms_f = @sqrt(se_f / @as(f64, @floatFromInt(H)));
    const rms_c = @sqrt(se_c / @as(f64, @floatFromInt(H)));
    std.debug.print("\n[moe-a4 ungated shared] H={d} I={d} SI={d}: folded_rms={e:.4} chain_rms={e:.4}\n", .{ H, I, SI, rms_f, rms_c });
    try testing.expect(rms_f <= rms_c * 1.15 + 1e-6);
}

test "moe affine-4 decode: declines mismatched bit-widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xA4DC);
    const rnd = prng.random();
    const H: c_int = 128;
    const I: c_int = 64;
    const E: c_int = 4;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const swg = try randBf16(rnd, &.{ I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(swg);
    const swd = try randBf16(rnd, &.{ H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(swd);

    const specs = [9]struct { w: mlx.mlx_array, bits: c_int }{
        .{ .w = gw, .bits = 2 },
        .{ .w = dw, .bits = 2 },
        .{ .w = gw, .bits = 8 },
        .{ .w = dw, .bits = 8 },
        .{ .w = gw, .bits = 3 },
        .{ .w = dw, .bits = 3 },
        .{ .w = dw, .bits = 4 },
        .{ .w = swg, .bits = 4 },
        .{ .w = swd, .bits = 4 },
    };
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var qb: [9]Q = undefined;
    for (&qb, specs) |*q, sp| {
        const r = try quant(sp.w, sp.bits, s);
        q.* = .{ .b = r.b, .deq = r.deq };
    }
    defer for (qb) |q| {
        freeBank(q.b);
        _ = mlx.mlx_array_free(q.deq);
    };

    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const idx = [2]u32{ 0, 2 };
    const scf = [2]f32{ 0.6, 0.4 };
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    // Positive control: 3/3/3 at the same geometry succeeds.
    const ok3 = (try decode(s, x, qb[4].b, qb[4].b, qb[5].b, null, null, null, inds, scores, sigtab, 64)) orelse return error.DecodeDeclined;
    defer _ = mlx.mlx_array_free(ok3);
    // 2-bit gate+up with an 8-bit down declines.
    try testing.expect((try decode(s, x, qb[0].b, qb[0].b, qb[3].b, null, null, null, inds, scores, sigtab, 64)) == null);
    // Mismatched gate/up (3-bit) vs down (4-bit) declines.
    try testing.expect((try decode(s, x, qb[4].b, qb[4].b, qb[6].b, null, null, null, inds, scores, sigtab, 64)) == null);
    // 3-bit routed with 4-bit ungated shared declines.
    try testing.expect((try decode(s, x, qb[4].b, qb[4].b, qb[5].b, null, null, .{ .gate = qb[7].b, .up = qb[7].b, .down = qb[8].b }, inds, scores, sigtab, 64)) == null);
}

fn randDtype(rnd: std.Random, shape: []const c_int, scale: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0 * scale;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    return out;
}

fn decodeRowsCase(comptime bits: c_int, comptime gs: u32, comptime dt: mlx.mlx_dtype, comptime R: c_int) !void {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xA4F0B3 + @as(u64, @intCast(bits)) * 17 + gs + @as(u64, @intCast(R)) * 31);
    const rnd = prng.random();
    const H: c_int = 128;
    const I: c_int = 128;
    const E: c_int = 6;
    const TOPK: c_int = 3;

    const gw = try randDtype(rnd, &.{ E, I, H }, 0.05, dt, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randDtype(rnd, &.{ E, I, H }, 0.05, dt, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randDtype(rnd, &.{ E, H, I }, 0.05, dt, s);
    defer _ = mlx.mlx_array_free(dw);
    const gq = try quantGs(gw, bits, @intCast(gs), s);
    defer {
        freeBank(gq.b);
        _ = mlx.mlx_array_free(gq.deq);
    }
    const uq = try quantGs(uw, bits, @intCast(gs), s);
    defer {
        freeBank(uq.b);
        _ = mlx.mlx_array_free(uq.deq);
    }
    const dq = try quantGs(dw, bits, @intCast(gs), s);
    defer {
        freeBank(dq.b);
        _ = mlx.mlx_array_free(dq.deq);
    }

    const x = try randDtype(rnd, &.{ R, H }, 1.0, dt, s);
    defer _ = mlx.mlx_array_free(x);
    const sdown = try randDtype(rnd, &.{ R, H }, 0.5, dt, s);
    defer _ = mlx.mlx_array_free(sdown);
    const glog = try randDtype(rnd, &.{R}, 2.0, dt, s);
    defer _ = mlx.mlx_array_free(glog);
    var idx_buf: [8 * TOPK]u32 = undefined;
    for (0..@intCast(R * TOPK)) |k| idx_buf[k] = @intCast((k * 5 + 1) % @as(usize, @intCast(E)));
    const inds = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{ R, TOPK }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scores = try randDtype(rnd, &.{ R, TOPK }, 1.0, dt, s);
    defer _ = mlx.mlx_array_free(scores);
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, dt, std.heap.c_allocator);

    for ([_]bool{ false, true }) |with_shared| {
        const sh: ?Shared = if (with_shared) .{ .down = sdown, .logit = glog } else null;
        const multi = (try decodeRows(s, x, gq.b, uq.b, dq.b, null, sh, inds, scores, sigtab, gs)) orelse return error.DecodeDeclined;
        defer _ = mlx.mlx_array_free(multi);
        try testing.expectEqualSlices(c_int, &.{ R, H }, mlx.getShape(multi));
        const mf = try readF32(multi, s);
        defer testing.allocator.free(mf);
        for (0..@intCast(R)) |r| {
            const rc: c_int = @intCast(r);
            const r_idx = mlx.mlx_array_new_int(rc);
            defer _ = mlx.mlx_array_free(r_idx);
            var x1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1);
            try mlx.check(mlx.mlx_take_axis(&x1, x, r_idx, 0, s));
            var ind1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ind1);
            try mlx.check(mlx.mlx_take_axis(&ind1, inds, r_idx, 0, s));
            var s1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(s1);
            try mlx.check(mlx.mlx_take_axis(&s1, scores, r_idx, 0, s));
            var sdr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sdr);
            var glr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(glr);
            const rsh: ?Shared = if (with_shared) blk: {
                try mlx.check(mlx.mlx_take_axis(&sdr, sdown, r_idx, 0, s));
                const g_idx = mlx.mlx_array_new_data(&[_]i32{rc}, &[_]c_int{1}, 1, .int32);
                defer _ = mlx.mlx_array_free(g_idx);
                try mlx.check(mlx.mlx_take_axis(&glr, glog, g_idx, 0, s));
                break :blk .{ .down = sdr, .logit = glr };
            } else null;
            const solo = (try decode(s, x1, gq.b, uq.b, dq.b, null, rsh, null, ind1, s1, sigtab, gs)) orelse return error.DecodeDeclined;
            defer _ = mlx.mlx_array_free(solo);
            try testing.expectEqualSlices(c_int, &.{H}, mlx.getShape(solo));
            const sf = try readF32(solo, s);
            defer testing.allocator.free(sf);
            try testing.expectEqualSlices(f32, sf, mf[r * @as(usize, @intCast(H)) ..][0..@intCast(H)]);
        }
    }
}

test "moe_affine4.decodeRows matches solo decode bit-for-bit across widths, dtypes, group sizes, and R=1/4" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try decodeRowsCase(4, 64, .bfloat16, 1);
    try decodeRowsCase(4, 64, .bfloat16, 4);
    try decodeRowsCase(4, 32, .float16, 3);
    try decodeRowsCase(4, 128, .bfloat16, 2);
    inline for (.{ 2, 3, 5, 6, 8 }) |bits| try decodeRowsCase(bits, 64, .bfloat16, 3);
}

test "moe_affine4 validates bounds: 2D decode decline, R=0/9, topk=0, mismatched group size and sigtab" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xA4B00D);
    const rnd = prng.random();
    const H: c_int = 128;
    const I: c_int = 64;
    const E: c_int = 4;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const gq = try quantGs(gw, 4, 64, s);
    defer {
        freeBank(gq.b);
        _ = mlx.mlx_array_free(gq.deq);
    }
    const dq = try quantGs(dw, 4, 64, s);
    defer {
        freeBank(dq.b);
        _ = mlx.mlx_array_free(dq.deq);
    }
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const x2_1 = try randBf16(rnd, &.{ 1, H }, 1.0, s);
    defer _ = mlx.mlx_array_free(x2_1);
    const x2_9 = try randBf16(rnd, &.{ 9, H }, 1.0, s);
    defer _ = mlx.mlx_array_free(x2_9);
    const ind1 = mlx.mlx_array_new_data(&[_]u32{ 0, 1 }, &[_]c_int{ 1, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ind1);
    const sc1 = try randBf16(rnd, &.{ 1, 2 }, 1.0, s);
    defer _ = mlx.mlx_array_free(sc1);
    const ind9_data: [18]u32 = @splat(0);
    const ind9 = mlx.mlx_array_new_data(&ind9_data, &[_]c_int{ 9, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ind9);
    const sc9 = try randBf16(rnd, &.{ 9, 2 }, 1.0, s);
    defer _ = mlx.mlx_array_free(sc9);
    var ind0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ind0);
    try mlx.check(mlx.mlx_zeros(&ind0, &[_]c_int{ 1, 0 }, 2, .uint32, s));
    var sc0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc0);
    try mlx.check(mlx.mlx_zeros(&sc0, &[_]c_int{ 1, 0 }, 2, .bfloat16, s));
    var bad_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_sig);
    try mlx.check(mlx.mlx_zeros(&bad_sig, &[_]c_int{16}, 1, .bfloat16, s));

    // decode() rejects 2D [1, H] input.
    try testing.expect((try decode(s, x2_1, gq.b, gq.b, dq.b, null, null, null, ind1, sc1, sigtab, 64)) == null);
    // decodeRows() rejects R=9, topk=0, wrong group_size (32 vs quantized 64), and short sigtab.
    try testing.expect((try decodeRows(s, x2_9, gq.b, gq.b, dq.b, null, null, ind9, sc9, sigtab, 64)) == null);
    try testing.expect((try decodeRows(s, x2_1, gq.b, gq.b, dq.b, null, null, ind0, sc0, sigtab, 64)) == null);
    try testing.expect((try decodeRows(s, x2_1, gq.b, gq.b, dq.b, null, null, ind1, sc1, sigtab, 32)) == null);
    try testing.expect((try decodeRows(s, x2_1, gq.b, gq.b, dq.b, null, null, ind1, sc1, bad_sig, 64)) == null);
}

test "downRedKl selects KL=8 for non-512-aligned 128-multiple inter off NAX" {
    try testing.expectEqual(@as(c_int, 8), downRedKl(640, 2560, 640, false));
    try testing.expectEqual(@as(c_int, 8), downRedKl(640, 2560, 0, false));
    try testing.expectEqual(@as(c_int, 32), downRedKl(640, 2560, 640, true));
    try testing.expectEqual(@as(c_int, 32), downRedKl(512, 2560, 512, false));
    try testing.expectEqual(@as(c_int, 32), downRedKl(640, 2560, 64, false));
    try testing.expectEqual(@as(c_int, 32), downRedKl(640, 16, 0, false));
}

fn fusedSharedCase(comptime r_bits: c_int, comptime sh_bits: c_int, comptime gs: u32, comptime dt: mlx.mlx_dtype, comptime H: c_int, comptime I: c_int, comptime SI: c_int, comptime R: c_int, comptime gated: bool) !void {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xF5ED + @as(u64, @intCast(r_bits * 7 + sh_bits * 13 + R * 31 + H)));
    const rnd = prng.random();
    const E: c_int = 8;
    const TOPK: c_int = 4;
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var banks: [3]Q = undefined;
    var sh_banks: [3]Q = undefined;
    for (&banks, [_][3]c_int{ .{ E, I, H }, .{ E, I, H }, .{ E, H, I } }) |*bk, sh| {
        const w = try randDtype(rnd, &sh, 0.05, dt, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quantGs(w, r_bits, @intCast(gs), s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    for (&sh_banks, [_][2]c_int{ .{ SI, H }, .{ SI, H }, .{ H, SI } }) |*bk, sh| {
        const w = try randDtype(rnd, &sh, 0.05, dt, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quantGs(w, sh_bits, @intCast(gs), s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    defer for (banks ++ sh_banks) |bk| {
        freeBank(bk.b);
        _ = mlx.mlx_array_free(bk.deq);
    };

    const x_shape: []const c_int = if (R == 1) &.{H} else &.{ R, H };
    const k_shape: []const c_int = if (R == 1) &.{TOPK} else &.{ R, TOPK };
    const x = try randDtype(rnd, x_shape, 1.0, dt, s);
    defer _ = mlx.mlx_array_free(x);
    var idx_buf: [8 * TOPK]u32 = undefined;
    for (0..@intCast(R * TOPK)) |k| idx_buf[k] = @intCast((k * 3 + 1) % @as(usize, @intCast(E)));
    const inds = mlx.mlx_array_new_data(&idx_buf, k_shape.ptr, @intCast(k_shape.len), .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scores = try randDtype(rnd, k_shape, 0.4, dt, s);
    defer _ = mlx.mlx_array_free(scores);
    const glog = try randDtype(rnd, &.{R}, 2.0, dt, s);
    defer _ = mlx.mlx_array_free(glog);
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, dt, std.heap.c_allocator);

    const fs: FusedShared = .{
        .gate = sh_banks[0].b,
        .up = sh_banks[1].b,
        .down = sh_banks[2].b,
        .group_size = gs,
        .logit = if (gated) glog else null,
    };
    const fused = (try decodeFused(s, x, banks[0].b, banks[1].b, banks[2].b, null, fs, inds, scores, sigtab, gs)) orelse return error.DecodeDeclined;
    defer _ = mlx.mlx_array_free(fused);

    // Reference chain: routed decode + MLX quantized_matmul shared expert + optional sigmoid gate.
    const routed = if (R == 1)
        (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, inds, scores, sigtab, gs)) orelse return error.DecodeDeclined
    else
        (try decodeRows(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, inds, scores, sigtab, gs)) orelse return error.DecodeDeclined;
    defer _ = mlx.mlx_array_free(routed);

    var sg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg);
    try mlx.check(mlx.mlx_quantized_matmul(&sg, x, sh_banks[0].b.w, sh_banks[0].b.s, sh_banks[0].b.b, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(sh_bits), "affine", s));
    var su = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(su);
    try mlx.check(mlx.mlx_quantized_matmul(&su, x, sh_banks[1].b.w, sh_banks[1].b.s, sh_banks[1].b.b, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(sh_bits), "affine", s));
    var ssig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssig);
    try mlx.check(mlx.mlx_sigmoid(&ssig, sg, s));
    var ssilu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssilu);
    try mlx.check(mlx.mlx_multiply(&ssilu, sg, ssig, s));
    var sact = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sact);
    try mlx.check(mlx.mlx_multiply(&sact, ssilu, su, s));
    var sdown = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sdown);
    try mlx.check(mlx.mlx_quantized_matmul(&sdown, sact, sh_banks[2].b.w, sh_banks[2].b.s, sh_banks[2].b.b, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(sh_bits), "affine", s));
    var sh_term = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh_term);
    if (gated) {
        var gl_sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gl_sig);
        try mlx.check(mlx.mlx_sigmoid(&gl_sig, glog, s));
        var gl_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gl_b);
        if (R == 1) {
            try mlx.check(mlx.mlx_array_set(&gl_b, gl_sig));
        } else {
            try mlx.check(mlx.mlx_reshape(&gl_b, gl_sig, &.{ R, 1 }, 2, s));
        }
        try mlx.check(mlx.mlx_multiply(&sh_term, gl_b, sdown, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&sh_term, sdown));
    }
    var chain = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_add(&chain, routed, sh_term, s));

    // f64 truth over dequantized weights.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const sch = try readF32(scores, s);
    defer testing.allocator.free(sch);
    const glh = try readF32(glog, s);
    defer testing.allocator.free(glh);
    var deq: [6][]f32 = undefined;
    for (&deq, banks ++ sh_banks) |*o, bk| o.* = try readF32(bk.deq, s);
    defer for (deq) |d| testing.allocator.free(d);
    const truth = try testing.allocator.alloc(f64, @intCast(R * H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const act_e = try testing.allocator.alloc(f64, @intCast(@max(I, SI)));
    defer testing.allocator.free(act_e);
    for (0..@intCast(R)) |r| {
        const xr = xh[r * @as(usize, @intCast(H)) ..][0..@intCast(H)];
        const out_r = truth[r * @as(usize, @intCast(H)) ..][0..@intCast(H)];
        for (0..@intCast(TOPK)) |k| {
            const e: usize = idx_buf[r * @as(usize, @intCast(TOPK)) + k];
            const w: f64 = sch[r * @as(usize, @intCast(TOPK)) + k];
            for (0..@intCast(I)) |n| {
                var gs_v: f64 = 0;
                var us_v: f64 = 0;
                const base = (e * @as(usize, @intCast(I)) + n) * @as(usize, @intCast(H));
                for (0..@intCast(H)) |j| {
                    gs_v += @as(f64, deq[0][base + j]) * xr[j];
                    us_v += @as(f64, deq[1][base + j]) * xr[j];
                }
                act_e[n] = gs_v / (1.0 + @exp(-gs_v)) * us_v;
            }
            for (0..@intCast(H)) |h| {
                var acc: f64 = 0;
                const base = (e * @as(usize, @intCast(H)) + h) * @as(usize, @intCast(I));
                for (0..@intCast(I)) |n| acc += @as(f64, deq[2][base + n]) * act_e[n];
                out_r[h] += w * acc;
            }
        }
        const sh_w: f64 = if (gated) 1.0 / (1.0 + @exp(-@as(f64, glh[r]))) else 1.0;
        for (0..@intCast(SI)) |n| {
            var gs_v: f64 = 0;
            var us_v: f64 = 0;
            const base = n * @as(usize, @intCast(H));
            for (0..@intCast(H)) |j| {
                gs_v += @as(f64, deq[3][base + j]) * xr[j];
                us_v += @as(f64, deq[4][base + j]) * xr[j];
            }
            act_e[n] = gs_v / (1.0 + @exp(-gs_v)) * us_v;
        }
        for (0..@intCast(H)) |h| {
            var acc: f64 = 0;
            const base = h * @as(usize, @intCast(SI));
            for (0..@intCast(SI)) |n| acc += @as(f64, deq[5][base + n]) * act_e[n];
            out_r[h] += sh_w * acc;
        }
    }

    const hf = try readF32(fused, s);
    defer testing.allocator.free(hf);
    const hc = try readF32(chain, s);
    defer testing.allocator.free(hc);
    var se_f: f64 = 0;
    var se_c: f64 = 0;
    for (hf, hc, truth) |f, c, t| {
        try testing.expect(std.math.isFinite(f));
        se_f += (f - t) * (f - t);
        se_c += (c - t) * (c - t);
    }
    const rms_f = @sqrt(se_f / @as(f64, @floatFromInt(R * H)));
    const rms_c = @sqrt(se_c / @as(f64, @floatFromInt(R * H)));
    try testing.expect(rms_f <= rms_c * 1.15 + 1e-5);
}

test "moe_affine4.decodeFused: 4-bit routed + 8-bit gated shared (Flash Next I=640 KL=8, R=1 and R=4, bf16 and fp16)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    downred_kl_override = 8;
    defer downred_kl_override = null;
    try fusedSharedCase(4, 8, 64, .bfloat16, 256, 640, 640, 1, true);
    try fusedSharedCase(4, 8, 64, .bfloat16, 256, 640, 640, 4, true);
    try fusedSharedCase(4, 8, 64, .float16, 256, 640, 640, 3, true);
    try fusedSharedCase(4, 4, 64, .bfloat16, 256, 384, 768, 2, false);
}
