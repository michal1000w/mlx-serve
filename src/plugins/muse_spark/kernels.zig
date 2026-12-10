//! Muse Spark custom Metal kernel wrappers with full ShapeKey config caches and pure-MLX CPU fallbacks.
//! All kernel handles and config caches follow `scripts/unit_globals_ok.txt` naming (`*_kernel`, `*_cfgs`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../mlx/kernel_cache.zig").KernelCfgCache;
const moe_affine4 = @import("../../sdk/blocks/moe/moe_affine4.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Graph = ops.Graph;

pub const QK_NORM_ROPE_SOURCE = kernelSource("plugins/muse_spark/kernels/qk_norm_rope.metal");
pub const RMS_NORM_SIGMOID_GATE_SOURCE = kernelSource("plugins/muse_spark/kernels/rms_norm_sigmoid_gate.metal");
pub const PRE_NORM_SOURCE = kernelSource("plugins/muse_spark/kernels/pre_norm.metal");
pub const NORM_ADD_NORM_SOURCE = kernelSource("plugins/muse_spark/kernels/norm_add_norm.metal");
pub const EXPERT_ROUTING_SOURCE = kernelSource("plugins/muse_spark/kernels/expert_routing.metal");
pub const POST_EXPERT_COMBINE_SOURCE = kernelSource("plugins/muse_spark/kernels/post_expert_norm_combine.metal");
pub const MOE_DECODE_HEADER = moe_affine4.DOT16 ++ kernelSource("plugins/muse_spark/kernels/moe_decode_header.metal");
pub const MOE_GATEUP_SOURCE = kernelSource("plugins/muse_spark/kernels/moe_gateup.metal");
pub const MOE_DOWN_SOURCE = kernelSource("plugins/muse_spark/kernels/moe_down.metal");

pub const MOE_ROWS: c_int = 2;
pub const MOE_SGS: c_int = 4;

/// 2 simdgroups/TG (64 threads) for the 32-weight aligned 3-bit path (`K % 1024 == 0 && GS % 32 == 0`), 4 otherwise.
pub fn moeSgs(bits: u32, gs: u32, k_dim: c_int) c_int {
    return if (bits == 3 and gs >= 32 and gs % 32 == 0 and k_dim >= 1024 and @rem(k_dim, 1024) == 0) 2 else MOE_SGS;
}

fn gpuMetalOk(s: Stream) bool {
    return mlx.streamIsGpu(s) and !mlx.cudaAvailable() and mlx.metalKernelsAvailable();
}

/// Threadgroup width for row reductions (`pre_norm`, `norm_add_norm`, `post_expert_norm_combine`), capped at 512 for M1/M2 headroom.
pub fn rowThreads(dim: c_int) c_int {
    const raw = @divTrunc(@divTrunc(dim, 8), 32) * 32;
    return std.math.clamp(raw, @as(c_int, 32), @as(c_int, 512));
}

fn compileKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
    ensure_row_contiguous: bool,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, ensure_row_contiguous, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

// ── 1. QK-Norm + Q-scale + Traditional RoPE + V extract ──

var qk_norm_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
const QkCfgKey = struct { b: c_int, s: c_int, hq: c_int, hk: c_int, d: c_int, use_rope: bool, off_stride: bool, dt: mlx.mlx_dtype };
var qk_norm_rope_cfgs = KernelCfgCache(QkCfgKey, 1, 32){};

pub fn qkNormRopeV(
    s: Stream,
    qkvg: Array,
    hq: c_int,
    hk: c_int,
    d: c_int,
    q_scale: f32,
    eps: f32,
    use_rope: bool,
    rope_theta: f32,
    offsets: Array,
) !?[3]Array {
    if (!gpuMetalOk(s)) return null;
    const dt = mlx.mlx_array_dtype(qkvg);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (hq <= 0 or hk <= 0 or d <= 0 or @rem(d, 2) != 0) return null;
    const sh = mlx.getShape(qkvg);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] != 2 * (hq + hk) * d) return null;
    const b_dim = sh[0];
    const s_dim = sh[1];
    if (use_rope and (mlx.mlx_array_size(offsets) < 1 or mlx.mlx_array_dtype(offsets) != .int32)) return null;
    const off_stride = mlx.mlx_array_size(offsets) > 1;
    if (off_stride and mlx.mlx_array_size(offsets) != @as(usize, @intCast(b_dim))) return null;

    const k = try compileKernel(
        &qk_norm_rope_kernel,
        "msv_muse_qk_norm_rope",
        &.{ "qkvg", "params", "scale", "eps", "offset", "log2_base" },
        &.{ "q_out", "k_out", "v_out" },
        QK_NORM_ROPE_SOURCE,
        "",
        true,
    );
    const key = QkCfgKey{ .b = b_dim, .s = s_dim, .hq = hq, .hk = hk, .d = d, .use_rope = use_rope, .off_stride = off_stride, .dt = dt };
    const cfg = if (qk_norm_rope_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, hq, s_dim, d }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, hk, s_dim, d }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, hk, s_dim, d }, 4, dt));
        const total_threads: c_int = b_dim * s_dim * (hq + 2 * hk) * 32;
        const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), total_threads));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HQ", hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HK", hk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "USE_ROPE", if (use_rope) 1 else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OFFSET_STRIDE", if (off_stride) 1 else 0));
        qk_norm_rope_cfgs.put(key, .{c});
        break :blk c;
    };

    const pdata = [_]i32{ b_dim, s_dim };
    const params = mlx.mlx_array_new_data(&pdata, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const sc = mlx.mlx_array_new_float(q_scale);
    defer _ = mlx.mlx_array_free(sc);
    const ep = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(ep);
    const l2b = mlx.mlx_array_new_float(if (use_rope and rope_theta > 0) @log2(rope_theta) else 0.0);
    defer _ = mlx.mlx_array_free(l2b);

    const ins = [_]Array{ qkvg, params, sc, ep, offsets, l2b };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));

    var q_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_out);
    var k_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_out);
    var v_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_out);
    try mlx.check(mlx.mlx_vector_array_get(&q_out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&k_out, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v_out, ov, 2));
    return .{ q_out, k_out, v_out };
}

// ── 2. Per-head RMSNorm * sigmoid(gate) ──

var rms_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
const RmsGateCfgKey = struct { b: c_int, h: c_int, l: c_int, d: c_int, dt: mlx.mlx_dtype };
var rms_gate_cfgs = KernelCfgCache(RmsGateCfgKey, 1, 32){};

pub fn rmsNormSigmoidGate(
    s: Stream,
    x: Array,
    qkvg: Array,
    gate_offset: c_int,
    eps: f32,
) !?Array {
    if (!gpuMetalOk(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(qkvg) != dt) return null;
    const xsh = mlx.getShape(x);
    const qsh = mlx.getShape(qkvg);
    if (xsh.len != 4 or qsh.len != 3) return null;
    const b_dim = xsh[0];
    const h_dim = xsh[1];
    const l_dim = xsh[2];
    const d_dim = xsh[3];
    if (b_dim <= 0 or h_dim <= 0 or l_dim <= 0 or d_dim <= 0 or gate_offset < 0) return null;
    if (qsh[0] != b_dim or qsh[1] != l_dim or gate_offset + h_dim * d_dim > qsh[2]) return null;

    var qkvg_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkvg_c);
    try mlx.check(mlx.mlx_contiguous(&qkvg_c, qkvg, false, s));

    const k = try compileKernel(
        &rms_gate_kernel,
        "msv_muse_rms_norm_sigmoid_gate",
        &.{ "x", "qkvg", "params", "eps" },
        &.{"out"},
        RMS_NORM_SIGMOID_GATE_SOURCE,
        "",
        false,
    );
    const key = RmsGateCfgKey{ .b = b_dim, .h = h_dim, .l = l_dim, .d = d_dim, .dt = dt };
    const cfg = if (rms_gate_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, l_dim, h_dim * d_dim }, 3, dt));
        const total_threads: c_int = b_dim * l_dim * h_dim * 32;
        const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), total_threads));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d_dim));
        rms_gate_cfgs.put(key, .{c});
        break :blk c;
    };

    const pdata = [_]i32{ qsh[2], gate_offset };
    const params = mlx.mlx_array_new_data(&pdata, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const ep = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(ep);

    const ins = [_]Array{ x, qkvg_c, params, ep };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── 3. Streaming pre_norm & norm_add_norm over FP32 residual stream ──

var pre_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
const PreNormCfgKey = struct { b: c_int, s: c_int, d: c_int, dt: mlx.mlx_dtype };
var pre_norm_cfgs = KernelCfgCache(PreNormCfgKey, 1, 32){};

pub fn preNorm(s: Stream, stream_f32: Array, pre_w: Array, pre_eps: f32, out_dt: mlx.mlx_dtype) !?Array {
    if (!gpuMetalOk(s)) return null;
    if (out_dt != .bfloat16 and out_dt != .float16) return null;
    if (mlx.mlx_array_dtype(stream_f32) != .float32) return null;
    const sh = mlx.getShape(stream_f32);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return null;
    const b_dim = sh[0];
    const s_dim = sh[1];
    const d_dim = sh[2];
    if (mlx.mlx_array_dtype(pre_w) != out_dt or mlx.mlx_array_size(pre_w) != @as(usize, @intCast(d_dim))) return null;

    const k = try compileKernel(
        &pre_norm_kernel,
        "msv_muse_pre_norm",
        &.{ "stream", "pre_w", "pre_eps" },
        &.{"normed"},
        PRE_NORM_SOURCE,
        "",
        true,
    );
    const key = PreNormCfgKey{ .b = b_dim, .s = s_dim, .d = d_dim, .dt = out_dt };
    const cfg = if (pre_norm_cfgs.get(key)) |hit| hit[0] else blk: {
        const tg = rowThreads(d_dim);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, s_dim, d_dim }, 3, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, b_dim * s_dim * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", tg));
        pre_norm_cfgs.put(key, .{c});
        break :blk c;
    };

    const ep = mlx.mlx_array_new_float(pre_eps);
    defer _ = mlx.mlx_array_free(ep);
    const ins = [_]Array{ stream_f32, pre_w, ep };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

var norm_add_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
const NanCfgKey = struct { b: c_int, s: c_int, d: c_int, post_scale: bool, dt: mlx.mlx_dtype };
var norm_add_norm_cfgs = KernelCfgCache(NanCfgKey, 1, 32){};

pub fn normAddNorm(
    s: Stream,
    branch: Array,
    stream_f32: Array,
    alpha: Array,
    beta: Array,
    post_w: ?Array,
    post_eps: f32,
    pre_w: Array,
    pre_eps: f32,
) !?[2]Array {
    if (!gpuMetalOk(s)) return null;
    const dt = mlx.mlx_array_dtype(branch);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(stream_f32) != .float32) return null;
    const sh = mlx.getShape(branch);
    const ssh = mlx.getShape(stream_f32);
    if (sh.len != 3 or ssh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return null;
    if (ssh[0] != sh[0] or ssh[1] != sh[1] or ssh[2] != sh[2]) return null;
    const b_dim = sh[0];
    const s_dim = sh[1];
    const d_dim = sh[2];
    const d_u: usize = @intCast(d_dim);
    if (mlx.mlx_array_dtype(alpha) != .float32 or mlx.mlx_array_dtype(beta) != .float32) return null;
    if (mlx.mlx_array_size(alpha) != d_u or mlx.mlx_array_size(beta) != d_u) return null;
    if (mlx.mlx_array_dtype(pre_w) != dt or mlx.mlx_array_size(pre_w) != d_u) return null;
    if (post_w) |pw| if (mlx.mlx_array_dtype(pw) != dt or mlx.mlx_array_size(pw) != d_u) return null;
    const has_post = post_w != null;

    const k = try compileKernel(
        &norm_add_norm_kernel,
        "msv_muse_norm_add_norm",
        &.{ "branch", "stream", "alpha", "beta", "post_w", "post_eps", "pre_w", "pre_eps" },
        &.{ "new_stream", "normed" },
        NORM_ADD_NORM_SOURCE,
        "",
        true,
    );
    const key = NanCfgKey{ .b = b_dim, .s = s_dim, .d = d_dim, .post_scale = has_post, .dt = dt };
    const cfg = if (norm_add_norm_cfgs.get(key)) |hit| hit[0] else blk: {
        const tg = rowThreads(d_dim);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, s_dim, d_dim }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ b_dim, s_dim, d_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, b_dim * s_dim * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "POST_SCALE", if (has_post) 1 else 0));
        norm_add_norm_cfgs.put(key, .{c});
        break :blk c;
    };

    const pep = mlx.mlx_array_new_float(post_eps);
    defer _ = mlx.mlx_array_free(pep);
    const nep = mlx.mlx_array_new_float(pre_eps);
    defer _ = mlx.mlx_array_free(nep);
    const ins = [_]Array{ branch, stream_f32, alpha, beta, post_w orelse alpha, pep, pre_w, nep };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));

    var new_stream = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(new_stream);
    var normed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(normed);
    try mlx.check(mlx.mlx_vector_array_get(&new_stream, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&normed, ov, 1));
    return .{ new_stream, normed };
}

// ── 4. Expert routing ──

var expert_routing_kernel: ?mlx.mlx_fast_metal_kernel = null;
const RouteCfgKey = struct { n: c_int, e: c_int, k: c_int };
var expert_routing_cfgs = KernelCfgCache(RouteCfgKey, 1, 32){};

pub fn expertRouting(
    s: Stream,
    logits: Array,
    bias: Array,
    top_k: c_int,
    multiplier: f32,
    score_eps: f32,
    route_scale: f32,
) !?[2]Array {
    if (!gpuMetalOk(s)) return null;
    if (mlx.mlx_array_dtype(logits) != .float32 or mlx.mlx_array_dtype(bias) != .float32) return null;
    const sh = mlx.getShape(logits);
    if (sh.len != 2) return null;
    const n_toks = sh[0];
    const e_dim = sh[1];
    if (n_toks <= 0 or e_dim <= 0 or top_k <= 0 or top_k > e_dim) return null;
    if (mlx.mlx_array_size(bias) != @as(usize, @intCast(e_dim))) return null;

    const k = try compileKernel(
        &expert_routing_kernel,
        "msv_muse_expert_routing",
        &.{ "logits", "bias", "params", "scalars" },
        &.{ "inds", "weights" },
        EXPERT_ROUTING_SOURCE,
        "",
        true,
    );
    const key = RouteCfgKey{ .n = n_toks, .e = e_dim, .k = top_k };
    const cfg = if (expert_routing_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n_toks, top_k }, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n_toks, top_k }, 2, .float32));
        const total_threads: c_int = n_toks * 32;
        const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), total_threads));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", top_k));
        expert_routing_cfgs.put(key, .{c});
        break :blk c;
    };

    const pdata = [_]i32{n_toks};
    const params = mlx.mlx_array_new_data(&pdata, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const sdata = [_]f32{ multiplier, score_eps, route_scale };
    const scalars = mlx.mlx_array_new_data(&sdata, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(scalars);

    const ins = [_]Array{ logits, bias, params, scalars };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));

    var inds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inds);
    var wts = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wts);
    try mlx.check(mlx.mlx_vector_array_get(&inds, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&wts, ov, 1));
    return .{ inds, wts };
}

// ── 5. Post-expert InputScaleRMSNorm + weighted combine (direct or indexed via inv_perm) ──

var post_expert_combine_kernel: ?mlx.mlx_fast_metal_kernel = null;
const CombineCfgKey = struct { n: c_int, k: c_int, d: c_int, indexed: bool, dt: mlx.mlx_dtype };
var post_expert_combine_cfgs = KernelCfgCache(CombineCfgKey, 1, 32){};

pub fn postExpertNormCombine(
    s: Stream,
    experts: Array,
    weights: Array,
    norm_w: Array,
    inv_perm: ?Array,
    n_toks: c_int,
    top_k: c_int,
    d_dim: c_int,
    eps: f32,
) !?Array {
    if (!gpuMetalOk(s)) return null;
    const dt = mlx.mlx_array_dtype(experts);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(weights) != .float32) return null;
    if (n_toks <= 0 or top_k <= 0 or d_dim <= 0) return null;
    const routes_u: usize = @intCast(@as(i64, n_toks) * @as(i64, top_k));
    const d_u: usize = @intCast(d_dim);
    if (mlx.mlx_array_size(experts) != routes_u * d_u) return null;
    if (mlx.mlx_array_size(weights) != routes_u) return null;
    if (mlx.mlx_array_dtype(norm_w) != dt or mlx.mlx_array_size(norm_w) != d_u) return null;
    if (inv_perm) |ip| if (mlx.mlx_array_dtype(ip) != .uint32 or mlx.mlx_array_size(ip) != routes_u) return null;
    const indexed = inv_perm != null;

    const k = try compileKernel(
        &post_expert_combine_kernel,
        "msv_muse_post_expert_norm_combine",
        &.{ "experts", "weights", "norm_w", "inv_perm", "eps" },
        &.{"out"},
        POST_EXPERT_COMBINE_SOURCE,
        "",
        true,
    );
    const key = CombineCfgKey{ .n = n_toks, .k = top_k, .d = d_dim, .indexed = indexed, .dt = dt };
    const cfg = if (post_expert_combine_cfgs.get(key)) |hit| hit[0] else blk: {
        const tg = rowThreads(d_dim);
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n_toks, d_dim }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_toks * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INDEXED", if (indexed) 1 else 0));
        post_expert_combine_cfgs.put(key, .{c});
        break :blk c;
    };

    const dummy_u32_val = [_]u32{0};
    const dummy = if (!indexed) mlx.mlx_array_new_data(&dummy_u32_val, &[_]c_int{1}, 1, .uint32) else Array{ .ctx = null };
    defer if (dummy.ctx != null) {
        _ = mlx.mlx_array_free(dummy);
    };
    const ep = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(ep);

    const ins = [_]Array{ experts, weights, norm_w, inv_perm orelse dummy, ep };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── 6. Register-direct affine MoE decode gate+up+PreciseSwiGLU & down ──

var moe_gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var moe_down_kernel: ?mlx.mlx_fast_metal_kernel = null;
const MoeCfgKey = struct { k: c_int, n: c_int, gs: c_int, bits: c_int, topk: c_int, toks: c_int, dt: mlx.mlx_dtype };
var moe_gateup_cfgs = KernelCfgCache(MoeCfgKey, 1, 32){};
var moe_down_cfgs = KernelCfgCache(MoeCfgKey, 1, 32){};

pub fn moeDecodeServes(dt: mlx.mlx_dtype, bits: u32, gs: u32, k: c_int, n: c_int) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (!moe_affine4.servesBits(@intCast(bits))) return false;
    if (gs < 16 or gs % 16 != 0) return false;
    // MLX packs affine rows into whole uint32 words (`k * bits / 32`), so `k * bits` must divide 32.
    return k >= 16 and @rem(k, 16) == 0 and @rem(k, @as(c_int, @intCast(gs))) == 0 and
        @rem(k * @as(c_int, @intCast(bits)), 32) == 0 and
        n >= MOE_ROWS * MOE_SGS and @rem(n, MOE_ROWS * MOE_SGS) == 0;
}

pub fn moeDecodeGateUp(
    s: Stream,
    x: Array,
    wg_q: Array,
    g_scales: Array,
    g_biases: Array,
    wu_q: Array,
    u_scales: Array,
    u_biases: Array,
    inds: Array,
    k_dim: c_int,
    n_dim: c_int,
    bits: u32,
    gs: u32,
    top_k: c_int,
    toks: c_int,
) !?Array {
    if (!gpuMetalOk(s)) return null;
    if (toks <= 0 or top_k <= 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!moeDecodeServes(dt, bits, gs, k_dim, n_dim)) return null;
    if (mlx.mlx_array_dtype(wg_q) != .uint32 or mlx.mlx_array_dtype(wu_q) != .uint32 or mlx.mlx_array_dtype(inds) != .uint32) return null;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(@as(i64, toks) * @as(i64, k_dim)))) return null;
    if (mlx.mlx_array_size(inds) != @as(usize, @intCast(@as(i64, toks) * @as(i64, top_k)))) return null;

    const k = try compileKernel(
        &moe_gateup_kernel,
        "msv_muse_moe_gateup",
        &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds" },
        &.{"y"},
        MOE_GATEUP_SOURCE,
        MOE_DECODE_HEADER,
        true,
    );
    const key = MoeCfgKey{ .k = k_dim, .n = n_dim, .gs = @intCast(gs), .bits = @intCast(bits), .topk = top_k, .toks = toks, .dt = dt };
    const cfg = if (moe_gateup_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ toks * top_k, n_dim }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, @divExact(n_dim, MOE_ROWS), toks * top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, moeSgs(bits, gs, k_dim), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", MOE_ROWS));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", @intCast(gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", top_k));
        moe_gateup_cfgs.put(key, .{c});
        break :blk c;
    };

    const ins = [_]Array{ x, wg_q, g_scales, g_biases, wu_q, u_scales, u_biases, inds };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub fn moeDecodeDown(
    s: Stream,
    x: Array,
    wd_q: Array,
    d_scales: Array,
    d_biases: Array,
    inds: Array,
    k_dim: c_int,
    n_dim: c_int,
    bits: u32,
    gs: u32,
    top_k: c_int,
    toks: c_int,
) !?Array {
    if (!gpuMetalOk(s)) return null;
    if (toks <= 0 or top_k <= 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!moeDecodeServes(dt, bits, gs, k_dim, n_dim)) return null;
    if (mlx.mlx_array_dtype(wd_q) != .uint32 or mlx.mlx_array_dtype(inds) != .uint32) return null;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(@as(i64, toks) * @as(i64, top_k) * @as(i64, k_dim)))) return null;
    if (mlx.mlx_array_size(inds) != @as(usize, @intCast(@as(i64, toks) * @as(i64, top_k)))) return null;

    const k = try compileKernel(
        &moe_down_kernel,
        "msv_muse_moe_down",
        &.{ "x", "wd_q", "d_scales", "d_biases", "inds" },
        &.{"y"},
        MOE_DOWN_SOURCE,
        MOE_DECODE_HEADER,
        true,
    );
    const key = MoeCfgKey{ .k = k_dim, .n = n_dim, .gs = @intCast(gs), .bits = @intCast(bits), .topk = top_k, .toks = toks, .dt = dt };
    const cfg = if (moe_down_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ toks * top_k, n_dim }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, @divExact(n_dim, MOE_ROWS), toks * top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, moeSgs(bits, gs, k_dim), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", MOE_ROWS));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", @intCast(gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", top_k));
        moe_down_cfgs.put(key, .{c});
        break :blk c;
    };

    const ins = [_]Array{ x, wd_q, d_scales, d_biases, inds };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Pure-MLX reference fallbacks (CPU / non-Metal streams) ──

pub fn preNormFallback(g: *Graph, stream_f32: Array, pre_w: Array, pre_eps: f32, out_dt: mlx.mlx_dtype) !Array {
    var sc = g.scope();
    defer sc.deinit();
    const w_f32 = try sc.astype(pre_w, .float32);
    const n = try sc.rmsNorm(stream_f32, w_f32, pre_eps);
    return g.keep(try sc.astype(n, out_dt));
}

pub fn normAddNormFallback(
    g: *Graph,
    branch: Array,
    stream_f32: Array,
    alpha: Array,
    beta: Array,
    post_w: ?Array,
    post_eps: f32,
    pre_w: Array,
    pre_eps: f32,
) ![2]Array {
    var sc = g.scope();
    defer sc.deinit();
    const dt = ops.dtype(branch);
    const br = if (post_w) |pw| try sc.mul(try sc.astype(pw, dt), branch) else branch;
    const br_n = try sc.call(mlx.mlx_fast_rms_norm, .{ br, Array{ .ctx = null }, post_eps });
    const br_f32 = try sc.astype(br_n, .float32);
    const new_s = try sc.add(try sc.mul(alpha, stream_f32), try sc.mul(beta, br_f32));
    const normed = try preNormFallback(&sc, new_s, pre_w, pre_eps, dt);
    return .{ try g.keep(new_s), try g.keep(normed) };
}

pub fn qkNormRopeVFallback(
    g: *Graph,
    qkvg: Array,
    hq: c_int,
    hk: c_int,
    d: c_int,
    q_scale: f32,
    eps: f32,
    use_rope: bool,
    rope_theta: f32,
    offsets: Array,
) ![3]Array {
    var sc = g.scope();
    defer sc.deinit();
    const sh = ops.shape(qkvg);
    const b_dim = sh[0];
    const s_dim = sh[1];
    const q_dim = hq * d;
    const kv_dim = hk * d;
    const perm = [_]c_int{ 0, 2, 1, 3 };

    const q_raw = try sc.reshape(try sc.sliceAxis(qkvg, 2, 0, q_dim), &.{ b_dim, s_dim, hq, d });
    const k_raw = try sc.reshape(try sc.sliceAxis(qkvg, 2, q_dim, q_dim + kv_dim), &.{ b_dim, s_dim, hk, d });
    const v_raw = try sc.reshape(try sc.sliceAxis(qkvg, 2, q_dim + kv_dim, q_dim + 2 * kv_dim), &.{ b_dim, s_dim, hk, d });

    var q = try sc.call(mlx.mlx_fast_rms_norm, .{ q_raw, Array{ .ctx = null }, eps });
    q = try sc.mulScalar(q, q_scale);
    var k = try sc.call(mlx.mlx_fast_rms_norm, .{ k_raw, Array{ .ctx = null }, eps });
    q = try sc.transpose(q, &perm);
    k = try sc.transpose(k, &perm);
    const v = try sc.transpose(v_raw, &perm);

    if (use_rope) {
        const base: mlx.mlx_optional_float = .{ .value = rope_theta, .has_value = true };
        if (mlx.mlx_array_size(offsets) > 1) {
            q = try sc.call(mlx.mlx_fast_rope_dynamic, .{ q, d, true, base, @as(f32, 1.0), offsets, Array{ .ctx = null } });
            k = try sc.call(mlx.mlx_fast_rope_dynamic, .{ k, d, true, base, @as(f32, 1.0), offsets, Array{ .ctx = null } });
        } else {
            try mlx.check(mlx.mlx_array_eval(offsets));
            const off_val: c_int = mlx.mlx_array_data_int32(offsets).?[0];
            q = try sc.call(mlx.mlx_fast_rope, .{ q, d, true, base, @as(f32, 1.0), off_val, Array{ .ctx = null } });
            k = try sc.call(mlx.mlx_fast_rope, .{ k, d, true, base, @as(f32, 1.0), off_val, Array{ .ctx = null } });
        }
    }
    return .{ try g.keep(q), try g.keep(k), try g.keep(v) };
}

pub fn rmsNormSigmoidGateFallback(g: *Graph, x: Array, qkvg: Array, gate_offset: c_int, eps: f32) !Array {
    var sc = g.scope();
    defer sc.deinit();
    const xsh = ops.shape(x);
    const b_dim = xsh[0];
    const h_dim = xsh[1];
    const l_dim = xsh[2];
    const d_dim = xsh[3];
    const perm = [_]c_int{ 0, 2, 1, 3 };
    const xn = try sc.call(mlx.mlx_fast_rms_norm, .{ x, Array{ .ctx = null }, eps });
    const flat = try sc.reshape(try sc.transpose(xn, &perm), &.{ b_dim, l_dim, h_dim * d_dim });
    const gate = try sc.sliceAxis(qkvg, 2, gate_offset, gate_offset + h_dim * d_dim);
    const sig = try sc.sigmoid(try sc.astype(gate, .float32));
    const prod = try sc.mul(try sc.astype(flat, .float32), sig);
    return g.keep(try sc.astype(prod, ops.dtype(x)));
}

pub fn expertRoutingFallback(
    g: *Graph,
    logits: Array,
    bias: Array,
    top_k: c_int,
    multiplier: f32,
    score_eps: f32,
    route_scale: f32,
) ![2]Array {
    var sc = g.scope();
    defer sc.deinit();
    const sh = ops.shape(logits);
    const e_dim = sh[1];
    const scaled = try sc.mulScalar(logits, multiplier);
    const scores = try sc.sigmoid(scaled);
    const biased = try sc.add(scores, bias);
    // Deterministic descending top-k via neg argsort (breaks ties by smallest index).
    const neg = try sc.neg(biased);
    const sorted_idx = try sc.call(mlx.mlx_argsort_axis, .{ neg, @as(c_int, -1) });
    const top_i32 = try sc.sliceAxis(sorted_idx, 1, 0, top_k);
    const top_u32 = try sc.astype(top_i32, .uint32);
    const picked = try sc.call(mlx.mlx_take_along_axis, .{ scores, top_i32, @as(c_int, -1) });
    _ = e_dim;
    const sum_k = try sc.sum(picked, 1, true);
    const denom = try sc.addScalar(sum_k, score_eps);
    const wts = try sc.mulScalar(try sc.div(picked, denom), route_scale);
    return .{ try g.keep(top_u32), try g.keep(wts) };
}

pub fn postExpertNormCombineFallback(
    g: *Graph,
    experts: Array,
    weights: Array,
    norm_w: Array,
    n_toks: c_int,
    top_k: c_int,
    d_dim: c_int,
    eps: f32,
) !Array {
    var sc = g.scope();
    defer sc.deinit();
    const dt = ops.dtype(experts);
    const e3 = try sc.reshape(experts, &.{ n_toks, top_k, d_dim });
    const x_f32 = try sc.astype(e3, .float32);
    const w_f32 = try sc.astype(norm_w, .float32);
    const scaled = try sc.mul(x_f32, w_f32);
    const normed = try sc.call(mlx.mlx_fast_rms_norm, .{ scaled, Array{ .ctx = null }, eps });
    const wt = try sc.reshape(try sc.astype(try sc.astype(weights, dt), .float32), &.{ n_toks, top_k, 1 });
    const weighted = try sc.mul(normed, wt);
    const summed = try sc.sum(weighted, 1, false);
    return g.keep(try sc.astype(summed, dt));
}
