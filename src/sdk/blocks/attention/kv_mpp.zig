//! Few-row attention over bf16/f16 KV on the M5 tensor units (matmul2d), the page loop `msv_qkv_mpp` runs for packed
//! KV: `denseAttn` (a cache view, causal verify rows) and `qsaDecodeAttn` (one decode row over a QSA selection read
//! in place). Served only where inferd measured its tensor-unit attention winning: GQA 12 (Qwen4 Flash-Next), 1..4
//! query rows, head dim 256, NAX. Everywhere else they decline and the caller's arm runs unchanged.

const std = @import("std");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");
const kvq = @import("kv_quant_attn.zig");

pub const KV_MPP_KERNEL_SOURCE = kernelSource("kernels/attention/kv_mpp.metal");
pub const KV_MPP_QSA_KERNEL_SOURCE = kernelSource("kernels/attention/kv_mpp_qsa.metal");

const HD: c_int = 256;
const PAGE: c_int = 32;
const MAX_SPLITS: c_int = 128;
/// Past 56 padded rows the threadgroup arrays exceed Metal's 32 KiB.
const MAX_MPAD: c_int = 56;

/// Test seam: force the gate's verdict (null = `device()` and the kill switch).
pub var nax_attn_override: ?bool = null;
var nax_attn_env: ?bool = null;

/// `MLX_SERVE_NAX_ATTN=0`: the one reader, so /props and the kernels never disagree.
pub fn enabled() bool {
    if (nax_attn_env) |v| return v;
    const v = env.notOff(.MLX_SERVE_NAX_ATTN);
    nax_attn_env = v;
    return v;
}

/// The rows inferd serves on its GQA-12 tensor-unit attention (`attn_fn`): 1..4 query rows a sequence, hd 256.
pub fn servesShape(gqa: c_int, t_q: c_int, head_dim: c_int) bool {
    return gqa == 12 and t_q >= 1 and t_q <= 4 and head_dim == HD;
}

/// Whether this machine runs the arms at that shape.
pub fn serves(d: device.Device, gqa: c_int, t_q: c_int, head_dim: c_int) bool {
    if (!servesShape(gqa, t_q, head_dim)) return false;
    if (nax_attn_override) |v| return v;
    return d.nax and enabled();
}

/// Splits over the key pages so the grid reaches about 8 threadgroups a GPU core (MLX's NAX split aims at 320 on a
/// 40-core M5 Max): bf16 pages are cheap, so occupancy, not dequant, sets the count.
pub fn splitsFor(gpu_cores: u32, h_kv: c_int, t_k: c_int) c_int {
    const pages = @max(1, @divTrunc(t_k + PAGE - 1, PAGE));
    const target: c_int = if (gpu_cores == 0) 320 else @intCast(8 * gpu_cores);
    const want = @divTrunc(target + h_kv - 1, h_kv);
    return std.math.clamp(want, 1, @min(pages, MAX_SPLITS));
}

const Variant = enum(u8) { dense, qsa };
const CfgKey = struct { variant: Variant, hq: c_int, hkv: c_int, tq: c_int, nsplit: c_int, kb: c_int, ratio: c_int, dtype: mlx.mlx_dtype };
// nsplit is in the key because the grid and output shapes follow it; a new key costs a config, never a recompile
// (the template args leave it out), and past MAX_SPLITS pages it stops changing.
const CFG_SLOTS = 8;
var kv_mpp_cfgs: [CFG_SLOTS]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var cfg_keys: [CFG_SLOTS]CfgKey = undefined;
var cfg_next: usize = 0;
var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var engaged: [2]bool = .{ false, false };

fn kernelFor(v: Variant) ?mlx.mlx_fast_metal_kernel {
    const i = @intFromEnum(v);
    if (kernels[i] == null) {
        const dense_in = [_][*:0]const u8{ "q", "k", "v", "scl" };
        const qsa_in = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks" };
        const outs = [_][*:0]const u8{ "m_out", "l_out", "o_out" };
        const ins: []const [*:0]const u8 = if (v == .dense) &dense_in else &qsa_in;
        const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const name: [*:0]const u8 = if (v == .dense) "msv_kv_mpp" else "msv_kv_mpp_qsa";
        const src = if (v == .dense) KV_MPP_KERNEL_SOURCE else KV_MPP_QSA_KERNEL_SOURCE;
        const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, kvq.QKV_MPP_HEADER, false, false);
        if (k.ctx == null) return null;
        kernels[i] = k;
    }
    return kernels[i];
}

fn configFor(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    for (kv_mpp_cfgs, 0..) |c, i| if (c != null and std.meta.eql(cfg_keys[i], key)) return c.?;
    const slot = cfg_next;
    cfg_next = (cfg_next + 1) % CFG_SLOTS;
    if (kv_mpp_cfgs[slot]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
    kv_mpp_cfgs[slot] = null;
    const gqa = @divExact(key.hq, key.hkv);
    const m_rows = mpad(gqa, key.tq);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const ml_shape = [_]c_int{ key.hkv, key.nsplit, m_rows };
    const o_shape = [_]c_int{ key.hkv, key.nsplit, m_rows, HD };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256, key.hkv, key.nsplit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", HD));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
    // The contract's order, so its gates run this very instantiation.
    if (key.variant == .dense) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TQ", key.tq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "MPAD", m_rows));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "MPAD", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "KB", key.kb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", key.ratio));
    }
    kv_mpp_cfgs[slot] = config;
    cfg_keys[slot] = key;
    return config;
}

pub fn mpad(gqa: c_int, t_q: c_int) c_int {
    return @divTrunc(gqa * t_q + 7, 8) * 8;
}

/// Shapes both arms share: `q` `[1, Hq, TQ, 256]`, `k`/`v` `[1, Hkv, kv, 256]` of q's dtype (bf16 or f16).
fn geometryOk(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array) ?[3]c_int {
    if (q.ctx == null or k.ctx == null or v.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    const dt = mlx.mlx_array_dtype(q);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(k) != dt or mlx.mlx_array_dtype(v) != dt) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    if (!std.mem.eql(c_int, ks, mlx.getShape(v))) return null;
    if (qs[0] != 1 or ks[0] != 1 or qs[3] != HD or ks[3] != HD) return null;
    if (ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return null;
    const gqa = @divExact(qs[1], ks[1]);
    if (mpad(gqa, qs[2]) > MAX_MPAD) return null;
    return .{ gqa, qs[2], ks[2] };
}

fn launch(s: mlx.mlx_stream, key: CfgKey, q_in: mlx.mlx_array, extra: []const mlx.mlx_array, scale: f32) !?mlx.mlx_array {
    const kernel = kernelFor(key.variant) orelse return null;
    const config = try configFor(key);
    const gqa = @divExact(key.hq, key.hkv);
    const real_rows = gqa * key.tq;
    const q = try kvq.mppPackQ(s, q_in, key.hkv, real_rows, mpad(gqa, key.tq), HD);
    defer _ = mlx.mlx_array_free(q);
    const scl = mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    var ins: [5]mlx.mlx_array = undefined;
    ins[0] = q;
    ins[1] = extra[0];
    ins[2] = extra[1];
    ins[3] = scl;
    if (extra.len > 2) ins[4] = extra[2];
    const n_in: usize = 4 + (extra.len - 2);
    const in_vec = mlx.mlx_vector_array_new_data(&ins, n_in);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel, in_vec, config, s));
    return try kvq.mppFinish(s, outs, key.hkv, key.hq, key.tq, real_rows, key.nsplit, HD, key.dtype);
}

/// Attention of `t_q` rows over a dense cache view: causal, end-aligned (row j sees kv - t_q + 1 + j keys); at one row
/// the same as no mask. Null = declined.
pub fn denseAttn(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const g = geometryOk(q, k, v) orelse return null;
    const d = device.device();
    if (!serves(d, g[0], g[1], HD) or g[2] < g[1]) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const key = CfgKey{ .variant = .dense, .hq = qs[1], .hkv = ks[1], .tq = g[1], .nsplit = splitsFor(d.gpu_cores, ks[1], g[2]), .kb = 0, .ratio = 0, .dtype = mlx.mlx_array_dtype(q) };
    const out = (try launch(s, key, q, &.{ k, v }, scale)) orelse return null;
    if (!engaged[0]) {
        engaged[0] = true;
        log.info("[nax-attn] tensor-unit attention engaged: rows={d} Hq={d} Hkv={d} kv={d}\n", .{ g[1], qs[1], ks[1], g[2] });
    }
    return out;
}

/// One decode row over a QSA selection read in place, the keys `msv_qsa_dec_parts` reads: the first min(nb, kb)
/// blocks of `blocks` `[1, 1, kb]` int32 (`ratio` tokens each), then the incomplete tail. Null = declined.
pub fn qsaDecodeAttn(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, scale: f32) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or blocks.ctx == null) return null;
    const g = geometryOk(q, k, v) orelse return null;
    if (g[1] != 1 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    if (mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    const bs = mlx.getShape(blocks);
    // An input under 8 elements binds in `constant` space, where the kernel's `device int*` read fails to compile.
    if (bs[0] != 1 or bs[1] != 1 or bs[2] < 8 or ratio <= 0) return null;
    const d = device.device();
    if (!serves(d, g[0], 1, HD)) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const nb = @divTrunc(g[2], ratio);
    const t_k = @min(nb, bs[2]) * ratio + (g[2] - nb * ratio);
    if (t_k < 1) return null;
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    const key = CfgKey{ .variant = .qsa, .hq = qs[1], .hkv = ks[1], .tq = 1, .nsplit = splitsFor(d.gpu_cores, ks[1], t_k), .kb = bs[2], .ratio = ratio, .dtype = .bfloat16 };
    const out = (try launch(s, key, q, &.{ k, v, b_c }, scale)) orelse return null;
    if (!engaged[1]) {
        engaged[1] = true;
        log.info("[nax-attn] tensor-unit QSA decode engaged: Hq={d} Hkv={d} kv={d} kb={d}\n", .{ qs[1], ks[1], g[2], bs[2] });
    }
    return out;
}

const testing = std.testing;

test "nax attention gate: inferd's GQA-12 rows on an M5 only" {
    defer nax_attn_override = null;
    const m5 = device.Device{ .gen = 17, .nax = true, .gpu_cores = 40 };
    const m2 = device.Device{ .gen = 14, .nax = false, .gpu_cores = 38 };
    for ([_]c_int{ 1, 2, 3, 4 }) |t| try testing.expect(serves(m5, 12, t, 256));
    try testing.expect(!serves(m5, 12, 5, 256));
    try testing.expect(!serves(m5, 12, 0, 256));
    try testing.expect(!serves(m5, 8, 2, 256));
    try testing.expect(!serves(m5, 16, 1, 256));
    try testing.expect(!serves(m5, 12, 2, 128));
    try testing.expect(!serves(m2, 12, 2, 256));
    nax_attn_override = false;
    try testing.expect(!serves(m5, 12, 2, 256));
    nax_attn_override = true;
    try testing.expect(serves(m2, 12, 2, 256));
    try testing.expect(!serves(m2, 8, 2, 256));
}

test "nax attention splits: occupancy over the key pages, never past the pages or the cap" {
    try testing.expectEqual(@as(c_int, 1), splitsFor(40, 2, 1));
    try testing.expectEqual(@as(c_int, 64), splitsFor(40, 2, 2048));
    try testing.expectEqual(@as(c_int, 128), splitsFor(40, 2, 1 << 20));
    try testing.expectEqual(@as(c_int, 40), splitsFor(0, 8, 1 << 20));
    try testing.expectEqual(@as(c_int, 3), splitsFor(10, 32, 3 * 32));
}

const randBf16 = @import("attn256.zig").attn256RandBf16;

fn testCast(s: mlx.mlx_stream, a: mlx.mlx_array, dt: mlx.mlx_dtype) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, a, dt, s));
    return o;
}

fn testRead(s: mlx.mlx_stream, a: mlx.mlx_array) ![]f32 {
    const f = try testCast(s, a, .float32);
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try testing.allocator.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(f).?[0..n]);
    return out;
}

fn testRms(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0;
    for (a, b) |x, y| acc += (@as(f64, x) - y) * (@as(f64, x) - y);
    return @sqrt(acc / @as(f64, @floatFromInt(a.len)));
}

fn testSdpa(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, causal: bool) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, q, k, v, scale, if (causal) "causal" else "", none, .{ .ctx = null }, false, s));
    return o;
}

/// The bar (engine AGENTS: f32-or-better truth, never cosine): ours is no further from truth than 3x the stock arm.
fn expectNoWorse(s: mlx.mlx_stream, ours: mlx.mlx_array, stock: mlx.mlx_array, t: []const f32) !void {
    const o = try testRead(s, ours);
    defer testing.allocator.free(o);
    const st = try testRead(s, stock);
    defer testing.allocator.free(st);
    for (o) |x| try testing.expect(std.math.isFinite(x));
    const e_ours = testRms(o, t);
    const e_stock = testRms(st, t);
    if (!(e_ours <= 3 * e_stock + 1e-6)) std.debug.print("rms vs truth: ours {e} stock {e}\n", .{ e_ours, e_stock });
    try testing.expect(e_ours <= 3 * e_stock + 1e-6);
}

/// End-aligned causal attention in f64 on the CPU: one MLX sdpa call at 3+ rows x GQA 12 from 128 keys is itself off
/// by ~2e-2, so it cannot be the truth here (production splits those rows, `splitCausalSdpa`).
fn cpuCausalTruth(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32) ![]f32 {
    const qs = mlx.getShape(q);
    const hq: usize = @intCast(qs[1]);
    const tq: usize = @intCast(qs[2]);
    const hkv: usize = @intCast(mlx.getShape(k)[1]);
    const kv: usize = @intCast(mlx.getShape(k)[2]);
    const d: usize = @intCast(HD);
    const qh = try testRead(s, q);
    defer testing.allocator.free(qh);
    const kh = try testRead(s, k);
    defer testing.allocator.free(kh);
    const vh = try testRead(s, v);
    defer testing.allocator.free(vh);
    const out = try testing.allocator.alloc(f32, hq * tq * d);
    errdefer testing.allocator.free(out);
    const p = try testing.allocator.alloc(f64, kv);
    defer testing.allocator.free(p);
    const acc = try testing.allocator.alloc(f64, d);
    defer testing.allocator.free(acc);
    for (0..hq) |h| for (0..tq) |t| {
        const g = h / (hq / hkv);
        const lim = kv - tq + 1 + t;
        const qr = qh[(h * tq + t) * d ..][0..d];
        var mx: f64 = -std.math.inf(f64);
        for (0..lim) |j| {
            var dot: f64 = 0;
            for (qr, kh[(g * kv + j) * d ..][0..d]) |a, b| dot += @as(f64, a) * b;
            p[j] = dot * scale;
            mx = @max(mx, p[j]);
        }
        var l: f64 = 0;
        @memset(acc, 0);
        for (0..lim) |j| {
            const w = @exp(p[j] - mx);
            l += w;
            for (acc, vh[(g * kv + j) * d ..][0..d]) |*a, b| a.* += w * b;
        }
        for (out[(h * tq + t) * d ..][0..d], acc) |*o, a| o.* = @floatCast(a / l);
    };
    return out;
}

fn testSlice(s: mlx.mlx_stream, a: mlx.mlx_array, hkv: c_int, kv: c_int) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, a, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, kv, HD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    return o;
}

// Bar: verify rows over strided cache views (kv short of the capacity, under and past 128 keys, off the 32-key page)
// in both float dtypes meet f64 truth as closely as the production arm (`splitCausalSdpa`, MLX sdpa at one row).
test "nax attention dense: GQA-12 causal rows over a cache view meet f64 truth" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    nax_attn_override = true;
    defer nax_attn_override = null;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const hkv: c_int = 2;
    const scale: f32 = 0.0625;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| for ([_]c_int{ 1, 2, 3, 4 }) |tq| for ([_]c_int{ 4, 31, 33, 127, 128, 700 }) |kv| {
        const kb = try randBf16(r, &.{ 1, hkv, kv + 40, HD }, s);
        defer _ = mlx.mlx_array_free(kb);
        const vb = try randBf16(r, &.{ 1, hkv, kv + 40, HD }, s);
        defer _ = mlx.mlx_array_free(vb);
        const q0 = try randBf16(r, &.{ 1, hkv * 12, tq, HD }, s);
        defer _ = mlx.mlx_array_free(q0);
        const kc = try testCast(s, kb, dt);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try testCast(s, vb, dt);
        defer _ = mlx.mlx_array_free(vc);
        const q = try testCast(s, q0, dt);
        defer _ = mlx.mlx_array_free(q);
        const k = try testSlice(s, kc, hkv, kv);
        defer _ = mlx.mlx_array_free(k);
        const v = try testSlice(s, vc, hkv, kv);
        defer _ = mlx.mlx_array_free(v);
        errdefer std.debug.print("case dt={s} tq={d} kv={d}\n", .{ @tagName(dt), tq, kv });
        const ours = (try denseAttn(s, q, k, v, scale)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(ours);
        const stock = (try sdpa.splitCausalSdpa(s, q, k, v, scale)) orelse try testSdpa(s, q, k, v, scale, tq > 1);
        defer _ = mlx.mlx_array_free(stock);
        const truth = try cpuCausalTruth(s, q, k, v, scale);
        defer testing.allocator.free(truth);
        try expectNoWorse(s, ours, stock, truth);
    };
}

test "nax attention dense: declines what it does not serve" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const k = try randBf16(r, &.{ 1, 2, 64, HD }, s);
    defer _ = mlx.mlx_array_free(k);
    const q8 = try randBf16(r, &.{ 1, 16, 2, HD }, s);
    defer _ = mlx.mlx_array_free(q8);
    const q12 = try randBf16(r, &.{ 1, 24, 5, HD }, s);
    defer _ = mlx.mlx_array_free(q12);
    nax_attn_override = true;
    defer nax_attn_override = null;
    try testing.expect((try denseAttn(s, q8, k, k, 0.0625)) == null); // GQA 8
    try testing.expect((try denseAttn(s, q12, k, k, 0.0625)) == null); // 5 rows
    nax_attn_override = false;
    const q2 = try randBf16(r, &.{ 1, 24, 2, HD }, s);
    defer _ = mlx.mlx_array_free(q2);
    try testing.expect((try denseAttn(s, q2, k, k, 0.0625)) == null); // gate off
}

const qsa_decode = @import("sparse_block/decode.zig");
const sdpa = @import("sdpa.zig");

fn testQsaCase(s: mlx.mlx_stream, r: std.Random, nb: c_int, tail: c_int, picks: []const i32, kb: c_int) !void {
    const hkv: c_int = 2;
    const ratio: c_int = 4;
    const kv = nb * ratio + tail;
    const scale: f32 = 0.0625;
    const kc = try randBf16(r, &.{ 1, hkv, kv + 64, HD }, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try randBf16(r, &.{ 1, hkv, kv + 64, HD }, s);
    defer _ = mlx.mlx_array_free(vc);
    const k = try testSlice(s, kc, hkv, kv);
    defer _ = mlx.mlx_array_free(k);
    const v = try testSlice(s, vc, hkv, kv);
    defer _ = mlx.mlx_array_free(v);
    const q = try randBf16(r, &.{ 1, hkv * 12, 1, HD }, s);
    defer _ = mlx.mlx_array_free(q);
    const blocks = mlx.mlx_array_new_data(picks.ptr, &[_]c_int{ 1, 1, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const ours = (try qsaDecodeAttn(s, q, k, v, blocks, ratio, scale)) orelse return error.Declined;
    defer _ = mlx.mlx_array_free(ours);
    const stock = (try qsa_decode.attend(s, q, k, v, blocks, ratio, scale)) orelse return error.StockDeclined;
    defer _ = mlx.mlx_array_free(stock);
    // Truth: the same keys gathered, attended in f32.
    var ids: std.ArrayList(i32) = .empty;
    defer ids.deinit(testing.allocator);
    const sel: usize = @intCast(@min(nb, kb));
    for (picks[0..sel]) |b| for (0..@intCast(ratio)) |i| try ids.append(testing.allocator, b * ratio + @as(i32, @intCast(i)));
    for (0..@intCast(tail)) |i| try ids.append(testing.allocator, nb * ratio + @as(i32, @intCast(i)));
    const idx = mlx.mlx_array_new_data(ids.items.ptr, &[_]c_int{@intCast(ids.items.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    var parts: [3]mlx.mlx_array = undefined;
    for ([_]mlx.mlx_array{ q, k, v }, 0..) |x, i| parts[i] = try testCast(s, x, .float32);
    defer for (parts) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var kg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kg);
    try mlx.check(mlx.mlx_take_axis(&kg, parts[1], idx, 2, s));
    var vg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vg);
    try mlx.check(mlx.mlx_take_axis(&vg, parts[2], idx, 2, s));
    const truth_arr = try testSdpa(s, parts[0], kg, vg, scale, false);
    defer _ = mlx.mlx_array_free(truth_arr);
    const truth = try testRead(s, truth_arr);
    defer testing.allocator.free(truth);
    try expectNoWorse(s, ours, stock, truth);
}

// Bar: the decode row attends exactly the keys `msv_qsa_dec_parts` reads (the selection, then the tail), including
// a selection longer than the complete blocks and a tail-only cache.
test "nax attention QSA decode: the selected blocks and tail, read in place, meet f32 truth" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    nax_attn_override = true;
    defer nax_attn_override = null;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    // 512 sorted picks out of 900 complete blocks, a 3-token tail.
    var picks: [512]i32 = undefined;
    var next: i32 = 0;
    for (&picks, 0..) |*p, i| {
        next += 1 + @as(i32, @intCast(r.uintLessThan(u32, if (i < 388) 2 else 1)));
        p.* = next - 1;
    }
    try testing.expect(picks[511] < 900);
    try testQsaCase(s, r, 900, 3, &picks, 512);
    // Fewer complete blocks than picks: the first nb picks, sentinels after them.
    var short: [16]i32 = undefined;
    for (&short, 0..) |*p, i| p.* = if (i < 10) @intCast(i) else std.math.maxInt(i32);
    try testQsaCase(s, r, 10, 2, &short, 16);
    // Tail only: no complete block, so no pick is read.
    try testQsaCase(s, r, 0, 3, &short, 16);
    // No incomplete block: the selection alone.
    var first: [512]i32 = undefined;
    for (&first, 0..) |*p, i| p.* = @intCast(i);
    try testQsaCase(s, r, 600, 0, &first, 512);
}
