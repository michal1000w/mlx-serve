//! Shared-prefix Cascade Attention: reads the shared `[0..P)` prefix KV ONCE from slot 0's
//! strided buffer across flattened `BQ = 32` query tiles (`msv_cascade_prefix_attn`, zero copy),
//! then merges the `NSPLIT` partials with each slot's short causal suffix (`msv_cascade_merge`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const DenseKVView = @import("kv_view.zig").DenseKVView;
const log = @import("../../util/log.zig");
const testing = std.testing;

pub const PREFIX_SOURCE = kernelSource("kernels/attention/cascade_prefix.metal");
pub const MERGE_SOURCE = kernelSource("kernels/attention/cascade_merge.metal");

pub const MIN_SLOTS: usize = 4;
pub const MIN_PREFIX: u32 = 4096;
pub const MAX_SUFFIX: c_int = 2048;
pub const BQ: c_int = 32;

const Array = ops.Array;
const Graph = ops.Graph;

var prefix_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged_logged: bool = false;

const PrefixKey = struct { hk: c_int, q_per_hk: c_int, nsplit: c_int, d: c_int, gqa: c_int, kv_bits: u32, dt: mlx.mlx_dtype };
const MergeKey = struct { n: c_int, hq: c_int, s: c_int, d: c_int, gqa: c_int, dt: mlx.mlx_dtype };

var prefix_cfgs: std.AutoHashMapUnmanaged(PrefixKey, mlx.mlx_fast_metal_kernel_config) = .{};
var merge_cfgs: std.AutoHashMapUnmanaged(MergeKey, mlx.mlx_fast_metal_kernel_config) = .{};

pub fn chooseSplits(p: u32, n: usize, s: c_int, hk: c_int, gqa: c_int) u32 {
    const q_per_hk: usize = n * @as(usize, @intCast(gqa)) * @as(usize, @intCast(s));
    const q_tiles: usize = (q_per_hk + 31) / 32;
    const base_tgs = q_tiles * @as(usize, @intCast(hk));
    const max_blocks = @max(@as(u32, 1), (p + 31) / 32);
    // Target >= 128 threadgroups to saturate 80-core M3 Ultra without excessive merge overhead.
    const want: u32 = if (base_tgs >= 128) 4 else if (base_tgs >= 64) 8 else 16;
    return @min(want, max_blocks);
}

pub fn prefixApply(
    q: Array,
    k_p: Array,
    v_p: Array,
    k_s: Array,
    k_b: Array,
    v_s: Array,
    v_b: Array,
    params: Array,
    scale_arr: Array,
    hk: c_int,
    q_per_hk: c_int,
    nsplit: c_int,
    d: c_int,
    gqa: c_int,
    kv_bits: u32,
    s: mlx.mlx_stream,
) ![3]Array {
    if (prefix_kernel == null) {
        const ins = [_][*:0]const u8{ "q", "k_p", "v_p", "k_s", "k_b", "v_s", "v_b", "params", "scale_arr" };
        const outs = [_][*:0]const u8{ "part_m", "part_l", "part_o" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        // ensure_row_contiguous = false: zero-copy read of strided slot0 KVCache views.
        const kern = mlx.mlx_fast_metal_kernel_new("msv_cascade_prefix_attn", iv, ov, PREFIX_SOURCE, "", false, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        prefix_kernel = kern;
    }
    const dt = mlx.mlx_array_dtype(q);
    const key: PrefixKey = .{ .hk = hk, .q_per_hk = q_per_hk, .nsplit = nsplit, .d = d, .gqa = gqa, .kv_bits = kv_bits, .dt = dt };
    const cfg = prefix_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const num_q_tiles: c_int = @divTrunc(q_per_hk + BQ - 1, BQ);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ hk, q_per_hk, nsplit }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ hk, q_per_hk, nsplit }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ hk, q_per_hk, nsplit, d }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_q_tiles * 256, hk, nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KV_BITS", @intCast(kv_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GQA", gqa));
        try prefix_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]Array{ q, k_p, v_p, k_s, k_b, v_s, v_b, params, scale_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, prefix_kernel.?, iv, cfg, s));
    var r = [3]Array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (r) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&r[0], outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&r[1], outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&r[2], outs, 2));
    return r;
}

pub fn mergeApply(
    q: Array,
    part_m: Array,
    part_l: Array,
    part_o: Array,
    k_suf: Array,
    v_suf: Array,
    suf_lens: Array,
    params: Array,
    scale_arr: Array,
    n: c_int,
    hq: c_int,
    seq: c_int,
    d: c_int,
    gqa: c_int,
    s: mlx.mlx_stream,
) !Array {
    if (merge_kernel == null) {
        const ins = [_][*:0]const u8{ "q", "part_m", "part_l", "part_o", "k_suf", "v_suf", "suf_lens", "params", "scale_arr" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_cascade_merge", iv, ov, MERGE_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        merge_kernel = kern;
    }
    const dt = mlx.mlx_array_dtype(q);
    const key: MergeKey = .{ .n = n, .hq = hq, .s = seq, .d = d, .gqa = gqa, .dt = dt };
    const cfg = merge_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const total_q: c_int = n * hq * seq;
        const num_tgs: c_int = @divTrunc(total_q + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n, hq, seq, d }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GQA", gqa));
        try merge_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]Array{ q, part_m, part_l, part_o, k_suf, v_suf, suf_lens, params, scale_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, merge_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Shared-prefix Cascade Attention over `q [N, Hq, S, D]` and per-slot `views[0..N]` sharing
/// `[0..prefix_len)`. Returns null when ineligible (falls back cleanly to standard attention).
pub fn attend(
    parent: *Graph,
    q: Array,
    views: []const DenseKVView,
    lens: []const c_int,
    prefix_len: u32,
    seq: c_int,
    scale: f32,
) !?Array {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(parent.s)) return null;
    const n = views.len;
    if (n < MIN_SLOTS or prefix_len < MIN_PREFIX) return null;
    const qsh = ops.shape(q);
    if (qsh.len != 4 or qsh[0] != @as(c_int, @intCast(n)) or qsh[2] != seq) return null;
    const hq = qsh[1];
    const d = qsh[3];
    if (d != 64) return null;
    const dt = ops.dtype(q);
    if (dt != .bfloat16 and dt != .float16) return null;

    const use_q8 = views[0].has_quant_triple and views[0].bits == 8 and views[0].group_size == 64;
    const k0_sh = if (use_q8) ops.shape(views[0].k_triple_q) else ops.shape(views[0].k);
    const expect_k_last: c_int = if (use_q8) @divExact(d, 4) else d;
    if (k0_sh.len != 4 or k0_sh[3] != expect_k_last or @rem(hq, k0_sh[1]) != 0) return null;
    const hk = k0_sh[1];
    const gqa = @divExact(hq, hk);

    const p_c: c_int = @intCast(prefix_len);
    var max_suf: c_int = 0;
    for (0..n) |i| {
        if (lens[i] < p_c + seq) return null;
        if (use_q8) {
            if (!views[i].has_quant_triple or views[i].bits != 8 or views[i].group_size != 64) return null;
            if (ops.dtype(views[i].k_triple_scales) != dt or ops.dtype(views[i].v_triple_scales) != dt) return null;
        } else {
            if (ops.dtype(views[i].k) != dt or ops.dtype(views[i].v) != dt) return null;
        }
        const suf = lens[i] - p_c;
        if (suf > MAX_SUFFIX) return null;
        max_suf = @max(max_suf, suf);
    }
    if (max_suf <= 0) return null;

    var sc = parent.scope();
    defer sc.deinit();
    const g = &sc;

    const nsplit = chooseSplits(prefix_len, n, seq, hk, gqa);
    const q_per_hk: c_int = @intCast(n * @as(usize, @intCast(gqa)) * @as(usize, @intCast(seq)));
    const p1_vals = [_]u32{ prefix_len, @intCast(n), @intCast(seq), nsplit, @intCast(hk) };
    const p1_arr = try g.fromSlice(u32, &p1_vals, &.{5});
    const sc_vals = [_]f32{scale};
    const sc_arr = try g.fromSlice(f32, &sc_vals, &.{1});

    const dummy_sb = try g.zeros(&.{1}, dt);
    const k_p = if (use_q8) views[0].k_triple_q else views[0].k;
    const v_p = if (use_q8) views[0].v_triple_q else views[0].v;
    const k_s = if (use_q8) views[0].k_triple_scales else dummy_sb;
    const k_b = if (use_q8) views[0].k_triple_biases else dummy_sb;
    const v_s = if (use_q8) views[0].v_triple_scales else dummy_sb;
    const v_b = if (use_q8) views[0].v_triple_biases else dummy_sb;

    const parts = try prefixApply(
        q,
        k_p,
        v_p,
        k_s,
        k_b,
        v_s,
        v_b,
        p1_arr,
        sc_arr,
        hk,
        q_per_hk,
        @intCast(nsplit),
        d,
        gqa,
        if (use_q8) 8 else 0,
        g.s,
    );
    // Graph.adopt unconditionally consumes ownership on both success and OOM, so advance before each call.
    var parts_adopted: usize = 0;
    errdefer for (parts[parts_adopted..]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    parts_adopted = 1;
    const part_m = try g.adopt(parts[0]);
    parts_adopted = 2;
    const part_l = try g.adopt(parts[1]);
    parts_adopted = 3;
    const part_o = try g.adopt(parts[2]);

    // Pad-concat ONLY the short suffix [P .. lens[i]) across slots (slice quantized triples BEFORE dequantizing).
    const zero = try g.scalar(0, dt);
    const k_parts = try g.a.alloc(Array, n);
    defer g.a.free(k_parts);
    const v_parts = try g.a.alloc(Array, n);
    defer g.a.free(v_parts);
    const slen_buf = try g.a.alloc(u32, n);
    defer g.a.free(slen_buf);
    for (0..n) |i| {
        const suf = lens[i] - p_c;
        slen_buf[i] = @intCast(suf);
        var ks: Array = undefined;
        var vs: Array = undefined;
        if (use_q8) {
            const kq_s = try g.sliceAxis(views[i].k_triple_q, 2, p_c, lens[i]);
            const ks_s = try g.sliceAxis(views[i].k_triple_scales, 2, p_c, lens[i]);
            const kb_s = try g.sliceAxis(views[i].k_triple_biases, 2, p_c, lens[i]);
            const vq_s = try g.sliceAxis(views[i].v_triple_q, 2, p_c, lens[i]);
            const vs_s = try g.sliceAxis(views[i].v_triple_scales, 2, p_c, lens[i]);
            const vb_s = try g.sliceAxis(views[i].v_triple_biases, 2, p_c, lens[i]);
            const kd = blk: {
                var arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(arr);
                try mlx.check(mlx.mlx_dequantize(&arr, kq_s, ks_s, kb_s, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, mlx.mlx_optional_dtype{ .value = dt, .has_value = true }, g.s));
                break :blk arr;
            };
            ks = try g.adopt(kd);
            const vd = blk: {
                var arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(arr);
                try mlx.check(mlx.mlx_dequantize(&arr, vq_s, vs_s, vb_s, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, mlx.mlx_optional_dtype{ .value = dt, .has_value = true }, g.s));
                break :blk arr;
            };
            vs = try g.adopt(vd);
        } else {
            ks = try g.sliceAxis(views[i].k, 2, p_c, lens[i]);
            vs = try g.sliceAxis(views[i].v, 2, p_c, lens[i]);
        }
        const pad_hi = max_suf - suf;
        if (pad_hi > 0) {
            const hi = [_]c_int{pad_hi};
            ks = try g.call(mlx.mlx_pad, .{ ks, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
            vs = try g.call(mlx.mlx_pad, .{ vs, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
        }
        k_parts[i] = ks;
        v_parts[i] = vs;
    }
    const k_suf = try chunkedConcat0(g, k_parts);
    const v_suf = try chunkedConcat0(g, v_parts);
    const slen_arr = try g.fromSlice(u32, slen_buf, &.{@intCast(n)});
    const p2_vals = [_]u32{ @intCast(n), @intCast(seq), @intCast(max_suf), nsplit, @intCast(hk) };
    const p2_arr = try g.fromSlice(u32, &p2_vals, &.{5});

    const merged = try mergeApply(q, part_m, part_l, part_o, k_suf, v_suf, slen_arr, p2_arr, sc_arr, @intCast(n), hq, seq, d, gqa, g.s);
    const out = try parent.keep(try g.adopt(merged));
    if (!engaged_logged) {
        engaged_logged = true;
        log.info("[cascade] shared-prefix attention engaged (N={d}, P={d}, max_suf={d}, q8={any}, splits={d})\n", .{
            n, prefix_len, max_suf, use_q8, nsplit,
        });
    }
    return out;
}

fn chunkedConcat0(g: *Graph, items: []const Array) !Array {
    if (items.len == 1) return items[0];
    const CHUNK = 32;
    if (items.len <= CHUNK) return g.concat(items, 0);
    const n_chunks = (items.len + CHUNK - 1) / CHUNK;
    const chunks = try g.a.alloc(Array, n_chunks);
    defer g.a.free(chunks);
    for (0..n_chunks) |ci| {
        const s0 = ci * CHUNK;
        const s1 = @min(items.len, s0 + CHUNK);
        chunks[ci] = if (s1 - s0 == 1) items[s0] else try g.concat(items[s0..s1], 0);
    }
    return g.concat(chunks, 0);
}

// ── Tests ──

test "CascadeAttention: matches dense SDPA across BF16 and 8-bit KV, strided KV_CAP, seq=1 and seq=4 causal" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const N: usize = 4;
    const Hk: c_int = 2;
    const GQA: c_int = 4;
    const Hq: c_int = Hk * GQA;
    const D: c_int = 64;
    const P: u32 = 4096;
    const KV_CAP: c_int = 4352; // > lens[i] to verify non-contiguous strided reads!
    const lens = [_]c_int{ 4110, 4125, 4104, 4140 };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    var prng = std.Random.DefaultPrng.init(0xCA5C_ADE1);
    const rng = prng.random();

    // Build shared prefix [1, Hk, P, D] in bf16.
    const p_host = try a.alloc(f32, @intCast(Hk * @as(c_int, @intCast(P)) * D));
    defer a.free(p_host);
    for (p_host) |*v| v.* = rng.floatNorm(f32) * 0.25;
    const vp_host = try a.alloc(f32, p_host.len);
    defer a.free(vp_host);
    for (vp_host) |*v| v.* = rng.floatNorm(f32) * 0.25;

    for ([_]c_int{ 1, 4 }) |seq| {
        for ([_]bool{ false, true }) |use_q8| {
            var g = Graph.init(a, s);
            defer g.deinit();

            const q_host = try a.alloc(f32, @intCast(@as(c_int, @intCast(N)) * Hq * seq * D));
            defer a.free(q_host);
            for (q_host) |*v| v.* = rng.floatNorm(f32) * 0.3;
            const q = try g.astype(try g.fromSlice(f32, q_host, &.{ @intCast(N), Hq, seq, D }), .bfloat16);

            var views: [N]DenseKVView = undefined;
            var refs: [N]Array = undefined;
            for (0..N) |i| {
                const l = lens[i];
                const full_k_host = try a.alloc(f32, @intCast(Hk * KV_CAP * D));
                defer a.free(full_k_host);
                const full_v_host = try a.alloc(f32, full_k_host.len);
                defer a.free(full_v_host);
                @memset(full_k_host, 0);
                @memset(full_v_host, 0);
                for (0..@intCast(Hk)) |h| {
                    const p_u: usize = @intCast(P);
                    const cap_u: usize = @intCast(KV_CAP);
                    const d_u: usize = @intCast(D);
                    const l_u: usize = @intCast(l);
                    @memcpy(full_k_host[(h * cap_u) * d_u .. (h * cap_u + p_u) * d_u], p_host[(h * p_u) * d_u .. (h * p_u + p_u) * d_u]);
                    @memcpy(full_v_host[(h * cap_u) * d_u .. (h * cap_u + p_u) * d_u], vp_host[(h * p_u) * d_u .. (h * p_u + p_u) * d_u]);
                    for (p_u..l_u) |t| {
                        for (0..d_u) |dd| {
                            full_k_host[(h * cap_u + t) * d_u + dd] = rng.floatNorm(f32) * 0.25;
                            full_v_host[(h * cap_u + t) * d_u + dd] = rng.floatNorm(f32) * 0.25;
                        }
                    }
                }
                const k_buf = try g.astype(try g.fromSlice(f32, full_k_host, &.{ 1, Hk, KV_CAP, D }), .bfloat16);
                const v_buf = try g.astype(try g.fromSlice(f32, full_v_host, &.{ 1, Hk, KV_CAP, D }), .bfloat16);
                if (!use_q8) {
                    const k_view = try g.sliceAxis(k_buf, 2, 0, l);
                    const v_view = try g.sliceAxis(v_buf, 2, 0, l);
                    views[i] = .{ .k = k_view, .v = v_view, .owned = false, .kv_cap = KV_CAP };
                } else {
                    var kqv = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(kqv);
                    try mlx.check(mlx.mlx_quantize(&kqv, k_buf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
                    var vqv = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(vqv);
                    try mlx.check(mlx.mlx_quantize(&vqv, v_buf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
                    var kq = mlx.mlx_array_new();
                    var ks = mlx.mlx_array_new();
                    var kb = mlx.mlx_array_new();
                    var vq = mlx.mlx_array_new();
                    var vs = mlx.mlx_array_new();
                    var vb_a = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_vector_array_get(&kq, kqv, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&ks, kqv, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&kb, kqv, 2));
                    try mlx.check(mlx.mlx_vector_array_get(&vq, vqv, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&vs, vqv, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&vb_a, vqv, 2));
                    const kq_v = try g.sliceAxis(try g.adopt(kq), 2, 0, l);
                    const ks_v = try g.sliceAxis(try g.adopt(ks), 2, 0, l);
                    const kb_v = try g.sliceAxis(try g.adopt(kb), 2, 0, l);
                    const vq_v = try g.sliceAxis(try g.adopt(vq), 2, 0, l);
                    const vs_v = try g.sliceAxis(try g.adopt(vs), 2, 0, l);
                    const vb_v = try g.sliceAxis(try g.adopt(vb_a), 2, 0, l);
                    var kd = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_dequantize(&kd, kq_v, ks_v, kb_v, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true }, s));
                    var vd = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_dequantize(&vd, vq_v, vs_v, vb_v, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true }, s));
                    views[i] = .{
                        .k = try g.adopt(kd),
                        .v = try g.adopt(vd),
                        .owned = false,
                        .k_triple_q = kq_v,
                        .k_triple_scales = ks_v,
                        .k_triple_biases = kb_v,
                        .v_triple_q = vq_v,
                        .v_triple_scales = vs_v,
                        .v_triple_biases = vb_v,
                        .has_quant_triple = true,
                        .bits = 8,
                        .group_size = 64,
                        .kv_cap = KV_CAP,
                    };
                }
                const qi = try g.sliceAxis(q, 0, @intCast(i), @intCast(i + 1));
                const mode: [*:0]const u8 = if (seq > 1) "causal" else "";
                refs[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qi, views[i].k, views[i].v, scale, mode, Array{}, Array{}, false });
            }

            const got = (try attend(&g, q, &views, &lens, P, seq, scale)).?;
            const ref = try g.concat(&refs, 0);
            const got_f32 = try g.astype(got, .float32);
            const ref_f32 = try g.astype(ref, .float32);
            try ops.evalMany(&.{ got_f32, ref_f32 });
            const gd = mlx.mlx_array_data_float32(got_f32).?;
            const rd = mlx.mlx_array_data_float32(ref_f32).?;
            const total: usize = @intCast(@as(c_int, @intCast(N)) * Hq * seq * D);
            var max_diff: f32 = 0;
            for (0..total) |j| max_diff = @max(max_diff, @abs(gd[j] - rd[j]));
            try testing.expect(max_diff < 2e-2);
        }
    }
}

test "KVCache prefix_info: preserved on truncate past prefix_len, cleared on truncate below or compactRows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const KVCache = @import("../../kv/cache.zig").KVCache;
    const cache_ops_for = @import("../../kv/cache_ops.zig").For(@import("../../kv/cache_ops.zig").Entry);
    const a = testing.allocator;
    const s = mlx.gpuStream();

    var kv = try KVCache.init(a, 1);
    defer kv.deinit();
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    var v0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v0);
    try mlx.check(mlx.mlx_zeros(&k0, &[_]c_int{ 1, 2, 16, 64 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v0, &[_]c_int{ 1, 2, 16, 64 }, 4, .bfloat16, s));
    var vw = try kv.update(0, k0, v0, s, 0);
    vw.deinit();

    kv.setPrefixInfo(42, 12);
    var slot: cache_ops_for.Slot = .{ .kv = &kv };
    const pinfo = cache_ops_for.ops.prefixInfoOp().?;
    var pid: u64 = 0;
    var plen: u32 = 0;
    pinfo(slot.handle(), 0, &pid, &plen);
    try testing.expectEqual(@as(u64, 42), pid);
    try testing.expectEqual(@as(u32, 12), plen);

    // Truncate to 14 (>= prefix_len=12): prefix_info MUST be preserved!
    try kv.truncate(14, s);
    pinfo(slot.handle(), 0, &pid, &plen);
    try testing.expectEqual(@as(u64, 42), pid);
    try testing.expectEqual(@as(u32, 12), plen);

    // Truncate to 8 (< prefix_len=12): prefix_info MUST be cleared!
    try kv.truncate(8, s);
    pinfo(slot.handle(), 0, &pid, &plen);
    try testing.expectEqual(@as(u64, 0), pid);
    try testing.expectEqual(@as(u32, 0), plen);

    // Re-tag at 6 and compactRows at base=4 (< prefix_len=6): MUST be cleared!
    kv.setPrefixInfo(99, 6);
    try kv.compactRows(4, &.{ 1, 2 }, s);
    pinfo(slot.handle(), 0, &pid, &plen);
    try testing.expectEqual(@as(u64, 0), pid);
    try testing.expectEqual(@as(u32, 0), plen);
}
