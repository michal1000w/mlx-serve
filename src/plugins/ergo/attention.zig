const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const block = @import("../../sdk/bases/block.zig");
const kv = @import("../../sdk/bases/kv.zig");
const sliding = @import("../../sdk/bases/blocks/sliding.zig");
const sliding_ring = @import("../../sdk/config/sliding_ring.zig");
const Config = @import("model_config.zig").Config;
const Array = ops.Array;

/// Projected BF16 QKV to BF16 context, before the output projection.
pub fn attend(c: *block.Ctx, cfg: *const Config, qkv: Array, q_norm: Array, k_norm: Array) !Array {
    if (c.slots != 1 or c.rows < 1 or c.positions.len != 1 or c.caches.len != 1)
        return error.InvalidErgoAttentionContext;

    const g = c.g;
    const d: c_int = @intCast(cfg.head_dim);
    const hq: c_int = @intCast(cfg.num_attention_heads);
    const hk: c_int = @intCast(cfg.num_key_value_heads);
    const fused = try g.reshape(qkv, &.{ 1, c.rows, hq + 2 * hk, d });
    const q_heads = try g.sliceAxis(fused, 2, 0, hq);
    const k_heads = try g.sliceAxis(fused, 2, hq, hq + hk);
    const v = try g.transpose(try g.sliceAxis(fused, 2, hq + hk, hq + 2 * hk), &.{ 0, 2, 1, 3 });
    const eps: f32 = @floatCast(cfg.rms_norm_eps);
    var q = try normHeads(g, q_heads, q_norm, eps);
    var k = try normHeads(g, k_heads, k_norm, eps);

    const global = cfg.isGlobal(c.layer);
    const offset: c_int = @intCast(c.offset());
    if (cfg.hasRope(c.layer)) {
        const rotated = try rotateQk(c, q, k, d, cfg.rope_theta);
        q, k = rotated;
    }
    if (global) {
        if (cfg.global_attention_scale) |scale| {
            const gain = try g.scalar(@floatCast(@sqrt(scale)), .bfloat16);
            q = try g.mul(q, gain);
            k = try g.mul(k, gain);
        }
    }

    const window = if (global) 0 else cfg.local_attention_window;
    const keep = sliding.view(window, d, offset + c.rows, c.rows).span;
    const ring = @max(sliding_ring.rows(window), keep);
    var cache = try kv.appendSliding(c, c.cache(), k, v, keep, window, ring);
    defer kv.release(c, &cache);
    const view = kv.dense(cache);
    const kv_len = ops.shape(view.k)[2];

    const scale = 1 / @sqrt(@as(f32, @floatFromInt(d)));
    const extra = if (c.mask_add.ctx != null and (global or !c.mask_add_global_only))
        try trimMask(g, c.mask_add, kv_len)
    else
        Array{};
    const out = if (c.mode == .verify and c.wide())
        try verifyRows(g, q, view.k, view.v, c.rows, kv_len, window, scale, extra)
    else blk: {
        var mask: Array = .{};
        if (window > 0) {
            if (c.wide()) {
                mask = try sliding.bandOnce(c, c.rows, kv_len, @intCast(window));
            } else if (kv_len > window) {
                mask = try sliding.decodeOnce(c, kv_len, @intCast(window));
            }
        }
        if (extra.ctx != null) {
            if (mask.ctx == null and c.wide()) mask = try sliding.causalMask(g, c.rows, kv_len);
            mask = if (mask.ctx == null) extra else try g.add(mask, extra);
        }
        break :blk try g.sdpa(q, view.k, view.v, scale, if (mask.ctx != null) .{ .array = mask } else if (c.wide()) .causal else .none);
    };
    return g.reshape(try g.transpose(out, &.{ 0, 2, 1, 3 }), &.{ 1, c.rows, hq * d });
}

fn trimMask(g: *ops.Graph, input: Array, kv_len: c_int) !Array {
    const shape = ops.shape(input);
    const axis = shape.len - 1;
    const cols = shape[axis];
    const tail = if (cols > kv_len) try g.sliceAxis(input, axis, cols - kv_len, cols) else input;
    return g.astype(tail, .bfloat16);
}

// Each verify query uses the same visible KV span and SDPA reduction as one decode.
fn verifyRows(g: *ops.Graph, q: Array, k: Array, v: Array, rows: c_int, kv_len: c_int, window: u32, scale: f32, extra: Array) !Array {
    const attended = try g.a.alloc(Array, @intCast(rows));
    defer g.a.free(attended);
    for (attended, 0..) |*out, row| {
        const r: c_int = @intCast(row);
        const end = kv_len - rows + r + 1;
        const start = if (window == 0) 0 else @max(0, end - @as(c_int, @intCast(window)));
        const query = try g.sliceAxis(q, 2, r, r + 1);
        const keys = try g.sliceAxis(k, 2, start, end);
        const values = try g.sliceAxis(v, 2, start, end);
        const mask: ops.Mask = if (extra.ctx == null)
            .none
        else
            .{ .array = try g.slice(extra, &.{ 0, 0, r, start }, &.{ 1, 1, r + 1, end }) };
        out.* = try g.sdpa(query, keys, values, scale, mask);
    }
    return g.concat(attended, 2);
}

fn rotateQk(c: *const block.Ctx, q: Array, k: Array, dim: c_int, theta: f64) ![2]Array {
    var sc = c.g.scope();
    defer sc.deinit();
    const pairs = @divExact(dim, 2);
    const q_heads = ops.shape(q)[1];
    const head_count = q_heads + ops.shape(k)[1];
    const table = try ropeAngles(c, dim, theta);
    const shape = [_]c_int{ 1, 1, c.rows, pairs, 1 };
    const cos = try sc.reshape(try sc.sliceAxis(table, 0, 0, 1), &shape);
    const sin = try sc.reshape(try sc.sliceAxis(table, 0, 1, 2), &shape);

    const heads = try sc.concat(&.{ q, k }, 1);
    const fp32 = try sc.astype(heads, .float32);
    const interleaved = try sc.reshape(fp32, &.{ 1, head_count, c.rows, pairs, 2 });
    const even = try sc.sliceAxis(interleaved, 4, 0, 1);
    const odd = try sc.sliceAxis(interleaved, 4, 1, 2);
    const re = try sc.sub(try sc.mul(even, cos), try sc.mul(odd, sin));
    const im = try sc.add(try sc.mul(odd, cos), try sc.mul(even, sin));
    const rotated = try sc.astype(try sc.concat(&.{ re, im }, 4), .bfloat16);
    const flat = try sc.reshape(rotated, &.{ 1, head_count, c.rows, dim });
    return .{
        try c.g.keep(try sc.sliceAxis(flat, 1, 0, q_heads)),
        try c.g.keep(try sc.sliceAxis(flat, 1, q_heads, head_count)),
    };
}

fn ropeAngles(c: *const block.Ctx, dim: c_int, theta: f64) !Array {
    const key: block.Memo.Key = .{ .what = .angles, .n = .{ c.offset(), c.rows, dim, @bitCast(theta), 0, 0, 0 } };
    if (c.recall(key)) |table| return table;

    const rows: usize = @intCast(c.rows);
    const pairs: usize = @intCast(@divExact(dim, 2));
    const count = rows * pairs;
    const buf = try c.g.a.alloc(f32, 2 * count);
    defer c.g.a.free(buf);
    const base: f32 = @floatCast(theta);
    for (0..pairs) |pair| {
        const exponent: f32 = @as(f32, @floatFromInt(pair)) / @as(f32, @floatFromInt(pairs));
        const divisor: f32 = @floatCast(std.math.pow(f64, base, exponent));
        const inverse: f32 = 1 / divisor;
        for (0..rows) |row| {
            const position: f64 = @floatFromInt(@as(usize, c.offset()) + row);
            const phase = position * @as(f64, inverse);
            const i = row * pairs + pair;
            buf[i] = roundedBf16(@floatCast(@cos(phase)));
            buf[count + i] = roundedBf16(@floatCast(@sin(phase)));
        }
    }
    // BF16-rounded constants are stored widened so both products accumulate in FP32.
    return c.remember(key, try c.g.fromSlice(f32, buf, &.{ 2, c.rows, @intCast(pairs) }));
}

fn roundedBf16(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    const bits: u32 = @bitCast(x);
    return @bitCast((bits +% (0x7fff + ((bits >> 16) & 1))) & 0xffff0000);
}

fn normHeads(g: *ops.Graph, heads: Array, weight: Array, eps: f32) !Array {
    const normalized = try g.rmsNorm(try g.astype(heads, .float32), try g.astype(weight, .float32), eps);
    return g.transpose(try g.astype(normalized, .bfloat16), &.{ 0, 2, 1, 3 });
}

test "Ergo attention matches the local and global BF16 oracle on Metal" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const cache = @import("../../sdk/testing/cache_ops.zig");
    const a = std.testing.allocator;
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g = ops.Graph.init(a, stream);
    defer g.deinit();
    var shared = block.Shared.init(1e-12, 1e-12);
    defer shared.deinit();
    var cfg = try Config.parse(a, @import("model_config.zig").checkpoint_config);
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 4;
    cfg.local_attention_window = 2;
    cfg.global_attention_scale = 2;

    const qkv = try g.astype(try g.fromSlice(f32, &.{
        0,   0,   0,    0,    0,   0,   0,    0,   1,    0.2,  0.3, 0.4,  0.1, 0,   2,   -3,
        1,   0.2, 0.5,  -0.3, 0.3, 0.5, -0.1, 0.6, 0.65, -0.3, 0.2, -0.1, 2,   4.2, 3,   1,
        0.3, 0.2, -0.8, 0.1,  1,   0.1, 0.2,  0.4, 0.2,  -0.6, 0.1, 0.95, 8,   10,  0.1, -0.34,
    }, &.{ 1, 3, 16 }), .bfloat16);
    const q_norm = try g.fromSlice(f32, &.{ 0.91, 1.3, 0.39, 0.6 }, &.{4});
    const k_norm = try g.fromSlice(f32, &.{ 1.02, 0.51, 0.67, 1.4 }, &.{4});
    const cases = [_]struct { layer: u32, gold: [16]f32 }{
        .{ .layer = 0, .gold = .{ 1.46875, 3.015625, 2.71875, -0.125, 1.234375, 2.5, 2.59375, -0.609375, 5.78125, 7.84375, 1.171875, 0.1552734375, 5.71875, 7.78125, 1.1953125, 0.166015625 } },
        .{ .layer = 3, .gold = .{ 1.09375, 2.1875, 2.53125, -0.90625, 0.306640625, 0.455078125, 2.109375, -2.5625, 2.1875, 3.171875, 1.921875, -1.3046875, 1.3046875, 2.03125, 2.125, -1.640625 } },
    };
    for (cases) |case| {
        var slot = try cache.TestCache.init(a, 4);
        defer slot.deinit();
        var c: block.Ctx = .{
            .g = &g,
            .mode = .decode,
            .rows = 1,
            .positions = &.{1048574},
            .caches = &.{slot.handle()},
            .cache_ops = &cache.ops,
            .layer = case.layer,
            .shared = &shared,
        };
        _ = try attend(&c, &cfg, try g.sliceAxis(qkv, 1, 0, 1), q_norm, k_norm);
        c.mode = .verify;
        c.rows = 2;
        c.positions = &.{1048575};
        const out = try attend(&c, &cfg, try g.sliceAxis(qkv, 1, 1, 3), q_norm, k_norm);
        try std.testing.expectEqual(.bfloat16, ops.dtype(out));
        try std.testing.expectEqualSlices(c_int, &.{ 1, 2, 8 }, ops.shape(out));
        const values = try g.contiguous(try g.astype(out, .float32));
        try ops.eval(values);
        for (case.gold, mlx.mlx_array_data_float32(values).?[0..16]) |want, got|
            try std.testing.expectApproxEqAbs(want, got, 0.065);

        var masked_slot = try cache.TestCache.init(a, 4);
        defer masked_slot.deinit();
        c.caches = &.{masked_slot.handle()};
        c.mode = .prefill;
        c.rows = 1;
        c.positions = &.{1048574};
        _ = try attend(&c, &cfg, try g.sliceAxis(qkv, 1, 0, 1), q_norm, k_norm);
        c.mode = .verify;
        c.rows = 2;
        c.positions = &.{1048575};
        const blocked = -std.math.inf(f32);
        c.mask_add = try g.fromSlice(f32, &.{ blocked, 0, blocked, blocked, blocked, 0 }, &.{ 1, 1, 2, 3 });
        const masked = try attend(&c, &cfg, try g.sliceAxis(qkv, 1, 1, 3), q_norm, k_norm);
        const masked_f32 = try g.contiguous(try g.astype(masked, .float32));
        const gold = try g.astype(try g.astype(try g.fromSlice(f32, &.{
            2, 4.2, 3,   1,     2, 4.2, 3,   1,
            8, 10,  0.1, -0.34, 8, 10,  0.1, -0.34,
        }, &.{ 1, 2, 8 }), .bfloat16), .float32);
        try ops.evalMany(&.{ masked_f32, gold });
        try std.testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(gold).?[0..16], mlx.mlx_array_data_float32(masked_f32).?[0..16]);
    }
}

test "Ergo attention stores the reference BF16 RoPE key at the last context position" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const cache = @import("../../sdk/testing/cache_ops.zig");
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var cfg = try Config.parse(a, @import("model_config.zig").checkpoint_config);
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    var shared = block.Shared.init(1e-12, 1e-12);
    defer shared.deinit();
    var slot = try cache.TestCache.init(a, 1);
    defer slot.deinit();
    var ctx: block.Ctx = .{
        .g = &g,
        .mode = .decode,
        .rows = 1,
        .positions = &.{1048575},
        .caches = &.{slot.handle()},
        .cache_ops = &cache.ops,
        .shared = &shared,
    };
    const qkv = try g.ones(&.{ 1, 1, 384 }, .bfloat16);
    const q_norm = try g.ones(&.{128}, .float32);
    var gains: [128]f32 = @splat(1);
    gains[0] = 0.625;
    gains[1] = 0.625;
    gains[7] = 0;
    const k_norm = try g.fromSlice(f32, &gains, &.{128});
    _ = try attend(&ctx, &cfg, qkv, q_norm, k_norm);

    var view: @import("../../abi/plugin.zig").KvView = .{};
    try std.testing.expect(cache.ops.view(slot.handle(), 0, .{ .ctx = s.ctx }, &view).isOk());
    defer cache.ops.release(&view);
    const k = try g.contiguous(.{ .ctx = view.k.ctx });
    try ops.eval(k);
    const bits = mlx.mlx_array_data_bfloat16(k).?;
    // Reference inverse frequency is FP32, phase FP64, and both trigonometric values BF16.
    try std.testing.expectEqualSlices(u16, &.{ 0x3c4f, 0x3f80 }, bits[6..8]);
    try std.testing.expectEqualSlices(u16, &.{ 0x3f61, 0x3ddc }, bits[0..2]);
}

test "Ergo attention verifies the serial BF16 rows across the local window and on global layers" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const cache = @import("../../sdk/testing/cache_ops.zig");
    const abi = @import("../../abi/plugin.zig");
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const cfg = try Config.parse(a, @import("model_config.zig").checkpoint_config);
    var shared = block.Shared.init(1e-12, 1e-12);
    defer shared.deinit();

    const prefix = 520;
    const rows = 9;
    const head_dim = 128;
    const kv_heads = 8;
    const width = 64 * head_dim;
    var prng = std.Random.DefaultPrng.init(792);
    const rng = prng.random();
    const history_k = try attentionFixture(&g, rng, &.{ 1, kv_heads, prefix, head_dim });
    const history_v = try attentionFixture(&g, rng, &.{ 1, kv_heads, prefix, head_dim });
    const qkv = try attentionFixture(&g, rng, &.{ 1, rows, width + 2 * kv_heads * head_dim });
    const norm = try g.ones(&.{head_dim}, .float32);
    const stream: abi.Stream = .{ .ctx = s.ctx };
    for ([_]u32{ 0, 3 }) |layer| {
        var serial = try cache.TestCache.init(a, 4);
        defer serial.deinit();
        var verify = try cache.TestCache.init(a, 4);
        defer verify.deinit();
        for ([_]*cache.TestCache{ &serial, &verify }) |slot| {
            var tail: abi.KvView = .{};
            try std.testing.expect(cache.ops.append(slot.handle(), layer, .{ .ctx = history_k.ctx }, .{ .ctx = history_v.ctx }, 0, stream, &tail).isOk());
            cache.ops.release(&tail);
        }
        var sc = g.scope();
        defer sc.deinit();
        var memo: block.Memo = .{ .g = &sc };
        var ctx: block.Ctx = .{
            .g = &sc,
            .mode = .verify,
            .rows = rows,
            .positions = &.{prefix},
            .caches = &.{verify.handle()},
            .cache_ops = &cache.ops,
            .layer = layer,
            .shared = &shared,
            .memo = &memo,
        };
        const wide = try attend(&ctx, &cfg, qkv, norm, norm);
        var single: [rows]Array = undefined;
        for (&single, 0..) |*out, row| {
            const r: c_int = @intCast(row);
            ctx.mode = .decode;
            ctx.rows = 1;
            ctx.positions = &.{prefix + @as(u32, @intCast(row))};
            ctx.caches = &.{serial.handle()};
            out.* = try attend(&ctx, &cfg, try sc.sliceAxis(qkv, 1, r, r + 1), norm, norm);
        }
        const expected = try sc.contiguous(try sc.concat(&single, 1));
        const actual = try sc.contiguous(wide);
        try ops.evalMany(&.{ expected, actual });
        try std.testing.expectEqualSlices(c_int, &.{ 1, rows, width }, ops.shape(actual));
        const before = mlx.mlx_array_data_bfloat16(expected).?[0 .. rows * width];
        const after = mlx.mlx_array_data_bfloat16(actual).?[0 .. rows * width];
        for (before, after, 0..) |want, got, i|
            if (want != got) {
                std.debug.print("Ergo attention layer {d}, row {d}, channel {d}: serial {x}, verify {x}\n", .{ layer, i / width, i % width, want, got });
                return error.AttentionWidthDrift;
            };
    }
}

fn attentionFixture(g: *ops.Graph, rng: std.Random, shape: []const c_int) !Array {
    var count: usize = 1;
    for (shape) |dim| count *= @intCast(dim);
    const values = try g.a.alloc(f32, count);
    defer g.a.free(values);
    for (values) |*v| v.* = rng.float(f32) * 2 - 1;
    return g.astype(try g.fromSlice(f32, values, shape), .bfloat16);
}
