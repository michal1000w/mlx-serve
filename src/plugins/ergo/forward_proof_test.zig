const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const KVCache = @import("../../sdk/kv/cache.zig").KVCache;
const cache_ops = @import("../../sdk/kv/cache_ops.zig");
const cache = cache_ops.For(cache_ops.Entry);
const ring = @import("../../sdk/config/sliding_ring.zig");
const Config = @import("model_config.zig").Config;
const model = @import("model_config.zig");
const weights = @import("weights.zig");
const forward = @import("forward.zig").tableForward;
const Graph = ops.Graph;
const Array = ops.Array;

const hidden = 8192;
const vocabulary = 16;
const experts = 8;
const window = 8;
const prefix: u32 = @intCast(KVCache.nextCapacity(0, ring.rows(window) + ring.drop_align) - 3);
const proposal = [_]u32{ 1, 5, 6, 2, 9, 8, 3, 10, 4 };

fn randomFloat(g: *Graph, shape: []const c_int, rng: std.Random) !Array {
    var count: usize = 1;
    for (shape) |dim| count *= @intCast(dim);
    const data = try g.a.alloc(f32, count);
    defer g.a.free(data);
    for (data) |*x| x.* = rng.float(f32) * 2 - 1;
    return g.fromSlice(f32, data, shape);
}

fn full(g: *Graph, shape: []const c_int, v: f32) !Array {
    return g.full(shape, try g.scalar(v, .float32), .float32);
}

fn w8(g: *Graph, n: c_int, k: c_int, gain: f32, random: std.Random) !weights.W8 {
    const data = try g.a.alloc(i8, @intCast(n * k));
    defer g.a.free(data);
    for (data) |*q| q.* = @intCast(random.intRangeAtMost(i16, -2, 2));
    return .{
        .q = try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ n, k }, 2, .int8)),
        .scale = try full(g, &.{n}, gain),
    };
}

fn sharedW8(g: *Graph, k: c_int, n: c_int, gain: f32, random: std.Random) !weights.W8 {
    var projection = try w8(g, k, n, gain, random);
    projection.input_major = true;
    return projection;
}

fn packedBank(g: *Graph, rng: std.Random, gain: f32) !weights.CVQ {
    const rates = [_]u32{ 5, 8 };
    const data = try g.a.alloc(u8, 65536 * (5 + 8));
    defer g.a.free(data);
    rng.bytes(data);
    var slabs: [experts * 32][4]u32 = undefined;
    for (&slabs, 0..) |*slab, i| {
        const rate_index = (i / 32 + i % 32) % 2;
        slab.* = .{ if (rate_index == 0) 0 else 5 * 65536, 0, rates[rate_index], 0 };
    }
    const gains = try full(g, &.{ experts, 4096 }, gain);
    const vary = try randomFloat(g, &.{ experts, 4096 }, rng);
    return .{
        .codes = try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ 13, 65536 }, 2, .uint8)),
        .slabs = try g.fromSlice(u32, (@as(*const [experts * 32 * 4]u32, @ptrCast(&slabs))), &.{ experts, 32, 4 }),
        .scale = try g.mul(gains, try g.addScalar(vary, 2)),
    };
}

fn seed(g: *Graph, c: *KVCache, keys: Array, values: Array) !void {
    var slot: cache.Slot = .{ .kv = c };
    var out: abi.KvView = .{};
    try std.testing.expect(cache.ops.append_ring(slot.handle(), 0, .{ .ctx = keys.ctx }, .{ .ctx = values.ctx }, window, window, ring.rows(window), .{ .ctx = g.s.ctx }, &out).isOk());
    cache.ops.release(&out);
    try std.testing.expectEqual(@as(usize, prefix), c.seqLen(0));
    try std.testing.expectEqual(@as(usize, prefix), c.step);
    try std.testing.expectEqual(@as(usize, 0), c.entries[0].base);
}

const Result = struct { logits: Array, tap: Array };

fn run(g: *Graph, cfg: *const Config, w: *const weights.Weights, kv: *KVCache, pos: u32, mode: abi.Mode, tokens: []const u32) !Result {
    var slot: cache.Slot = .{ .kv = kv };
    var taps: [1]abi.Array = @splat(.{});
    var out: abi.ForwardOut = .{ .captured = &taps };
    const req: abi.Forward = .{
        .mode = mode,
        .logits = .all_rows,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .positions = .of(&.{pos}),
        .caches = .of(&.{slot.handle()}),
        .cache_ops = &cache.ops,
        .capture_layers = .of(&.{0}),
    };
    const verdict = forward(cfg, w, g.s, &req, &out);
    if (!verdict.isOk()) {
        std.debug.print("Ergo forward {t} refused: {s}\n", .{ mode, verdict.why.slice() });
        return error.ForwardRefused;
    }
    try std.testing.expectEqualSlices(c_int, &.{ @intCast(tokens.len), vocabulary }, ops.shape(.{ .ctx = out.logits.ctx }));
    try std.testing.expectEqualSlices(c_int, &.{ 1, @intCast(tokens.len), hidden }, ops.shape(.{ .ctx = taps[0].ctx }));
    try std.testing.expectEqual(.float32, ops.dtype(.{ .ctx = out.logits.ctx }));
    try std.testing.expectEqual(.bfloat16, ops.dtype(.{ .ctx = taps[0].ctx }));
    const got = Result{
        .logits = try g.adopt(.{ .ctx = out.logits.ctx }),
        .tap = try g.adopt(.{ .ctx = taps[0].ctx }),
    };
    try ops.evalMany(&.{ got.logits, got.tap });
    return got;
}

fn compare(g: *Graph, serial: Result, verify: Result, row: c_int) !void {
    var scope = g.scope();
    defer scope.deinit();
    const vg = &scope;
    const logits = try vg.contiguous(try vg.sliceAxis(verify.logits, 0, row, row + 1));
    const tap = try vg.contiguous(try vg.astype(try vg.sliceAxis(verify.tap, 1, row, row + 1), .float32));
    const serial_tap = try vg.contiguous(try vg.astype(serial.tap, .float32));
    try ops.evalMany(&.{ logits, tap, serial_tap });

    const want = mlx.mlx_array_data_float32(serial.logits).?[0..vocabulary];
    const got = mlx.mlx_array_data_float32(logits).?[0..vocabulary];
    try std.testing.expectEqual(std.mem.indexOfMax(f32, want), std.mem.indexOfMax(f32, got));
    for (want, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 0.01 + @abs(a) * 0.005);
    for (mlx.mlx_array_data_float32(serial_tap).?[0..hidden], mlx.mlx_array_data_float32(tap).?[0..hidden]) |a, b|
        try std.testing.expectApproxEqAbs(a, b, 0.008 + @abs(a) * 0.008);
}

test "Ergo routed verify matches serial decode across acceptance and ring rollover" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var cfg = try Config.parse(a, model.checkpoint_config);
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = vocabulary;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 8;
    cfg.local_attention_window = window;
    cfg.num_experts = experts;
    var prng = std.Random.DefaultPrng.init(614);
    const rng = prng.random();
    const unit = try full(&g, &.{hidden}, 1);
    const raw_gate = try full(&g, &.{hidden}, 0);
    const attn_norm = try full(&g, &.{@intCast(cfg.head_dim)}, 1);
    const layer: weights.Layer = .{
        .attn_norm = unit,
        .qkv = try w8(&g, 24, hidden, 1.0 / 128.0, rng),
        .q_norm = attn_norm,
        .k_norm = attn_norm,
        .out = try w8(&g, hidden, 8, 1.0 / 32.0, rng),
        .post_attn = unit,
        .attn_gate = raw_gate,
        .ffn_norm = unit,
        .ffn = .{ .moe = .{
            .up = try packedBank(&g, rng, 1.0 / 8192.0),
            .down = try packedBank(&g, rng, 1.0 / 4096.0),
            .shared = .{ .up = try sharedW8(&g, hidden, 8, 1.0 / 128.0, rng), .down = try sharedW8(&g, 8, hidden, 1.0 / 32.0, rng) },
            .gate = try g.astype(try g.mulScalar(try randomFloat(&g, &.{ hidden, experts }, rng), 1.0 / 128.0), .bfloat16),
            .bias = try g.fromSlice(f32, &.{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 }, &.{experts}),
            .norm = try full(&g, &.{ experts, hidden }, 1),
            .shared_norm = unit,
        } },
        .post_ffn = unit,
        .ffn_gate = raw_gate,
    };
    const lut = try g.astype(try g.addScalar(try g.arange(0, 256, 1, .int32), -128), .int8);
    const w: weights.Weights = .{
        .embed = try g.astype(try randomFloat(&g, &.{ vocabulary, hidden }, rng), .bfloat16),
        .lut = lut,
        .norm = unit,
        .head = try w8(&g, vocabulary, hidden, 1.0 / 128.0, rng),
        .layers = &.{layer},
    };
    const keys = try g.astype(try randomFloat(&g, &.{ 1, 1, prefix, 8 }, rng), .bfloat16);
    const values = try g.astype(try randomFloat(&g, &.{ 1, 1, prefix, 8 }, rng), .bfloat16);
    var serial_cache = try KVCache.init(a, 1);
    defer serial_cache.deinit();
    try seed(&g, &serial_cache, keys, values);

    const counts = [_]usize{ 1, 4, 9 }; // Anchor plus zero, partial, or full draft acceptance.
    var expected: [proposal.len]Result = undefined;
    var after_commit: [counts.len]Result = undefined;
    for (&proposal, 0..) |*token, row| {
        const pos: u32 = prefix + @as(u32, @intCast(row));
        expected[row] = try run(&g, &cfg, &w, &serial_cache, pos, .decode, @as(*const [1]u32, @ptrCast(token)));
        for (counts, 0..) |accepted, i| {
            if (row + 1 != accepted) continue;
            var snap = try serial_cache.snapshot();
            defer snap.deinit();
            after_commit[i] = try run(&g, &cfg, &w, &serial_cache, pos + 1, .decode, &.{15});
            try serial_cache.restore(&snap);
        }
    }

    for (counts, after_commit) |accepted, want| {
        var verify_cache = try KVCache.init(a, 1);
        defer verify_cache.deinit();
        try seed(&g, &verify_cache, keys, values);
        const block = try run(&g, &cfg, &w, &verify_cache, prefix, .verify, &proposal);
        for (expected, 0..) |row, idx| try compare(&g, row, block, @intCast(idx));
        try std.testing.expect(verify_cache.entries[0].base > 0);
        const committed: u32 = prefix + @as(u32, @intCast(accepted));
        try verify_cache.truncate(committed, g.s);
        try std.testing.expectEqual(@as(usize, committed), verify_cache.seqLen(0));
        try std.testing.expectEqual(@as(usize, committed), verify_cache.step);
        const got = try run(&g, &cfg, &w, &verify_cache, committed, .decode, &.{15});
        try std.testing.expectEqual(@as(usize, committed) + 1, verify_cache.step);
        try compare(&g, want, got, 0);
    }
}
