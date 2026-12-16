const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant = @import("../../abi/quant.zig");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const weights = @import("weights.zig");
const max_prefill_rows = @import("model_config.zig").max_prefill_rows;
const prefill_eval_every = 4;
pub const config = @import("config.zig");
pub const plugin = config.plugin;
const gpa = std.heap.c_allocator;

const Linear = @import("../../sdk/bases/blocks/linear.zig").Linear;

pub const table = abi.ModelTable{
    .name = .of(plugin.name),
    .claims = config.claims,
    .parse = config.parse,
    .free_parsed = config.freeParsed,
    .bill = bill,
    .load = load,
    .unload = unload,
    .forward = forward,
    .cache = &.{ .layout = config.cacheLayout },
    .weights = &.{ .resident_bytes = residentBytes },
    .spec = &.{ .trunk_weight = trunkWeight },
};

fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    const hidden: u64 = c.hidden_size;
    const k: u64 = c.num_experts_per_tok;
    // The FP32 expert projection, Walsh transform, normalization and weighted mix retain separate rows.
    const experts = k * (8 * hidden + 2 * c.moe_intermediate_size) * @sizeOf(f32);
    const w8 = @import("w8.zig");
    const width: u64 = c.shared_intermediate_size;
    const shared = if (c.pack_kind == .cvq_v23) blk: {
        const up: u64 = @intCast(w8.majorParts(@intCast(hidden)));
        const down: u64 = @intCast(w8.majorParts(@intCast(width)));
        break :blk (up * width + down * hidden) * @sizeOf(f32);
    } else 0;
    const grouped_up = @import("cvq_up_grouped.zig");
    const grouped = if (c.pack_kind == .cvq_v23 and hidden == 8192 and c.num_experts == 256)
        @max(grouped_up.bytesPerRow(9, 256, false), grouped_up.bytesPerRow(32, 256, true))
    else
        0;
    const logits = @as(u64, c.vocab_size) * @sizeOf(f32);
    const captures = 5 * hidden * (@sizeOf(f32) + 2 * @sizeOf(u16));
    out.* = .{ .prefill_streams = prefill_eval_every * (experts + shared + grouped) + logits + captures };
}

fn draftEnabled(json: abi.Str) bool {
    const Settings = struct { ergo_dspark: bool = false };
    const settings = std.json.parseFromSlice(Settings, gpa, json.slice(), .{ .ignore_unknown_fields = true }) catch return false;
    defer settings.deinit();
    return settings.value.ergo_dspark;
}

fn validateBufferLimit(c: *const config.Config, limit: u64) !void {
    const embedding_element_bytes: u64 = if (c.pack_kind == .cvq_v23) @sizeOf(u16) else @sizeOf(f32);
    const embedding = @as(u64, c.vocab_size) * c.hidden_size * embedding_element_bytes;
    const coefficients = @as(u64, c.num_experts) * c.moe_intermediate_size * c.hidden_size;
    const bank = switch (c.pack_kind) {
        .cvq_v23, .mxfp4 => coefficients / 2,
        .mxfp8 => coefficients,
        .bf16 => coefficients * @sizeOf(u16),
    };
    if (limit < @max(embedding, bank)) return error.ErgoWeightExceedsMetalBufferLimit;
}

const residency = @import("../../mlx/residency.zig");
const Loaded = struct {
    wiring: ?residency.Check = null,
    cfg: config.Config,
    graph: ops.Graph,
    layers: [64]weights.Layer = undefined,
    model: weights.Weights = undefined,
    embedding: Linear = .{},
    draft: ?Linear = null,
};

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const source = ctx.weights orelse return error.NoWeightSource;
    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{
        .cfg = config.of(ctx.parsed).*,
        .graph = ops.Graph.init(gpa, .{ .ctx = ctx.stream.ctx }),
    };
    errdefer m.graph.deinit();
    if (m.cfg.num_hidden_layers > m.layers.len) return error.InvalidErgoLayers;
    m.model = try weights.loadResident(&m.graph, source, &m.cfg, m.layers[0..m.cfg.num_hidden_layers]);
    m.embedding = .{ .w = m.model.embed };
    if (draftEnabled(ctx.settings_json)) {
        if (m.graph.s.ctx == null) return error.ErgoRequiresMetal;
        const draft_head = @import("draft_head.zig");
        const head = m.model.head;
        const capacity = try residency.maxLoadCapacity();
        try capacity.requireAdditional(draft_head.conversionBytes(m.cfg.vocab_size, m.cfg.hidden_size));
        m.draft = draft_head.convert(&m.graph, head.q, head.scale) catch |err| {
            if (err == error.MlxError and mlx.latchedErrorIs(mlx.mlxErrorIsMemory)) return error.InsufficientMemory;
            return err;
        };
        try draft_head.shareCodes(&m.graph, &m.model.head.q, m.draft.?.w);
        _ = try checkWiring(m);
    }
    return m;
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const c = config.of(ctx.parsed);
    const cvq = c.pack_kind == .cvq_v23;
    if (!cvq and draftEnabled(ctx.settings_json)) {
        out.* = abi.Verdict.refuse(.unsupported, "ergo: DSpark requires a CVQ v2.3 target");
        return null;
    }
    if (ctx.weights != null and ctx.streamKind() == .cpu) {
        out.* = if (cvq) abi.Verdict.refuse(.unsupported, "ergo: CVQ inference requires a Metal stream") else abi.Verdict.refuse(.unsupported, "ergo: native inference requires a Metal stream");
        return null;
    }
    if (ctx.stream.ctx != null and ctx.streamKind() == .gpu) {
        if (mlx.cudaAvailable() or !mlx.metalKernelsAvailable()) {
            out.* = if (cvq) abi.Verdict.refuse(.unsupported, "ergo: CVQ inference requires Metal kernels") else abi.Verdict.refuse(.unsupported, "ergo: native inference requires Metal kernels");
            return null;
        }
        validateBufferLimit(c, mlx.maxBufferLength()) catch {
            out.* = switch (c.pack_kind) {
                .cvq_v23 => abi.Verdict.refuse(.unsupported, "ergo: Metal device cannot allocate the 4 GiB weight buffers"),
                .mxfp4, .mxfp8 => abi.Verdict.refuse(.unsupported, "ergo: Metal device cannot allocate the 8 GiB weight buffers"),
                .bf16 => abi.Verdict.refuse(.unsupported, "ergo: Metal device cannot allocate the 16 GiB weight buffers"),
            };
            return null;
        };
    }
    return loadModel(ctx) catch |err| {
        out.* = if (err == error.InsufficientMemory)
            abi.Verdict.refuse(.too_large, "InsufficientMemory")
        else
            .{ .code = .failed, .why = .of(@errorName(err)) };
        return null;
    };
}

fn unload(ptr: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(ptr));
    m.graph.deinit();
    gpa.destroy(m);
}

pub fn verifyWiring(ptr: *anyopaque) !void {
    _ = try checkWiring(ptr);
}

pub fn finalizeWiring(ptr: *anyopaque) !void {
    const report = try checkWiring(ptr);
    @import("../../sdk/util/log.zig").info("ergo: wired {d} MiB in Metal residency sets ({d} MiB capacity)\n", .{ report.wired >> 20, report.target >> 20 });
}

fn checkWiring(ptr: *anyopaque) !struct { wired: usize, target: usize } {
    const m: *Loaded = @ptrCast(@alignCast(ptr));
    _ = mlx.mlx_clear_cache();
    const policy = mlx.applyWiredPolicy();
    if (policy.mode != .max) return error.ErgoRequiresMaxWiring;
    const target = policy.target orelse return error.InsufficientMemory;
    const wired = try residency.verify(m.graph.s, target, 0);
    m.wiring = .{ .verified_generation = mlx.wired_generation_shared.get().load(.acquire) };
    return .{ .wired = wired, .target = target };
}

fn recheckWiring(m: *Loaded) !void {
    const limit = mlx.wired_limit_shared.get().load(.acquire);
    if (limit == 0) return error.InsufficientMemory;
    _ = try residency.verify(m.graph.s, limit, 0);
}

fn forward(ptr: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(ptr));
    if (f.rows > max_prefill_rows) return abi.Verdict.refuse(.unsupported, "ergo: forward exceeds the 32-row CVQ limit");
    const status = wiringStatus(m);
    if (!status.isOk()) return status;
    var bounded = f.*;
    if (bounded.mode == .prefill and bounded.rows > 1) {
        bounded.eval_every = if (f.eval_every == 0) prefill_eval_every else @min(f.eval_every, prefill_eval_every);
    }
    return @import("forward.zig").tableForward(&m.cfg, &m.model, m.graph.s, &bounded, out);
}

fn trunkWeight(ptr: *anyopaque, which: abi.TrunkWeight, out: *quant.Weight) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(ptr));
    const head = if (m.draft) |*draft| draft else return abi.Verdict.refuse(.unsupported, "ergo: no DSpark sidecar selected");
    const linear = switch (which) {
        .embed => &m.embedding,
        .head => head,
    };
    @import("../../sdk/bases/blocks/trunk_weight.zig").trunkWeight(linear, out);
    return .ok;
}

/// The generic fixture exercises config and index admission. Its CPU stream
/// receives the same Metal requirement as any CPU load of a CVQ pack.
pub fn conformanceFixture(a: std.mem.Allocator) !@import("../../sdk/testing/fixture.zig").Fixture {
    const fx = @import("../../sdk/testing/fixture.zig");
    const files = try a.alloc(fx.File, 3);
    files[0] = .{ .name = "config.json", .bytes = @embedFile("../../fixtures/model-configs/ergo-cvq-v23.json") };
    files[1] = .{ .name = "model.safetensors.index.json", .bytes = try @import("index.zig").fixtureJson(a) };
    files[2] = .{ .name = "fixture.safetensors", .bytes = try fx.safetensors(a, &.{
        .{ .name = "norm.weight", .shape = &.{1}, .data = &.{1} },
    }) };
    return .{ .files = files };
}

test "Ergo plugin distinguishes a CPU load from Metal pack validation" {
    const t = std.testing;
    const fx = @import("../../sdk/testing/fixture.zig");
    const mem: fx.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    var cfg = try config.Config.parse(t.allocator, @import("model_config.zig").checkpoint_config);
    const parsed: abi.Parsed = .{ .private = &cfg };
    var weights_map = @import("../../sdk/weights/resident.zig").Weights.init(t.allocator);
    defer weights_map.deinit();
    const source = weights_map.source();
    var ctx: abi.LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .weights = &source, .stream_kind = .cpu };
    var why: abi.Verdict = .{};
    try t.expect(load(&ctx, &why) == null);
    try t.expectEqual(.unsupported, why.code);
    ctx.stream_kind = .gpu;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    try t.expect(load(&ctx, &why) == null);
    try t.expectEqual(.failed, why.code);
    try t.expectEqualStrings("MissingErgoWeight", why.why.slice());
    try t.expectEqual(had_error, mlx.errorPending());
}

test "Ergo plugin rejects a missing weight source before inference" {
    const t = std.testing;
    const dir = @import("../../sdk/testing/fixture.zig").MemDir{ .files = &.{} };
    const pd = dir.packDir();
    var cfg = try config.Config.parse(t.allocator, @import("model_config.zig").checkpoint_config);
    const parsed: abi.Parsed = .{ .private = &cfg };
    var verdict: abi.Verdict = .{};
    const loaded = load(&.{ .model_dir = .{}, .dir = &pd, .parsed = &parsed }, &verdict);
    try t.expect(loaded == null);
    try t.expect(!verdict.isOk());
    try t.expectEqualStrings("NoWeightSource", verdict.why.slice());
}

test "Ergo admission gates the draft head on sidecar selection" {
    const t = std.testing;
    try t.expect(!draftEnabled(.of("{}")));
    try t.expect(!draftEnabled(.of("{\"mtp\":true}")));
    try t.expect(draftEnabled(.of("{\"ergo_dspark\":true,\"mtp\":false}")));
}

test "Ergo admission bills FP32 routed intermediates and draft captures" {
    var cfg = try config.Config.parse(std.testing.allocator, @import("model_config.zig").checkpoint_config);
    const parsed: abi.Parsed = .{ .private = &cfg };
    var out: abi.Bill = .{};
    bill(&parsed, &.{ .context = 16384 }, &out);
    const routed_row: u64 = 8 * 8192 * @sizeOf(f32);
    try std.testing.expect(out.prefill_streams >= 8 * routed_row + 5 * 8192 * @sizeOf(f32));
}

test "Ergo admission requires room for one full Metal weight buffer" {
    const cfg = try config.Config.parse(std.testing.allocator, @import("model_config.zig").checkpoint_config);
    try std.testing.expectError(error.ErgoWeightExceedsMetalBufferLimit, validateBufferLimit(&cfg, (4 << 30) - 1));
    try validateBufferLimit(&cfg, 4 << 30);
}

test "Ergo native buffer limits include the FP32 embedding and the BF16 routed bank" {
    const a = std.testing.allocator;
    const bf16 = try config.Config.parse(a, @embedFile("../../fixtures/model-configs/ergo-native-bf16.json"));
    try std.testing.expectError(error.ErgoWeightExceedsMetalBufferLimit, validateBufferLimit(&bf16, (16 << 30) - 1));
    try validateBufferLimit(&bf16, 16 << 30);
    const mx4 = try config.Config.parse(a, @embedFile("../../fixtures/model-configs/ergo-native-mxfp4.json"));
    try std.testing.expectError(error.ErgoWeightExceedsMetalBufferLimit, validateBufferLimit(&mx4, (8 << 30) - 1));
    try validateBufferLimit(&mx4, 8 << 30);
}

test "Ergo native draft requests are refused before reading a weight source" {
    const dir = (@import("../../sdk/testing/fixture.zig").MemDir{ .files = &.{} }).packDir();
    var cfg = try config.Config.parse(std.testing.allocator, @embedFile("../../fixtures/model-configs/ergo-native-bf16.json"));
    const parsed: abi.Parsed = .{ .private = &cfg };
    var out: abi.Verdict = .{};
    try std.testing.expect(load(&.{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .settings_json = .of("{\"ergo_dspark\":true}") }, &out) == null);
    try std.testing.expectEqual(.unsupported, out.code);
    try std.testing.expectEqualStrings("ergo: DSpark requires a CVQ v2.3 target", out.why.slice());
    try std.testing.expect(load(&.{ .model_dir = .{}, .dir = &dir, .parsed = &parsed }, &out) == null);
    try std.testing.expectEqualStrings("NoWeightSource", out.why.slice());
}

fn wiringStatus(m: *Loaded) abi.Verdict {
    if (m.wiring) |*check| {
        check.verify(mlx.wired_generation_shared.get().load(.acquire), m, recheckWiring) catch
            return abi.Verdict.refuse(.failed, "InsufficientMemory");
    }
    return .ok;
}

test "Ergo residency loss never reports prompt overflow" {
    const accepted = mlx.wired_limit_shared.get();
    const before = accepted.swap(0, .acq_rel);
    defer accepted.store(before, .release);
    var m: Loaded = undefined;
    m.wiring = .{ .verified_generation = mlx.wired_generation_shared.get().load(.acquire) +% 1 };
    const v = wiringStatus(&m);
    try std.testing.expectEqual(.failed, v.code);
    try std.testing.expectEqualStrings("InsufficientMemory", v.why.slice());
}

fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = config.of(p);
    const factors = if (c.pack_kind == .cvq_v23)
        @as(u64, c.num_hidden_layers - c.num_dense_blocks) * c.num_experts * c.hidden_size * @sizeOf(f32)
    else
        0;
    out.* = shards +| factors;
    return .ok;
}

test "Ergo Ciru reciprocal factors are in the mandatory resident bill only for CVQ" {
    const t = std.testing;
    const fixtures = [_]struct { json: []const u8, added: u64 }{
        .{ .json = @embedFile("../../fixtures/model-configs/ergo-cvq-v23.json"), .added = 504 * 1024 * 1024 },
        .{ .json = @embedFile("../../fixtures/model-configs/ergo-native-bf16.json"), .added = 0 },
        .{ .json = @embedFile("../../fixtures/model-configs/ergo-native-mxfp4.json"), .added = 0 },
        .{ .json = @embedFile("../../fixtures/model-configs/ergo-native-mxfp8.json"), .added = 0 },
    };
    for (fixtures) |fixture| {
        var c = try config.Config.parse(t.allocator, fixture.json);
        const parsed: abi.Parsed = .{ .private = &c };
        const shards: u64 = 10 * 1024 * 1024 * 1024;
        var billed: u64 = 0;
        try t.expect(table.weights.resident_bytes.?(&parsed, .{}, .{}, shards, &billed).isOk());
        try t.expectEqual(shards + fixture.added, billed);
    }
}

test "Ergo CVQ bill includes split projections and grouped buffers at each pending layer" {
    var c = try config.Config.parse(std.testing.allocator, @embedFile("../../fixtures/model-configs/ergo-cvq-v23.json"));
    const parsed: abi.Parsed = .{ .private = &c };
    var cvq_bill: abi.Bill = .{};
    var native: abi.Bill = .{};
    bill(&parsed, &.{ .context = 16384 }, &cvq_bill);
    c.pack_kind = .bf16;
    bill(&parsed, &.{ .context = 16384 }, &native);
    const grouped_up = @import("cvq_up_grouped.zig");
    try std.testing.expectEqual(@as(u64, 65), grouped_up.bytesPerRow(9, 256, false));
    const grouped_per_row = (32 * 8192 * @sizeOf(f32) + 513 * @sizeOf(u32) + 31) / 32;
    try std.testing.expectEqual(@as(u64, grouped_per_row), grouped_up.bytesPerRow(32, 256, true));
    try std.testing.expectEqual(native.prefill_streams + prefill_eval_every * (2 * 32 * 8192 * @sizeOf(f32) + grouped_per_row), cvq_bill.prefill_streams);
}
