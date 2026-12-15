const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const fixtures = @import("../../sdk/testing/fixture.zig");
const model = @import("model_config.zig");
const index = @import("index.zig");
const sdk = @import("../../sdk/plugin.zig");
const generation = @import("../../sdk/config/generation.zig");
const sliding_ring = @import("../../sdk/config/sliding_ring.zig");
const llama = @import("../llama/config.zig");

pub const Config = model.Config;
pub const model_types = [_][]const u8{"ergo"};
pub const plugin = sdk.Plugin{
    .name = "ergo",
    .kind = .model,
    .claims = &model_types,
};
pub const claims = sdk.claimsByType(&model_types);

const gpa = std.heap.c_allocator;
const index_name = "model.safetensors.index.json";
const max_index_bytes = 1024 * 1024;

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("layer spans");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, alloc, config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "ergo: invalid config.json");
    const c = Config.parseValue(alloc, doc) catch |err| return switch (err) {
        error.InvalidErgoConfig => abi.Verdict.refuse(.failed, "ergo: invalid architecture fields in config.json"),
        error.OutOfMemory => outOfMemory(),
        error.UnsupportedErgoModelType => unsupported("model_type"),
        error.UnsupportedErgoGeometry => unsupported("checkpoint geometry"),
        error.UnsupportedErgoPack => unsupported("quantization format"),
        else => unsupported("architecture"),
    };
    const cvq = c.pack_kind == .cvq_v23;
    if (dir.has(index_name)) {
        const buffer = alloc.alloc(u8, max_index_bytes) catch return outOfMemory();
        var why: abi.Verdict = .{};
        const json = dir.readFile(index_name, buffer, &why) orelse return why;
        _ = index.validate(alloc, json, c, if (!cvq and !stub) dir else null) catch |err| return switch (err) {
            error.UnsupportedErgoIndexFormat => if (cvq) unsupported("expected index metadata.format=" ++ index.format) else unsupported("expected a native safetensors index"),
            error.MissingErgoTensor => abi.Verdict.refuse(.failed, "ergo: required tensor missing from the index"),
            error.MissingErgoShard => abi.Verdict.refuse(.failed, "ergo: indexed shard missing from the pack"),
            error.InvalidErgoSafetensorsHeader => abi.Verdict.refuse(.failed, "ergo: malformed native safetensors header"),
            error.InvalidErgoMxfp8Dtype => abi.Verdict.refuse(.failed, "ergo: MXFP8 expert weights must use F8_E4M3 safetensors storage"),
            error.OutOfMemory => outOfMemory(),
            else => if (cvq) abi.Verdict.refuse(.failed, "ergo: invalid CVQ index") else abi.Verdict.refuse(.failed, "ergo: invalid native index"),
        };
    } else if (!stub) return if (cvq) unsupported("CVQ requires model.safetensors.index.json") else unsupported("native weights require model.safetensors.index.json");
    var parsed: abi.Parsed = .{
        .shell = .{
            .model_type = abi.Str.of("ergo"),
            .act_dtype = .bf16,
            .vocab_size = c.vocab_size,
            .hidden_size = c.hidden_size,
            .intermediate_size = c.first_dense_intermediate_size,
            .moe_intermediate_size = c.moe_intermediate_size,
            .num_experts_per_tok = c.num_experts_per_tok,
            .num_hidden_layers = c.num_hidden_layers,
            .num_attention_heads = c.num_attention_heads,
            .num_key_value_heads = c.num_key_value_heads,
            .head_dim = c.head_dim,
        },
        .caps = .{
            .dflash_capture = cvq,
            .moe = true,
            .verify_truncates = true,
            .prompt_last_row = true,
        },
        .cache = .{ .sliding_ring = sliding_ring.rows(c.local_attention_window) },
    };
    const shell = &parsed.shell;
    llama.readShell(doc.object, doc.object, shell) catch return unsupported("a token ID or the context limit");
    if (!stub) generation.apply(dir, shell);
    if (shell.bos >= c.vocab_size) return unsupported("BOS token ID outside vocabulary");
    for (shell.eos[0..shell.eos_count]) |id| {
        if (id >= c.vocab_size) return unsupported("EOS token ID outside vocabulary");
    }

    const owned = gpa.create(Config) catch return outOfMemory();
    owned.* = c;
    parsed.private = owned;
    out.* = parsed;
    return .ok;
}

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "ergo: " ++ why);
}

fn outOfMemory() abi.Verdict {
    return abi.Verdict.refuse(.failed, "ergo: out of memory");
}

pub fn freeParsed(parsed: *abi.Parsed) callconv(.c) void {
    if (parsed.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    parsed.private = null;
}

pub fn of(parsed: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(parsed.private.?));
}

pub fn cacheLayout(parsed: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = of(parsed);
    const first = if (span) |sp| sp.first else 0;
    const count = if (span) |sp| sp.count else c.num_hidden_layers;
    const n = @min(@min(count, c.num_hidden_layers -| first), cap);
    for (out[0..n], first..) |*layer, i| {
        const full = c.isGlobal(i);
        layer.* = .{
            .kind = if (full) .full else .sliding,
            .nope = !c.hasRope(i),
            .window = if (full) 0 else c.local_attention_window,
            .kv_heads = c.num_key_value_heads,
            .k_dim = c.head_dim,
            .v_dim = c.head_dim,
        };
    }
    return n;
}

test "ergo ABI config: discovery stub reports one-sequence capabilities and exact mixed cache layout" {
    const dir = (fixtures.MemDir{ .files = &.{} }).packDir();
    var p: abi.Parsed = .{};
    try std.testing.expect(parse(&dir, abi.Str.of(model.checkpoint_config), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try std.testing.expectEqual(@as(u32, 262144), p.shell.vocab_size);
    try std.testing.expectEqual(@as(u32, 2560), p.cache.sliding_ring);
    try std.testing.expectEqual(false, p.caps.prefill_rows);
    try std.testing.expect(p.caps.verify_truncates and p.caps.dflash_capture);
    try std.testing.expectEqual(false, p.caps.dflash_policy);
    try std.testing.expect(!p.caps.batches_decode);
    var layout: [64]abi.LayerCache = undefined;
    try std.testing.expectEqual(@as(u32, 64), cacheLayout(&p, null, &layout, layout.len));
    for (layout, 0..) |layer, i| {
        try std.testing.expectEqual(@as(u32, 8), layer.kv_heads);
        try std.testing.expectEqual(@as(u32, 128), layer.k_dim);
        try std.testing.expectEqual((i + 1) % 4 == 0, of(&p).isGlobal(i));
        if ((i + 1) % 4 == 0) {
            try std.testing.expectEqual(.full, layer.kind);
        } else {
            try std.testing.expectEqual(.sliding, layer.kind);
            try std.testing.expectEqual(@as(u32, 512), layer.window);
        }
    }
}

test "ergo ABI config: real loads require the authoritative index and reject other CVQ versions" {
    const missing = (fixtures.MemDir{ .files = &.{} }).packDir();
    const wrong = (fixtures.MemDir{ .files = &.{.{
        .name = "model.safetensors.index.json",
        .bytes = "{\"metadata\":{\"format\":\"ciru_cvq_v2\"}}",
    }} }).packDir();
    var p: abi.Parsed = .{};
    const cfg = abi.Str.of(model.checkpoint_config);
    try std.testing.expectEqual(.unsupported, parse(&missing, cfg, .{}, null, false, &p).code);
    try std.testing.expectEqual(.unsupported, parse(&wrong, cfg, .{}, null, false, &p).code);
    try std.testing.expectEqual(.unsupported, parse(&wrong, cfg, .{}, null, true, &p).code);
}

fn nativeIndexFixture(a: std.mem.Allocator, quantized: bool, omit_scale: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var weights: std.json.ObjectMap = .empty;
    const shard: std.json.Value = .{ .string = "fixture.safetensors" };
    for ([_][]const u8{ "norm.weight", "output.weight", "tok_embeddings.weight" }) |key| try weights.put(tmp, key, shard);
    const layer_keys = [_][]const u8{
        "attention.k_norm.weight", "attention.q_norm.weight",    "attention.wo.weight",           "attention.wqkv.weight", "attention_norm.weight",
        "ffn_norm.weight",         "post_attention_norm.weight", "post_attention_residual.scale", "post_ffn_norm.weight",  "post_ffn_residual.scale",
    };
    const dense_keys = [_][]const u8{ "feed_forward.down.weight", "feed_forward.up.weight" };
    const moe_keys = [_][]const u8{
        "feed_forward.down_proj",        "feed_forward.expert_output_norm.scale",        "feed_forward.gate_kernel",    "feed_forward.router_bias",
        "feed_forward.shared_down_proj", "feed_forward.shared_expert_output_norm.scale", "feed_forward.shared_up_proj", "feed_forward.up_proj",
    };
    const scale_keys = [_][]const u8{ "feed_forward.down_proj_scale", "feed_forward.up_proj_scale" };
    for (0..64) |i| {
        const ffn: []const []const u8 = if (i == 0) &dense_keys else &moe_keys;
        const scales: []const []const u8 = if (i == 0 or !quantized) &.{} else if (i == 63 and omit_scale) scale_keys[0..1] else &scale_keys;
        for ([_][]const []const u8{ &layer_keys, ffn, scales }) |group| for (group) |suffix| {
            const key = try std.fmt.allocPrint(tmp, "layers.{d}.{s}", .{ i, suffix });
            try weights.put(tmp, key, shard);
        };
    }
    return std.json.Stringify.valueAlloc(a, .{ .metadata = .{ .total_size = 1 }, .weight_map = std.json.Value{ .object = weights } }, .{});
}

fn mxfp8HeaderFixture(a: std.mem.Allocator, dtype: []const u8) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var offset: usize = 0;
    for (1..64) |layer| for ([_][]const u8{ "up_proj", "down_proj" }) |proj| {
        try header.print(a, "{s}\"layers.{d}.feed_forward.{s}\":{{\"dtype\":\"{s}\",\"shape\":[1,1,1],\"data_offsets\":[{d},{d}]}}", .{
            if (offset == 0) "" else ",", layer, proj, dtype, offset, offset + 1,
        });
        offset += 1;
    };
    try header.append(a, '}');
    const encoded = try a.alloc(u8, 8 + header.items.len + offset);
    std.mem.writeInt(u64, encoded[0..8], header.items.len, .little);
    @memcpy(encoded[8..][0..header.items.len], header.items);
    @memset(encoded[8 + header.items.len ..], 0);
    return encoded;
}

/// The index and small shard metadata for a released config used by the plugin parse tests.
pub fn fixturePack(a: std.mem.Allocator, config_json: []const u8) !fixtures.Fixture {
    const cfg = try Config.parse(a, config_json);
    const files = try a.alloc(fixtures.File, 3);
    files[0] = .{ .name = "config.json", .bytes = config_json };
    files[1] = .{ .name = index_name, .bytes = if (cfg.pack_kind == .cvq_v23)
        try index.fixtureJson(a)
    else
        try nativeIndexFixture(a, cfg.pack_kind != .bf16, false) };
    files[2] = .{ .name = "fixture.safetensors", .bytes = if (cfg.pack_kind == .mxfp8)
        try mxfp8HeaderFixture(a, "F8_E4M3")
    else
        try fixtures.safetensors(a, &.{.{ .name = "norm.weight", .shape = &.{1}, .data = &.{1} }}) };
    return .{ .files = files };
}

test "Ergo native config admits all publisher layouts with a complete local index" {
    const a = std.testing.allocator;
    const cases = .{
        .{ "bf16", @embedFile("../../fixtures/model-configs/ergo-native-bf16.json") },
        .{ "mxfp4", @embedFile("../../fixtures/model-configs/ergo-native-mxfp4.json") },
        .{ "mxfp8", @embedFile("../../fixtures/model-configs/ergo-native-mxfp8.json") },
    };
    inline for (cases, 0..) |case, i| {
        const json = try nativeIndexFixture(a, i != 0, false);
        defer a.free(json);
        const header = try mxfp8HeaderFixture(a, "F8_E4M3");
        defer a.free(header);
        const dir = (fixtures.MemDir{ .files = &.{
            .{ .name = "model.safetensors.index.json", .bytes = json },
            .{ .name = "fixture.safetensors", .bytes = header },
        } }).packDir();
        var p: abi.Parsed = .{};
        try std.testing.expectEqual(.ok, parse(&dir, .of(case[1]), .{}, null, false, &p).code);
        defer freeParsed(&p);
        try std.testing.expectEqualStrings(case[0], @tagName(of(&p).pack_kind));
        try std.testing.expect(!p.caps.dflash_capture and !p.caps.dflash_policy and !p.caps.prefill_rows and !p.caps.batches_decode);
    }
}

test "Ergo native config refuses missing MX scales and missing indexed shards" {
    const a = std.testing.allocator;
    const cfg = abi.Str.of(@embedFile("../../fixtures/model-configs/ergo-native-mxfp4.json"));
    var p: abi.Parsed = .{};
    const incomplete = try nativeIndexFixture(a, true, true);
    defer a.free(incomplete);
    const missing_scale = (fixtures.MemDir{ .files = &.{
        .{ .name = "model.safetensors.index.json", .bytes = incomplete },
        .{ .name = "fixture.safetensors", .bytes = "fixture" },
    } }).packDir();
    const scale_result = parse(&missing_scale, cfg, .{}, null, false, &p);
    try std.testing.expectEqual(.failed, scale_result.code);
    try std.testing.expectEqualStrings("ergo: required tensor missing from the index", scale_result.why.slice());

    const complete = try nativeIndexFixture(a, true, false);
    defer a.free(complete);
    const missing_shard = (fixtures.MemDir{ .files = &.{.{ .name = "model.safetensors.index.json", .bytes = complete }} }).packDir();
    const shard_result = parse(&missing_shard, cfg, .{}, null, false, &p);
    try std.testing.expectEqual(.failed, shard_result.code);
    try std.testing.expectEqualStrings("ergo: indexed shard missing from the pack", shard_result.why.slice());
}

test "Ergo native MXFP8 config checks the original safetensors storage tag" {
    const a = std.testing.allocator;
    const json = try nativeIndexFixture(a, true, false);
    defer a.free(json);
    const header = try mxfp8HeaderFixture(a, "U8");
    defer a.free(header);
    const dir = (fixtures.MemDir{ .files = &.{
        .{ .name = "model.safetensors.index.json", .bytes = json },
        .{ .name = "fixture.safetensors", .bytes = header },
    } }).packDir();
    var p: abi.Parsed = .{};
    const cfg = abi.Str.of(@embedFile("../../fixtures/model-configs/ergo-native-mxfp8.json"));
    const result = parse(&dir, cfg, .{}, null, false, &p);
    try std.testing.expectEqual(.failed, result.code);
    try std.testing.expectEqualStrings("ergo: MXFP8 expert weights must use F8_E4M3 safetensors storage", result.why.slice());
}
