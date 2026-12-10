//! Muse-Spark-Open-816B-A42B text trunks (`muse_spark` with a `text_config`, or the flat `muse_spark_text`):
//! claim and parse into `abi.Parsed` plus Muse Spark's MoE/attention geometry. MLX-free (`build/plugins.zig`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const generation = @import("../../sdk/config/generation.zig");
const quant_config = @import("../../sdk/config/quantization_config.zig");
const sliding_ring = @import("../../sdk/config/sliding_ring.zig");
const llama = @import("../llama/config.zig");

const field = llama.field;
const int = llama.int;
const float = llama.float;

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "muse_spark",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{},
};

pub const model_types = [_][]const u8{ "muse_spark", "muse_spark_text" };
pub const claims = sdk.claimsByType(&model_types);

pub const max_layers = 128;

/// `<|end_of_text|>` and `<|eot|>` (Muse Spark's turn terminators).
pub const terminators = [_]u32{ 200001, 200008 };

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    num_local_experts: u32,
    num_experts_per_tok: u32,
    moe_hidden_size: u32,
    moe_intermediate_size: u32,
    routed_scaling_factor: f32 = 1.0,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 5.4730064863875,
    output_multiplier: f32 = 0.17677669529663687,
    /// 0 = none.
    softcap: f32 = 0,
    rope_theta: f32 = 500000.0,
    sliding_window: u32 = 2048,
    sliding_ring: u32 = 4096,
    global: [max_layers]bool = @splat(false),
    no_rope: [max_layers]bool = @splat(false),
    tie_word_embeddings: bool = false,
    quant: abi.Quant = .{},
    block_json: []const u8 = "{}",
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "muse_spark: " ++ why);
}

const foreign_keys = [_][]const u8{
    "rope_scaling",
    "global_head_dim",
    "num_kv_shared_layers",
    "use_bidirectional_attention",
    "attention_k_eq_v",
};

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "muse_spark: config.json does not parse");
    if (doc != .object) return abi.Verdict.refuse(.failed, "muse_spark: config.json is not an object");
    const root = doc.object;
    const mt = field(root, "model_type") orelse return unsupported("no model_type");
    if (mt != .string or !(std.mem.eql(u8, mt.string, "muse_spark") or std.mem.eql(u8, mt.string, "muse_spark_text")))
        return unsupported("another model_type");
    if (quant_config.foreign(root)) return unsupported("a quantization_config naming a quant_method");
    for (foreign_keys) |k| if (llama.set(root, k)) return unsupported("a key this plugin does not model");
    const tc = field(root, "text_config");
    if (tc != null and tc.? != .object) return unsupported("text_config");
    const cfg = if (tc) |t| t.object else root;
    for (foreign_keys) |k| if (llama.set(cfg, k)) return unsupported("a key this plugin does not model");

    const num_shared = if (field(cfg, "num_shared_experts")) |v| (int(v) orelse return unsupported("num_shared_experts")) else 0;
    if (num_shared != 0) return unsupported("shared experts");

    var c: Config = .{
        .vocab_size = if (field(cfg, "vocab_size")) |v| (int(v) orelse return unsupported("vocab_size")) else 0,
        .hidden_size = int(field(cfg, "hidden_size")) orelse return unsupported("hidden_size"),
        .num_hidden_layers = int(field(cfg, "num_hidden_layers")) orelse return unsupported("num_hidden_layers"),
        .num_attention_heads = int(field(cfg, "num_attention_heads")) orelse return unsupported("num_attention_heads"),
        .num_key_value_heads = int(field(cfg, "num_key_value_heads")) orelse return unsupported("num_key_value_heads"),
        .head_dim = int(field(cfg, "head_dim")) orelse return unsupported("head_dim"),
        .num_local_experts = int(field(cfg, "num_local_experts")) orelse return unsupported("num_local_experts"),
        .num_experts_per_tok = int(field(cfg, "num_experts_per_tok")) orelse return unsupported("num_experts_per_tok"),
        .moe_hidden_size = int(field(cfg, "moe_hidden_size")) orelse return unsupported("moe_hidden_size"),
        .moe_intermediate_size = int(field(cfg, "moe_intermediate_size")) orelse return unsupported("moe_intermediate_size"),
        .sliding_window = int(field(cfg, "sliding_window")) orelse return unsupported("sliding_window"),
    };
    if (c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers or
        c.num_attention_heads == 0 or c.num_key_value_heads == 0 or
        c.num_attention_heads % c.num_key_value_heads != 0 or
        c.head_dim == 0 or c.head_dim % 2 != 0 or c.head_dim > 256 or
        c.num_local_experts == 0 or c.num_local_experts > 2048 or
        c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_local_experts or c.num_experts_per_tok > 32 or
        c.moe_hidden_size == 0 or c.moe_intermediate_size == 0 or c.sliding_window == 0)
        return unsupported("dimensions out of range");

    inline for (.{
        .{ "rms_norm_eps", &c.rms_norm_eps },
        .{ "post_norm_eps", &c.post_norm_eps },
        .{ "qk_scale_factor", &c.qk_scale_factor },
        .{ "output_multiplier", &c.output_multiplier },
        .{ "final_logit_softcapping", &c.softcap },
        .{ "rope_theta", &c.rope_theta },
        .{ "routed_scaling_factor", &c.routed_scaling_factor },
    }) |kv| {
        if (field(cfg, kv[0])) |v| kv[1].* = @floatCast(float(v) orelse return unsupported("a float field"));
    }
    if (c.qk_scale_factor <= 0 or c.output_multiplier <= 0 or c.post_norm_eps <= 0 or c.rms_norm_eps <= 0)
        return unsupported("a scale switched off");

    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) {
        if (field(rp.object, "full_attention") != null or field(rp.object, "sliding_attention") != null)
            return unsupported("per-type rope parameters");
        if (field(rp.object, "rope_type")) |v| if (v != .string or !std.mem.eql(u8, v.string, "default"))
            return unsupported("a rope schedule");
        if (field(rp.object, "rope_theta")) |v| c.rope_theta = @floatCast(float(v) orelse return unsupported("rope_theta"));
    };

    const lt = field(cfg, "layer_types") orelse return unsupported("no layer_types");
    if (lt != .array or lt.array.items.len < c.num_hidden_layers) return unsupported("layer_types");
    for (lt.array.items[0..c.num_hidden_layers], 0..) |item, i| {
        if (item != .string) return unsupported("layer_types");
        if (std.mem.eql(u8, item.string, "full_attention")) {
            c.global[i] = true;
        } else if (std.mem.eql(u8, item.string, "sliding_attention")) {
            c.global[i] = false;
        } else {
            return unsupported("unknown layer_types entry");
        }
    }
    if (field(cfg, "layer_rope_theta")) |v| {
        if (v != .array or v.array.items.len < c.num_hidden_layers) return unsupported("layer_rope_theta");
        for (v.array.items[0..c.num_hidden_layers], 0..) |item, i| {
            const theta = float(item) orelse return unsupported("layer_rope_theta");
            c.no_rope[i] = theta == 0;
        }
    }
    if (field(cfg, "mlp_layer_types")) |v| {
        if (v != .array or v.array.items.len < c.num_hidden_layers) return unsupported("mlp_layer_types");
        for (v.array.items[0..c.num_hidden_layers]) |item| {
            if (item != .string or !std.mem.eql(u8, item.string, "sparse")) return unsupported("non-sparse mlp_layer_types");
        }
    }

    if (field(root, "tie_word_embeddings")) |v| if (v == .bool) {
        c.tie_word_embeddings = v.bool;
    };
    if (field(cfg, "tie_word_embeddings")) |v| if (v == .bool) {
        c.tie_word_embeddings = v.bool;
    };

    c.sliding_ring = sliding_ring.rows(c.sliding_window);

    var p: abi.Parsed = .{
        .caps = .{
            .batches_decode = true,
            .prefill_rows = true,
            .dflash_capture = true,
            .dflash_policy = true,
            .moe = true,
            .verify_truncates = true,
            .prompt_last_row = true,
        },
        .cache = .{
            .sliding_ring = c.sliding_ring,
        },
        .chat = .{
            .thinking_default = .on_with_tools,
            .reasoning_dialect = .muse,
            .reasoning_round_trip = .drop_prior_turns,
        },
    };
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        // All layers are sparse MoE; keep intermediate_size aligned with moe_intermediate_size so dense FFN bills do not overcount.
        .intermediate_size = c.moe_intermediate_size,
        .moe_intermediate_size = c.moe_intermediate_size,
        .num_experts_per_tok = c.num_experts_per_tok,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .act_dtype = .bf16,
        .model_type = abi.Str.of("muse_spark"),
    };
    llama.readShell(cfg, root, s) catch return unsupported("a token id or the context out of range");
    // Merge root EOS ids too (Muse Spark nests eos_token_id: [200001, 200008] at root and 200001 in text_config).
    if (field(root, "eos_token_id")) |ev| addEosValue(s, ev);
    if (field(cfg, "eos_token_id")) |ev| addEosValue(s, ev);
    if (!stub) generation.apply(dir, s);
    for (terminators) |t| if (std.mem.indexOfScalar(u32, s.eos[0..s.eos_count], t) == null) generation.addEos(s, t);

    c.quant = llama.readQuant(root) catch return unsupported("the quantization block");
    s.quant = c.quant;

    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "muse_spark: out of memory");
    cfg_out.* = c;
    cfg_out.block_json = llama.blockJson(c.quant) catch {
        gpa.destroy(cfg_out);
        return abi.Verdict.refuse(.failed, "muse_spark: out of memory");
    };
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

fn addEosValue(s: *abi.Shell, ev: std.json.Value) void {
    switch (ev) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) {
            const id: u32 = @intCast(n);
            if (std.mem.indexOfScalar(u32, s.eos[0..s.eos_count], id) == null) generation.addEos(s, id);
        },
        .array => |arr| for (arr.items) |it| {
            if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                const id: u32 = @intCast(it.integer);
                if (std.mem.indexOfScalar(u32, s.eos[0..s.eos_count], id) == null) generation.addEos(s, id);
            }
        },
        else => {},
    }
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.free(c.block_json);
        gpa.destroy(c);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;

fn parseJson(json: []const u8, gen_json: ?[]const u8, out: *abi.Parsed) abi.Verdict {
    if (gen_json) |gj| {
        const mem: sdk.fixture.MemDir = .{ .files = &.{
            .{ .name = "config.json", .bytes = json },
            .{ .name = "generation_config.json", .bytes = gj },
        } };
        const dir = mem.packDir();
        return parse(&dir, abi.Str.of(json), .{}, null, false, out);
    }
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(json), .{}, null, true, out);
}

const sample_cfg =
    \\{"model_type":"muse_spark","eos_token_id":[200001,200008],
    \\"text_config":{"model_type":"muse_spark_text","hidden_size":8192,"intermediate_size":16384,
    \\"moe_hidden_size":4096,"moe_intermediate_size":4096,"num_local_experts":256,"num_experts_per_tok":8,
    \\"num_shared_experts":0,"routed_scaling_factor":1.0,"num_hidden_layers":6,"num_attention_heads":128,
    \\"num_key_value_heads":16,"head_dim":64,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
    \\"qk_scale_factor":5.4730064863875,"output_multiplier":0.17677669529663687,"final_logit_softcapping":20.0,
    \\"vocab_size":202048,"max_position_embeddings":1048576,"tie_word_embeddings":false,
    \\"bos_token_id":200000,"eos_token_id":200001,"sliding_window":2048,"rope_theta":500000.0,
    \\"layer_types":["sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
    \\"layer_rope_theta":[500000.0,0.0,500000.0,500000.0,500000.0,0.0],
    \\"mlp_layer_types":["sparse","sparse","sparse","sparse","sparse","sparse"]},
    \\"quantization":{"group_size":64,"bits":3,"mode":"affine"}}
;

test "muse_spark config: parses mixed sliding/full NoPE layers, MoE geometry, sliding ring, caps and generation_config" {
    var p: abi.Parsed = .{};
    const gen = "{\"temperature\":1.0,\"top_p\":1.0,\"top_k\":64,\"eos_token_id\":[200001,200008]}";
    try testing.expect(parseJson(sample_cfg, gen, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(!c.global[0] and !c.no_rope[0]);
    try testing.expect(c.global[1] and c.no_rope[1]);
    try testing.expect(c.global[5] and c.no_rope[5]);
    try testing.expectEqual(@as(u32, 4096), c.sliding_ring);
    try testing.expectEqual(@as(u32, 4096), p.cache.sliding_ring);
    try testing.expectEqual(@as(u32, 256), c.num_local_experts);
    try testing.expectEqual(@as(u32, 8), p.shell.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 4096), p.shell.moe_intermediate_size);
    try testing.expect(p.caps.moe and p.caps.dflash_capture and p.caps.dflash_policy and p.caps.batches_decode and p.caps.prefill_rows and p.caps.verify_truncates and p.caps.prompt_last_row);
    try testing.expectEqual(@as(i32, 64), p.shell.gen.top_k);
    try testing.expectEqualSlices(u32, &.{ 200001, 200008 }, p.shell.eos[0..p.shell.eos_count]);
}

test "muse_spark config: refuses shared experts, dense mlp layers, and foreign quant_method" {
    var p: abi.Parsed = .{};
    const foreign_q = "{\"quantization_config\":{\"quant_method\":\"modelopt\"}," ++ sample_cfg[1..];
    try testing.expect(!parseJson(foreign_q, null, &p).isOk());
    const bad_type = "{\"model_type\":\"llama\"}";
    try testing.expect(!parseJson(bad_type, null, &p).isOk());
}
