const std = @import("std");

// Bound the per-token CVQ expert launches until a tiled prefill path is measured.
pub const max_prefill_rows = 32;

pub const PackKind = enum { cvq_v23, bf16, mxfp4, mxfp8 };

pub const Config = struct {
    pack_kind: PackKind = .bf16,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    num_dense_blocks: u32,
    first_dense_intermediate_size: u32,
    moe_intermediate_size: u32,
    shared_intermediate_size: u32,
    moe_latent_size: u32,
    local_attention_window: u32,
    global_attention_every_n_layers: u32,
    global_attention_scale: ?f64 = null,
    max_position_embeddings: u32,
    rope_theta: f64,
    rms_norm_eps: f64,
    moe_routed_scaling_factor: f64,

    const Raw = struct {
        model_type: []const u8,
        moe_routing_method: []const u8,
        moe_load_balance_strategy: []const u8,
        moe_expert_output_rms_norm: bool,
        tie_word_embeddings: bool,
    };

    pub fn parse(allocator: std.mem.Allocator, json: []const u8) !Config {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const options: std.json.ParseOptions = .{ .ignore_unknown_fields = true };
        const root = std.json.parseFromSliceLeaky(std.json.Value, alloc, json, options) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidErgoConfig;
        return parseValue(alloc, root);
    }

    pub fn allowsSidecar(self: Config, explicit: bool) error{ErgoNativeDrafterUnsupported}!bool {
        if (self.pack_kind == .cvq_v23) return true;
        if (explicit) return error.ErgoNativeDrafterUnsupported;
        return false;
    }

    pub fn isGlobal(self: Config, layer: usize) bool {
        return (layer + 1) % self.global_attention_every_n_layers == 0;
    }

    pub fn hasRope(self: Config, layer: usize) bool {
        return !self.isGlobal(layer);
    }

    pub fn parseValue(alloc: std.mem.Allocator, root: std.json.Value) !Config {
        const options: std.json.ParseOptions = .{ .ignore_unknown_fields = true };
        const arch = std.json.parseFromValueLeaky(Raw, alloc, root, options) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidErgoConfig;
        if (!std.mem.eql(u8, arch.model_type, "ergo")) return error.UnsupportedErgoModelType;
        if (!std.mem.eql(u8, arch.moe_routing_method, "sigmoid_topk") or
            !std.mem.eql(u8, arch.moe_load_balance_strategy, "deepseek") or
            !arch.moe_expert_output_rms_norm or arch.tie_word_embeddings)
            return error.UnsupportedErgoArchitecture;

        var cfg = std.json.parseFromValueLeaky(Config, alloc, root, options) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidErgoConfig;
        if (cfg.hidden_size != 8192 or cfg.num_hidden_layers != 64 or
            cfg.num_attention_heads != 64 or cfg.num_key_value_heads != 8 or cfg.head_dim != 128 or
            cfg.vocab_size != 262144 or cfg.num_experts != 256 or cfg.num_experts_per_tok != 8 or
            cfg.num_dense_blocks != 1 or cfg.first_dense_intermediate_size != 32768 or
            cfg.moe_intermediate_size != 4096 or cfg.shared_intermediate_size != 8192 or
            cfg.moe_latent_size != 0 or cfg.local_attention_window != 512 or
            cfg.global_attention_every_n_layers != 4 or cfg.max_position_embeddings < cfg.local_attention_window)
            return error.UnsupportedErgoGeometry;

        if (!positiveFinite(cfg.rope_theta) or !positiveFinite(cfg.rms_norm_eps) or
            !positiveFinite(cfg.moe_routed_scaling_factor))
            return error.InvalidErgoConfig;
        if (cfg.global_attention_scale) |scale| {
            if (!positiveFinite(scale)) return error.InvalidErgoConfig;
        }
        cfg.pack_kind = try packKind(root.object);
        return cfg;
    }
};

fn packKind(root: std.json.ObjectMap) !PackKind {
    if (root.get("quantization")) |q| {
        if (q != .null) return error.UnsupportedErgoPack;
    }
    const quant = root.get("quantization_config") orelse return .bf16;
    if (quant == .null) return .bf16;
    if (quant != .object) return error.InvalidErgoConfig;
    const method = quant.object.get("quant_method") orelse return error.UnsupportedErgoPack;
    if (method != .string) return error.InvalidErgoConfig;
    if (std.mem.eql(u8, method.string, "mxfp4")) return .mxfp4;
    if (std.mem.eql(u8, method.string, "mxfp8")) {
        const activation = quant.object.get("activation_scheme") orelse return error.UnsupportedErgoPack;
        const block = quant.object.get("weight_block_size") orelse return error.UnsupportedErgoPack;
        if (activation != .string or !std.mem.eql(u8, activation.string, "dynamic") or
            block != .array or block.array.items.len != 2) return error.UnsupportedErgoPack;
        const rows, const columns = .{ block.array.items[0], block.array.items[1] };
        if (rows != .integer or rows.integer != 1 or columns != .integer or columns.integer != 32)
            return error.UnsupportedErgoPack;
        return .mxfp8;
    }
    // The published v2.3 pack still uses this v2 config label. The pack index verifies the version.
    if (std.mem.eql(u8, method.string, "ciru_cvq_v2")) return .cvq_v23;
    return error.UnsupportedErgoPack;
}

fn positiveFinite(value: f64) bool {
    return std.math.isFinite(value) and value > 0;
}

pub const checkpoint_config =
    \\{"model_type":"ergo","hidden_size":8192,"num_hidden_layers":64,"num_attention_heads":64,
    \\"num_key_value_heads":8,"head_dim":128,"vocab_size":262144,"num_experts":256,
    \\"num_experts_per_tok":8,"num_dense_blocks":1,"first_dense_intermediate_size":32768,
    \\"moe_intermediate_size":4096,"shared_intermediate_size":8192,"moe_latent_size":0,
    \\"local_attention_window":512,"global_attention_every_n_layers":4,"global_attention_scale":null,
    \\"max_position_embeddings":1048576,"rope_theta":1000000.0,"rms_norm_eps":1e-12,
    \\"moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk",
    \\"moe_load_balance_strategy":"deepseek","moe_expert_output_rms_norm":true,"tie_word_embeddings":false,
    \\"quantization_config":{"quant_method":"ciru_cvq_v2","cvq_version":2,"trellis_V":2,"trellis_L":15,
    \\"hadamard_block":1024,"trellis_hash":"1mad_0x9E3779B1","down_proj_layout":"neuron_major_h1024_out"}}
;

test "ergo accepts the published CVQ config geometry" {
    _ = try Config.parse(std.testing.allocator, checkpoint_config);
}

test "ergo rejects an incompatible attention geometry" {
    const bad = try std.mem.replaceOwned(u8, std.testing.allocator, checkpoint_config, "\"head_dim\":128", "\"head_dim\":129");
    defer std.testing.allocator.free(bad);
    try std.testing.expectError(error.UnsupportedErgoGeometry, Config.parse(std.testing.allocator, bad));
}

test "Ergo native MXFP8 config requires the released dynamic group-32 settings" {
    const a = std.testing.allocator;
    const json = @embedFile("../../fixtures/model-configs/ergo-native-mxfp8.json");
    const cfg = try Config.parse(a, json);
    try std.testing.expectEqualStrings("mxfp8", @tagName(cfg.pack_kind));
    const bad = try std.mem.replaceOwned(u8, a, json, "dynamic", "static");
    defer a.free(bad);
    try std.testing.expectError(error.UnsupportedErgoPack, Config.parse(a, bad));
}

test "Ergo native sidecar selection skips discovery and refuses explicit requests" {
    const a = std.testing.allocator;
    const native = try Config.parse(a, @embedFile("../../fixtures/model-configs/ergo-native-bf16.json"));
    const cvq = try Config.parse(a, checkpoint_config);
    try std.testing.expectEqual(false, try native.allowsSidecar(false));
    try std.testing.expectError(error.ErgoNativeDrafterUnsupported, native.allowsSidecar(true));
    try std.testing.expect(try cvq.allowsSidecar(false));
    try std.testing.expect(try cvq.allowsSidecar(true));
}
