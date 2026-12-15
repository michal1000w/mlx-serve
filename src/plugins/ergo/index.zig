const std = @import("std");
const model_config = @import("model_config.zig");
const Config = model_config.Config;
const abi = @import("../../abi/plugin.zig");

pub const Summary = struct {
    total_size: u64,
    tensor_count: usize,
};

pub const format = "ciru_cvq_v23_slab128_sout_w8dense";

pub fn validate(allocator: std.mem.Allocator, json: []const u8, config: Config, native_dir: ?*const abi.PackDir) !Summary {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidErgoIndex;
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return error.InvalidErgoIndex;
    const metadata = root.object.get("metadata") orelse return error.InvalidErgoIndex;
    if (metadata != .object) return error.InvalidErgoIndex;
    const cvq = config.pack_kind == .cvq_v23;
    const identifier = metadata.object.get("format");
    if (cvq or identifier != null) {
        const want = if (cvq) format else "pt";
        if (identifier == null or identifier.? != .string or !std.mem.eql(u8, identifier.?.string, want))
            return error.UnsupportedErgoIndexFormat;
    }
    const size = metadata.object.get("total_size") orelse return error.InvalidErgoIndex;
    if (size != .integer or size.integer <= 0) return error.InvalidErgoIndex;
    const weights = root.object.get("weight_map") orelse return error.InvalidErgoIndex;
    if (weights != .object) return error.InvalidErgoIndex;

    var shards: std.StringHashMapUnmanaged(void) = .empty;
    defer shards.deinit(allocator);
    for (weights.object.values()) |shard| {
        if (shard != .string or !safeShardName(shard.string)) return error.InvalidErgoShardName;
        if (native_dir != null) try shards.put(allocator, shard.string, {});
    }
    const globals: []const []const u8 = if (cvq) &required_global else &native_global;
    for (globals) |name| try requireTensor(weights.object, name);
    for (0..config.num_hidden_layers) |layer| {
        try requireLayer(weights.object, layer, if (cvq) &required_layer else &native_layer);
        if (layer < config.num_dense_blocks) {
            try requireLayer(weights.object, layer, if (cvq) &required_dense else &native_dense);
        } else {
            try requireLayer(weights.object, layer, if (cvq) &required_moe else &native_moe);
            if (config.pack_kind == .mxfp4 or config.pack_kind == .mxfp8)
                try requireLayer(weights.object, layer, &.{ "feed_forward.up_proj_scale", "feed_forward.down_proj_scale" });
        }
    }
    if (native_dir) |dir| {
        var names = shards.keyIterator();
        while (names.next()) |name| if (!dir.has(name.*)) return error.MissingErgoShard;
        if (config.pack_kind == .mxfp8) try validateMxfp8Headers(allocator, dir, weights.object, config);
    }
    return .{ .total_size = @intCast(size.integer), .tensor_count = weights.object.count() };
}

// MLX maps F8_E4M3 and U8 to the same array dtype. Check the original tag before reading payloads.
fn validateMxfp8Headers(a: std.mem.Allocator, dir: *const abi.PackDir, weights: std.json.ObjectMap, config: Config) !void {
    const buffer = try a.alloc(u8, 1024 * 1024);
    defer a.free(buffer);
    var current: []const u8 = "";
    var header: ?std.json.Parsed(std.json.Value) = null;
    defer if (header) |parsed| parsed.deinit();
    for (config.num_dense_blocks..config.num_hidden_layers) |layer| {
        for ([_][]const u8{ "up_proj", "down_proj" }) |proj| {
            var key_buf: [128]u8 = undefined;
            const key = try std.fmt.bufPrint(&key_buf, "layers.{d}.feed_forward.{s}", .{ layer, proj });
            const shard = weights.get(key).?.string;
            if (!std.mem.eql(u8, current, shard)) {
                if (header) |parsed| parsed.deinit();
                header = null;
                var len: usize = 0;
                if (!dir.safetensors_header(dir.ctx, .of(shard), buffer.ptr, buffer.len, &len).isOk())
                    return error.InvalidErgoSafetensorsHeader;
                header = std.json.parseFromSlice(std.json.Value, a, buffer[0..len], .{}) catch |err|
                    return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidErgoSafetensorsHeader;
                current = shard;
            }
            const root = header.?.value;
            if (root != .object) return error.InvalidErgoSafetensorsHeader;
            const tensor = root.object.get(key) orelse return error.InvalidErgoSafetensorsHeader;
            if (tensor != .object) return error.InvalidErgoSafetensorsHeader;
            const dtype = tensor.object.get("dtype") orelse return error.InvalidErgoSafetensorsHeader;
            if (dtype != .string or !std.mem.eql(u8, dtype.string, "F8_E4M3")) return error.InvalidErgoMxfp8Dtype;
        }
    }
}

fn safeShardName(name: []const u8) bool {
    if (!std.mem.endsWith(u8, name, ".safetensors") or name.len <= ".safetensors".len) return false;
    for (name) |byte| {
        if (!std.ascii.isAlphanumeric(byte) and byte != '-' and byte != '_' and byte != '.') return false;
    }
    return true;
}

fn requireTensor(weights: std.json.ObjectMap, name: []const u8) !void {
    if (!weights.contains(name)) return error.MissingErgoTensor;
}

fn requireLayer(weights: std.json.ObjectMap, layer: usize, suffixes: []const []const u8) !void {
    for (suffixes) |suffix| {
        var buffer: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&buffer, "layers.{d}.{s}", .{ layer, suffix });
        try requireTensor(weights, name);
    }
}

const native_global = [_][]const u8{ "tok_embeddings.weight", "norm.weight", "output.weight" };
const native_layer = [_][]const u8{
    "attention.k_norm.weight", "attention.q_norm.weight",    "attention.wo.weight",           "attention.wqkv.weight", "attention_norm.weight",
    "ffn_norm.weight",         "post_attention_norm.weight", "post_attention_residual.scale", "post_ffn_norm.weight",  "post_ffn_residual.scale",
};
const native_dense = [_][]const u8{ "feed_forward.down.weight", "feed_forward.up.weight" };
const native_moe = [_][]const u8{
    "feed_forward.down_proj",        "feed_forward.expert_output_norm.scale",        "feed_forward.gate_kernel",    "feed_forward.router_bias",
    "feed_forward.shared_down_proj", "feed_forward.shared_expert_output_norm.scale", "feed_forward.shared_up_proj", "feed_forward.up_proj",
};

const required_global = [_][]const u8{
    "cvq.trellis_lut_i8",
    "tok_embeddings.weight",
    "norm.weight",
    "output.weight.w8",
    "output.weight.w8_sc",
};

const required_layer = [_][]const u8{
    "attention.k_norm.weight",
    "attention.q_norm.weight",
    "attention.wo.weight.w8",
    "attention.wo.weight.w8_sc",
    "attention.wqkv.weight.w8",
    "attention.wqkv.weight.w8_sc",
    "attention_norm.weight",
    "ffn_norm.weight",
    "post_attention_norm.weight",
    "post_attention_residual.scale",
    "post_ffn_norm.weight",
    "post_ffn_residual.scale",
};

const required_dense = [_][]const u8{
    "feed_forward.down.weight.w8",
    "feed_forward.down.weight.w8_sc",
    "feed_forward.up.weight.w8",
    "feed_forward.up.weight.w8_sc",
};

const required_moe = [_][]const u8{
    "feed_forward.down_proj.cvq_sc",
    "feed_forward.down_proj.cvq_v2_codes",
    "feed_forward.down_proj.cvq_v2_slabs",
    "feed_forward.expert_output_norm.scale",
    "feed_forward.gate_kernel",
    "feed_forward.router_bias",
    "feed_forward.shared_down_proj.w8",
    "feed_forward.shared_down_proj.w8_sc",
    "feed_forward.shared_expert_output_norm.scale",
    "feed_forward.shared_up_proj.w8",
    "feed_forward.shared_up_proj.w8_sc",
    "feed_forward.up_proj.cvq_sc",
    "feed_forward.up_proj.cvq_v2_codes",
    "feed_forward.up_proj.cvq_v2_slabs",
};

/// A synthetic index with the full released key set and one fixture shard.
pub fn fixtureJson(a: std.mem.Allocator) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var map: std.json.ObjectMap = .empty;
    for (required_global) |name| try map.put(tmp, name, .{ .string = "fixture.safetensors" });
    for (0..64) |layer| {
        const ffn: []const []const u8 = if (layer == 0) &required_dense else &required_moe;
        for ([_][]const []const u8{ &required_layer, ffn }) |names| {
            for (names) |name| {
                const key = try std.fmt.allocPrint(tmp, "layers.{d}.{s}", .{ layer, name });
                try map.put(tmp, key, .{ .string = "fixture.safetensors" });
            }
        }
    }
    return std.json.Stringify.valueAlloc(a, .{
        .metadata = .{ .format = format, .total_size = 1 },
        .weight_map = std.json.Value{ .object = map },
    }, .{});
}

test "ergo index format is authoritative and required names must be present" {
    const alloc = std.testing.allocator;
    const config = try Config.parse(alloc, model_config.checkpoint_config);
    try std.testing.expectError(error.UnsupportedErgoIndexFormat, validate(alloc,
        \\{"metadata":{"format":"ciru_cvq_v2","total_size":1},"weight_map":{}}
    , config, null));
    try std.testing.expectError(error.MissingErgoTensor, validate(alloc,
        \\{"metadata":{"format":"ciru_cvq_v23_slab128_sout_w8dense","total_size":1},"weight_map":{}}
    , config, null));
}
