const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Source = @import("../../abi/quant.zig").Source;
const model_config = @import("model_config.zig");
const Config = model_config.Config;
const Array = mlx.mlx_array;
const Graph = ops.Graph;

const Reader = struct {
    graph: *Graph,
    source: *const Source,

    prefix: []const u8 = "",

    fn tensor(r: Reader, key: []const u8, dtype: mlx.mlx_dtype, shape: []const c_int) !Array {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ r.prefix, key });
        const arr = Array{ .ctx = r.source.tensor(name).ctx };
        if (arr.ctx == null) return error.MissingErgoWeight;
        if (ops.dtype(arr) != dtype) return error.InvalidErgoWeightType;
        if (!std.mem.eql(c_int, ops.shape(arr), shape)) return error.InvalidErgoWeightShape;
        return r.graph.keep(arr);
    }
    fn linear(r: Reader, comptime base: []const u8, n: c_int, k: c_int) !W8 {
        return .{
            .q = try r.tensor(base ++ ".w8", .int8, &.{ n, k }),
            .scale = try r.tensor(base ++ ".w8_sc", .float32, &.{n}),
        };
    }

    fn projection(r: Reader, comptime base: []const u8, kind: model_config.PackKind, n: c_int, k: c_int, input_major: bool) !W8 {
        if (kind == .cvq_v23) {
            if (!input_major) return r.linear(base, n, k);
            var shared = try r.linear(base, k, n);
            shared.input_major = true;
            return shared;
        }
        const weight = try r.tensor(base, .bfloat16, if (input_major) &.{ k, n } else &.{ n, k });
        return .{ .q = if (input_major) try r.graph.transpose(weight, &.{ 1, 0 }) else weight, .scale = .{} };
    }

    fn routed(r: Reader, comptime base: []const u8, cfg: *const Config, n: c_int, k: c_int, min_rate: u32) !CVQ {
        const e: c_int = @intCast(cfg.num_experts);
        return switch (cfg.pack_kind) {
            .cvq_v23 => r.expert(base, cfg, min_rate),
            .bf16 => .{ .codes = try r.tensor(base, .bfloat16, &.{ e, k, n }), .slabs = .{}, .scale = .{} },
            .mxfp4, .mxfp8 => blk: {
                if (k <= 0 or @rem(k, 32) != 0) return error.InvalidErgoWeightShape;
                const packed_width = if (cfg.pack_kind == .mxfp4) @divExact(k, 2) else k;
                const bytes = try r.tensor(base, .uint8, &.{ e, n, packed_width });
                const words = try r.graph.call(mlx.mlx_view, .{ bytes, mlx.mlx_dtype.uint32 });
                break :blk .{
                    .codes = words,
                    .slabs = .{},
                    .scale = try r.tensor(base ++ "_scale", .uint8, &.{ e, n, @divExact(k, 32) }),
                };
            },
        };
    }

    fn expert(r: Reader, comptime base: []const u8, cfg: *const Config, min_rate: u32) !CVQ {
        const e: c_int = @intCast(cfg.num_experts);
        const m: c_int = @intCast(cfg.moe_intermediate_size);
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}" ++ base ++ ".cvq_v2_codes", .{r.prefix});
        const arr = Array{ .ctx = r.source.tensor(name).ctx };
        if (arr.ctx == null) return error.MissingErgoWeight;
        if (ops.dtype(arr) != .uint8) return error.InvalidErgoWeightType;
        const size = mlx.mlx_array_size(arr);
        const coeffs = @as(usize, cfg.num_experts) * cfg.moe_intermediate_size * cfg.hidden_size;
        if (size < coeffs / 4 or size > coeffs / 2 or size % 65536 != 0) return error.InvalidErgoWeightShape;
        const slabs = try r.tensor(base ++ ".cvq_v2_slabs", .uint32, &.{ e, @divExact(m, 128), 4 });
        if (!mlx.arrayIsAvailable(slabs)) try ops.eval(slabs);
        const words = mlx.mlx_array_data_uint32(slabs) orelse return error.InvalidErgoSlabs;
        @import("trellis.zig").validate(words[0..mlx.mlx_array_size(slabs)], size, min_rate) catch return error.InvalidErgoSlabs;
        return .{
            .codes = try r.graph.keep(arr),
            .slabs = slabs,
            .scale = try r.tensor(base ++ ".cvq_sc", .float32, &.{ e, m }),
        };
    }
};

test "Ergo packed tensor handles survive source release and enforce geometry" {
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();
    const name = "layers.0.attention.wqkv.weight.w8_sc";
    const scale = blk: {
        var weights = @import("../../sdk/weights/resident.zig").Weights.init(a);
        defer weights.deinit();
        const source = weights.source();
        const r = Reader{ .graph = &g, .source = &source };
        try t.expectError(error.MissingErgoWeight, r.tensor(name, .float32, &.{2}));
        var scratch = g.scope();
        defer scratch.deinit();
        const values = try scratch.fromSlice(f32, &.{ 0.125, -0.75 }, &.{2});
        try weights.map.put(try a.dupe(u8, name), scratch.escape(values));
        try t.expectError(error.InvalidErgoWeightType, r.tensor(name, .bfloat16, &.{2}));
        try t.expectError(error.InvalidErgoWeightShape, r.tensor(name, .float32, &.{ 2, 1 }));
        break :blk try r.tensor(name, .float32, &.{2});
    };
    try ops.eval(scale);
    try t.expectEqualSlices(f32, &.{ 0.125, -0.75 }, mlx.mlx_array_data_float32(scale).?[0..2]);
}

/// Ciru stores shared projections as [K,N] with one scale per input.
pub const W8 = struct { q: Array, scale: Array, input_major: bool = false };
/// Routed bank. Null slabs selects native weights: BF16 `[E,K,N]` with null scale,
/// or MLX packed words `[E,N,K*bits/32]` with E8M0 scales.
pub const CVQ = struct { codes: Array, slabs: Array, scale: Array };
pub const Dense = struct { up: W8, down: W8 };
pub const MoE = struct {
    up: CVQ,
    down: CVQ,
    shared: Dense,
    gate: Array,
    bias: Array,
    norm: Array,
    shared_norm: Array,
    ciru_factors: ?Array = null,
};
pub const Layer = struct {
    attn_norm: Array,
    qkv: W8,
    q_norm: Array,
    k_norm: Array,
    out: W8,
    post_attn: Array,
    attn_gate: Array,
    ffn_norm: Array,
    ffn: union(enum) { dense: Dense, moe: MoE },
    post_ffn: Array,
    ffn_gate: Array,
};
pub const Weights = struct {
    embed: Array,
    lut: Array,
    norm: Array,
    head: W8,
    layers: []const Layer,
};

fn load(g: *Graph, source: *const Source, cfg: *const Config, layers: []Layer) !Weights {
    if (layers.len != cfg.num_hidden_layers) return error.InvalidErgoPack;
    const kind = cfg.pack_kind;
    const cvq = kind == .cvq_v23;
    const r = Reader{ .graph = g, .source = source };
    const h: c_int = @intCast(cfg.hidden_size);
    const v: c_int = @intCast(cfg.vocab_size);
    const d: c_int = @intCast(cfg.head_dim);
    const experts: c_int = @intCast(cfg.num_experts);
    const qkv: c_int = @intCast((cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim);
    const width: c_int = @intCast(cfg.shared_intermediate_size);
    const dense: c_int = @intCast(cfg.first_dense_intermediate_size);
    const routed: c_int = @intCast(cfg.moe_intermediate_size);
    const weights = Weights{
        .embed = try r.tensor("tok_embeddings.weight", if (cvq) .bfloat16 else .float32, &.{ v, h }),
        .lut = if (cvq) try r.tensor("cvq.trellis_lut_i8", .int8, &.{256}) else .{},
        .norm = try r.tensor("norm.weight", .float32, &.{h}),
        .head = try r.projection("output.weight", kind, v, h, false),
        .layers = layers,
    };
    for (layers, 0..) |*layer, i| {
        var prefix: [32]u8 = undefined;
        var l = r;
        l.prefix = try std.fmt.bufPrint(&prefix, "layers.{d}.", .{i});
        layer.* = .{
            .attn_norm = try l.tensor("attention_norm.weight", .float32, &.{h}),
            .qkv = try l.projection("attention.wqkv.weight", kind, qkv, h, false),
            .q_norm = try l.tensor("attention.q_norm.weight", .float32, &.{d}),
            .k_norm = try l.tensor("attention.k_norm.weight", .float32, &.{d}),
            .out = try l.projection("attention.wo.weight", kind, h, h, false),
            .post_attn = try l.tensor("post_attention_norm.weight", .float32, &.{h}),
            .attn_gate = try l.tensor("post_attention_residual.scale", .float32, &.{h}),
            .ffn_norm = try l.tensor("ffn_norm.weight", .float32, &.{h}),
            .post_ffn = try l.tensor("post_ffn_norm.weight", .float32, &.{h}),
            .ffn_gate = try l.tensor("post_ffn_residual.scale", .float32, &.{h}),
            .ffn = if (i < cfg.num_dense_blocks) .{ .dense = .{
                .up = try l.projection("feed_forward.up.weight", kind, dense, h, false),
                .down = try l.projection("feed_forward.down.weight", kind, h, dense, false),
            } } else .{ .moe = .{
                .up = try l.routed("feed_forward.up_proj", cfg, routed, h, 5),
                .down = try l.routed("feed_forward.down_proj", cfg, h, routed, 4),
                .shared = .{
                    .up = try l.projection("feed_forward.shared_up_proj", kind, width, h, true),
                    .down = try l.projection("feed_forward.shared_down_proj", kind, h, width, true),
                },
                .gate = try l.tensor("feed_forward.gate_kernel", .bfloat16, &.{ h, experts }),
                .bias = try l.tensor("feed_forward.router_bias", .float32, &.{experts}),
                .norm = try l.tensor("feed_forward.expert_output_norm.scale", .float32, &.{ experts, h }),
                .shared_norm = try l.tensor("feed_forward.shared_expert_output_norm.scale", .float32, &.{h}),
            } },
        };
    }
    return weights;
}

pub fn loadResident(g: *Graph, source: *const Source, cfg: *const Config, layers: []Layer) !Weights {
    const placement = MetalPlacement{ .s = g.s };
    _ = try placement.capacity(&.{});
    const weights = try load(g, source, cfg, layers);
    // Validate every layer before allocating the large payloads, then finish
    // each shard's weight reads before queuing the next layer.
    try materializeBatch(placement, &.{ weights.head.q, weights.head.scale, weights.norm, weights.embed, weights.lut });
    for (layers) |*layer| {
        const common = [_]Array{
            layer.attn_norm,
            layer.qkv.q,
            layer.qkv.scale,
            layer.q_norm,
            layer.k_norm,
            layer.out.q,
            layer.out.scale,
            layer.post_attn,
            layer.attn_gate,
            layer.ffn_norm,
            layer.post_ffn,
            layer.ffn_gate,
        };
        switch (layer.ffn) {
            .dense => |ff| try materializeBatch(placement, &(common ++ [_]Array{ ff.up.q, ff.up.scale, ff.down.q, ff.down.scale })),
            .moe => |*moe| {
                if (cfg.pack_kind == .cvq_v23) {
                    var scope = g.scope();
                    defer scope.deinit();
                    const factors = try @import("math.zig").ciruRestoreFactors(&scope, moe.norm, layer.post_ffn);
                    moe.ciru_factors = try g.keep(factors);
                }
                try materializeBatch(placement, &(common ++ [_]Array{
                    moe.gate,
                    moe.bias,
                    moe.norm,
                    moe.ciru_factors orelse .{},
                    moe.shared_norm,
                    moe.shared.up.q,
                    moe.shared.up.scale,
                    moe.shared.down.q,
                    moe.shared.down.scale,
                    moe.up.codes,
                    moe.up.scale,
                    moe.down.codes,
                    moe.down.scale,
                }));
            },
        }
    }
    return weights;
}

const residency = @import("../../mlx/residency.zig");

const MetalPlacement = struct {
    s: mlx.mlx_stream,

    fn materialize(_: MetalPlacement, arrays: []const Array) !void {
        try evalPending(arrays);
    }

    fn capacity(self: MetalPlacement, pending: []const Array) !?residency.LoadCapacity {
        if (comptime @import("builtin").os.tag != .macos) return null;
        if (self.s.ctx == null or !mlx.streamIsGpu(self.s)) return null;
        const cap = try residency.maxLoadCapacity();
        var additional: u64 = 0;
        for (pending) |arr| {
            if (arr.ctx != null and !mlx.arrayIsAvailable(arr)) {
                additional +|= mlx.mlx_array_size(arr) *| mlx.mlx_array_itemsize(arr);
            }
        }
        try cap.requireAdditional(additional);
        return cap;
    }

    fn publish(self: MetalPlacement, cap: residency.LoadCapacity) !void {
        try cap.submit(self.s);
    }
};

fn materializeBatch(placement: anytype, arrays: []const Array) !void {
    _ = try placement.capacity(arrays);
    try placement.materialize(arrays);
    if (try placement.capacity(&.{})) |cap| try placement.publish(cap);
}

test "Ergo resident load stops when a layer exceeds available wiring" {
    const FakePlacement = struct {
        materialized: usize = 0,
        published: usize = 0,

        fn materialize(self: *@This(), _: []const Array) !void {
            self.materialized += 1;
        }

        fn capacity(self: *@This(), _: []const Array) !?residency.LoadCapacity {
            const active = self.materialized * 1024;
            const target: usize = if (self.materialized < 3) 8192 else 2048;
            const cap = residency.LoadCapacity{ .target = target, .accepted = target, .active = active, .footprint = @max(active, 1) };
            try cap.requireAdditional(0);
            return cap;
        }

        fn publish(self: *@This(), _: residency.LoadCapacity) !void {
            self.published += 1;
        }

        fn loadAll(self: *@This()) !void {
            for (0..5) |_| try materializeBatch(self, &.{});
        }
    };
    var placement: FakePlacement = .{};
    try std.testing.expectError(error.InsufficientMemory, placement.loadAll());
    try std.testing.expectEqual(@as(usize, 3), placement.materialized);
    try std.testing.expectEqual(@as(usize, 2), placement.published);
}

fn evalPending(arrays: []const Array) !void {
    const pending = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pending);
    for (arrays) |arr| {
        if (arr.ctx != null and !mlx.arrayIsAvailable(arr)) try mlx.check(mlx.mlx_vector_array_append_value(pending, arr));
    }
    if (mlx.mlx_vector_array_size(pending) > 0) try mlx.check(mlx.mlx_eval(pending));
}

test "Ergo resident load materializes validated checkpoint tensors" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();

    var cfg = try Config.parse(a, @import("model_config.zig").checkpoint_config);
    cfg.num_hidden_layers = 1;
    cfg.hidden_size = 2;
    cfg.vocab_size = 2;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 2;
    cfg.first_dense_intermediate_size = 2;

    var td = t.tmpDir(.{});
    defer td.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try td.dir.realPath(io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/fixture.safetensors", .{dir}, 0);
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const desc = struct { [:0]const u8, mlx.mlx_dtype, []const c_int };
    const tensors = [_]desc{
        .{ "output.weight.w8", .int8, &.{ 2, 2 } },
        .{ "output.weight.w8_sc", .float32, &.{2} },
        .{ "norm.weight", .float32, &.{2} },
        .{ "tok_embeddings.weight", .bfloat16, &.{ 2, 2 } },
        .{ "cvq.trellis_lut_i8", .int8, &.{256} },
        .{ "layers.0.attention_norm.weight", .float32, &.{2} },
        .{ "layers.0.attention.wqkv.weight.w8", .int8, &.{ 6, 2 } },
        .{ "layers.0.attention.wqkv.weight.w8_sc", .float32, &.{6} },
        .{ "layers.0.attention.q_norm.weight", .float32, &.{2} },
        .{ "layers.0.attention.k_norm.weight", .float32, &.{2} },
        .{ "layers.0.attention.wo.weight.w8", .int8, &.{ 2, 2 } },
        .{ "layers.0.attention.wo.weight.w8_sc", .float32, &.{2} },
        .{ "layers.0.post_attention_norm.weight", .float32, &.{2} },
        .{ "layers.0.post_attention_residual.scale", .float32, &.{2} },
        .{ "layers.0.ffn_norm.weight", .float32, &.{2} },
        .{ "layers.0.feed_forward.up.weight.w8", .int8, &.{ 2, 2 } },
        .{ "layers.0.feed_forward.up.weight.w8_sc", .float32, &.{2} },
        .{ "layers.0.feed_forward.down.weight.w8", .int8, &.{ 2, 2 } },
        .{ "layers.0.feed_forward.down.weight.w8_sc", .float32, &.{2} },
        .{ "layers.0.post_ffn_norm.weight", .float32, &.{2} },
        .{ "layers.0.post_ffn_residual.scale", .float32, &.{2} },
    };
    for (tensors) |d| {
        const arr = try g.full(d[2], try g.scalar(3, d[1]), d[1]);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, d[0], arr));
    }
    try mlx.check(mlx.mlx_save_safetensors(path.ptr, map, meta));

    var pack = @import("../../sdk/weights/resident.zig").Weights.init(a);
    defer pack.deinit();
    try @import("../../sdk/weights/load.zig").loadSafetensorsFile(a, &pack, path.ptr, s, .{});
    for (tensors) |d| try t.expect(!mlx.arrayIsAvailable(pack.get(d[0]).?));
    const source = pack.source();
    var layers: [1]Layer = undefined;
    const model = try loadResident(&g, &source, &cfg, &layers);
    for (tensors) |d| {
        if (!mlx.arrayIsAvailable(pack.get(d[0]).?)) return error.ErgoCheckpointWeightStillLazy;
    }
    try t.expectEqualSlices(f32, &.{ 3, 3 }, mlx.mlx_array_data_float32(model.norm).?[0..2]);
}

test "Ergo packed tensor loader binds both FFN kinds from published headers" {
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();
    var cfg = try Config.parse(a, @import("model_config.zig").checkpoint_config);
    cfg.num_hidden_layers = 2;
    var pack = @import("../../sdk/weights/resident.zig").Weights.init(a);
    defer pack.deinit();
    const desc = struct { []const u8, mlx.mlx_dtype, []const c_int };
    const shapes = [_]desc{
        .{ "cvq.trellis_lut_i8", .int8, &.{256} },
        .{ "norm.weight", .float32, &.{8192} },
        .{ "output.weight.w8", .int8, &.{ 262144, 8192 } },
        .{ "output.weight.w8_sc", .float32, &.{262144} },
        .{ "tok_embeddings.weight", .bfloat16, &.{ 262144, 8192 } },
        .{ "layers.0.attention.k_norm.weight", .float32, &.{128} },
        .{ "layers.0.attention.q_norm.weight", .float32, &.{128} },
        .{ "layers.0.attention.wo.weight.w8", .int8, &.{ 8192, 8192 } },
        .{ "layers.0.attention.wo.weight.w8_sc", .float32, &.{8192} },
        .{ "layers.0.attention.wqkv.weight.w8", .int8, &.{ 10240, 8192 } },
        .{ "layers.0.attention.wqkv.weight.w8_sc", .float32, &.{10240} },
        .{ "layers.0.attention_norm.weight", .float32, &.{8192} },
        .{ "layers.0.feed_forward.down.weight.w8", .int8, &.{ 8192, 32768 } },
        .{ "layers.0.feed_forward.down.weight.w8_sc", .float32, &.{8192} },
        .{ "layers.0.feed_forward.up.weight.w8", .int8, &.{ 32768, 8192 } },
        .{ "layers.0.feed_forward.up.weight.w8_sc", .float32, &.{32768} },
        .{ "layers.0.ffn_norm.weight", .float32, &.{8192} },
        .{ "layers.0.post_attention_norm.weight", .float32, &.{8192} },
        .{ "layers.0.post_attention_residual.scale", .float32, &.{8192} },
        .{ "layers.0.post_ffn_norm.weight", .float32, &.{8192} },
        .{ "layers.0.post_ffn_residual.scale", .float32, &.{8192} },
        .{ "layers.1.attention.k_norm.weight", .float32, &.{128} },
        .{ "layers.1.attention.q_norm.weight", .float32, &.{128} },
        .{ "layers.1.attention.wo.weight.w8", .int8, &.{ 8192, 8192 } },
        .{ "layers.1.attention.wo.weight.w8_sc", .float32, &.{8192} },
        .{ "layers.1.attention.wqkv.weight.w8", .int8, &.{ 10240, 8192 } },
        .{ "layers.1.attention.wqkv.weight.w8_sc", .float32, &.{10240} },
        .{ "layers.1.attention_norm.weight", .float32, &.{8192} },
        .{ "layers.1.feed_forward.down_proj.cvq_sc", .float32, &.{ 256, 4096 } },
        .{ "layers.1.feed_forward.down_proj.cvq_v2_codes", .uint8, &.{ 55936, 65536 } },
        .{ "layers.1.feed_forward.down_proj.cvq_v2_slabs", .uint32, &.{ 256, 32, 4 } },
        .{ "layers.1.feed_forward.expert_output_norm.scale", .float32, &.{ 256, 8192 } },
        .{ "layers.1.feed_forward.gate_kernel", .bfloat16, &.{ 8192, 256 } },
        .{ "layers.1.feed_forward.router_bias", .float32, &.{256} },
        .{ "layers.1.feed_forward.shared_down_proj.w8", .int8, &.{ 8192, 8192 } },
        .{ "layers.1.feed_forward.shared_down_proj.w8_sc", .float32, &.{8192} },
        .{ "layers.1.feed_forward.shared_expert_output_norm.scale", .float32, &.{8192} },
        .{ "layers.1.feed_forward.shared_up_proj.w8", .int8, &.{ 8192, 8192 } },
        .{ "layers.1.feed_forward.shared_up_proj.w8_sc", .float32, &.{8192} },
        .{ "layers.1.feed_forward.up_proj.cvq_sc", .float32, &.{ 256, 4096 } },
        .{ "layers.1.feed_forward.up_proj.cvq_v2_codes", .uint8, &.{ 46816, 65536 } },
        .{ "layers.1.feed_forward.up_proj.cvq_v2_slabs", .uint32, &.{ 256, 32, 4 } },
        .{ "layers.1.ffn_norm.weight", .float32, &.{8192} },
        .{ "layers.1.post_attention_norm.weight", .float32, &.{8192} },
        .{ "layers.1.post_attention_residual.scale", .float32, &.{8192} },
        .{ "layers.1.post_ffn_norm.weight", .float32, &.{8192} },
        .{ "layers.1.post_ffn_residual.scale", .float32, &.{8192} },
    };
    for (shapes) |d| {
        const value = try g.zeros(d[2], d[1]);
        try pack.map.put(try a.dupe(u8, d[0]), g.escape(value));
    }
    const source = pack.source();
    var layers: [2]Layer = undefined;
    if (load(&g, &source, &cfg, &layers)) |_| {
        return error.AcceptedCorruptSlabs;
    } else |err| try t.expectEqual(error.InvalidErgoSlabs, err);
    inline for (.{ .{ "up", 46816 }, .{ "down", 55936 } }) |spec| {
        var slabs: [8192][4]u32 = undefined;
        var offset: u32 = 0;
        for (&slabs, 0..) |*entry, i| {
            const rate = spec[1] / 8192 + @as(u32, @intFromBool(i < spec[1] % 8192));
            entry.* = .{ offset, 0, rate, 0 };
            offset += rate * 65536;
        }
        const arr = pack.map.getPtr("layers.1.feed_forward." ++ spec[0] ++ "_proj.cvq_v2_slabs").?;
        const valid = try g.fromSlice(u32, @as([*]const u32, @ptrCast(&slabs))[0..32768], &.{ 256, 32, 4 });
        _ = mlx.mlx_array_free(arr.*);
        arr.* = g.escape(valid);
    }
    const weights = try load(&g, &source, &cfg, &layers);
    try t.expectEqualSlices(c_int, &.{ 262144, 8192 }, ops.shape(weights.embed));
    try t.expect(layers[0].ffn == .dense);
    try t.expect(layers[1].ffn == .moe);
    try t.expectEqual(@as(usize, 3665821696), mlx.mlx_array_size(layers[1].ffn.moe.down.codes));
}

test "Ergo shared CVQ scales input channels before multiplying stored rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const t = std.testing;
    var g = Graph.init(t.allocator, mlx.gpuStream());
    defer g.deinit();
    var pack = @import("../../sdk/weights/resident.zig").Weights.init(t.allocator);
    defer pack.deinit();
    const src = pack.source();
    const r: Reader = .{ .graph = &g, .source = &src };
    const x = try g.astype(try g.fromSlice(f32, &.{ 2, 3 }, &.{ 1, 1, 2 }), .bfloat16);
    const q = try g.astype(try g.fromSlice(i32, &.{ 1, 2, 3, 4 }, &.{ 2, 2 }), .int8);
    try pack.put("shared.w8", g.escape(q));
    try pack.put("shared.w8_sc", g.escape(try g.fromSlice(f32, &.{ 2, 0.5 }, &.{2})));
    const matrix = try r.projection("shared", .cvq_v23, 2, 2, true);
    const y = try @import("forward.zig").project(&g, x, matrix);
    const values = try g.astype(y, .float32);
    try ops.eval(values);
    try t.expectEqualSlices(f32, &.{ 8.5, 14 }, mlx.mlx_array_data_float32(values).?[0..2]);
    const rectangular = try g.astype(try g.fromSlice(i32, &.{ 1, 2, 3, 4, 5, 6 }, &.{ 2, 3 }), .int8);
    try pack.put("other.w8", g.escape(rectangular));
    try pack.put("other.w8_sc", g.escape(try g.fromSlice(f32, &.{ 2, 0.5 }, &.{2})));
    const other = try r.projection("other", .cvq_v23, 3, 2, true);
    const z = try @import("forward.zig").project(&g, x, other);
    const result = try g.astype(z, .float32);
    try ops.eval(result);
    try t.expectEqualSlices(f32, &.{ 10, 15.5, 21 }, mlx.mlx_array_data_float32(result).?[0..3]);
}

test "Ergo native reader binds BF16, MXFP4 and MXFP8 resident views" {
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();
    const bind = struct { W8, CVQ, CVQ, CVQ };
    const linear, const bf16, const mx4, const mx8 = blk: {
        var pack = @import("../../sdk/weights/resident.zig").Weights.init(a);
        defer pack.deinit();
        var sc = g.scope();
        defer sc.deinit();
        const shared = try sc.astype(try sc.fromSlice(f32, &.{ 1, 2, 3, 4, 5, 6 }, &.{ 2, 3 }), .bfloat16);
        try pack.put("shared", sc.escape(shared));
        const dense = try sc.full(&.{ 2, 32, 64 }, try sc.scalar(1, .bfloat16), .bfloat16);
        try pack.put("up", sc.escape(dense));
        const codes = try sc.full(&.{ 2, 64, 16 }, try sc.scalar(18, .uint8), .uint8);
        try pack.put("down", sc.escape(codes));
        const scales = try sc.full(&.{ 2, 64, 1 }, try sc.scalar(127, .uint8), .uint8);
        try pack.put("down_scale", sc.escape(scales));
        const fp8 = try sc.full(&.{ 2, 64, 32 }, try sc.scalar(56, .uint8), .uint8);
        try pack.put("fp8", sc.escape(fp8));
        try pack.put("fp8_scale", sc.escape(try sc.keep(pack.get("down_scale").?)));
        const src = pack.source();
        const r: Reader = .{ .graph = &g, .source = &src };
        var cfg = try Config.parse(a, @embedFile("../../fixtures/model-configs/ergo-native-bf16.json"));
        cfg.num_experts = 2;
        const native_shared = try r.projection("shared", .bf16, 3, 2, true);
        const dense_up = try r.routed("up", &cfg, 64, 32, 0);
        cfg.pack_kind = .mxfp4;
        const quant_down = try r.routed("down", &cfg, 64, 32, 0);
        cfg.pack_kind = .mxfp8;
        const mx8_down = try r.routed("fp8", &cfg, 64, 32, 0);
        break :blk bind{ native_shared, dense_up, quant_down, mx8_down };
    };
    try t.expect(linear.scale.ctx == null and bf16.scale.ctx == null and bf16.slabs.ctx == null and mx4.slabs.ctx == null);
    try t.expectEqualSlices(c_int, &.{ 3, 2 }, ops.shape(linear.q));
    try t.expectEqualSlices(c_int, &.{ 2, 32, 64 }, ops.shape(bf16.codes));
    try t.expectEqualSlices(c_int, &.{ 2, 64, 4 }, ops.shape(mx4.codes));
    try t.expectEqualSlices(c_int, &.{ 2, 64, 8 }, ops.shape(mx8.codes));
    try t.expectEqual(.uint32, ops.dtype(mx4.codes));
    try t.expectEqual(.uint32, ops.dtype(mx8.codes));
    const shared = try g.contiguous(try g.astype(linear.q, .float32));
    try ops.evalMany(&.{ shared, bf16.codes, mx4.codes, mx4.scale, mx8.codes, mx8.scale });
    try t.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, mlx.mlx_array_data_float32(shared).?[0..6]);
    try t.expectEqual(@as(u32, 0x12121212), mlx.mlx_array_data_uint32(mx4.codes).?[0]);
    try t.expectEqual(@as(u32, 0x38383838), mlx.mlx_array_data_uint32(mx8.codes).?[0]);
    try t.expectEqual(@as(u8, 127), mlx.mlx_array_data_uint8(mx8.scale).?[0]);
    try t.expectEqual(@as(u8, 127), mlx.mlx_array_data_uint8(mx4.scale).?[0]);
}

test "Ergo MXFP8 resident load preserves F8_E4M3 payload bytes from disk" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();
    var cfg = try Config.parse(a, @embedFile("../../fixtures/model-configs/ergo-native-mxfp8.json"));
    cfg.num_hidden_layers = 1;
    cfg.num_dense_blocks = 0;
    cfg.hidden_size = 32;
    cfg.vocab_size = 2;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 2;
    cfg.num_experts = 2;
    cfg.moe_intermediate_size = 32;
    cfg.shared_intermediate_size = 2;

    var td = t.tmpDir(.{});
    defer td.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try td.dir.realPath(io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/fixture.safetensors", .{dir}, 0);
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const tensors = [_]struct { [:0]const u8, mlx.mlx_dtype, []const c_int }{
        .{ "tok_embeddings.weight", .float32, &.{ 2, 32 } },
        .{ "norm.weight", .float32, &.{32} },
        .{ "output.weight", .bfloat16, &.{ 2, 32 } },
        .{ "layers.0.attention_norm.weight", .float32, &.{32} },
        .{ "layers.0.attention.wqkv.weight", .bfloat16, &.{ 6, 32 } },
        .{ "layers.0.attention.q_norm.weight", .float32, &.{2} },
        .{ "layers.0.attention.k_norm.weight", .float32, &.{2} },
        .{ "layers.0.attention.wo.weight", .bfloat16, &.{ 32, 32 } },
        .{ "layers.0.post_attention_norm.weight", .float32, &.{32} },
        .{ "layers.0.post_attention_residual.scale", .float32, &.{32} },
        .{ "layers.0.ffn_norm.weight", .float32, &.{32} },
        .{ "layers.0.post_ffn_norm.weight", .float32, &.{32} },
        .{ "layers.0.post_ffn_residual.scale", .float32, &.{32} },
        .{ "layers.0.feed_forward.shared_up_proj", .bfloat16, &.{ 32, 2 } },
        .{ "layers.0.feed_forward.shared_down_proj", .bfloat16, &.{ 2, 32 } },
        .{ "layers.0.feed_forward.gate_kernel", .bfloat16, &.{ 32, 2 } },
        .{ "layers.0.feed_forward.router_bias", .float32, &.{2} },
        .{ "layers.0.feed_forward.expert_output_norm.scale", .float32, &.{ 2, 32 } },
        .{ "layers.0.feed_forward.shared_expert_output_norm.scale", .float32, &.{32} },
    };
    for (tensors) |name_dtype_shape| {
        const name, const dtype, const shape = name_dtype_shape;
        const arr = try g.zeros(shape, dtype);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, name, arr));
    }
    try mlx.check(mlx.mlx_save_safetensors(path.ptr, map, meta));

    var up_bytes: [2048]u8 = @splat(0x38);
    up_bytes[0..4].* = .{ 0x38, 0xb8, 0x7e, 0x01 };
    var down_bytes: [2048]u8 = @splat(0x40);
    down_bytes[2044..].* = .{ 0x00, 0x80, 0x40, 0xc0 };
    var up_scales: [64]u8 = @splat(126);
    up_scales[63] = 128;
    var down_scales: [64]u8 = @splat(129);
    down_scales[0] = 125;
    const packed_shard = "experts.safetensors";
    const header_json =
        \\{"layers.0.feed_forward.up_proj":{"dtype":"F8_E4M3","shape":[2,32,32],"data_offsets":[0,2048]},
        \\ "layers.0.feed_forward.down_proj":{"dtype":"F8_E4M3","shape":[2,32,32],"data_offsets":[2048,4096]},
        \\ "layers.0.feed_forward.up_proj_scale":{"dtype":"U8","shape":[2,32,1],"data_offsets":[4096,4160]},
        \\ "layers.0.feed_forward.down_proj_scale":{"dtype":"U8","shape":[2,32,1],"data_offsets":[4160,4224]}}
    ;
    var header_size: [8]u8 = undefined;
    std.mem.writeInt(u64, &header_size, header_json.len, .little);
    var shard: std.ArrayList(u8) = .empty;
    defer shard.deinit(a);
    for ([_][]const u8{ &header_size, header_json, &up_bytes, &down_bytes, &up_scales, &down_scales }) |bytes|
        try shard.appendSlice(a, bytes);
    try td.dir.writeFile(io, .{ .sub_path = packed_shard, .data = shard.items });

    const disk = @import("../../sdk/util/pack_dir.zig").FsPackDir{ .io = io, .root = td.dir };
    const pack_dir = disk.packDir();
    var header_buf: [4096]u8 = undefined;
    var header_len: usize = 0;
    try t.expect(pack_dir.safetensors_header(pack_dir.ctx, .of(packed_shard), &header_buf, header_buf.len, &header_len).isOk());
    const header = try std.json.parseFromSlice(std.json.Value, a, header_buf[0..header_len], .{});
    defer header.deinit();
    for ([_][]const u8{ "layers.0.feed_forward.up_proj", "layers.0.feed_forward.down_proj" }) |key| {
        const tensor = header.value.object.get(key) orelse return error.MissingFixtureTensor;
        try t.expectEqualStrings("F8_E4M3", tensor.object.get("dtype").?.string);
    }

    var pack = try @import("../../sdk/weights/load.zig").loadWeightsOpt(io, a, dir, .{ .keep_f16 = true, .packed_cvq = true });
    defer pack.deinit();
    const src = pack.source();
    var layers: [1]Layer = undefined;
    const model = try loadResident(&g, &src, &cfg, &layers);
    const moe = model.layers[0].ffn.moe;
    for ([_]CVQ{ moe.up, moe.down }, [_][]const u8{ &up_bytes, &down_bytes }, [_][]const u8{ &up_scales, &down_scales }) |expert, codes, scales| {
        try t.expect(expert.slabs.ctx == null);
        try t.expect(mlx.arrayIsAvailable(expert.codes) and mlx.arrayIsAvailable(expert.scale));
        try t.expectEqual(.uint32, ops.dtype(expert.codes));
        try t.expectEqualSlices(c_int, &.{ 2, 32, 8 }, ops.shape(expert.codes));
        const words = mlx.mlx_array_data_uint32(expert.codes).?[0 .. codes.len / @sizeOf(u32)];
        try t.expectEqualSlices(u8, codes, std.mem.sliceAsBytes(words));
        try t.expectEqualSlices(u8, scales, mlx.mlx_array_data_uint8(expert.scale).?[0..scales.len]);
    }
}
