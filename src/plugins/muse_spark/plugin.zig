//! Muse-Spark-Open-816B-A42B text trunk plugin (`muse_spark`, `muse_spark_text`):
//! FP32 residual stream, 46 sliding-2048 traditional-RoPE + 16 full-NoPE layers, 256-expert top-8 latent MoE
//! (3-bit affine g64), mixed 4/5/8-bit attention/bottleneck projections, dense BF16 `lm_head`, DFlash2 capture &
//! `trunk_weight`, `keep_key` vision/audio filtering, and multi-agent batched decode up to `MAX_BATCH_ROWS`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const bases = @import("../../sdk/bases/bases.zig");
const moe_affine4 = @import("../../sdk/blocks/moe/moe_affine4.zig");
const loader = @import("../llama/load.zig");
pub const config = @import("config.zig");
pub const forward_mod = @import("forward.zig");
pub const kernels = @import("kernels.zig");
pub const moe = @import("moe.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &cacheLayout },
    .weights = &.{ .keep_key = &keepKey },
    .spec = &.{ .trunk_weight = &trunkWeight },
};

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const Linear = bases.blocks.linear.Linear;

fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

/// Skip loading unserved vision and audio towers (~5.6 GB on Muse-Spark-Open-816B) while keeping all text keys.
pub fn keepKey(_: *const abi.Parsed, name: abi.Str) callconv(.c) bool {
    const k = name.slice();
    const drop = [_][]const u8{
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
        "model.audio_tower.",
        "model.audio_adapter.",
        "model.audio_projection.",
        "vision_tower.",
        "vision_adapter.",
        "vision_projection.",
        "audio_tower.",
        "audio_adapter.",
        "audio_projection.",
    };
    for (drop) |p| if (std.mem.startsWith(u8, k, p)) return false;
    return true;
}

/// Exact per-layer cache geometry from parsed `layer_types` (46 sliding-2048 + 16 full on 816B).
pub fn cacheLayout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |sp| sp.first else 0;
    const count: u32 = if (span) |sp| sp.count else c.num_hidden_layers;
    const avail: u32 = c.num_hidden_layers -| first;
    const n = @min(@min(count, avail), cap);
    for (out[0..n], first..) |*lc, li| {
        lc.* = if (c.global[li])
            .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim }
        else
            .{ .kind = .sliding, .window = c.sliding_window, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim };
    }
    return n;
}

const Loaded = struct {
    mdl: forward_mod.Model,
    owned: loader.Owned = .{},

    fn release(m: *Loaded) void {
        m.owned.release();
        gpa.free(m.mdl.layers);
        m.mdl.shared.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

fn ones(o: *loader.Owned, n: u32, s: mlx.mlx_stream) !Array {
    const one = try loader.bf16Scalar(o, 1.0, s);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_full(&out, &[_]c_int{@intCast(n)}, 1, one, .bfloat16, s));
    try o.own(out);
    return out;
}

fn castOwned(o: *loader.Owned, raw: Array, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    if (mlx.mlx_array_dtype(raw) == dt) {
        try o.own(raw);
        return raw;
    }
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, dt, s));
    try o.own(out);
    return out;
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    var r = try loader.Reader.open(ctx, c.block_json, &.{ "model.language_model", "language_model.model", "model" }, "embed_tokens.weight");
    defer r.close();
    const s = r.s;

    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{
        .mdl = .{
            .cfg = c.*,
            .embed = undefined,
            .layers = &.{},
            .final_norm = .{},
            .lm_head = .{},
            .shared = bases.Shared.init(c.rms_norm_eps, c.post_norm_eps),
            .a = gpa,
            .s = s,
        },
    };
    errdefer m.release();
    m.mdl.layers = try gpa.alloc(forward_mod.Layer, c.num_hidden_layers);
    const o = &m.owned;

    const hidden = c.hidden_size;
    const attn_out_dim = c.num_attention_heads * c.head_dim;
    const moe_h = c.moe_hidden_size;
    const moe_i = c.moe_intermediate_size;

    var nb: [256]u8 = undefined;
    for (m.mdl.layers, 0..) |*L, i| {
        const input_norm = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.input_layernorm.weight", .{i})), .bfloat16, s);
        const qkvg = try r.proj(try r.name(&nb, "layers.{d}.self_attn.qkvg_proj", .{i}), hidden);
        try o.linear(qkvg);
        const ow = try r.proj(try r.name(&nb, "layers.{d}.self_attn.o_proj", .{i}), attn_out_dim);
        try o.linear(ow);
        const add_attn_alpha = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.add_attn_alpha", .{i})), .float32, s);
        const add_attn_beta = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.add_attn_beta", .{i})), .float32, s);
        const pre_ffn_norm = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.pre_feedforward_layernorm.weight", .{i})), .bfloat16, s);

        // Keep router weight UNTRANSPOSED [E, H] F32 so x @ W.T uses MLX's fast gemv at M=1.
        const gate_w = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.mlp.gate.weight", .{i})), .float32, s);
        const gate_bias = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.mlp.gate.e_score_correction_bias", .{i})), .float32, s);
        const pre_proj = try r.proj(try r.name(&nb, "layers.{d}.mlp.pre_expert_proj", .{i}), hidden);
        try o.linear(pre_proj);
        const pre_norm = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.mlp.pre_expert_norm.weight", .{i})), .bfloat16, s);

        const g_bank = try r.bank(try r.name(&nb, "layers.{d}.mlp.experts.gate_proj", .{i}), moe_h);
        for ([_]Array{ g_bank.w, g_bank.s, g_bank.b }) |a| try o.own(a);
        const u_bank = try r.bank(try r.name(&nb, "layers.{d}.mlp.experts.up_proj", .{i}), moe_h);
        for ([_]Array{ u_bank.w, u_bank.s, u_bank.b }) |a| try o.own(a);
        const d_bank = try r.bank(try r.name(&nb, "layers.{d}.mlp.experts.down_proj", .{i}), moe_i);
        for ([_]Array{ d_bank.w, d_bank.s, d_bank.b }) |a| try o.own(a);
        // Build 1-expert Metal binding views so 5.6 GB banks do not trigger per-layer CB commits.
        // Evaluate each layer's views immediately so lazy load graphs never stack across all 62 layers.
        const views = try moe_affine4.bindViews(
            .{ .w = g_bank.w, .s = g_bank.s, .b = g_bank.b },
            .{ .w = u_bank.w, .s = u_bank.s, .b = u_bank.b },
            .{ .w = d_bank.w, .s = d_bank.s, .b = d_bank.b },
            &o.list,
            gpa,
            s,
        );
        if (views) |vw| {
            const lv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(lv);
            for ([_]moe_affine4.Bank{ vw.gate, vw.up, vw.down }) |bk| {
                for ([_]Array{ bk.w, bk.s, bk.b }) |a| if (a.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(lv, a);
                };
            }
            if (mlx.mlx_vector_array_size(lv) > 0) try mlx.check(mlx.mlx_eval(lv));
            if ((i + 1) % 8 == 0) _ = mlx.mlx_clear_cache();
        }

        const post_exp_norm = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.mlp.experts.post_expert_norm.weight", .{i})), .bfloat16, s);
        const post_proj = try r.proj(try r.name(&nb, "layers.{d}.mlp.post_expert_proj", .{i}), moe_h);
        try o.linear(post_proj);
        const post_ffn_norm = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.post_feedforward_layernorm.weight", .{i})), .bfloat16, s);
        const add_ffn_alpha = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.add_ffn_alpha", .{i})), .float32, s);
        const add_ffn_beta = try castOwned(o, try r.need(try r.name(&nb, "layers.{d}.add_ffn_beta", .{i})), .float32, s);

        L.* = .{
            .input_norm = input_norm,
            .qkvg = qkvg,
            .o = ow,
            .add_attn_alpha = add_attn_alpha,
            .add_attn_beta = add_attn_beta,
            .pre_ffn_norm = pre_ffn_norm,
            .mlp = .{
                .gate_w = gate_w,
                .gate_bias = gate_bias,
                .pre_proj = pre_proj,
                .pre_norm = pre_norm,
                .gate_bank = g_bank,
                .up_bank = u_bank,
                .down_bank = d_bank,
                .views = views,
                .post_expert_norm = post_exp_norm,
                .post_proj = post_proj,
                .num_experts = c.num_local_experts,
                .top_k = c.num_experts_per_tok,
                .moe_hidden = moe_h,
                .moe_inter = moe_i,
                .router_multiplier = c.output_multiplier,
                .route_scale = c.routed_scaling_factor,
                .rms_norm_eps = c.rms_norm_eps,
                .post_norm_eps = c.post_norm_eps,
            },
            .post_ffn_norm = post_ffn_norm,
            .add_ffn_alpha = add_ffn_alpha,
            .add_ffn_beta = add_ffn_beta,
            .use_rope = !c.no_rope[i],
            .window = if (c.global[i]) 0 else c.sliding_window,
        };
    }

    const embed = try r.tableAt(try r.name(&nb, "embed_tokens", .{}), hidden);
    try o.linear(embed);
    const final_norm = try castOwned(o, try r.need(try r.name(&nb, "norm.weight", .{})), .bfloat16, s);
    // Keep lm_head untransposed [V, H] so head.project and DFlash2 trunk_weight share one 3.31 GB buffer.
    const lm_head = try loader.headOf(&r, o, embed, hidden, c.tie_word_embeddings);

    m.mdl.embed = .{ .table = embed, .hidden = @intCast(hidden), .act = .bfloat16, .ones = try ones(o, hidden, s) };
    m.mdl.final_norm = final_norm;
    m.mdl.lm_head = lm_head;
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    return forward_mod.tableForward(&m.mdl, f, out);
}

/// Raw embed_tokens and untransposed [V, H] lm_head lent to DFlash2.
fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    bases.blocks.trunk_weight.trunkWeight(switch (which) {
        .embed => &m.mdl.embed.table,
        .head => &m.mdl.lm_head,
    }, out);
    return .ok;
}

/// Tiny 2-layer Muse Spark pack (1 sliding-window=4 traditional-RoPE, 1 full NoPE) for `sdk/testing/conformance.zig`.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const fx = sdk.fixture;
    const V = 64;
    const H = 64;
    const HQ = 2;
    const HK = 1;
    const D = 32;
    const E = 4;
    const MH = 32;
    const MI = 32;
    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 41;

    const ones_h = try a.alloc(f32, H);
    @memset(ones_h, 1.0);
    const half_h = try a.alloc(f32, H);
    @memset(half_h, 0.5);
    const ones_mh = try a.alloc(f32, MH);
    @memset(ones_mh, 1.0);
    const zeros_e = try a.alloc(f32, E);
    @memset(zeros_e, 0.0);

    const Put = struct {
        a: std.mem.Allocator,
        list: *std.ArrayList(fx.Tensor),
        seed: *u64,
        fn rand(p: @This(), name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |dim| n *= @intCast(dim);
            p.seed.* += 1;
            try p.list.append(p.a, .{ .name = name, .shape = try p.a.dupe(u64, shape), .data = try fx.randomF32(p.a, p.seed.*, n, scale) });
        }
        fn at(p: @This(), li: usize, leaf: []const u8) ![]const u8 {
            return std.fmt.allocPrint(p.a, "model.language_model.layers.{d}.{s}", .{ li, leaf });
        }
    };
    const p: Put = .{ .a = a, .list = &tensors, .seed = &seed };
    try p.rand("model.language_model.embed_tokens.weight", &.{ V, H }, 0.5);
    try p.rand("lm_head.weight", &.{ V, H }, 0.5);
    try tensors.append(a, .{ .name = "model.language_model.norm.weight", .shape = &.{H}, .data = ones_h });

    for (0..2) |i| {
        try tensors.append(a, .{ .name = try p.at(i, "input_layernorm.weight"), .shape = &.{H}, .data = ones_h });
        try tensors.append(a, .{ .name = try p.at(i, "pre_feedforward_layernorm.weight"), .shape = &.{H}, .data = ones_h });
        try tensors.append(a, .{ .name = try p.at(i, "post_feedforward_layernorm.weight"), .shape = &.{H}, .data = ones_h });
        try tensors.append(a, .{ .name = try p.at(i, "add_attn_alpha"), .shape = &.{H}, .data = ones_h });
        try tensors.append(a, .{ .name = try p.at(i, "add_attn_beta"), .shape = &.{H}, .data = half_h });
        try tensors.append(a, .{ .name = try p.at(i, "add_ffn_alpha"), .shape = &.{H}, .data = ones_h });
        try tensors.append(a, .{ .name = try p.at(i, "add_ffn_beta"), .shape = &.{H}, .data = half_h });
        try p.rand(try p.at(i, "self_attn.qkvg_proj.weight"), &.{ 2 * (HQ + HK) * D, H }, 0.1);
        try p.rand(try p.at(i, "self_attn.o_proj.weight"), &.{ H, HQ * D }, 0.1);
        try p.rand(try p.at(i, "mlp.gate.weight"), &.{ E, H }, 0.1);
        try tensors.append(a, .{ .name = try p.at(i, "mlp.gate.e_score_correction_bias"), .shape = &.{E}, .data = zeros_e });
        try p.rand(try p.at(i, "mlp.pre_expert_proj.weight"), &.{ MH, H }, 0.1);
        try tensors.append(a, .{ .name = try p.at(i, "mlp.pre_expert_norm.weight"), .shape = &.{MH}, .data = ones_mh });
        try p.rand(try p.at(i, "mlp.experts.gate_proj.weight"), &.{ E, MI, MH }, 0.1);
        try p.rand(try p.at(i, "mlp.experts.up_proj.weight"), &.{ E, MI, MH }, 0.1);
        try p.rand(try p.at(i, "mlp.experts.down_proj.weight"), &.{ E, MH, MI }, 0.1);
        try tensors.append(a, .{ .name = try p.at(i, "mlp.experts.post_expert_norm.weight"), .shape = &.{MH}, .data = ones_mh });
        try p.rand(try p.at(i, "mlp.post_expert_proj.weight"), &.{ H, MH }, 0.1);
    }

    return .{ .files = try a.dupe(fx.File, &.{
        .{
            .name = "config.json",
            .bytes =
            \\{"model_type":"muse_spark_text","hidden_size":64,"intermediate_size":32,"moe_hidden_size":32,
            \\"moe_intermediate_size":32,"num_local_experts":4,"num_experts_per_tok":2,"num_shared_experts":0,
            \\"routed_scaling_factor":1.0,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
            \\"head_dim":32,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"qk_scale_factor":2.0,
            \\"output_multiplier":0.25,"final_logit_softcapping":20.0,"vocab_size":64,"max_position_embeddings":4096,
            \\"tie_word_embeddings":false,"eos_token_id":2,"sliding_window":4,"rope_theta":500000.0,
            \\"layer_types":["sliding_attention","full_attention"],"layer_rope_theta":[500000.0,0.0],
            \\"mlp_layer_types":["sparse","sparse"]}
            ,
        },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
    }) };
}

// ── tests ──

test {
    _ = config;
    _ = moe;
}
