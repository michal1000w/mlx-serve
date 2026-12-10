//! End-to-end proof tests for `muse_spark`:
//! 1. Mixed-precision 3/4/5/8-bit affine g64 quantized pack (matching `Muse-Spark-Open-816B-A42B-oQ3e` quant layout:
//!    8-bit embed, 4/5-bit qkvg/o/pre/post, 3-bit experts, BF16 lm_head, F32 router & alpha/beta) verifying:
//!    - Single-token AR decode vs multi-token verify S=4 crossing sliding-window wrap + BF16 DFlash2 layer capture.
//!    - Multi-slot batched decode (`N=36` heterogeneous lengths) matching serial per-slot decode.
//!    - Joined prefill (`Caps.prefill_rows`) across heterogeneous lengths/offsets with `want_hidden` + post-prefill decode.
//! 2. Non-contiguous strided `sdpa_out` view parity test for `rmsNormSigmoidGate` and GPU-vs-CPU pure-MLX parity.
//! 3. `keep_key` vision/audio filtering & `cacheLayout` (46 sliding + 16 full) tests.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const sdk = @import("../../sdk/root.zig");
const resident = @import("../../sdk/weights/resident.zig");
const KVCache = @import("../../sdk/kv/cache.zig").KVCache;
const cache_ops_sdk = @import("../../sdk/kv/cache_ops.zig");
const cache_ops_mod = cache_ops_sdk.For(cache_ops_sdk.Entry);
const plugin = @import("plugin.zig");
const config = @import("config.zig");
const kernels = @import("kernels.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

fn makeArrF32(data: []const f32, shape: []const c_int) Array {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
}

fn makeArrBf16(data: []const f32, shape: []const c_int, s: mlx.mlx_stream) !Array {
    const f = makeArrF32(data, shape);
    defer _ = mlx.mlx_array_free(f);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(b));
    return b;
}

fn putQuantized(w: *resident.Weights, base: []const u8, raw_bf16: Array, bits: c_int, gs: c_int, s: mlx.mlx_stream) !void {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, raw_bf16, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var nb: [192]u8 = undefined;
    for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |leaf, idx| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, qv, idx));
        try mlx.check(mlx.mlx_array_eval(t));
        const key = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf });
        try w.put(key, t);
    }
}

fn fillRand(rng: std.Random, buf: []f32, scale: f32) void {
    for (buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

fn readF32Slice(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try a.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(f).?[0..n]);
    return out;
}

const TinyPack = struct {
    parsed: abi.Parsed,
    model: *anyopaque,
    s: mlx.mlx_stream,

    fn close(self: *TinyPack) void {
        plugin.table.unload(self.model);
        plugin.table.free_parsed(&self.parsed);
    }
};

/// Build a mixed-precision 3/4/5/8-bit affine g64 Muse Spark pack (same quant mix as real 816B!).
fn loadMixedPack(a: std.mem.Allocator, s: mlx.mlx_stream, quantized: bool) !TinyPack {
    const V: usize = 128;
    const H: usize = 256;
    const HQ: usize = 4;
    const HK: usize = 2;
    const D: usize = 64;
    const E: usize = 16;
    const MH: usize = 256;
    const MI: usize = 256;

    const cfg_json = if (quantized)
        \\{"model_type":"muse_spark","eos_token_id":[200001,200008],
        \\"text_config":{"model_type":"muse_spark_text","hidden_size":256,"intermediate_size":256,
        \\"moe_hidden_size":256,"moe_intermediate_size":256,"num_local_experts":16,"num_experts_per_tok":8,
        \\"num_shared_experts":0,"routed_scaling_factor":1.0,"num_hidden_layers":2,"num_attention_heads":4,
        \\"num_key_value_heads":2,"head_dim":64,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
        \\"qk_scale_factor":5.4730064863875,"output_multiplier":0.17677669529663687,"final_logit_softcapping":20.0,
        \\"vocab_size":128,"max_position_embeddings":4096,"tie_word_embeddings":false,"eos_token_id":200001,
        \\"sliding_window":4,"rope_theta":500000.0,"layer_types":["sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,0.0],"mlp_layer_types":["sparse","sparse"]},
        \\"quantization":{"group_size":64,"bits":3,"mode":"affine"}}
    else
        \\{"model_type":"muse_spark_text","hidden_size":256,"intermediate_size":256,
        \\"moe_hidden_size":256,"moe_intermediate_size":256,"num_local_experts":16,"num_experts_per_tok":8,
        \\"num_shared_experts":0,"routed_scaling_factor":1.0,"num_hidden_layers":2,"num_attention_heads":4,
        \\"num_key_value_heads":2,"head_dim":64,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
        \\"qk_scale_factor":5.4730064863875,"output_multiplier":0.17677669529663687,"final_logit_softcapping":20.0,
        \\"vocab_size":128,"max_position_embeddings":4096,"tie_word_embeddings":false,"eos_token_id":200001,
        \\"sliding_window":4,"rope_theta":500000.0,"layer_types":["sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,0.0],"mlp_layer_types":["sparse","sparse"]}
    ;

    var parsed: abi.Parsed = .{};
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_json }} };
    const dir = mem.packDir();
    try testing.expect(config.parse(&dir, abi.Str.of(cfg_json), .{}, null, true, &parsed).isOk());
    errdefer config.freeParsed(&parsed);

    var prng = std.Random.DefaultPrng.init(0x5A12C816);
    const rng = prng.random();
    var w = resident.Weights.init(a);
    errdefer w.deinit();

    const max_buf = try a.alloc(f32, E * MI * MH);
    defer a.free(max_buf);

    // embed_tokens (8-bit g64 when quantized), norm.weight (bf16), lm_head (BF16 untransposed).
    fillRand(rng, max_buf[0 .. V * H], 0.3);
    const emb_bf = try makeArrBf16(max_buf[0 .. V * H], &.{ V, H }, s);
    if (quantized) {
        defer _ = mlx.mlx_array_free(emb_bf);
        try putQuantized(&w, "model.language_model.embed_tokens", emb_bf, 8, 64, s);
    } else {
        try w.put("model.language_model.embed_tokens.weight", emb_bf);
    }
    fillRand(rng, max_buf[0 .. V * H], 0.2);
    try w.put("lm_head.weight", try makeArrBf16(max_buf[0 .. V * H], &.{ V, H }, s));

    for (max_buf[0..H]) |*v| v.* = 0.8 + 0.4 * rng.float(f32);
    try w.put("model.language_model.norm.weight", try makeArrBf16(max_buf[0..H], &.{H}, s));

    var nb: [192]u8 = undefined;
    for (0..2) |li| {
        const lin_bits: c_int = if (li == 0) 4 else 5;
        for ([_][]const u8{ "input_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight" }) |nm| {
            for (max_buf[0..H]) |*v| v.* = 0.7 + 0.5 * rng.float(f32);
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.{s}", .{ li, nm }), try makeArrBf16(max_buf[0..H], &.{H}, s));
        }
        for ([_][]const u8{ "add_attn_alpha", "add_ffn_alpha" }) |nm| {
            for (max_buf[0..H]) |*v| v.* = 0.8 + 0.2 * rng.float(f32);
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.{s}", .{ li, nm }), makeArrF32(max_buf[0..H], &.{H}));
        }
        for ([_][]const u8{ "add_attn_beta", "add_ffn_beta" }) |nm| {
            for (max_buf[0..H]) |*v| v.* = 0.2 + 0.3 * rng.float(f32);
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.{s}", .{ li, nm }), makeArrF32(max_buf[0..H], &.{H}));
        }

        const qkvg_out = 2 * (HQ + HK) * D;
        fillRand(rng, max_buf[0 .. qkvg_out * H], 0.1);
        const qkvg_bf = try makeArrBf16(max_buf[0 .. qkvg_out * H], &.{ qkvg_out, H }, s);
        const qkvg_name = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.qkvg_proj", .{li});
        if (quantized) {
            defer _ = mlx.mlx_array_free(qkvg_bf);
            try putQuantized(&w, qkvg_name, qkvg_bf, lin_bits, 64, s);
        } else {
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.qkvg_proj.weight", .{li}), qkvg_bf);
        }

        fillRand(rng, max_buf[0 .. H * HQ * D], 0.1);
        const o_bf = try makeArrBf16(max_buf[0 .. H * HQ * D], &.{ H, HQ * D }, s);
        const o_name = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj", .{li});
        if (quantized) {
            defer _ = mlx.mlx_array_free(o_bf);
            try putQuantized(&w, o_name, o_bf, lin_bits, 64, s);
        } else {
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li}), o_bf);
        }

        fillRand(rng, max_buf[0 .. E * H], 0.15);
        try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{li}), makeArrF32(max_buf[0 .. E * H], &.{ E, H }));
        // Add a clean rank-8/9 margin in e_score_correction_bias so random synthetic weights do not sit on a 1e-4 router tie between qmv (M=1) and qmm (M=36).
        for (0..E) |e| max_buf[e] = (if (e < 8) @as(f32, 0.25) else -0.25) + (rng.float(f32) * 2.0 - 1.0) * 0.05;
        try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{li}), makeArrF32(max_buf[0..E], &.{E}));

        fillRand(rng, max_buf[0 .. MH * H], 0.1);
        const pre_bf = try makeArrBf16(max_buf[0 .. MH * H], &.{ MH, H }, s);
        const pre_name = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_proj", .{li});
        if (quantized) {
            defer _ = mlx.mlx_array_free(pre_bf);
            try putQuantized(&w, pre_name, pre_bf, lin_bits, 64, s);
        } else {
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_proj.weight", .{li}), pre_bf);
        }

        for (max_buf[0..MH]) |*v| v.* = 0.8 + 0.4 * rng.float(f32);
        try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.pre_expert_norm.weight", .{li}), try makeArrBf16(max_buf[0..MH], &.{MH}, s));
        for (max_buf[0..MH]) |*v| v.* = 0.8 + 0.4 * rng.float(f32);
        try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.post_expert_norm.weight", .{li}), try makeArrBf16(max_buf[0..MH], &.{MH}, s));

        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            fillRand(rng, max_buf[0 .. E * MI * MH], 0.08);
            const eb = try makeArrBf16(max_buf[0 .. E * MI * MH], &.{ E, MI, MH }, s);
            if (quantized) {
                defer _ = mlx.mlx_array_free(eb);
                try putQuantized(&w, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.{s}", .{ li, proj }), eb, 3, 64, s);
            } else {
                try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.experts.{s}.weight", .{ li, proj }), eb);
            }
        }

        fillRand(rng, max_buf[0 .. H * MH], 0.1);
        const post_bf = try makeArrBf16(max_buf[0 .. H * MH], &.{ H, MH }, s);
        const post_name = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.post_expert_proj", .{li});
        if (quantized) {
            defer _ = mlx.mlx_array_free(post_bf);
            try putQuantized(&w, post_name, post_bf, lin_bits, 64, s);
        } else {
            try w.put(try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.post_expert_proj.weight", .{li}), post_bf);
        }
    }

    var res = resident.Resident.adopt(w);
    defer res.deinit();
    const src = res.source();
    var why: abi.Verdict = .{};
    const m = plugin.table.load(&.{
        .model_dir = abi.Str.of(""),
        .dir = &dir,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .of(mlx.streamIsGpu(s)),
        .weights = &src,
    }, &why) orelse return error.LoadFailed;
    return .{ .parsed = parsed, .model = m, .s = s };
}

fn forwardStep(
    pack: *const TinyPack,
    cache: *KVCache,
    mode: abi.Mode,
    tokens: []const u32,
    pos: u32,
    logits_mode: abi.Logits,
    cap_layers: []const u32,
    cap_out: []abi.Array,
) !abi.ForwardOut {
    var slot: cache_ops_mod.Slot = .{ .kv = cache, .ssm = &.{} };
    const handles = [_]abi.Handle{slot.handle()};
    const positions = [_]u32{pos};
    var out: abi.ForwardOut = .{ .captured = if (cap_out.len > 0) cap_out.ptr else null };
    const v = plugin.table.forward(pack.model, &.{
        .mode = mode,
        .logits = logits_mode,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .positions = .of(&positions),
        .caches = .of(&handles),
        .capture_layers = .of(cap_layers),
        .cache_ops = &cache_ops_mod.ops,
    }, &out);
    if (!v.isOk()) return error.ForwardFailed;
    return out;
}

test "muse_spark: keep_key skips vision/audio towers and cacheLayout reports sliding/full accurately" {
    var p: abi.Parsed = .{};
    const cfg_json =
        \\{"model_type":"muse_spark_text","hidden_size":64,"moe_hidden_size":32,"moe_intermediate_size":32,
        \\"num_local_experts":4,"num_experts_per_tok":2,"num_hidden_layers":4,"num_attention_heads":2,
        \\"num_key_value_heads":1,"head_dim":32,"sliding_window":2048,
        \\"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,0.0,500000.0,0.0]}
    ;
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_json }} };
    const dir = mem.packDir();
    try testing.expect(config.parse(&dir, abi.Str.of(cfg_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);

    try testing.expect(plugin.keepKey(&p, abi.Str.of("model.language_model.layers.0.self_attn.qkvg_proj.weight")));
    try testing.expect(plugin.keepKey(&p, abi.Str.of("lm_head.weight")));
    try testing.expect(plugin.keepKey(&p, abi.Str.of("lm_head.scales")));
    try testing.expect(!plugin.keepKey(&p, abi.Str.of("model.vision_tower.blocks.0.weight")));
    try testing.expect(!plugin.keepKey(&p, abi.Str.of("model.vision_adapter.weight")));
    try testing.expect(!plugin.keepKey(&p, abi.Str.of("model.vision_projection.weight")));
    try testing.expect(!plugin.keepKey(&p, abi.Str.of("model.audio_tower.conv.weight")));

    var layout: [4]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 4), plugin.cacheLayout(&p, null, &layout, 4));
    try testing.expectEqual(abi.LayerKind.sliding, layout[0].kind);
    try testing.expectEqual(@as(u32, 2048), layout[0].window);
    try testing.expectEqual(abi.LayerKind.full, layout[1].kind);
    try testing.expectEqual(abi.LayerKind.sliding, layout[2].kind);
    try testing.expectEqual(abi.LayerKind.full, layout[3].kind);
}

test "muse_spark: mixed 3/4/5/8-bit pack — verify S=4 matches serial AR decode, capture_layers returns bf16, sliding window wraps" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var pack = try loadMixedPack(a, s, true);
    defer pack.close();

    // Serial: prefill 3 tokens + 4 single-token AR decodes (crosses sliding_window = 4!).
    var serial_cache = try KVCache.init(a, 2);
    defer serial_cache.deinit();
    const prompt = [_]u32{ 5, 17, 42 };
    const tail = [_]u32{ 9, 23, 61, 11 };

    const p_out = try forwardStep(&pack, &serial_cache, .prefill, &prompt, 0, .last_row, &.{}, &.{});
    defer _ = mlx.mlx_array_free(.{ .ctx = p_out.logits.ctx });

    var serial_logits: [4][]f32 = undefined;
    var got_serial: usize = 0;
    defer for (serial_logits[0..got_serial]) |sl| a.free(sl);
    for (tail, 0..) |tok, i| {
        const one = [_]u32{tok};
        const out = try forwardStep(&pack, &serial_cache, .decode, &one, @intCast(prompt.len + i), .last_row, &.{}, &.{});
        defer _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(.{ .ctx = out.logits.ctx }));
        serial_logits[i] = try readF32Slice(a, .{ .ctx = out.logits.ctx }, s);
        got_serial = i + 1;
    }

    // Verify S=4 in one shot (exercises Path B sorted rows_qmv + indexed post_expert_norm_combine + layer capture!).
    var ver_cache = try KVCache.init(a, 2);
    defer ver_cache.deinit();
    const vp_out = try forwardStep(&pack, &ver_cache, .prefill, &prompt, 0, .last_row, &.{}, &.{});
    defer _ = mlx.mlx_array_free(.{ .ctx = vp_out.logits.ctx });

    var captured = [_]abi.Array{ .{}, .{} };
    const cap_ids = [_]u32{ 0, 1 };
    const v_out = try forwardStep(&pack, &ver_cache, .verify, &tail, @intCast(prompt.len), .all_rows, &cap_ids, &captured);
    defer _ = mlx.mlx_array_free(.{ .ctx = v_out.logits.ctx });
    defer for (captured) |c| if (c.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = c.ctx });
    };

    // Captured layer hidden states are BF16 [1, 4, 256].
    for (captured) |c| {
        try testing.expect(c.ctx != null);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(.{ .ctx = c.ctx }));
        const csh = mlx.getShape(.{ .ctx = c.ctx });
        try testing.expectEqualSlices(c_int, &.{ 1, 4, 256 }, csh);
    }

    const ver_logits = try readF32Slice(a, .{ .ctx = v_out.logits.ctx }, s);
    defer a.free(ver_logits);
    const V = 128;
    for (0..4) |row| {
        var max_diff: f32 = 0;
        for (0..V) |j| max_diff = @max(max_diff, @abs(ver_logits[row * V + j] - serial_logits[row][j]));
        try testing.expect(max_diff < 5e-2);
    }
}

test "muse_spark: multi-slot batched decode (N=36 > old 32-slot cap) matches serial decode per slot" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var pack = try loadMixedPack(a, s, true);
    defer pack.close();

    const N = 36;
    var serial_caches: [N]KVCache = undefined;
    var batch_caches: [N]KVCache = undefined;
    var init_n: usize = 0;
    defer for (0..init_n) |i| {
        serial_caches[i].deinit();
        batch_caches[i].deinit();
    };
    for (0..N) |i| {
        serial_caches[i] = try KVCache.init(a, 2);
        batch_caches[i] = try KVCache.init(a, 2);
        init_n = i + 1;
    }

    // Give slots varying prompt lengths (2..5 tokens) to test heterogeneous padded batched SDPA + sliding wrap.
    var pos: [N]u32 = undefined;
    var next_toks: [N]u32 = undefined;
    var serial_out: [N][]f32 = undefined;
    var got_s: usize = 0;
    defer for (serial_out[0..got_s]) |sl| a.free(sl);

    for (0..N) |i| {
        const plen: usize = 2 + (i % 4);
        var ptoks: [5]u32 = undefined;
        for (0..plen) |j| ptoks[j] = @intCast((i * 7 + j * 13 + 3) % 120);
        const o1 = try forwardStep(&pack, &serial_caches[i], .prefill, ptoks[0..plen], 0, .last_row, &.{}, &.{});
        _ = mlx.mlx_array_free(.{ .ctx = o1.logits.ctx });
        const o2 = try forwardStep(&pack, &batch_caches[i], .prefill, ptoks[0..plen], 0, .last_row, &.{}, &.{});
        _ = mlx.mlx_array_free(.{ .ctx = o2.logits.ctx });
        pos[i] = @intCast(plen);
        next_toks[i] = @intCast((i * 11 + 5) % 120);
        const one = [_]u32{next_toks[i]};
        const sd = try forwardStep(&pack, &serial_caches[i], .decode, &one, pos[i], .last_row, &.{}, &.{});
        defer _ = mlx.mlx_array_free(.{ .ctx = sd.logits.ctx });
        serial_out[i] = try readF32Slice(a, .{ .ctx = sd.logits.ctx }, s);
        got_s = i + 1;
    }

    // Batched decode of all 36 slots in ONE forward!
    var slots_arr: [N]cache_ops_mod.Slot = undefined;
    var handles: [N]abi.Handle = undefined;
    for (0..N) |i| {
        slots_arr[i] = .{ .kv = &batch_caches[i], .ssm = &.{} };
        handles[i] = slots_arr[i].handle();
    }
    var b_out: abi.ForwardOut = .{};
    const v = plugin.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&next_toks),
        .positions = .of(&pos),
        .caches = .of(&handles),
        .cache_ops = &cache_ops_mod.ops,
    }, &b_out);
    try testing.expect(v.isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = b_out.logits.ctx });

    const b_logits = try readF32Slice(a, .{ .ctx = b_out.logits.ctx }, s);
    defer a.free(b_logits);
    const V = 128;
    for (0..N) |i| {
        var max_diff: f32 = 0;
        for (0..V) |j| max_diff = @max(max_diff, @abs(b_logits[i * V + j] - serial_out[i][j]));
        try testing.expect(max_diff < 5e-2);
    }

    // Also verify dense N=36 batched decode matches serial decode tightly (< 2e-2 across all 36 slots).
    {
        var dpack = try loadMixedPack(a, s, false);
        defer dpack.close();
        var dsc: [N]KVCache = undefined;
        var dbc: [N]KVCache = undefined;
        for (0..N) |i| {
            dsc[i] = try KVCache.init(a, 2);
            dbc[i] = try KVCache.init(a, 2);
        }
        defer for (0..N) |i| {
            dsc[i].deinit();
            dbc[i].deinit();
        };
        var dser: [N][]f32 = undefined;
        var got_d: usize = 0;
        defer for (dser[0..got_d]) |sl| a.free(sl);
        for (0..N) |i| {
            const plen: usize = 2 + (i % 4);
            var ptoks: [5]u32 = undefined;
            for (0..plen) |j| ptoks[j] = @intCast((i * 7 + j * 13 + 3) % 120);
            const o1 = try forwardStep(&dpack, &dsc[i], .prefill, ptoks[0..plen], 0, .last_row, &.{}, &.{});
            _ = mlx.mlx_array_free(.{ .ctx = o1.logits.ctx });
            const o2 = try forwardStep(&dpack, &dbc[i], .prefill, ptoks[0..plen], 0, .last_row, &.{}, &.{});
            _ = mlx.mlx_array_free(.{ .ctx = o2.logits.ctx });
            const one = [_]u32{next_toks[i]};
            const sd = try forwardStep(&dpack, &dsc[i], .decode, &one, pos[i], .last_row, &.{}, &.{});
            defer _ = mlx.mlx_array_free(.{ .ctx = sd.logits.ctx });
            dser[i] = try readF32Slice(a, .{ .ctx = sd.logits.ctx }, s);
            got_d = i + 1;
        }
        var dslots: [N]cache_ops_mod.Slot = undefined;
        var dh: [N]abi.Handle = undefined;
        for (0..N) |i| {
            dslots[i] = .{ .kv = &dbc[i], .ssm = &.{} };
            dh[i] = dslots[i].handle();
        }
        var db_out: abi.ForwardOut = .{};
        try testing.expect(plugin.table.forward(dpack.model, &.{
            .mode = .batched_rows,
            .logits = .last_row,
            .rows = 1,
            .tokens = .of(&next_toks),
            .positions = .of(&pos),
            .caches = .of(&dh),
            .cache_ops = &cache_ops_mod.ops,
        }, &db_out).isOk());
        defer _ = mlx.mlx_array_free(.{ .ctx = db_out.logits.ctx });
        const dblog = try readF32Slice(a, .{ .ctx = db_out.logits.ctx }, s);
        defer a.free(dblog);
        for (0..N) |i| {
            var max_diff: f32 = 0;
            for (0..V) |j| max_diff = @max(max_diff, @abs(dblog[i * V + j] - dser[i][j]));
            try testing.expect(max_diff < 2e-2);
        }
    }
}

test "muse_spark: rmsNormSigmoidGate matches pure-MLX reference on non-contiguous transposed sdpa_out" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const B: c_int = 2;
    const H: c_int = 4;
    const L: c_int = 3;
    const D: c_int = 64;
    const HK: c_int = 2;
    const row_w = 2 * (H + HK) * D;
    const gate_off = (H + 2 * HK) * D;

    var prng = std.Random.DefaultPrng.init(0x9A7E);
    const rng = prng.random();
    const x_buf = try a.alloc(f32, @intCast(B * L * H * D));
    defer a.free(x_buf);
    fillRand(rng, x_buf, 1.5);
    const q_buf = try a.alloc(f32, @intCast(B * L * row_w));
    defer a.free(q_buf);
    fillRand(rng, q_buf, 2.0);

    // Create a genuinely non-contiguous [B, H, L, D] view by transposing [B, L, H, D].
    const x_blhd = try makeArrBf16(x_buf, &.{ B, L, H, D }, s);
    defer _ = mlx.mlx_array_free(x_blhd);
    var x_strided = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_strided);
    try mlx.check(mlx.mlx_transpose_axes(&x_strided, x_blhd, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    const qkvg = try makeArrBf16(q_buf, &.{ B, L, row_w }, s);
    defer _ = mlx.mlx_array_free(qkvg);

    const got = (try kernels.rmsNormSigmoidGate(s, x_strided, qkvg, gate_off, 1e-5)).?;
    defer _ = mlx.mlx_array_free(got);

    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const want = try kernels.rmsNormSigmoidGateFallback(&g, x_strided, qkvg, gate_off, 1e-5);
    const got_f = try readF32Slice(a, got, s);
    defer a.free(got_f);
    const want_f = try readF32Slice(a, want, s);
    defer a.free(want_f);

    var max_diff: f32 = 0;
    for (got_f, want_f) |gv, wv| max_diff = @max(max_diff, @abs(gv - wv));
    try testing.expect(max_diff < 2e-2);
}

test "muse_spark: GPU plugin forward matches pure-MLX CPU fallback end-to-end on dense pack" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const gpu_s = mlx.gpuStream();
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);

    var g_pack = try loadMixedPack(a, gpu_s, false);
    defer g_pack.close();
    var c_pack = try loadMixedPack(a, cpu_s, false);
    defer c_pack.close();

    var gc = try KVCache.init(a, 2);
    defer gc.deinit();
    var cc = try KVCache.init(a, 2);
    defer cc.deinit();

    const prompt = [_]u32{ 3, 19, 77, 12, 55 };
    const go = try forwardStep(&g_pack, &gc, .prefill, &prompt, 0, .all_rows, &.{}, &.{});
    defer _ = mlx.mlx_array_free(.{ .ctx = go.logits.ctx });
    const co = try forwardStep(&c_pack, &cc, .prefill, &prompt, 0, .all_rows, &.{}, &.{});
    defer _ = mlx.mlx_array_free(.{ .ctx = co.logits.ctx });

    const gf = try readF32Slice(a, .{ .ctx = go.logits.ctx }, gpu_s);
    defer a.free(gf);
    const cf = try readF32Slice(a, .{ .ctx = co.logits.ctx }, cpu_s);
    defer a.free(cf);
    var max_diff: f32 = 0;
    for (gf, cf) |gv, cv| max_diff = @max(max_diff, @abs(gv - cv));
    try testing.expect(max_diff < 5e-2);
}

test "muse_spark: Caps.prefill_rows joined prefill matches solo prefills across heterogeneous lengths and offsets" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    var pack = try loadMixedPack(a, s, true);
    defer pack.close();

    const N = 4;
    var solo_c: [N]KVCache = undefined;
    var join_c: [N]KVCache = undefined;
    for (0..N) |i| {
        solo_c[i] = try KVCache.init(a, 2);
        join_c[i] = try KVCache.init(a, 2);
    }
    defer for (0..N) |i| {
        solo_c[i].deinit();
        join_c[i].deinit();
    };

    // Prime slot 1 with 3 prefix tokens (testing non-zero starting position + sliding window wrap at window=4).
    const pfx = [_]u32{ 5, 11, 23 };
    const p1 = try forwardStep(&pack, &solo_c[1], .prefill, &pfx, 0, .last_row, &.{}, &.{});
    _ = mlx.mlx_array_free(.{ .ctx = p1.logits.ctx });
    const p2 = try forwardStep(&pack, &join_c[1], .prefill, &pfx, 0, .last_row, &.{}, &.{});
    _ = mlx.mlx_array_free(.{ .ctx = p2.logits.ctx });

    const spans = [_][]const u32{
        &.{ 1, 9, 17, 25, 33 },
        &.{ 41, 49, 57, 65 },
        &.{ 2, 14 },
        &.{ 7, 19, 31, 43, 55, 67, 79 },
    };
    const starts = [_]u32{ 0, 3, 0, 0 };
    var solo_logits: [N][]f32 = undefined;
    var got_s: usize = 0;
    defer for (solo_logits[0..got_s]) |sl| a.free(sl);

    var all_toks: [18]u32 = undefined;
    var counts: [N]u32 = undefined;
    var off: usize = 0;
    for (spans, 0..) |sp, i| {
        const so = try forwardStep(&pack, &solo_c[i], .prefill, sp, starts[i], .last_row, &.{}, &.{});
        defer _ = mlx.mlx_array_free(.{ .ctx = so.logits.ctx });
        solo_logits[i] = try readF32Slice(a, .{ .ctx = so.logits.ctx }, s);
        got_s = i + 1;
        @memcpy(all_toks[off..][0..sp.len], sp);
        counts[i] = @intCast(sp.len);
        off += sp.len;
    }

    var slots_arr: [N]cache_ops_mod.Slot = undefined;
    var handles: [N]abi.Handle = undefined;
    for (0..N) |i| {
        slots_arr[i] = .{ .kv = &join_c[i], .ssm = &.{} };
        handles[i] = slots_arr[i].handle();
    }
    var j_out: abi.ForwardOut = .{};
    const v = plugin.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .want_hidden = true,
        .rows = @intCast(off),
        .tokens = .of(all_toks[0..off]),
        .positions = .of(&starts),
        .caches = .of(&handles),
        .cache_ops = &cache_ops_mod.ops,
        .row_counts = .of(&counts),
    }, &j_out);
    try testing.expect(v.isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = j_out.logits.ctx });
    defer _ = mlx.mlx_array_free(.{ .ctx = j_out.hidden.ctx });
    try testing.expect(j_out.hidden.ctx != null);
    const hsh = ops.shape(.{ .ctx = j_out.hidden.ctx });
    try testing.expectEqual(@as(c_int, 1), hsh[0]);
    try testing.expectEqual(@as(c_int, @intCast(off)), hsh[1]);
    try testing.expectEqual(@as(c_int, 256), hsh[2]);

    const j_logits = try readF32Slice(a, .{ .ctx = j_out.logits.ctx }, s);
    defer a.free(j_logits);
    const V = 128;
    for (0..N) |i| {
        var max_diff: f32 = 0;
        for (0..V) |j| max_diff = @max(max_diff, @abs(j_logits[i * V + j] - solo_logits[i][j]));
        try testing.expect(max_diff < 5e-2);
    }

    // Verify subsequent decode step after joined prefill matches solo decode (proves per-slot KV state is exact).
    for (spans, 0..) |sp, i| {
        const next_t = [_]u32{@intCast(80 + i)};
        const npos = starts[i] + @as(u32, @intCast(sp.len));
        const sd = try forwardStep(&pack, &solo_c[i], .decode, &next_t, npos, .last_row, &.{}, &.{});
        defer _ = mlx.mlx_array_free(.{ .ctx = sd.logits.ctx });
        const jd = try forwardStep(&pack, &join_c[i], .decode, &next_t, npos, .last_row, &.{}, &.{});
        defer _ = mlx.mlx_array_free(.{ .ctx = jd.logits.ctx });
        const sf = try readF32Slice(a, .{ .ctx = sd.logits.ctx }, s);
        defer a.free(sf);
        const jf = try readF32Slice(a, .{ .ctx = jd.logits.ctx }, s);
        defer a.free(jf);
        var max_diff: f32 = 0;
        for (sf, jf) |sv, jv| max_diff = @max(max_diff, @abs(sv - jv));
        try testing.expect(max_diff < 5e-2);
    }
}

test "muse_spark batched verify: rows=4 + sliding window + capture_layers matches solo across dense BF16 and 8-bit KV" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var pack = try loadMixedPack(a, s, true);
    defer pack.close();

    const N: usize = 3;
    const W: usize = 4;
    const V: usize = 128;
    const H: usize = 256;
    const cap_ids = [_]u32{ 0, 1 };

    // Test both dense BF16 and 8-bit affine KV (g64 matches head_dim=64).
    const kv_cfgs = [_]@import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig{
        @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig.dense,
        .{ .scheme = .affine, .bits = 8, .group_size = 64 },
    };
    for (kv_cfgs) |kcfg| {
        var solo_c: [N]KVCache = undefined;
        var batch_c: [N]KVCache = undefined;
        var inited: usize = 0;
        defer for (0..inited) |i| {
            solo_c[i].deinit();
            batch_c[i].deinit();
        };
        for (0..N) |i| {
            solo_c[i] = try KVCache.initWithConfig(a, 2, kcfg);
            errdefer solo_c[i].deinit();
            batch_c[i] = try KVCache.initWithConfig(a, 2, kcfg);
            inited = i + 1;
        }

        // Heterogeneous prompt lengths crossing sliding window=4 (lengths 3, 7, 10).
        const prompts = [_][]const u32{
            &.{ 5, 11, 17 },
            &.{ 1, 2, 3, 4, 5, 6, 7 },
            &.{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 },
        };
        const verify_rows = [_][W]u32{
            .{ 13, 19, 23, 29 },
            .{ 8, 12, 16, 20 },
            .{ 3, 9, 15, 21 },
        };

        var solo_logits: [N][]f32 = undefined;
        var solo_caps: [N][2][]f32 = undefined;
        var got_s: usize = 0;
        defer for (0..got_s) |i| {
            a.free(solo_logits[i]);
            a.free(solo_caps[i][0]);
            a.free(solo_caps[i][1]);
        };

        var positions: [N]u32 = undefined;
        var flat_toks: [N * W]u32 = undefined;
        for (0..N) |i| {
            const p1 = try forwardStep(&pack, &solo_c[i], .prefill, prompts[i], 0, .last_row, &.{}, &.{});
            _ = mlx.mlx_array_free(.{ .ctx = p1.logits.ctx });
            const p2 = try forwardStep(&pack, &batch_c[i], .prefill, prompts[i], 0, .last_row, &.{}, &.{});
            _ = mlx.mlx_array_free(.{ .ctx = p2.logits.ctx });
            positions[i] = @intCast(prompts[i].len);
            @memcpy(flat_toks[i * W .. (i + 1) * W], &verify_rows[i]);

            var scaps: [2]abi.Array = @splat(.{});
            const sv = try forwardStep(&pack, &solo_c[i], .verify, &verify_rows[i], positions[i], .all_rows, &cap_ids, &scaps);
            defer _ = mlx.mlx_array_free(.{ .ctx = sv.logits.ctx });
            defer for (scaps) |cx| {
                if (cx.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = cx.ctx });
            };
            solo_logits[i] = try readF32Slice(a, .{ .ctx = sv.logits.ctx }, s);
            solo_caps[i][0] = try readF32Slice(a, .{ .ctx = scaps[0].ctx }, s);
            solo_caps[i][1] = try readF32Slice(a, .{ .ctx = scaps[1].ctx }, s);
            got_s = i + 1;
        }

        var slots_arr: [N]cache_ops_mod.Slot = undefined;
        var handles: [N]abi.Handle = undefined;
        for (0..N) |i| {
            slots_arr[i] = .{ .kv = &batch_c[i], .ssm = &.{}, .packed_reads = kcfg.scheme != .off };
            handles[i] = slots_arr[i].handle();
        }
        var bcaps: [2]abi.Array = @splat(.{});
        var b_out: abi.ForwardOut = .{ .captured = &bcaps };
        const v = plugin.table.forward(pack.model, &.{
            .mode = .batched_rows,
            .logits = .all_rows,
            .want_hidden = true,
            .rows = W,
            .tokens = .of(&flat_toks),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .capture_layers = .of(&cap_ids),
            .cache_ops = &cache_ops_mod.ops,
        }, &b_out);
        try testing.expect(v.isOk());
        defer _ = mlx.mlx_array_free(.{ .ctx = b_out.logits.ctx });
        defer _ = mlx.mlx_array_free(.{ .ctx = b_out.hidden.ctx });
        defer for (bcaps) |cx| {
            if (cx.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = cx.ctx });
        };

        const bl = try readF32Slice(a, .{ .ctx = b_out.logits.ctx }, s);
        defer a.free(bl);
        const bc0 = try readF32Slice(a, .{ .ctx = bcaps[0].ctx }, s);
        defer a.free(bc0);
        const bc1 = try readF32Slice(a, .{ .ctx = bcaps[1].ctx }, s);
        defer a.free(bc1);

        for (0..N) |i| {
            var max_ldiff: f32 = 0;
            for (0..W * V) |j| max_ldiff = @max(max_ldiff, @abs(bl[i * W * V + j] - solo_logits[i][j]));
            try testing.expect(max_ldiff < 5e-2);

            var max_c0: f32 = 0;
            var max_c1: f32 = 0;
            for (0..W * H) |j| {
                max_c0 = @max(max_c0, @abs(bc0[i * W * H + j] - solo_caps[i][0][j]));
                max_c1 = @max(max_c1, @abs(bc1[i * W * H + j] - solo_caps[i][1][j]));
            }
            try testing.expect(max_c0 < 5e-2);
            try testing.expect(max_c1 < 5e-2);
        }
    }
}


