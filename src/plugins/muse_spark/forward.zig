//! Muse Spark forward pass: FP32 residual stream, cross-layer fused `norm_add_norm`, sliding-window ring KV
//! (`ring = max(sliding_ring, keep)`), zero-cliff stacked & power-of-2 bucketed batched SDPA (`head_dim = 64`,
//! up to `MAX_BATCH_ROWS = 512`), Latent MoE, `capture_layers` (bf16), and FP32 softcapped `lm_head`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const kv = @import("../../sdk/bases/kv.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const sliding = @import("../../sdk/bases/blocks/sliding.zig");
const head_blk = @import("../../sdk/bases/blocks/head.zig");
const batched_attn = @import("../../sdk/blocks/attention/batched.zig");
const cascade_attn = @import("../../sdk/blocks/attention/cascade_prefix.zig");
const kvq = @import("../../sdk/blocks/attention/kv_quant_attn.zig");
const sdpa = @import("../../sdk/blocks/attention/sdpa.zig");
const DenseKVView = @import("../../sdk/blocks/attention/kv_view.zig").DenseKVView;
const NormedEmbed = @import("../muse_glimmer/embed.zig").NormedEmbed;
const config_mod = @import("config.zig");
const kernels = @import("kernels.zig");
const moe = @import("moe.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = bases.blocks.linear.Linear;

pub const MAX_BATCH_ROWS = run_mod.MAX_BATCH_ROWS;
const CONCAT_CHUNK: usize = 32;

pub const Layer = struct {
    input_norm: Array,
    qkvg: Linear,
    o: Linear,
    add_attn_alpha: Array,
    add_attn_beta: Array,
    pre_ffn_norm: Array,
    mlp: moe.LayerMoe,
    post_ffn_norm: Array,
    add_ffn_alpha: Array,
    add_ffn_beta: Array,
    use_rope: bool,
    window: u32,
};

pub const Model = struct {
    cfg: config_mod.Config,
    embed: NormedEmbed.Weights,
    layers: []Layer,
    final_norm: Array,
    lm_head: Linear,
    shared: block.Shared,
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
};

pub fn tableForward(m: *const Model, f: *const abi.Forward, out: *abi.ForwardOut) abi.Verdict {
    if (!abi.declaresMode(.{ .batches_decode = true }, f.mode))
        return abi.Verdict.refuse(.unsupported, "muse_spark: forward mode not declared");
    if (f.tree.table.ctx != null)
        return abi.Verdict.refuse(.unsupported, "muse_spark: draft tree verify not supported");

    const row_counts = f.rowCounts();
    const joined = f.mode == .prefill and row_counts.len > 1;
    if (joined) {
        if (row_counts.len > MAX_BATCH_ROWS or f.caches.len != row_counts.len or f.positions.len < row_counts.len)
            return abi.Verdict.refuse(.failed, "muse_spark: joined prefill metadata mismatch");
        if (f.capture_layers.len > 0 or f.mask_add.ctx != null or f.embeds.ctx != null)
            return abi.Verdict.refuse(.unsupported, "muse_spark: joined prefill does not support captures, mask_add, or embeds");
        var total: usize = 0;
        for (row_counts) |cnt| {
            if (cnt == 0) return abi.Verdict.refuse(.failed, "muse_spark: joined prefill empty span");
            total += cnt;
        }
        const n_ids: usize = if (f.ids.ctx != null) idCount(f.ids) else f.tokens.len;
        if (total != f.rows or n_ids != total)
            return abi.Verdict.refuse(.failed, "muse_spark: joined prefill row count sum mismatch");
        runForward(m, f, out, 1, row_counts) catch |e| {
            return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        };
        return .ok;
    }

    const slots: usize = if (f.mode == .batched_rows) f.caches.len else 1;
    const n_ids: usize = if (f.ids.ctx != null) idCount(f.ids) else f.tokens.len;
    if (slots == 0 or slots > MAX_BATCH_ROWS or f.rows == 0 or n_ids != slots * f.rows or f.positions.len < slots or f.caches.len < slots)
        return abi.Verdict.refuse(.failed, "muse_spark: tokens, rows, positions and caches disagree");
    if (f.mode == .decode and f.rows != 1)
        return abi.Verdict.refuse(.failed, "muse_spark: decode step must be one row");

    runForward(m, f, out, slots, &.{}) catch |e| {
        return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    };
    return .ok;
}

fn idCount(ids: abi.Array) usize {
    var n: usize = 1;
    for (ops.shape(.{ .ctx = ids.ctx })) |d| n *= @intCast(d);
    return n;
}

fn tokenIds(g: *Graph, a: std.mem.Allocator, f: *const abi.Forward, slots: usize) !Array {
    const sh = [_]c_int{ @intCast(slots), @intCast(f.rows) };
    if (f.ids.ctx != null) return g.reshape(.{ .ctx = f.ids.ctx }, &sh);
    const tokens = f.tokens.slice();
    const buf = try a.alloc(i32, tokens.len);
    defer a.free(buf);
    for (tokens, buf) |t, *i| i.* = @intCast(t);
    return g.fromSlice(i32, buf, &sh);
}

fn wantsCapture(ids: []const u32, layer: u32) bool {
    for (ids) |id| if (id == layer) return true;
    return false;
}

fn runForward(m: *const Model, f: *const abi.Forward, out: *abi.ForwardOut, slots: usize, row_counts: []const u32) !void {
    var g = Graph.init(m.a, m.s);
    defer g.deinit();

    const joined = row_counts.len > 1;
    const rows: c_int = @intCast(f.rows);
    const slots_c: c_int = @intCast(slots);
    const pos_len: usize = if (joined) row_counts.len else slots;
    const caps = f.capture_layers.slice();
    const captured = try m.a.alloc(Array, caps.len);
    defer m.a.free(captured);
    @memset(captured, .{});

    var memo: block.Memo = .{ .g = &g };
    var ctx: Ctx = .{
        .g = &g,
        .mode = f.mode,
        .rows = rows,
        .slots = slots_c,
        .positions = f.positions.slice()[0..pos_len],
        .caches = f.caches.slice(),
        .cache_ops = f.cache_ops,
        .shared = &m.shared,
        .memo = &memo,
        .mask_add = .{ .ctx = f.mask_add.ctx },
        .mask_add_global_only = f.maskAddGlobalOnly(),
    };

    // 1. Embedding -> weightless RMSNorm -> FP32 residual stream.
    const ids = try tokenIds(&g, m.a, f, slots);
    const emb_bf16 = if (f.embeds.ctx != null) blk: {
        var own = mlx.mlx_array_new();
        mlx.check(mlx.mlx_array_set(&own, .{ .ctx = f.embeds.ctx })) catch |e| {
            _ = mlx.mlx_array_free(own);
            return e;
        };
        break :blk try g.adopt(own);
    } else try NormedEmbed.forward(&m.embed, &ctx, ids);
    var h = try g.astype(emb_bf16, .float32);

    // 2. Layer 0 pre-attention norm.
    var attn_in = if (try kernels.preNorm(g.s, h, m.layers[0].input_norm, m.cfg.rms_norm_eps, .bfloat16)) |an|
        try g.adopt(an)
    else
        try kernels.preNormFallback(&g, h, m.layers[0].input_norm, m.cfg.rms_norm_eps, .bfloat16);

    // Build offsets once across all layers: [slots] for solo/batched, or per-slot [1] for joined prefill.
    var off_buf: [MAX_BATCH_ROWS]i32 = undefined;
    for (ctx.positions, 0..) |p, i| off_buf[i] = @intCast(p);
    const offsets: Array = if (joined) .{} else try g.fromSlice(i32, off_buf[0..slots], &.{slots_c});
    var joined_offs: [MAX_BATCH_ROWS]Array = undefined;
    if (joined) {
        for (0..row_counts.len) |si| {
            joined_offs[si] = try g.fromSlice(i32, off_buf[si .. si + 1], &.{1});
        }
    }

    // Clamp prefill eval_every <= 4 only when prefill cadence is already active (never during verify where eval_every == 0).
    const eval_every: u32 = if (f.rows > 1 and f.eval_every > 0) @min(f.eval_every, 4) else 0;
    const pipeline_every: u32 = f.pipeline_every;
    const n_layers = m.layers.len;

    for (m.layers, 0..) |*L, li| {
        ctx.layer = @intCast(li);
        var ls = g.scope();
        defer ls.deinit();
        ctx.g = &ls;

        // 2a. Attention.
        const r_attn = if (joined)
            try forwardAttentionJoined(m, L, &ctx, attn_in, row_counts, joined_offs[0..row_counts.len])
        else
            try forwardAttention(m, L, &ctx, attn_in, offsets);

        // 2b. Post-attention norm_add_norm -> updated FP32 h + BF16 ffn_in.
        const after_attn = if (try kernels.normAddNorm(
            ls.s,
            r_attn,
            h,
            L.add_attn_alpha,
            L.add_attn_beta,
            null,
            m.cfg.post_norm_eps,
            L.pre_ffn_norm,
            m.cfg.rms_norm_eps,
        )) |pair|
            try adoptPair(&ls, pair)
        else
            try kernels.normAddNormFallback(&ls, r_attn, h, L.add_attn_alpha, L.add_attn_beta, null, m.cfg.post_norm_eps, L.pre_ffn_norm, m.cfg.rms_norm_eps);

        // 2c. Latent MoE.
        const r_ffn = try moe.forward(&L.mlp, &ls, after_attn[1]);

        // 2d. Post-FFN norm_add_norm fused with next layer's input_layernorm (or final_norm on the last layer!).
        const next_w = if (li + 1 < n_layers) m.layers[li + 1].input_norm else m.final_norm;
        const after_ffn = if (try kernels.normAddNorm(
            ls.s,
            r_ffn,
            after_attn[0],
            L.add_ffn_alpha,
            L.add_ffn_beta,
            L.post_ffn_norm,
            m.cfg.post_norm_eps,
            next_w,
            m.cfg.rms_norm_eps,
        )) |pair|
            try adoptPair(&ls, pair)
        else
            try kernels.normAddNormFallback(&ls, r_ffn, after_attn[0], L.add_ffn_alpha, L.add_ffn_beta, L.post_ffn_norm, m.cfg.post_norm_eps, next_w, m.cfg.rms_norm_eps);

        const old_h = h;
        const old_in = attn_in;
        h = try g.keep(after_ffn[0]);
        attn_in = try g.keep(after_ffn[1]);
        g.drop(old_h);
        g.drop(old_in);

        // 2e. Capture post-block residual in BF16 only for requested DFlash2 target layers.
        if (wantsCapture(caps, @intCast(li))) {
            const h_bf16 = try g.astype(h, .bfloat16);
            for (caps, 0..) |id, k| if (id == @as(u32, @intCast(li))) {
                captured[k] = try g.keep(h_bf16);
            };
        }

        // 2f. Eval / async pipeline cadence (include captured BF16 tensors at eval_every so parent FP32 h can free).
        if (eval_every == 0 and pipeline_every > 0 and (li + 1) % pipeline_every == 0 and li + 1 < n_layers) {
            const pair_arr = [_]Array{ h, attn_in };
            const v = mlx.mlx_vector_array_new_data(&pair_arr, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_async_eval(v));
        } else if (eval_every > 0 and ((li + 1) % eval_every == 0 or li + 1 == n_layers)) {
            const v = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(v);
            _ = mlx.mlx_vector_array_append_value(v, h);
            _ = mlx.mlx_vector_array_append_value(v, attn_in);
            for (captured) |cx| if (cx.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(v, cx);
            };
            try mlx.check(mlx.mlx_eval(v));
        }
    }

    ctx.g = &g;
    // `attn_in` after the last layer IS `final_norm(h)` in BF16!
    const final_bf16 = attn_in;

    var out_logits: Array = .{};
    const out_hidden: Array = if (f.want_hidden) final_bf16 else .{};
    if (f.logits != .none) {
        const picked = if (joined and f.logits == .last_row) blk: {
            var last_idx: [MAX_BATCH_ROWS]i32 = undefined;
            var end: i32 = 0;
            for (row_counts, 0..) |cnt, si| {
                end += @intCast(cnt);
                last_idx[si] = end - 1;
            }
            const idx_arr = try g.fromSlice(i32, last_idx[0..row_counts.len], &.{@intCast(row_counts.len)});
            const head_in = try g.take(final_bf16, idx_arr, 1);
            const raw_logits = try head_blk.project(&g, &m.lm_head, head_in);
            const lsh = ops.shape(raw_logits);
            break :blk try g.reshape(raw_logits, &.{ @intCast(row_counts.len), lsh[2] });
        } else blk: {
            // Caps.prompt_last_row: slice head_tail_rows = 32 when S > 32 so matmul stays on steel GEMM (bit-identical to all_rows),
            // then slice row 31 before multiplier + softcap.
            const use_tail = f.logits == .last_row and slots == 1 and rows > run_mod.head_tail_rows;
            const head_in = if (use_tail)
                try g.sliceAxis(final_bf16, 1, rows - run_mod.head_tail_rows, rows)
            else
                final_bf16;
            const raw_logits = try head_blk.project(&g, &m.lm_head, head_in);
            const lsh = ops.shape(raw_logits);
            break :blk switch (f.logits) {
                .last_row => try g.reshape(try g.sliceAxis(raw_logits, 1, lsh[1] - 1, lsh[1]), &.{ lsh[0], lsh[2] }),
                .all_rows => try g.reshape(raw_logits, &.{ lsh[0] * lsh[1], lsh[2] }),
                .none => unreachable,
            };
        };
        // Exact mlx-vlm head math in FP32: out = float32(logits) * output_multiplier; tanh(out / cap) * cap.
        var scaled = try g.mulScalar(try g.astype(picked, .float32), m.cfg.output_multiplier);
        if (m.cfg.softcap > 0) {
            const inv_cap = 1.0 / m.cfg.softcap;
            scaled = try g.mulScalar(try g.tanh(try g.mulScalar(scaled, inv_cap)), m.cfg.softcap);
        }
        out_logits = scaled;
    }

    if (caps.len > 0) {
        const dst = out.captured orelse return error.NoCaptureBuffer;
        for (captured, 0..) |x, k| dst[k] = if (x.ctx != null) .{ .ctx = g.escape(x).ctx } else .{};
    }
    out.logits = if (out_logits.ctx != null) .{ .ctx = g.escape(out_logits).ctx } else .{};
    out.hidden = if (out_hidden.ctx != null) .{ .ctx = g.escape(out_hidden).ctx } else .{};
}

fn adoptPair(g: *Graph, pair: [2]Array) ![2]Array {
    var a1 = pair[1];
    errdefer if (a1.ctx != null) {
        _ = mlx.mlx_array_free(a1);
    };
    const r0 = try g.adopt(pair[0]);
    const in1 = a1;
    a1 = .{ .ctx = null };
    return .{ r0, try g.adopt(in1) };
}

fn adoptTriple(g: *Graph, tri: [3]Array) ![3]Array {
    var a1 = tri[1];
    var a2 = tri[2];
    errdefer {
        if (a1.ctx != null) _ = mlx.mlx_array_free(a1);
        if (a2.ctx != null) _ = mlx.mlx_array_free(a2);
    }
    const r0 = try g.adopt(tri[0]);
    const in1 = a1;
    a1 = .{ .ctx = null };
    const r1 = try g.adopt(in1);
    const in2 = a2;
    a2 = .{ .ctx = null };
    return .{ r0, r1, try g.adopt(in2) };
}

fn forwardAttention(m: *const Model, L: *const Layer, c: *Ctx, x: Array, offsets: Array) !Array {
    const g = c.g;
    const hq: c_int = @intCast(m.cfg.num_attention_heads);
    const hk: c_int = @intCast(m.cfg.num_key_value_heads);
    const d: c_int = @intCast(m.cfg.head_dim);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const qkvg = try L.qkvg.forward(g, x);
    const qkv = if (try kernels.qkNormRopeV(g.s, qkvg, hq, hk, d, m.cfg.qk_scale_factor, m.cfg.rms_norm_eps, L.use_rope, m.cfg.rope_theta, offsets)) |t|
        try adoptTriple(g, t)
    else
        try kernels.qkNormRopeVFallback(g, qkvg, hq, hk, d, m.cfg.qk_scale_factor, m.cfg.rms_norm_eps, L.use_rope, m.cfg.rope_theta, offsets);

    const attn_out = if (c.mode == .batched_rows)
        try attendBatched(m, L, c, qkv[0], qkv[1], qkv[2], scale)
    else
        try attendSolo(m, L, c, qkv[0], qkv[1], qkv[2], scale);

    const gate_offset = (hq + 2 * hk) * d;
    const gated = if (try kernels.rmsNormSigmoidGate(g.s, attn_out, qkvg, gate_offset, m.cfg.rms_norm_eps)) |go|
        try g.adopt(go)
    else
        try kernels.rmsNormSigmoidGateFallback(g, attn_out, qkvg, gate_offset, m.cfg.rms_norm_eps);

    return L.o.forward(g, gated);
}

/// Weight-shared joined prefill attention (`Caps.prefill_rows`): QKV+gate, rms_norm_sigmoid_gate, and o_proj run
/// once across all concatenated spans while each slot attends against its own KV cache and offset.
fn forwardAttentionJoined(
    m: *const Model,
    L: *const Layer,
    c: *Ctx,
    x: Array,
    row_counts: []const u32,
    slot_offs: []const Array,
) !Array {
    const g = c.g;
    const hq: c_int = @intCast(m.cfg.num_attention_heads);
    const hk: c_int = @intCast(m.cfg.num_key_value_heads);
    const d: c_int = @intCast(m.cfg.head_dim);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const qkvg = try L.qkvg.forward(g, x);
    var parts: [MAX_BATCH_ROWS]Array = undefined;
    var off: c_int = 0;
    for (row_counts, 0..) |cnt_u32, si| {
        const cnt: c_int = @intCast(cnt_u32);
        const qkvg_s = try g.sliceAxis(qkvg, 1, off, off + cnt);
        off += cnt;
        const qkv = if (try kernels.qkNormRopeV(g.s, qkvg_s, hq, hk, d, m.cfg.qk_scale_factor, m.cfg.rms_norm_eps, L.use_rope, m.cfg.rope_theta, slot_offs[si])) |t|
            try adoptTriple(g, t)
        else
            try kernels.qkNormRopeVFallback(g, qkvg_s, hq, hk, d, m.cfg.qk_scale_factor, m.cfg.rms_norm_eps, L.use_rope, m.cfg.rope_theta, slot_offs[si]);
        var sc: Ctx = c.*;
        sc.rows = cnt;
        sc.slots = 1;
        sc.positions = c.positions[si .. si + 1];
        sc.caches = c.caches[si .. si + 1];
        parts[si] = try attendSolo(m, L, &sc, qkv[0], qkv[1], qkv[2], scale);
    }

    // Chunked concat along the sequence axis (axis 2 of [1, hq, cnt, d]) so MLX concat stays shallow.
    const n = row_counts.len;
    var chunks: [(MAX_BATCH_ROWS + CONCAT_CHUNK - 1) / CONCAT_CHUNK]Array = undefined;
    var n_chunks: usize = 0;
    var start: usize = 0;
    while (start < n) : (start += CONCAT_CHUNK) {
        const end = @min(n, start + CONCAT_CHUNK);
        chunks[n_chunks] = if (end - start == 1) parts[start] else try g.concat(parts[start..end], 2);
        n_chunks += 1;
    }
    const attn_out = if (n_chunks == 1) chunks[0] else try g.concat(chunks[0..n_chunks], 2);

    const gate_offset = (hq + 2 * hk) * d;
    const gated = if (try kernels.rmsNormSigmoidGate(g.s, attn_out, qkvg, gate_offset, m.cfg.rms_norm_eps)) |go|
        try g.adopt(go)
    else
        try kernels.rmsNormSigmoidGateFallback(g, attn_out, qkvg, gate_offset, m.cfg.rms_norm_eps);

    return L.o.forward(g, gated);
}

fn attendSolo(m: *const Model, L: *const Layer, c: *Ctx, q: Array, k: Array, v: Array, scale: f32) !Array {
    const g = c.g;
    const s = c.rows;
    const offset: c_int = @intCast(c.offset());
    const total_kv = offset + s;
    const window = L.window;
    const sv = sliding.view(window, @intCast(m.cfg.head_dim), total_kv, s);
    // Keep ring >= keep even if caller overrides --prefill-chunk past 2048.
    const keep: u32 = if (window > 0) sv.span else 0;
    const ring: u32 = if (window > 0) @max(m.cfg.sliding_ring, keep) else 0;

    var view = try kv.appendSliding(c, c.cache(), k, v, keep, window, ring);
    defer kv.release(c, &view);
    const dv = kv.dense(view);
    const kv_len: c_int = ops.shape(dv.k)[2];

    var mode: [:0]const u8 = if (c.wide()) "causal" else "";
    var mask: Array = .{};
    if (window > 0) {
        const w_c: c_int = @intCast(window);
        if (c.wide()) {
            mode = "array";
            mask = try sliding.bandOnce(c, s, kv_len, w_c);
        } else if (kv_len > w_c) {
            mode = "array";
            mask = try sliding.decodeOnce(c, kv_len, w_c);
        }
    }

    const extra = c.wide() and c.mask_add.ctx != null and !(window > 0 and c.mask_add_global_only);
    if (extra) {
        mode = "array";
        mask = if (window > 0) try g.add(try sliding.bandOnce(c, s, kv_len, @intCast(window)), c.mask_add) else c.mask_add;
    }

    if (!extra) {
        if (view.packed_reads and kvq.kvAttnFusedEligible(&dv, s)) {
            if (std.mem.eql(u8, mode, "array") and mask.ctx == null) mask = try sliding.bandOnce(c, s, kv_len, @intCast(window));
            if (try kvq.qkvAttnDecodeKernel(g.s, q, &dv, scale, mode, mask)) |o| {
                kvq.logKvAttnFusedEngaged(&dv, q, s);
                return g.adopt(o);
            }
        } else if (view.packed_reads and kvq.kvAttnVerifyEligible(&dv, s)) {
            if (try kvq.qkvAttnVerifyKernel(g.s, q, &dv, scale, mode)) |o| return g.adopt(o);
        }
        if (std.mem.eql(u8, mode, "causal")) {
            if (try sdpa.splitCausalSdpa(g.s, q, dv.k, dv.v, scale)) |o| return g.adopt(o);
            return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, dv.k, dv.v, scale, "causal", Array{}, Array{}, sdpa.sdpaForceFused(q, dv.k) });
        }
    }
    return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, dv.k, dv.v, scale, mode.ptr, mask, Array{}, false });
}

/// Zero-cliff batched decode attention for `head_dim = 64` up to `MAX_BATCH_ROWS = 512`:
/// - All dense & (sliding window OR balanced full <= 4096 with pad_waste < 2.0): ONE stacked SDPA dispatch (chunked concat by 32).
/// - Heterogeneous full dense layers: power-of-2 length buckets, 1 stacked SDPA per bucket, reordered back to slot order.
/// - Quantized KV (`packed_reads`) or huge singleton outliers: `batched.perSlotAttn`.
fn attendBatched(_: *const Model, L: *const Layer, c: *Ctx, q: Array, k: Array, v: Array, scale: f32) !Array {
    const g = c.g;
    const n: usize = @intCast(c.slots);
    const s = c.rows;
    const keep: u32 = if (L.window > 0) sliding.slidingTailSpan(L.window, @intCast(s), sliding.SLIDING_TRIM_UNBOUNDED) else 0;
    try kv.appendRows(c, k, v, keep);

    var views: [MAX_BATCH_ROWS]abi.KvView = undefined;
    var dense: [MAX_BATCH_ROWS]DenseKVView = undefined;
    var packed_reads: [MAX_BATCH_ROWS]bool = undefined;
    var lens: [MAX_BATCH_ROWS]c_int = undefined;
    var got: usize = 0;
    defer for (views[0..got]) |*vw| kv.release(c, vw);

    var any_packed = false;
    var max_kv: c_int = 0;
    var sum_kv: i64 = 0;
    const keep_c: c_int = @intCast(keep);
    for (c.caches, 0..) |h, i| {
        views[i] = try kv.view(c, h, c.layer);
        got = i + 1;
        dense[i] = kv.dense(views[i]);
        var l = ops.shape(dense[i].k)[2];
        const needs_window_trim = keep_c > 0 and l > keep_c;
        packed_reads[i] = views[i].packed_reads and dense[i].has_quant_triple and !needs_window_trim and !(L.window > 0 and s > 1) and
            (if (s == 1) kvq.kvAttnFusedEligible(&dense[i], s) else kvq.kvAttnVerifyEligible(&dense[i], s));
        if (packed_reads[i]) any_packed = true;
        // A sliding ring holds up to `ring` (4096) rows for rollback slack; trim each slot's view to its newest `keep` rows.
        if (needs_window_trim and !packed_reads[i]) {
            dense[i].k = try g.sliceAxis(dense[i].k, 2, l - keep_c, l);
            dense[i].v = try g.sliceAxis(dense[i].v, 2, l - keep_c, l);
            l = keep_c;
        }
        lens[i] = l;
        max_kv = @max(max_kv, l);
        sum_kv += l;
    }

    // Shared-prefix Cascade Attention on full layers (L.window == 0, N >= 4, identical prefix_id, P >= 4096):
    // reads the 32K shared prefix KV ONCE from slot 0 across flattened BQ=32 tiles (BF16 and 8-bit KV).
    if (L.window == 0 and n >= cascade_attn.MIN_SLOTS) {
        if (c.cache_ops) |cops| if (cops.prefixInfoOp()) |pinfo| {
            var shared_id: u64 = 0;
            var min_p: u32 = std.math.maxInt(u32);
            var ok = true;
            for (c.caches, 0..) |h, i| {
                var pid: u64 = 0;
                var plen: u32 = 0;
                pinfo(h, c.layer, &pid, &plen);
                if (pid == 0 or plen < cascade_attn.MIN_PREFIX) {
                    ok = false;
                    break;
                }
                if (i == 0) {
                    shared_id = pid;
                } else if (pid != shared_id) {
                    ok = false;
                    break;
                }
                min_p = @min(min_p, plen);
            }
            if (ok and min_p >= cascade_attn.MIN_PREFIX) {
                if (try cascade_attn.attend(g, q, dense[0..n], lens[0..n], min_p, s, scale)) |casc| {
                    return casc;
                }
            }
        };
    }

    if (any_packed) {
        return g.adopt(try batched_attn.perSlotAttn(g.s, q, dense[0..n], packed_reads[0..n], s, scale));
    }

    // Sliding verify (s > 1) MUST run stackedSdpa so every query row gets the sliding lower-bound mask.
    const waste_ok = @as(i64, max_kv) * @as(i64, @intCast(n)) <= 2 * sum_kv;
    if ((L.window > 0 and (s > 1 or waste_ok)) or (max_kv <= 4096 and waste_ok)) {
        return stackedSdpa(g, q, dense[0..n], lens[0..n], max_kv, s, L.window, scale);
    }

    // Heterogeneous or long (> 4096) full layers: bucket slots into power-of-2 length ranges (pad_waste < 2.0 per bucket).
    return bucketedSdpa(g, q, dense[0..n], lens[0..n], packed_reads[0..n], s, L.window, scale);
}

fn stackedSdpa(parent: *Graph, q: Array, views: []const DenseKVView, lens: []const c_int, max_kv: c_int, seq: c_int, window: u32, scale: f32) !Array {
    var sc = parent.scope();
    defer sc.deinit();
    const g = &sc;
    const dt = ops.dtype(q);
    const k_cat = try padConcatChunked(g, views, lens, true, max_kv, dt);
    const v_cat = try padConcatChunked(g, views, lens, false, max_kv, dt);
    // All slots identical length and seq == 1: no mask needed at all!
    var all_equal = seq == 1;
    if (all_equal) for (lens) |l| if (l != max_kv) {
        all_equal = false;
        break;
    };
    if (all_equal) {
        return parent.keep(try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, k_cat, v_cat, scale, "", Array{}, Array{}, false }));
    }
    const mask = try batchedDecodeMask(g, lens, max_kv, seq, window, dt);
    return parent.keep(try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, k_cat, v_cat, scale, "array", mask, Array{}, false }));
}

fn padConcatChunked(g: *Graph, views: []const DenseKVView, lens: []const c_int, keys: bool, max_kv: c_int, dt: mlx.mlx_dtype) !Array {
    const n = views.len;
    const zero = try g.scalar(0, dt);
    var chunks: [(MAX_BATCH_ROWS + CONCAT_CHUNK - 1) / CONCAT_CHUNK]Array = undefined;
    var n_chunks: usize = 0;
    var start: usize = 0;
    while (start < n) : (start += CONCAT_CHUNK) {
        const end = @min(n, start + CONCAT_CHUNK);
        var part: [CONCAT_CHUNK]Array = undefined;
        for (start..end, 0..) |idx, j| {
            const x = if (keys) views[idx].k else views[idx].v;
            const pad_hi = max_kv - lens[idx];
            if (pad_hi == 0) {
                part[j] = x;
            } else {
                const hi = [_]c_int{pad_hi};
                part[j] = try g.call(mlx.mlx_pad, .{ x, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
            }
        }
        chunks[n_chunks] = if (end - start == 1) part[0] else try g.concat(part[0 .. end - start], 0);
        n_chunks += 1;
    }
    return if (n_chunks == 1) chunks[0] else g.concat(chunks[0..n_chunks], 0);
}

fn batchedDecodeMask(g: *Graph, lens: []const c_int, max_kv: c_int, seq: c_int, window: u32, dt: mlx.mlx_dtype) !Array {
    const n: c_int = @intCast(lens.len);
    const pos = try g.reshape(try g.arange(0, @floatFromInt(max_kv), 1, .int32), &.{ 1, 1, 1, max_kv });
    var lim: [MAX_BATCH_ROWS]i32 = undefined;
    for (lens, 0..) |l, i| lim[i] = l - seq + 1;
    const limits = try g.fromSlice(i32, lim[0..lens.len], &.{ n, 1, 1, 1 });
    const hi = if (seq > 1) blk: {
        const q_off = try g.reshape(try g.arange(0, @floatFromInt(seq), 1, .int32), &.{ 1, 1, seq, 1 });
        break :blk try g.add(limits, q_off);
    } else limits;
    var valid = try g.less(pos, hi);
    if (window > 0 and seq > 1) {
        const w_sc = try g.scalar(@as(f32, @floatFromInt(window)), .int32);
        const lo = try g.sub(hi, w_sc);
        const ge_lo = try g.call(mlx.mlx_greater_equal, .{ pos, lo });
        valid = try g.call(mlx.mlx_logical_and, .{ valid, ge_lo });
    }
    return g.where(valid, try g.scalar(0, dt), try g.scalar(-std.math.inf(f32), dt));
}

fn bucketId(len: c_int) usize {
    if (len <= 512) return 0;
    if (len <= 1024) return 1;
    if (len <= 2048) return 2;
    if (len <= 4096) return 3;
    if (len <= 8192) return 4;
    if (len <= 16384) return 5;
    return 6;
}

fn bucketedSdpa(parent: *Graph, q: Array, views: []const DenseKVView, lens: []const c_int, packed_reads: []const bool, seq: c_int, window: u32, scale: f32) !Array {
    const n = views.len;
    const N_BUCKETS = 7;
    var b_idx: [N_BUCKETS][MAX_BATCH_ROWS]usize = undefined;
    var b_cnt: [N_BUCKETS]usize = @splat(0);
    for (lens, 0..) |l, i| {
        const bi = bucketId(l);
        b_idx[bi][b_cnt[bi]] = i;
        b_cnt[bi] += 1;
    }

    var sc = parent.scope();
    defer sc.deinit();
    const g = &sc;

    var parts: [N_BUCKETS]Array = undefined;
    var n_parts: usize = 0;
    var inv_map: [MAX_BATCH_ROWS]i32 = undefined;
    var out_pos: i32 = 0;

    for (0..N_BUCKETS) |bi| {
        const cnt = b_cnt[bi];
        if (cnt == 0) continue;
        var b_views: [MAX_BATCH_ROWS]DenseKVView = undefined;
        var b_lens: [MAX_BATCH_ROWS]c_int = undefined;
        var b_packed: [MAX_BATCH_ROWS]bool = undefined;
        var q_sel: [MAX_BATCH_ROWS]i32 = undefined;
        var b_max: c_int = 0;
        for (0..cnt) |j| {
            const orig = b_idx[bi][j];
            b_views[j] = views[orig];
            b_lens[j] = lens[orig];
            b_packed[j] = packed_reads[orig];
            q_sel[j] = @intCast(orig);
            inv_map[orig] = out_pos;
            out_pos += 1;
            b_max = @max(b_max, lens[orig]);
        }
        const idx_arr = try g.fromSlice(i32, q_sel[0..cnt], &.{@intCast(cnt)});
        const q_sub = try g.take(q, idx_arr, 0);
        // Very long (> 8192) singletons or huge buckets fall back to perSlotAttn to avoid padded KV allocations.
        parts[n_parts] = if (bi >= 5 or cnt == 1)
            try g.adopt(try batched_attn.perSlotAttn(g.s, q_sub, b_views[0..cnt], b_packed[0..cnt], seq, scale))
        else
            try stackedSdpa(g, q_sub, b_views[0..cnt], b_lens[0..cnt], b_max, seq, window, scale);
        n_parts += 1;
    }
    const joined = if (n_parts == 1) parts[0] else try g.concat(parts[0..n_parts], 0);
    const inv_arr = try g.fromSlice(i32, inv_map[0..n], &.{@intCast(n)});
    return parent.keep(try g.take(joined, inv_arr, 0));
}
