//! GLM-5.3-Flash's forward behind the model table: the [B, S, hc, D] hyper-connection stream through KDA and DSA
//! sublayers and the MoE, every slot's KV and recurrent state through `CacheOps`. Prefill, decode, verify (rows
//! capture their KDA states) and batched rows (each slot's state advanced by its own call, the MLP shared).
//! copied_from: plugins/glm5_next/forward.zig (`forwardGlm5With`, `glmSublayer`, `glmBranch`, `glmBranchSlots`,
//! `glmKdaSlots`, `glmDsaAttn`, `forwardGlmBatchedDecode`), the ForwardCtx reads replaced by `Slots`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glm5 = @import("glm5_next.zig");
const slots_mod = @import("../../sdk/bases/kda_hybrid/slots.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const kda = @import("../../sdk/bases/kda_hybrid/kda.zig");
const kda_recurrence = @import("../../sdk/blocks/kda/recurrence.zig");
const spliceVisionRows = @import("../../sdk/vision/splice.zig").spliceVisionRows;
const axisView = @import("../../mlx/array.zig").axisView;
const concatAxis1 = @import("../../mlx/array.zig").concatAxis1;
const glm_moe = @import("../../sdk/bases/kda_hybrid/moe.zig");

const Array = mlx.mlx_array;
const Slots = slots_mod.Slots;
const Model = trunk.Model;
const Layer = trunk.Layer;

/// Per-head projection over `q` `[H, out, in]`: `x @ w^T` when `transpose`, else `x @ w`.
fn headMm(m: *const Model, x: Array, q: *const trunk.Linear, transpose: bool) !Array {
    const s = m.s;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (q.s.ctx == null) {
        if (transpose) {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_swapaxes(&wt, q.w, -1, -2, s));
            try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
        } else try mlx.check(mlx.mlx_matmul(&out, x, q.w, s));
        return out;
    }
    if (transpose and q.mode == .affine) if (try glm5.headQmv(s, x, q.w, q.s, q.b, q.bits, q.group_size, 1.0)) |y| {
        _ = mlx.mlx_array_free(out);
        return y;
    };
    try mlx.check(mlx.mlx_quantized_matmul(&out, x, q.w, q.s, q.b, transpose, mlx.mlx_optional_int.some(@intCast(q.group_size)), mlx.mlx_optional_int.some(@intCast(q.bits)), q.mode.cstr(), s));
    return out;
}

/// The rows a batched tick carries per trunk forward, so that many slots share one read of every weight; the MoE takes
/// its one-kernel decode up to `glm5.MOE_DECODE_MAX_ROWS` rows and the block's gathered kernels past it.
pub const BATCH_ROWS_MAX = 512;

/// One forward's inputs beyond the token ids.
pub const Step = struct {
    slots: Slots,
    /// A batched tick: `ids` holds one next token per slot as rows of one window.
    batched: bool = false,
    /// A joined prefill: slot i's prompt rows, laid end to end in `ids`; empty = one slot.
    spans: []const u32 = &.{},
    /// Per-row KDA state capture (a speculative verify).
    capture: bool = false,
    /// Layers whose stream mean is published (DFlash), and where.
    capture_ids: []const u32 = &.{},
    capture_out: []Array = &.{},
    /// Media rows spliced at the image placeholders of a prompt chunk, from row `media_offset`.
    media: Array = .{ .ctx = null },
    media_offset: usize = 0,
    /// Evaluate the stream (and the recurrent states) every this many layers of a wide forward; 0 = never.
    eval_every: u32 = 0,
};

/// The final-normed hidden `[1, S, H]`; the head is the caller's.
pub fn hidden(m: *Model, st: *const Step, token_ids: Array) !Array {
    const cfg = m.c;
    const s = m.s;

    var emb = try m.embedding(token_ids);
    {
        errdefer _ = mlx.mlx_array_free(emb);
        // Prompt rows only; the splice frees the embedding it replaces.
        if (st.media.ctx != null and mlx.getShape(emb)[1] > 1 and cfg.image_token_id != 0)
            emb = try spliceVisionRows(emb, token_ids, st.media, cfg.image_token_id, 0, 0, st.media_offset, s);
    }
    defer _ = mlx.mlx_array_free(emb);
    const x_shape = mlx.getShape(emb);
    const batch: c_int = x_shape[0];
    const seq_len: c_int = x_shape[1];
    const is_prefill = seq_len > 1 and !st.batched;
    var stream = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream);
    {
        var e4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e4);
        try mlx.check(mlx.mlx_expand_dims(&e4, emb, 2, m.s));
        try mlx.check(mlx.mlx_broadcast_to(&stream, e4, &[_]c_int{ batch, seq_len, glm5.HC, x_shape[2] }, 4, m.s));
    }

    const n_layers = cfg.num_hidden_layers;
    var deferred: ?glm5.Deferred = null;
    defer if (deferred) |*df| df.deinit();
    for (m.layers[0..n_layers], 0..) |*lw, li| {
        for ([_]bool{ true, false }) |attn| {
            try sublayer(m, st, &stream, &deferred, lw, attn, li, batch, seq_len, is_prefill);
        }
        // DFlash taps the MEAN of the layer's hyper-connection streams (SGLang's `hc_contract`).
        for (st.capture_ids, st.capture_out) |cid, *slot| if (cid == li) {
            if (deferred) |*df| {
                _ = mlx.mlx_array_free(stream);
                stream = try df.materialize(m.s);
                df.deinit();
                deferred = null;
            }
            var mean = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean);
            try mlx.check(mlx.mlx_mean_axis(&mean, stream, 2, false, m.s));
            _ = mlx.mlx_array_set(slot, mean);
        };
        if (is_prefill and st.eval_every > 0 and ((li + 1) % st.eval_every == 0 or li + 1 == n_layers)) {
            try st.slots.evalWith(stream, @intCast(li + 1));
        } else if (st.batched and deferred == null and li + 1 < n_layers) {
            // The GPU runs this layer while the next one is built.
            const vec = mlx.mlx_vector_array_new_data(&[_]Array{stream}, 1);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_async_eval(vec));
        } else if (!st.batched and st.eval_every == 0 and li + 1 < n_layers and (li + 1) % 4 == 0) {
            // Overlap CPU graph build of subsequent layers with GPU execution on decode and short verify.
            const anchor = if (deferred) |*df| df.y else stream;
            const vec = mlx.mlx_vector_array_new_data(&[_]Array{anchor}, 1);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_async_eval(vec));
        }
    }
    if (deferred) |*df| {
        _ = mlx.mlx_array_free(stream);
        stream = try df.materialize(m.s);
    }
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, stream, 2, false, m.s));
    return m.rmsNorm(mean, m.final_norm);
}

/// One sublayer (attention when `attn`, else the MLP) inside its hyper-connection. For one token the expand stays
/// in `deferred` (then `stream` is stale until the forward materializes it).
fn sublayer(m: *Model, st: *const Step, stream: *Array, deferred: *?glm5.Deferred, lw: *const Layer, attn: bool, li: usize, batch: c_int, seq_len: c_int, is_prefill: bool) !void {
    const cfg = m.c;
    const w = if (attn) lw.attn_hc.? else lw.ffn_hc.?;
    const norm_w = if (attn) lw.input_norm else lw.post_norm;
    const one = glm5.hcRowsServes(m.s, mlx.getShape(stream.*), mlx.mlx_array_dtype(stream.*), w.fn_rows, norm_w);
    if (!one) if (deferred.*) |*df| {
        _ = mlx.mlx_array_free(stream.*);
        stream.* = try df.materialize(m.s);
        df.deinit();
        deferred.* = null;
    };
    if (one) {
        var pre = try glm5.hcPre(m.s, if (deferred.* == null) stream.* else null, if (deferred.*) |*df| df else null, w.fn_rows, w.scale, w.base, norm_w, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps, cfg.rms_norm_eps, cfg.rms_norm_eps);
        defer pre.deinit();
        const out = try branch(m, st, pre.normed, lw, attn, li, batch, seq_len, is_prefill);
        defer _ = mlx.mlx_array_free(out);
        if (deferred.*) |*df| {
            _ = mlx.mlx_array_set(stream, pre.h);
            df.deinit();
        }
        deferred.* = pre.defer_(out, stream.*);
        return;
    }
    var c = try glm5.collapseNorm(m.s, stream.*, w.fn_rows, w.scale, w.base, norm_w, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps, cfg.rms_norm_eps);
    defer c.deinit();
    const out = try branch(m, st, c.x, lw, attn, li, batch, seq_len, is_prefill);
    defer _ = mlx.mlx_array_free(out);
    const res = try glm5.expand(m.s, out, stream.*, &c);
    _ = mlx.mlx_array_free(stream.*);
    stream.* = res;
}

fn branch(m: *Model, st: *const Step, normed: Array, lw: *const Layer, attn: bool, li: usize, batch: c_int, seq_len: c_int, is_prefill: bool) !Array {
    if (st.batched) return branchSlots(m, st.slots, normed, lw, attn, li);
    if (attn and st.spans.len > 0) return branchSpans(m, st, normed, lw, li);
    return if (attn) switch (lw.mixer) {
        .kda => |*la| try slots_mod.kda(m, st.slots, 0, normed, la, @intCast(li), batch, seq_len, is_prefill, st.capture),
        .dsa => |*d| try dsaAttn(m, st.slots, 0, normed, d, @intCast(li), batch, seq_len),
        .mla => error.GlmLayerIsMla,
    } else switch (lw.mlp) {
        .moe => |*mw| try glm_moe.forward(mw, m.s, normed),
        .dense => |*dw| try m.denseMlp(dw, normed),
    };
}

/// A joined prefill's attention branch: each slot's mixer over its own rows and state.
fn branchSpans(m: *Model, st: *const Step, normed: Array, lw: *const Layer, li: usize) !Array {
    var parts: [BATCH_ROWS_MAX]Array = undefined;
    var built: usize = 0;
    defer for (parts[0..built]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const hidden_w = mlx.getShape(normed)[2];
    var start: c_int = 0;
    for (st.spans, 0..) |cnt, i| {
        const len: c_int = @intCast(cnt);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_slice(&x, normed, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ 1, start + len, hidden_w }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
        const one: Slots = .{ .ops = st.slots.ops, .caches = st.slots.caches[i .. i + 1], .positions = st.slots.positions[i .. i + 1] };
        parts[built] = switch (lw.mixer) {
            .kda => |*la| try slots_mod.kda(m, one, 0, x, la, @intCast(li), 1, len, len > 1, false),
            .dsa => |*d| try dsaAttn(m, one, 0, x, d, @intCast(li), 1, len),
            .mla => return error.GlmLayerIsMla,
        };
        built += 1;
        start += len;
    }
    return concatAxis1(m.s, parts[0..built]);
}

/// One batched tick's branch: `normed` `[1, N, H]` holds N slots' next-token rows. The MLP and the projections read
/// their weights once for all N rows; a slot's own state (its KDA recurrence, its DSA cache) is advanced by its call.
fn branchSlots(m: *Model, sl: Slots, normed: Array, lw: *const Layer, attn: bool, li: usize) !Array {
    if (!attn) return switch (lw.mlp) {
        .moe => |*mw| try glm_moe.forward(mw, m.s, normed),
        .dense => |*dw| try m.denseMlp(dw, normed),
    };
    switch (lw.mixer) {
        .kda => |*la| return kdaSlots(m, sl, normed, la, @intCast(li)),
        .mla => return error.GlmLayerIsMla,
        .dsa => |*d| {
            if (sl.len() >= DSA_JOINED_MIN_ROWS) return dsaSlots(m, sl, normed, d, @intCast(li));
            var rows: [BATCH_ROWS_MAX]Array = undefined;
            var built: usize = 0;
            defer for (rows[0..built]) |r| {
                _ = mlx.mlx_array_free(r);
            };
            var all = try dsaProject(m, normed, d, 1, @intCast(sl.len()));
            defer all.deinit();
            for (0..sl.len()) |i| {
                const x_row = try contiguousRow(normed, 1, i, m.s);
                defer _ = mlx.mlx_array_free(x_row);
                var p = try all.row(i, m.s);
                defer p.deinit();
                rows[i] = try dsaCore(m, sl, i, x_row, &p, d, @intCast(li), 1, 1);
                built += 1;
            }
            const heads = try concatAxis1(m.s, rows[0..sl.len()]);
            defer _ = mlx.mlx_array_free(heads);
            return m.mm(&d.o, heads);
        },
    }
}

/// KDA over N slots' rows: one joined input projection and one output projection, the fused one-token step per
/// slot against that slot's own conv and recurrent state. A layer whose projection is not joined runs per slot.
fn kdaSlots(m: *Model, sl: Slots, x: Array, la: *const trunk.Kda, layer: u32) !Array {
    const cfg = m.c;
    const heads: c_int = @intCast(cfg.linear_num_value_heads);
    var rows: [BATCH_ROWS_MAX]Array = undefined;
    var built: usize = 0;
    defer for (rows[0..built]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const joined = la.in.built() and la.a_log_h.ctx != null and la.a2.w.ctx != null and la.z2.w.ctx != null;
    // A GPU that cannot launch the fused step declines at the first slot, and a slot with no state yet steps from
    // zeros: the per-slot path below serves both.
    if (joined) joined_path: {
        for (0..sl.len()) |i| {
            if (sl.state(i, layer, .ssm).ctx == null or sl.state(i, layer, .conv).ctx == null) break :joined_path;
        }
        const all = try m.mm(&la.in.lin, x);
        defer _ = mlx.mlx_array_free(all);
        const w = la.in.widths;
        const sh_all = mlx.getShape(all);
        var a_pre: Array = .{ .ctx = null };
        var gate_pre: Array = .{ .ctx = null };
        var conv_all: Array = .{ .ctx = null };
        defer if (a_pre.ctx != null) {
            _ = mlx.mlx_array_free(a_pre);
        };
        defer if (gate_pre.ctx != null) {
            _ = mlx.mlx_array_free(gate_pre);
        };
        defer if (conv_all.ctx != null) {
            _ = mlx.mlx_array_free(conv_all);
        };
        if (sl.len() >= DSA_JOINED_MIN_ROWS) {
            var ga_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ga_in);
            try mlx.check(mlx.mlx_slice(&ga_in, all, &[_]c_int{ 0, 0, w[0] }, 3, &[_]c_int{ 1, sh_all[1], w[0] + w[1] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
            var fa_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fa_in);
            try mlx.check(mlx.mlx_slice(&fa_in, all, &[_]c_int{ 0, 0, w[0] + w[1] }, 3, &[_]c_int{ 1, sh_all[1], w[0] + w[1] + w[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
            a_pre = try m.mm(&la.a2, fa_in);
            gate_pre = try m.mm(&la.z2, ga_in);
            var convs_all: [BATCH_ROWS_MAX]Array = undefined;
            for (0..sl.len()) |si| convs_all[si] = sl.state(si, layer, .conv);
            const cv_vec = mlx.mlx_vector_array_new_data(&convs_all, sl.len());
            defer _ = mlx.mlx_vector_array_free(cv_vec);
            conv_all = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&conv_all, cv_vec, 0, m.s));
        }
        const fb = kda.low(m, &la.a2);
        const gb = kda.low(m, &la.z2);
        var i: usize = 0;
        while (i < sl.len()) {
            const g_pre = @min(kda_recurrence.SLOT_GROUP_PRE, sl.len() - i);
            if (g_pre > 1 and a_pre.ctx != null and gate_pre.ctx != null and conv_all.ctx != null) {
                if (try kdaGroupPreAg(m, sl, all, a_pre, gate_pre, conv_all, la, layer, i, g_pre)) |y| {
                    rows[built] = y;
                    built += 1;
                    i += g_pre;
                    continue;
                }
            }
            const g = @min(kda_recurrence.SLOT_GROUP, sl.len() - i);
            if (g > 1) {
                if (try kdaGroup(m, sl, all, la, layer, i, g, fb, gb)) |y| {
                    rows[built] = y;
                    built += 1;
                    i += g;
                    continue;
                }
            }
            const proj = try axisView(m.s, all, 1, i);
            defer _ = mlx.mlx_array_free(proj);
            const r = (try kda_recurrence.decodeStep(m.s, proj, w[0], w[0] + w[1], w[0] + w[1] + w[2], heads, sl.state(i, layer, .conv), la.conv_w, la.a_log_h, la.dt_f32, sl.state(i, layer, .ssm), la.norm_w, fb, gb, cfg.kda_gate_lower_bound, cfg.rms_norm_eps, false)) orelse if (i == 0) break :joined_path else return error.GlmBatchedKdaDeclined;
            defer _ = mlx.mlx_array_free(r.conv_state);
            defer _ = mlx.mlx_array_free(r.state);
            try sl.setState(i, layer, .conv, r.conv_state);
            try sl.setState(i, layer, .ssm, r.state);
            rows[built] = r.y;
            built += 1;
            i += 1;
        }
        const y = try concatAxis1(m.s, rows[0..built]);
        defer _ = mlx.mlx_array_free(y);
        return m.mm(&la.out, y);
    }
    for (0..sl.len()) |i| {
        const row = try axisView(m.s, x, 1, i);
        defer _ = mlx.mlx_array_free(row);
        rows[i] = try slots_mod.kda(m, sl, i, row, la, layer, 1, 1, false, false);
        built += 1;
    }
    return concatAxis1(m.s, rows[0..sl.len()]);
}

/// Slots `first..first+g` of a joined KDA projection `all` stepped in one launch, their states written back:
/// `[1, g, H*Dk]`, or null where the launch declines (the caller steps them one by one).
fn kdaGroup(m: *Model, sl: Slots, all: Array, la: *const trunk.Kda, layer: u32, first: usize, g: usize, fb: kda_recurrence.Low, gb: kda_recurrence.Low) !?Array {
    const w = la.in.widths;
    var convs: [kda_recurrence.SLOT_GROUP]Array = undefined;
    var states: [kda_recurrence.SLOT_GROUP]Array = undefined;
    for (0..g) |j| {
        convs[j] = sl.state(first + j, layer, .conv);
        states[j] = sl.state(first + j, layer, .ssm);
    }
    const sh = mlx.getShape(all);
    var proj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(proj);
    const lo: c_int = @intCast(first);
    try mlx.check(mlx.mlx_slice(&proj, all, &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ 1, lo + @as(c_int, @intCast(g)), sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
    var conv_out: [kda_recurrence.SLOT_GROUP]Array = undefined;
    var state_out: [kda_recurrence.SLOT_GROUP]Array = undefined;
    const y = (try kda_recurrence.decodeSlots(m.s, proj, w[0], w[0] + w[1], w[0] + w[1] + w[2], @intCast(m.c.linear_num_value_heads), convs[0..g], la.conv_w, la.a_log_h, la.dt_f32, states[0..g], la.norm_w, fb, gb, m.c.kda_gate_lower_bound, m.c.rms_norm_eps, conv_out[0..g], state_out[0..g])) orelse return null;
    errdefer _ = mlx.mlx_array_free(y);
    defer for (0..g) |j| {
        _ = mlx.mlx_array_free(conv_out[j]);
        _ = mlx.mlx_array_free(state_out[j]);
    };
    for (0..g) |j| {
        try sl.setState(first + j, layer, .conv, conv_out[j]);
        try sl.setState(first + j, layer, .ssm, state_out[j]);
    }
    return y;
}

/// Slots `first..first+g` stepped with pre-projected low-rank gates `a_pre`/`gate_pre` (`SLOT_GROUP_PRE = 9`).
fn kdaGroupPreAg(m: *Model, sl: Slots, all: Array, a_pre: Array, gate_pre: Array, conv_all: Array, la: *const trunk.Kda, layer: u32, first: usize, g: usize) !?Array {
    const w = la.in.widths;
    var states: [kda_recurrence.SLOT_GROUP_PRE]Array = undefined;
    for (0..g) |j| states[j] = sl.state(first + j, layer, .ssm);
    var conv_out: [kda_recurrence.SLOT_GROUP_PRE]Array = undefined;
    var state_out: [kda_recurrence.SLOT_GROUP_PRE]Array = undefined;
    const y = (try kda_recurrence.decodeSlotsPreAgAt(m.s, all, a_pre, gate_pre, conv_all, first, w[0] + w[1] + w[2], @intCast(m.c.linear_num_value_heads), la.conv_w, la.a_log_h, la.dt_f32, states[0..g], la.norm_w, m.c.kda_gate_lower_bound, m.c.rms_norm_eps, conv_out[0..g], state_out[0..g])) orelse return null;
    errdefer _ = mlx.mlx_array_free(y);
    defer for (0..g) |j| {
        _ = mlx.mlx_array_free(conv_out[j]);
        _ = mlx.mlx_array_free(state_out[j]);
    };
    for (0..g) |j| {
        try sl.setState(first + j, layer, .conv, conv_out[j]);
        try sl.setState(first + j, layer, .ssm, state_out[j]);
    }
    return y;
}

/// DeepSeek sparse attention on slot `i`. The cache holds, per token, the latent (`k`) and the indexer's key and
/// pool gate (`v`). Queries attend in the latent (absorbed MLA) over the tokens the indexer picks; when every query
/// picks every earlier token the attention is plain causal and prefill runs it on lifted keys.
pub fn dsaAttn(m: *const Model, sl: Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int) !Array {
    var p = try dsaProject(m, x, d, batch, seq_len);
    defer p.deinit();
    const of = try dsaCore(m, sl, slot, x, &p, d, layer, batch, seq_len);
    defer _ = mlx.mlx_array_free(of);
    return m.mm(&d.o, of);
}

/// What DSA computes from its input rows alone, before any slot's cache: row `i` of each reads input row `i` only.
const DsaProj = struct {
    q_resid: Array, // [B, S, q_lora]
    qh: Array, // [B, H, S, hd]
    lat4: Array, // [B, 1, S, r]
    idx_new: Array, // [B, 1, S, 2 * ihd]

    fn deinit(p: *DsaProj) void {
        inline for (.{ p.q_resid, p.qh, p.lat4, p.idx_new }) |a| _ = mlx.mlx_array_free(a);
    }

    /// Row `i` of every array (batch 1), each a contiguous copy: strided views of a joint projection fed to the
    /// pooled-keys kernel once corrupted it.
    fn row(p: *const DsaProj, i: usize, s: mlx.mlx_stream) !DsaProj {
        const q_resid = try contiguousRow(p.q_resid, 1, i, s);
        errdefer _ = mlx.mlx_array_free(q_resid);
        const qh = try contiguousRow(p.qh, 2, i, s);
        errdefer _ = mlx.mlx_array_free(qh);
        const lat4 = try contiguousRow(p.lat4, 2, i, s);
        errdefer _ = mlx.mlx_array_free(lat4);
        return .{ .q_resid = q_resid, .qh = qh, .lat4 = lat4, .idx_new = try contiguousRow(p.idx_new, 2, i, s) };
    }
};

fn contiguousRow(a: Array, axis: usize, i: usize, s: mlx.mlx_stream) !Array {
    const v = try axisView(s, a, axis, i);
    defer _ = mlx.mlx_array_free(v);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, v, false, s));
    return out;
}

fn dsaProject(m: *const Model, x: Array, d: *const trunk.Dsa, batch: c_int, seq_len: c_int) !DsaProj {
    const cfg = m.c;
    const s = m.s;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);

    const q_a = try m.mm(&d.q_a, x);
    defer _ = mlx.mlx_array_free(q_a);
    const kv_a = try m.mm(&d.kv_a, x);
    defer _ = mlx.mlx_array_free(kv_a);
    const q_resid = try m.rmsNorm(q_a, d.q_a_norm);
    errdefer _ = mlx.mlx_array_free(q_resid);
    const q_flat = try m.mm(&d.q_b, q_resid);
    defer _ = mlx.mlx_array_free(q_flat);
    var q4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q4);
    try mlx.check(mlx.mlx_reshape(&q4, q_flat, &[_]c_int{ batch, seq_len, heads, hd }, 4, s));
    var qh = mlx.mlx_array_new(); // [B, H, S, hd]
    errdefer _ = mlx.mlx_array_free(qh);
    try mlx.check(mlx.mlx_transpose_axes(&qh, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));

    const lat = try m.rmsNorm(kv_a, d.kv_a_norm);
    defer _ = mlx.mlx_array_free(lat);
    var lat4 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(lat4);
    try mlx.check(mlx.mlx_reshape(&lat4, lat, &[_]c_int{ batch, 1, seq_len, r }, 4, s));

    // Indexer key (LayerNorm) and pool gate (f32 projection, stored in the key's dtype).
    const ik = try m.mm(&d.idx_wk, x);
    defer _ = mlx.mlx_array_free(ik);
    var ikn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ikn);
    try mlx.check(mlx.mlx_fast_layer_norm(&ikn, ik, d.idx_k_norm_w, d.idx_k_norm_b, 1e-6, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_matmul(&gate, xf, d.idx_gate_t, s));
    var gate_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_c);
    try mlx.check(mlx.mlx_astype(&gate_c, gate, mlx.mlx_array_dtype(ikn), s));
    var idx_new = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(idx_new);
    {
        const parts = [_]Array{ ikn, gate_c };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, -1, s));
        try mlx.check(mlx.mlx_reshape(&idx_new, cat, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
    }

    return .{ .q_resid = q_resid, .qh = qh, .lat4 = lat4, .idx_new = idx_new };
}

/// Slot `slot`'s DSA over its projected rows `p`: cache append, indexer, attention. Returns the heads' output
/// `[B, S, H * hd]` before the output projection.
fn dsaCore(m: *const Model, sl: Slots, slot: usize, x: Array, p: *const DsaProj, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int) !Array {
    const cfg = m.c;
    const s = m.s;
    const offset: usize = sl.positions[slot];
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ih: c_int = @intCast(cfg.dsa_index_heads);
    const q_resid = p.q_resid;
    const qh = p.qh;
    const lat4 = p.lat4;
    const idx_new = p.idx_new;

    const idx_rows = try pooledIdxRows(m, sl, slot, idx_new, d, layer, offset, batch, seq_len);
    defer _ = mlx.mlx_array_free(idx_rows);
    var view = try sl.append(slot, layer, lat4, idx_rows, s);
    defer view.deinit();
    const t: c_int = @intCast(offset + @as(usize, @intCast(seq_len)));
    const ix = glm5.Indexer{ .topk = @intCast(cfg.dsa_index_topk), .kpool = @intCast(cfg.dsa_index_kpool), .heads = ih, .head_dim = ihd };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const none = Array{ .ctx = null };

    // A row at a position below `dense_end` reads every earlier token (all its pools fit the budget): plain causal
    // attention. Prefill runs those rows on lifted keys and the rest through the indexer; decode and verify rows
    // stay in the latent.
    const dense_end: c_int = (@divTrunc(ix.topk, ix.kpool) + 1) * ix.kpool - 1;
    const dense_rows: c_int = std.math.clamp(dense_end - @as(c_int, @intCast(offset)), 0, seq_len);
    var parts: [2]Array = .{ .{ .ctx = null }, .{ .ctx = null } };
    defer for (parts) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    if (seq_len > glm5.HC_PRE_MAX_ROWS and dense_rows > 0) {
        var kv_rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kv_rows);
        try mlx.check(mlx.mlx_slice(&kv_rows, view.k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, 1, @as(c_int, @intCast(offset)) + dense_rows, r }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        const keys = try headMm(m, kv_rows, &d.embed_q, false);
        defer _ = mlx.mlx_array_free(keys);
        const values = try headMm(m, kv_rows, &d.unembed, true);
        defer _ = mlx.mlx_array_free(values);
        var q_rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_rows);
        try mlx.check(mlx.mlx_slice(&q_rows, qh, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, heads, dense_rows, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        parts[0] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&parts[0], q_rows, keys, values, scale, "causal", none, none, false, s));
    }
    const sparse_from: c_int = if (seq_len > glm5.HC_PRE_MAX_ROWS) dense_rows else 0;
    if (sparse_from < seq_len) {
        const rows = seq_len - sparse_from;
        const qh_s = try rowsFrom(qh, 2, sparse_from, s);
        defer _ = mlx.mlx_array_free(qh_s);
        // One query: the per-head kernel applies the attention scale as it rounds.
        var q_scale: ?f32 = scale;
        const q_abs = blk: {
            if (rows == 1 and d.embed_q.s.ctx != null) {
                if (d.embed_q.mode == .affine) if (try glm5.headQmv(s, qh_s, d.embed_q.w, d.embed_q.s, d.embed_q.b, d.embed_q.bits, d.embed_q.group_size, scale)) |y| {
                    q_scale = null;
                    break :blk y;
                };
            }
            break :blk try headMm(m, qh_s, &d.embed_q, true);
        };
        defer _ = mlx.mlx_array_free(q_abs);
        var o_lat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(o_lat);
        if (glm5.selectsAll(t, ix) and rows <= glm5.HC_PRE_MAX_ROWS and batch == 1) {
            var keys = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(keys);
            try mlx.check(mlx.mlx_reshape(&keys, view.k, &[_]c_int{ 1, t, r }, 3, s));
            _ = mlx.mlx_array_free(o_lat);
            if (rows == 1) {
                o_lat = try glm5.latentAttendFolded(s, q_abs, keys, null, q_scale);
            } else {
                // A verify window folds its rows into the head axis under a per-row causal mask: MLX's sdpa
                // declines the 64:1 GQA factor and reads the keys per head.
                var qf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qf);
                try mlx.check(mlx.mlx_reshape(&qf, q_abs, &[_]c_int{ 1, heads * rows, 1, r }, 4, s));
                const valid = try glm5.latentCausalMask(s, heads, rows, t);
                defer _ = mlx.mlx_array_free(valid);
                const of = try glm5.latentAttendFolded(s, qf, keys, valid, q_scale);
                defer _ = mlx.mlx_array_free(of);
                o_lat = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&o_lat, of, &[_]c_int{ 1, heads, rows, r }, 4, s));
            }
        } else if (glm5.selectsAll(t, ix)) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_lat, q_abs, view.k, view.k, q_scale orelse 1.0, if (rows > 1) "causal" else "", none, none, false, s));
        } else {
            const qr_s = try rowsFrom(q_resid, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(qr_s);
            const q_idx_flat = try m.mm(&d.idx_wq_b, qr_s);
            defer _ = mlx.mlx_array_free(q_idx_flat);
            var q_idx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_idx);
            try mlx.check(mlx.mlx_reshape(&q_idx, q_idx_flat, &[_]c_int{ batch, rows, ih, ihd }, 4, s));
            const x_s = try rowsFrom(x, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(x_s);
            const wp = try m.mm(&d.idx_wproj, x_s);
            defer _ = mlx.mlx_array_free(wp);
            var wpf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wpf);
            try mlx.check(mlx.mlx_astype(&wpf, wp, .float32, s));
            const hscale = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(ih))));
            defer _ = mlx.mlx_array_free(hscale);
            var wts = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wts);
            try mlx.check(mlx.mlx_multiply(&wts, wpf, hscale, s));
            var idx_cache = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(idx_cache);
            try mlx.check(mlx.mlx_reshape(&idx_cache, view.v, &[_]c_int{ batch, t, 2 * ihd }, 3, s));
            const sel = try glm5.selectTokens(s, q_idx, wts, idx_cache, ix);
            defer _ = mlx.mlx_array_free(sel);
            const nax = if (rows > 8) try glm5.sparseLatentNax(s, q_abs, view.k, sel, q_scale orelse 1.0) else null;
            const lat_out = nax orelse try glm5.sparseLatentAttention(s, q_abs, view.k, sel, q_scale, 64);
            _ = mlx.mlx_array_free(o_lat);
            o_lat = lat_out;
        }
        parts[1] = try headMm(m, o_lat, &d.unembed, true);
    }
    var o = mlx.mlx_array_new(); // [B, H, S, hd]
    defer _ = mlx.mlx_array_free(o);
    if (parts[0].ctx != null and parts[1].ctx != null) {
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&o, if (parts[0].ctx != null) parts[0] else parts[1]));
    }
    var ot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ot);
    try mlx.check(mlx.mlx_transpose_axes(&ot, o, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, ot, &[_]c_int{ batch, seq_len, heads * hd }, 3, s));
    return glm5.withDependency(flat, view.v);
}

/// From this many slots a batched tick's DSA reads its per-head and indexer weights once for every slot (`dsaSlots`);
/// below it each slot's call projects its own row, bit for bit the legacy row groups.
const DSA_JOINED_MIN_ROWS = 16;

/// DSA over N slots' rows `x` `[1, N, H]`: the absorbed queries, the indexer's queries and weights and the value
/// unembedding over every row at once; each slot's cache append, selection and latent attention its own.
fn dsaSlots(m: *const Model, sl: Slots, x: Array, d: *const trunk.Dsa, layer: u32) !Array {
    const cfg = m.c;
    const s = m.s;
    const n: c_int = @intCast(sl.len());
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ih: c_int = @intCast(cfg.dsa_index_heads);
    const ix = glm5.Indexer{ .topk = @intCast(cfg.dsa_index_topk), .kpool = @intCast(cfg.dsa_index_kpool), .heads = ih, .head_dim = ihd };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var p = try dsaProject(m, x, d, 1, n);
    defer p.deinit();
    const q_abs = try headMm(m, p.qh, &d.embed_q, true); // [1, H, N, r]
    defer _ = mlx.mlx_array_free(q_abs);
    var sparse = false;
    for (0..sl.len()) |i| sparse = sparse or !glm5.selectsAll(@intCast(sl.positions[i] + 1), ix);
    var q_idx = mlx.mlx_array_new(); // [1, N, ih, ihd]
    defer _ = mlx.mlx_array_free(q_idx);
    var wts = mlx.mlx_array_new(); // f32 [1, N, ih], scaled by ih^-0.5
    defer _ = mlx.mlx_array_free(wts);
    if (sparse) {
        const q_idx_flat = try m.mm(&d.idx_wq_b, p.q_resid);
        defer _ = mlx.mlx_array_free(q_idx_flat);
        try mlx.check(mlx.mlx_reshape(&q_idx, q_idx_flat, &[_]c_int{ 1, n, ih, ihd }, 4, s));
        const wp = try m.mm(&d.idx_wproj, x);
        defer _ = mlx.mlx_array_free(wp);
        var wpf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wpf);
        try mlx.check(mlx.mlx_astype(&wpf, wp, .float32, s));
        const hscale = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(ih))));
        defer _ = mlx.mlx_array_free(hscale);
        try mlx.check(mlx.mlx_multiply(&wts, wpf, hscale, s));
    }
    if (glm5.latentDecodeServes(s, q_abs) and (!sparse or (ih == 32 and ihd == 128)))
        return dsaSlotsBatched(m, sl, &p, q_abs, q_idx, wts, sparse, d, layer, scale);
    var rows: [BATCH_ROWS_MAX]Array = undefined;
    var built: usize = 0;
    defer for (rows[0..built]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..sl.len()) |i| {
        const offset: usize = sl.positions[i];
        const t: c_int = @intCast(offset + 1);
        const idx_new = try contiguousRow(p.idx_new, 2, i, s);
        defer _ = mlx.mlx_array_free(idx_new);
        const idx_rows = try pooledIdxRows(m, sl, i, idx_new, d, layer, offset, 1, 1);
        defer _ = mlx.mlx_array_free(idx_rows);
        const lat4 = try contiguousRow(p.lat4, 2, i, s);
        defer _ = mlx.mlx_array_free(lat4);
        var view = try sl.append(i, layer, lat4, idx_rows, s);
        defer view.deinit();
        const q = try contiguousRow(q_abs, 2, i, s); // [1, H, 1, r]
        defer _ = mlx.mlx_array_free(q);
        const o = if (glm5.selectsAll(t, ix)) blk: {
            var keys = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(keys);
            try mlx.check(mlx.mlx_reshape(&keys, view.k, &[_]c_int{ 1, t, r }, 3, s));
            break :blk try glm5.latentAttendFolded(s, q, keys, null, scale);
        } else blk: {
            const qi = try contiguousRow(q_idx, 1, i, s);
            defer _ = mlx.mlx_array_free(qi);
            const wi = try contiguousRow(wts, 1, i, s);
            defer _ = mlx.mlx_array_free(wi);
            var idx_cache = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(idx_cache);
            try mlx.check(mlx.mlx_reshape(&idx_cache, view.v, &[_]c_int{ 1, t, 2 * ihd }, 3, s));
            const sel = try glm5.selectTokens(s, qi, wi, idx_cache, ix);
            defer _ = mlx.mlx_array_free(sel);
            break :blk try glm5.sparseLatentAttention(s, q, view.k, sel, scale, 64);
        };
        defer _ = mlx.mlx_array_free(o);
        rows[i] = try glm5.withDependency(o, view.v);
        built += 1;
    }
    var o_lat = mlx.mlx_array_new(); // [1, H, N, r]
    defer _ = mlx.mlx_array_free(o_lat);
    {
        const vec = mlx.mlx_vector_array_new_data(&rows, built);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&o_lat, vec, 2, s));
    }
    return dsaOut(m, o_lat, d, n, heads, hd);
}

/// The output projection of the slots' latent rows `o_lat` [1, H, N, r].
fn dsaOut(m: *const Model, o_lat: Array, d: *const trunk.Dsa, n: c_int, heads: c_int, hd: c_int) !Array {
    const s = m.s;
    const o = try headMm(m, o_lat, &d.unembed, true); // [1, H, N, hd]
    defer _ = mlx.mlx_array_free(o);
    var ot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ot);
    try mlx.check(mlx.mlx_transpose_axes(&ot, o, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, ot, &[_]c_int{ 1, n, heads * hd }, 3, s));
    return m.mm(&d.o, flat);
}

/// `dsaSlots` when batched decode kernels serve the layer: appends pooled indexer keys and latent rows for all N
/// slots, then partitions dense (`selectsAll`) slots to `latentDecode` and sparse slots to `sparseLatentDecodeSlots`.
fn dsaSlotsBatched(m: *const Model, sl: Slots, p: *const DsaProj, q_abs: Array, q_idx: Array, wts: Array, has_sparse: bool, d: *const trunk.Dsa, layer: u32, scale: f32) !Array {
    const cfg = m.c;
    const s = m.s;
    const n: c_int = @intCast(sl.len());
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ix = glm5.Indexer{ .topk = @intCast(cfg.dsa_index_topk), .kpool = @intCast(cfg.dsa_index_kpool), .heads = @intCast(cfg.dsa_index_heads), .head_dim = ihd };
    var pooled: [BATCH_ROWS_MAX / glm5.LATENT_DECODE_SLOTS + 1]Array = undefined;
    var n_pooled: usize = 0;
    defer for (pooled[0..n_pooled]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, p.idx_new, &[_]c_int{ n, 2 * ihd }, 2, s));
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_contiguous(&rows, flat, false, s));
        var prev: [BATCH_ROWS_MAX]slots_mod.View = undefined;
        var prevs: [BATCH_ROWS_MAX]Array = undefined;
        var held: usize = 0;
        defer for (prev[0..held]) |*v| v.deinit();
        for (0..sl.len()) |i| {
            if (sl.positions[i] == 0) {
                prevs[i] = rows;
                continue;
            }
            prev[held] = try sl.view(i, layer, s);
            prevs[i] = prev[held].v;
            held += 1;
        }
        n_pooled = try glm5.withPooledKeysSlots(s, rows, prevs[0..sl.len()], sl.positions, d.idx_ape, ix, &pooled);
    }
    var views: [BATCH_ROWS_MAX]slots_mod.View = undefined;
    var keys: [BATCH_ROWS_MAX]Array = undefined;
    var vs: [BATCH_ROWS_MAX]Array = undefined;
    var made: usize = 0;
    defer for (views[0..made]) |*v| v.deinit();
    for (0..sl.len()) |i| {
        const pc = pooled[i / glm5.LATENT_DECODE_SLOTS];
        const pi: c_int = @intCast(i % glm5.LATENT_DECODE_SLOTS);
        var prow = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prow);
        try mlx.check(mlx.mlx_slice(&prow, pc, &[_]c_int{ pi, 0 }, 2, &[_]c_int{ pi + 1, 2 * ihd }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var idx_rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_rows);
        try mlx.check(mlx.mlx_reshape(&idx_rows, prow, &[_]c_int{ 1, 1, 1, 2 * ihd }, 4, s));
        const lat4 = try axisView(s, p.lat4, 2, i);
        defer _ = mlx.mlx_array_free(lat4);
        views[i] = try sl.append(i, layer, lat4, idx_rows, s);
        keys[i] = views[i].k;
        vs[i] = views[i].v;
        made += 1;
    }
    const o = if (!has_sparse)
        try glm5.latentDecode(s, q_abs, keys[0..made], scale)
    else blk: {
        var dense_idx: [BATCH_ROWS_MAX]i32 = undefined;
        var sparse_idx: [BATCH_ROWS_MAX]i32 = undefined;
        var dense_keys: [BATCH_ROWS_MAX]Array = undefined;
        var sparse_keys: [BATCH_ROWS_MAX]Array = undefined;
        var sparse_vs: [BATCH_ROWS_MAX]Array = undefined;
        var sparse_pos: [BATCH_ROWS_MAX]u32 = undefined;
        var inv_perm: [BATCH_ROWS_MAX]i32 = undefined;
        var dn: usize = 0;
        var sn: usize = 0;
        for (0..made) |i| {
            if (glm5.selectsAll(@intCast(sl.positions[i] + 1), ix)) {
                dense_idx[dn] = @intCast(i);
                dense_keys[dn] = keys[i];
                dn += 1;
            } else {
                sparse_idx[sn] = @intCast(i);
                sparse_keys[sn] = keys[i];
                sparse_vs[sn] = vs[i];
                sparse_pos[sn] = sl.positions[i];
                sn += 1;
            }
        }
        if (dn == 0) {
            break :blk try glm5.sparseLatentDecodeSlots(s, q_abs, q_idx, wts, sparse_keys[0..sn], sparse_vs[0..sn], sparse_pos[0..sn], ix, scale);
        }
        for (0..dn) |j| inv_perm[@intCast(dense_idx[j])] = @intCast(j);
        for (0..sn) |j| inv_perm[@intCast(sparse_idx[j])] = @intCast(dn + j);
        const d_idx_a = mlx.mlx_array_new_data(&dense_idx, &[_]c_int{@intCast(dn)}, 1, .int32);
        defer _ = mlx.mlx_array_free(d_idx_a);
        const s_idx_a = mlx.mlx_array_new_data(&sparse_idx, &[_]c_int{@intCast(sn)}, 1, .int32);
        defer _ = mlx.mlx_array_free(s_idx_a);
        var q_d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_d);
        try mlx.check(mlx.mlx_take_axis(&q_d, q_abs, d_idx_a, 2, s));
        const o_d = try glm5.latentDecode(s, q_d, dense_keys[0..dn], scale);
        defer _ = mlx.mlx_array_free(o_d);

        var q_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_s);
        try mlx.check(mlx.mlx_take_axis(&q_s, q_abs, s_idx_a, 2, s));
        var qi_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qi_s);
        try mlx.check(mlx.mlx_take_axis(&qi_s, q_idx, s_idx_a, 1, s));
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_take_axis(&w_s, wts, s_idx_a, 1, s));
        const o_s = try glm5.sparseLatentDecodeSlots(s, q_s, qi_s, w_s, sparse_keys[0..sn], sparse_vs[0..sn], sparse_pos[0..sn], ix, scale);
        defer _ = mlx.mlx_array_free(o_s);

        const parts = [_]Array{ o_d, o_s };
        const pvec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(pvec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, pvec, 2, s));
        const inv_a = mlx.mlx_array_new_data(&inv_perm, &[_]c_int{@intCast(made)}, 1, .int32);
        defer _ = mlx.mlx_array_free(inv_a);
        var reordered = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(reordered);
        try mlx.check(mlx.mlx_take_axis(&reordered, cat, inv_a, 2, s));
        break :blk reordered;
    };
    defer _ = mlx.mlx_array_free(o);
    const o_lat = try glm5.withDependencies(o, vs[0..made]);
    defer _ = mlx.mlx_array_free(o_lat);
    return dsaOut(m, o_lat, d, n, @intCast(cfg.num_attention_heads), @intCast(cfg.dsa_head_dim));
}

/// Slot `slot`'s indexer rows for the new rows `idx_new` at `offset`: a row that completes a pool stores the pool's key
/// (`glm5.withPooledKeys`).
fn pooledIdxRows(m: *const Model, sl: Slots, slot: usize, idx_new: Array, d: *const trunk.Dsa, layer: u32, offset: usize, batch: c_int, seq_len: c_int) !Array {
    const cfg = m.c;
    const s = m.s;
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ih: c_int = @intCast(cfg.dsa_index_heads);

    var rows3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows3);
    try mlx.check(mlx.mlx_reshape(&rows3, idx_new, &[_]c_int{ batch, seq_len, 2 * ihd }, 3, s));
    const kpool: c_int = @intCast(cfg.dsa_index_kpool);
    const n_prev: c_int = @min(@as(c_int, @intCast(offset)), kpool - 1);
    var prev = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev);
    if (n_prev > 0) {
        var cached = try sl.view(slot, layer, s);
        defer cached.deinit();
        const vsh = mlx.getShape(cached.v);
        var tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_slice(&tail, cached.v, &[_]c_int{ 0, 0, vsh[2] - n_prev, 0 }, 4, &[_]c_int{ vsh[0], vsh[1], vsh[2], vsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_reshape(&prev, tail, &[_]c_int{ batch, n_prev, 2 * ihd }, 3, s));
    } else _ = mlx.mlx_array_set(&prev, rows3);
    const pooled = try glm5.withPooledKeys(s, prev, rows3, d.idx_ape, @intCast(offset), .{ .topk = @intCast(cfg.dsa_index_topk), .kpool = kpool, .heads = ih, .head_dim = ihd });
    defer _ = mlx.mlx_array_free(pooled);
    var r4 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&r4, pooled, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
    return r4;
}

/// `a` from index `from` on along `axis`, a new reference.
fn rowsFrom(a: Array, axis: usize, from: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(a);
    var lo: [4]c_int = @splat(0);
    var hi: [4]c_int = undefined;
    for (sh, 0..) |v, i| hi[i] = v;
    lo[axis] = from;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, a, &lo, sh.len, &hi, sh.len, &[_]c_int{ 1, 1, 1, 1 }, sh.len, s));
    return out;
}
