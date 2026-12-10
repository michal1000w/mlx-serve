//! Bit-plane progressive exact target verify lm_head (100% lossless greedy argmax):
//!   Pass 1a (`msv_vhead_bounds`): reads a 3-bit or 4-bit/gs64 coarse approximation of `lm_head`
//!     + per-row L2 residual norms `row_err[V]` to compute exact Cauchy-Schwarz lower/upper bounds
//!     for `M = 1..8` rows simultaneously (applying `suppress_bits` BEFORE lower-bound reduction).
//!   Pass 1b (`msv_vhead_collect`): reduces `thr[m] = max_r(lower[m, r])` and compacts all rows with
//!     `upper[m, r] >= thr[m]` into `surv_ids[m, MAX_SURV]` (flagging overflow on `> MAX_SURV` or NaN/Inf).
//!   Pass 2 (`msv_vhead_rescore`): rescores ONLY surviving rows (<0.1% of vocab) at exact full trunk
//!     precision (dense BF16/F16, affine 8-bit/gs64, or affine 6-bit/gs64), matching target BF16
//!     rounding and optional `output_multiplier`/`logit_softcap` saturation tie-breaks.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const log = @import("../../util/log.zig");
const testing = std.testing;

pub const BOUNDS_SOURCE = kernelSource("kernels/linear/vhead_bounds.metal");
pub const COLLECT_SOURCE = kernelSource("kernels/linear/vhead_collect.metal");
pub const RESCORE_SOURCE = kernelSource("kernels/linear/vhead_rescore.metal");

pub const MAX_ROWS: usize = 8;
pub const MAX_SURV: c_int = 2048;
pub const COARSE_GS: u32 = 64;
pub const MIN_VOCAB: u32 = 65536;

/// Rounding slack multiplier for `||W_r||_2 + ||W_hat_r||_2` covering BF16 cast + FP32 FMA error.
const EPS_DOT: f32 = 8.0e-4;
const ERR_SCALE: f32 = 1.002;
const ERR_BIAS: f32 = 1.0e-4;
const XNORM_SCALE: f32 = 1.001;

pub const SourceFormat = enum(u8) {
    dense_16 = 16,
    affine_8 = 8,
    affine_6 = 6,
};

pub const LazyArgmax = struct {
    /// `[M]` i32 exact argmax token IDs (valid where `overflow[m] == 0`).
    ids: mlx.mlx_array = .{},
    /// `[M]` f32 exact winning logit values.
    vals: mlx.mlx_array = .{},
    /// `[M]` u32 overflow / non-finite flags (nonzero => caller runs exact full lm_head on row `m`).
    overflow: mlx.mlx_array = .{},

    pub fn deinit(self: *LazyArgmax) void {
        if (self.ids.ctx != null) _ = mlx.mlx_array_free(self.ids);
        if (self.vals.ctx != null) _ = mlx.mlx_array_free(self.vals);
        if (self.overflow.ctx != null) _ = mlx.mlx_array_free(self.overflow);
        self.* = .{};
    }
};

pub const CachedMask = struct {
    src_ctx: ?*anyopaque = null,
    bits: mlx.mlx_array = .{},

    pub fn deinit(self: *CachedMask) void {
        if (self.bits.ctx != null) _ = mlx.mlx_array_free(self.bits);
        self.* = .{};
    }
};

pub const VheadBitplane = struct {
    /// Coarse affine approximation `[V, K*coarse_bits/32]` u32, `[V, K/64]` bf16/f16.
    q_w: mlx.mlx_array = .{},
    q_s: mlx.mlx_array = .{},
    q_b: mlx.mlx_array = .{},
    /// Exact per-row Cauchy-Schwarz error radius `[V]` f32.
    row_err: mlx.mlx_array = .{},
    /// Borrowed references to the trunk's exact `lm_head` weights (never freed by `VheadBitplane`).
    lm_w: mlx.mlx_array = .{},
    lm_s: mlx.mlx_array = .{},
    lm_b: mlx.mlx_array = .{},
    /// Zero-mask `[ceil(V/32)]` u32 used when no suppress mask is active.
    empty_suppress: mlx.mlx_array = .{},
    /// Cached bitsets for standard (`xfm.suppress_mask`) and CJK (`xfm.suppress_mask_cjk`) masks.
    cached_masks: [2]CachedMask = .{ .{}, .{} },
    /// Pre-built `[1]` u32 valid_vocab array and `[2]` f32 `{ output_multiplier, logit_softcap }`.
    params_arr: mlx.mlx_array = .{},
    xform_arr: mlx.mlx_array = .{},
    vocab: u32 = 0,
    valid_vocab: u32 = 0,
    hidden: u32 = 0,
    coarse_bits: u32 = 4,
    src_fmt: SourceFormat = .dense_16,
    round_bf16: bool = true,
    output_multiplier: f32 = 1.0,
    logit_softcap: f32 = 0.0,
    engaged_logged: bool = false,
    pipelined_ovf_count: u32 = 0,

    /// After this many overflows in pipelined AR, disable pipelined AR use so full-trunk rollbacks never repeat
    /// (speculative verify still uses VheadBitplane because overflow there only re-runs lm_head).
    pub const MAX_PIPELINED_OVF: u32 = 2;

    pub fn pipelinedArAllowed(self: *const VheadBitplane) bool {
        return self.pipelined_ovf_count < MAX_PIPELINED_OVF;
    }

    pub fn notePipelinedOverflow(self: *VheadBitplane) void {
        self.pipelined_ovf_count +|= 1;
    }

    pub fn deinit(self: *VheadBitplane) void {
        if (self.q_w.ctx != null) _ = mlx.mlx_array_free(self.q_w);
        if (self.q_s.ctx != null) _ = mlx.mlx_array_free(self.q_s);
        if (self.q_b.ctx != null) _ = mlx.mlx_array_free(self.q_b);
        if (self.row_err.ctx != null) _ = mlx.mlx_array_free(self.row_err);
        if (self.empty_suppress.ctx != null) _ = mlx.mlx_array_free(self.empty_suppress);
        for (&self.cached_masks) |*cm| cm.deinit();
        if (self.params_arr.ctx != null) _ = mlx.mlx_array_free(self.params_arr);
        if (self.xform_arr.ctx != null) _ = mlx.mlx_array_free(self.xform_arr);
        self.* = .{};
    }

    /// Build the coarse screening bank + exact per-row L2 residual norms in 32K-row GPU chunks.
    pub fn build(
        s: mlx.mlx_stream,
        lm_w: mlx.mlx_array,
        lm_s: mlx.mlx_array,
        lm_b: mlx.mlx_array,
        src_fmt: SourceFormat,
        coarse_bits: u32,
        vocab: u32,
        valid_vocab: u32,
        hidden: u32,
        round_bf16: bool,
        output_multiplier: f32,
        logit_softcap: f32,
    ) !VheadBitplane {
        if (coarse_bits != 3 and coarse_bits != 4) return error.UnsupportedVheadConfig;
        if (hidden == 0 or hidden % COARSE_GS != 0 or vocab == 0) return error.UnsupportedVheadConfig;
        if (src_fmt != .dense_16 and (lm_s.ctx == null or lm_b.ctx == null)) return error.UnsupportedVheadConfig;
        if (!(output_multiplier > 0.0) or !std.math.isFinite(output_multiplier)) return error.UnsupportedVheadConfig;
        if (logit_softcap < 0.0 or !std.math.isFinite(logit_softcap)) return error.UnsupportedVheadConfig;

        var vh: VheadBitplane = .{
            .lm_w = lm_w,
            .lm_s = lm_s,
            .lm_b = lm_b,
            .vocab = vocab,
            .valid_vocab = @min(valid_vocab, vocab),
            .hidden = hidden,
            .coarse_bits = coarse_bits,
            .src_fmt = src_fmt,
            .round_bf16 = round_bf16,
            .output_multiplier = output_multiplier,
            .logit_softcap = logit_softcap,
        };
        errdefer vh.deinit();

        const wv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(wv);
        const sv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(sv);
        const bv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(bv);
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);

        const chunk: c_int = 32768;
        const rows_c: c_int = @intCast(vocab);
        const w_cols: c_int = mlx.getShape(lm_w)[1];
        const sb_cols: c_int = if (src_fmt == .dense_16) 0 else mlx.getShape(lm_s)[1];
        const src_bits: c_int = @intFromEnum(src_fmt);

        var r0: c_int = 0;
        while (r0 < rows_c) : (r0 += chunk) {
            const r1: c_int = @min(rows_c, r0 + chunk);
            var w_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_f32);
            var w_dense = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_dense);
            if (src_fmt == .dense_16) {
                var sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, lm_w, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r1, w_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_astype(&w_f32, sl, .float32, s));
                try mlx.check(mlx.mlx_astype(&w_dense, sl, .bfloat16, s));
            } else {
                var wq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(wq);
                var sq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sq);
                var bq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bq);
                try mlx.check(mlx.mlx_slice(&wq, lm_w, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r1, w_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_slice(&sq, lm_s, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r1, sb_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_slice(&bq, lm_b, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r1, sb_cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
                // Dequantize directly to f32 so the residual error bound covers the full exact source weights.
                try mlx.check(mlx.mlx_dequantize(
                    &w_f32,
                    wq,
                    sq,
                    bq,
                    mlx.mlx_optional_int.some(@intCast(COARSE_GS)),
                    mlx.mlx_optional_int.some(src_bits),
                    "affine",
                    .{ .ctx = null },
                    mlx.mlx_optional_dtype{ .value = .float32, .has_value = true },
                    s,
                ));
                try mlx.check(mlx.mlx_astype(&w_dense, w_f32, .bfloat16, s));
            }

            // Quantize chunk to coarse_bits/gs64.
            var qres = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qres);
            try mlx.check(mlx.mlx_quantize(&qres, w_dense, mlx.mlx_optional_int.some(@intCast(COARSE_GS)), mlx.mlx_optional_int.some(@intCast(coarse_bits)), "affine", .{ .ctx = null }, s));
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            try mlx.check(mlx.mlx_vector_array_get(&cw, qres, 0));
            try mlx.check(mlx.mlx_vector_array_get(&cs, qres, 1));
            try mlx.check(mlx.mlx_vector_array_get(&cb, qres, 2));

            // Reconstruct W_hat in f32 and compute exact per-row L2 error + ||W_r||_2 + ||W_hat_r||_2.
            var w_hat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_hat);
            try mlx.check(mlx.mlx_dequantize(
                &w_hat,
                cw,
                cs,
                cb,
                mlx.mlx_optional_int.some(@intCast(COARSE_GS)),
                mlx.mlx_optional_int.some(@intCast(coarse_bits)),
                "affine",
                .{ .ctx = null },
                mlx.mlx_optional_dtype{ .value = .float32, .has_value = true },
                s,
            ));

            var diff = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(diff);
            try mlx.check(mlx.mlx_subtract(&diff, w_f32, w_hat, s));

            const e_norm = try rowL2Norm(diff, s);
            defer _ = mlx.mlx_array_free(e_norm);
            const w_norm = try rowL2Norm(w_f32, s);
            defer _ = mlx.mlx_array_free(w_norm);
            const wh_norm = try rowL2Norm(w_hat, s);
            defer _ = mlx.mlx_array_free(wh_norm);

            // row_err = e_norm * ERR_SCALE + EPS_DOT * (w_norm + wh_norm) + ERR_BIAS
            const s_scale = mlx.mlx_array_new_float(ERR_SCALE);
            defer _ = mlx.mlx_array_free(s_scale);
            const s_eps = mlx.mlx_array_new_float(EPS_DOT);
            defer _ = mlx.mlx_array_free(s_eps);
            const s_bias = mlx.mlx_array_new_float(ERR_BIAS);
            defer _ = mlx.mlx_array_free(s_bias);

            var t0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(t0);
            try mlx.check(mlx.mlx_multiply(&t0, e_norm, s_scale, s));
            var norm_sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(norm_sum);
            try mlx.check(mlx.mlx_add(&norm_sum, w_norm, wh_norm, s));
            var t1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(t1);
            try mlx.check(mlx.mlx_multiply(&t1, norm_sum, s_eps, s));
            var t01 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(t01);
            try mlx.check(mlx.mlx_add(&t01, t0, t1, s));
            var err_chunk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(err_chunk);
            try mlx.check(mlx.mlx_add(&err_chunk, t01, s_bias, s));

            const eval_c = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ cw, cs, cb, err_chunk }, 4);
            defer _ = mlx.mlx_vector_array_free(eval_c);
            try mlx.check(mlx.mlx_eval(eval_c));

            _ = mlx.mlx_vector_array_append_value(wv, cw);
            _ = mlx.mlx_vector_array_append_value(sv, cs);
            _ = mlx.mlx_vector_array_append_value(bv, cb);
            _ = mlx.mlx_vector_array_append_value(ev, err_chunk);
        }

        vh.q_w = mlx.mlx_array_new();
        vh.q_s = mlx.mlx_array_new();
        vh.q_b = mlx.mlx_array_new();
        vh.row_err = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&vh.q_w, wv, 0, s));
        try mlx.check(mlx.mlx_concatenate_axis(&vh.q_s, sv, 0, s));
        try mlx.check(mlx.mlx_concatenate_axis(&vh.q_b, bv, 0, s));
        try mlx.check(mlx.mlx_concatenate_axis(&vh.row_err, ev, 0, s));

        const n_words: c_int = @intCast((vocab + 31) / 32);
        vh.empty_suppress = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&vh.empty_suppress, &[_]c_int{n_words}, 1, .uint32, s));

        const p_val: u32 = vh.valid_vocab;
        vh.params_arr = mlx.mlx_array_new_data(@ptrCast(&p_val), &[_]c_int{1}, 1, .uint32);
        const xf_vals = [_]f32{ output_multiplier, logit_softcap };
        vh.xform_arr = mlx.mlx_array_new_data(@ptrCast(&xf_vals), &[_]c_int{2}, 1, .float32);

        const eval_all = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ vh.q_w, vh.q_s, vh.q_b, vh.row_err, vh.empty_suppress, vh.params_arr, vh.xform_arr }, 7);
        defer _ = mlx.mlx_vector_array_free(eval_all);
        try mlx.check(mlx.mlx_eval(eval_all));

        const coarse_mb = @as(f64, @floatFromInt(
            @as(u64, mlx.mlx_array_size(vh.q_w)) * mlx.mlx_array_itemsize(vh.q_w) +
                @as(u64, mlx.mlx_array_size(vh.q_s)) * mlx.mlx_array_itemsize(vh.q_s) +
                @as(u64, mlx.mlx_array_size(vh.q_b)) * mlx.mlx_array_itemsize(vh.q_b) +
                @as(u64, mlx.mlx_array_size(vh.row_err)) * 4,
        )) / (1024.0 * 1024.0);
        log.info("[vhead] exact progressive {d}-bit screen built over {d}-bit lm_head ({d}x{d}, {d:.1} MB)\n", .{
            coarse_bits, @intFromEnum(src_fmt), vocab, hidden, coarse_mb,
        });
        return vh;
    }

    /// Pack a `[V]` bool suppress mask into `[ceil(V/32)]` u32 bitset (cached across ticks by handle).
    pub fn resolveSuppressBits(self: *VheadBitplane, suppress_mask: ?mlx.mlx_array) !?mlx.mlx_array {
        const mask = suppress_mask orelse return self.empty_suppress;
        if (mask.ctx == null) return self.empty_suppress;
        for (&self.cached_masks) |*cm| {
            if (cm.src_ctx == mask.ctx and cm.bits.ctx != null) return cm.bits;
        }
        if (mlx.mlx_array_size(mask) < self.vocab or mlx.mlx_array_dtype(mask) != .bool_) return null;
        try mlx.check(mlx.mlx_array_eval(mask));
        const flags = mlx.mlx_array_data_bool(mask) orelse return null;
        const n_words: usize = (self.vocab + 31) / 32;
        const buf = try std.heap.page_allocator.alloc(u32, n_words);
        defer std.heap.page_allocator.free(buf);
        @memset(buf, 0);
        for (0..self.vocab) |i| {
            if (flags[i]) buf[i >> 5] |= (@as(u32, 1) << @intCast(i & 31));
        }
        const sh = [_]c_int{@intCast(n_words)};
        const arr = mlx.mlx_array_new_data(@ptrCast(buf.ptr), &sh, 1, .uint32);
        errdefer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        // Cache in first free slot (overwrite slot 1 if both occupied).
        const slot: usize = if (self.cached_masks[0].bits.ctx == null) 0 else 1;
        self.cached_masks[slot].deinit();
        self.cached_masks[slot] = .{ .src_ctx = mask.ctx, .bits = arr };
        return arr;
    }

    /// Zero-sync lazy exact argmax over `x` (`[M, K]` or `[1, M, K]` or `[M, 1, K]`, `1 <= M <= 8`).
    /// Caller evaluates `(res.ids, res.overflow)` at its existing sync point and falls back to full
    /// `lm_head` only for rows where `overflow[m] != 0`.
    pub fn argmaxLazy(
        self: *VheadBitplane,
        x_in: mlx.mlx_array,
        suppress_mask: ?mlx.mlx_array,
        s: mlx.mlx_stream,
    ) !?LazyArgmax {
        if (!mlx.streamIsGpu(s)) return null;
        const xsh = mlx.getShape(x_in);
        if (xsh.len < 2 or xsh[xsh.len - 1] != @as(c_int, @intCast(self.hidden))) return null;
        var m_u: usize = 1;
        for (xsh[0 .. xsh.len - 1]) |d| m_u *= @intCast(d);
        if (m_u == 0 or m_u > MAX_ROWS) return null;

        const sup_bits = (try self.resolveSuppressBits(suppress_mask)) orelse return null;

        var x2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2d);
        const target_dt = mlx.mlx_array_dtype(self.q_s);
        if (mlx.mlx_array_dtype(x_in) != target_dt) {
            var x_cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_cast);
            try mlx.check(mlx.mlx_astype(&x_cast, x_in, target_dt, s));
            try mlx.check(mlx.mlx_reshape(&x2d, x_cast, &[_]c_int{ @intCast(m_u), @intCast(self.hidden) }, 2, s));
        } else {
            try mlx.check(mlx.mlx_reshape(&x2d, x_in, &[_]c_int{ @intCast(m_u), @intCast(self.hidden) }, 2, s));
        }

        // x_norm[m] = ||x_m||_2 * XNORM_SCALE (f32).
        var x_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_f32);
        try mlx.check(mlx.mlx_astype(&x_f32, x2d, .float32, s));
        const xn_raw = try rowL2Norm(x_f32, s);
        defer _ = mlx.mlx_array_free(xn_raw);
        const xn_sc = mlx.mlx_array_new_float(XNORM_SCALE);
        defer _ = mlx.mlx_array_free(xn_sc);
        var x_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_norm);
        try mlx.check(mlx.mlx_multiply(&x_norm, xn_raw, xn_sc, s));

        const st1a = try boundsApply(
            x2d,
            x_norm,
            self.q_w,
            self.q_s,
            self.q_b,
            self.row_err,
            sup_bits,
            self.params_arr,
            self.xform_arr,
            m_u,
            self.vocab,
            self.hidden,
            self.coarse_bits,
            self.round_bf16,
            s,
        );
        defer _ = mlx.mlx_array_free(st1a.upper);
        defer _ = mlx.mlx_array_free(st1a.tg_max_lower);
        defer _ = mlx.mlx_array_free(st1a.tg_ovf);

        const st1b = try collectApply(st1a.upper, st1a.tg_max_lower, st1a.tg_ovf, m_u, s);
        defer _ = mlx.mlx_array_free(st1b.surv_ids);
        defer _ = mlx.mlx_array_free(st1b.surv_cnt);
        defer _ = mlx.mlx_array_free(st1b.overflow);

        const lm_s_in = if (self.src_fmt == .dense_16) self.q_s else self.lm_s;
        const lm_b_in = if (self.src_fmt == .dense_16) self.q_b else self.lm_b;
        const out = try rescoreApply(
            x2d,
            self.lm_w,
            lm_s_in,
            lm_b_in,
            st1b.surv_ids,
            st1b.surv_cnt,
            st1b.overflow,
            self.xform_arr,
            m_u,
            self.hidden,
            self.src_fmt,
            self.round_bf16,
            s,
        );
        if (!self.engaged_logged) {
            self.engaged_logged = true;
            log.info("[vhead] exact progressive {d}-bit -> {d}-bit lm_head engaged (M={d}, V={d})\n", .{
                self.coarse_bits, @intFromEnum(self.src_fmt), m_u, self.vocab,
            });
        }
        return out;
    }
};

fn rowL2Norm(mat_f32: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_square(&sq, mat_f32, s));
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum_axis(&sum, sq, 1, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sqrt(&out, sum, s));
    return out;
}

// ── Metal kernel wrappers ──

const BoundsOut = struct { upper: mlx.mlx_array, tg_max_lower: mlx.mlx_array, tg_ovf: mlx.mlx_array };
const CollectOut = struct { surv_ids: mlx.mlx_array, surv_cnt: mlx.mlx_array, overflow: mlx.mlx_array };

var bounds_kernel: ?mlx.mlx_fast_metal_kernel = null;
var collect_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rescore_kernel: ?mlx.mlx_fast_metal_kernel = null;

const BoundsKey = struct { m: u32, v: u32, k: u32, bits: u32, round_bf16: u8, dt: mlx.mlx_dtype };
const CollectKey = struct { m: u32 };
const RescoreKey = struct { m: u32, k: u32, src_bits: u8, round_bf16: u8, dt: mlx.mlx_dtype };

var bounds_cfgs: std.AutoHashMapUnmanaged(BoundsKey, mlx.mlx_fast_metal_kernel_config) = .{};
var collect_cfgs: std.AutoHashMapUnmanaged(CollectKey, mlx.mlx_fast_metal_kernel_config) = .{};
var rescore_cfgs: std.AutoHashMapUnmanaged(RescoreKey, mlx.mlx_fast_metal_kernel_config) = .{};

pub fn boundsApply(
    x: mlx.mlx_array,
    x_norm: mlx.mlx_array,
    q_w: mlx.mlx_array,
    q_s: mlx.mlx_array,
    q_b: mlx.mlx_array,
    row_err: mlx.mlx_array,
    suppress_bits: mlx.mlx_array,
    params: mlx.mlx_array,
    xform: mlx.mlx_array,
    m: usize,
    v: u32,
    k: u32,
    bits: u32,
    round_bf16: bool,
    s: mlx.mlx_stream,
) !BoundsOut {
    if (m == 0 or m > MAX_ROWS) return error.UnsupportedVheadConfig;
    if (bounds_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "x_norm", "q_w", "q_s", "q_b", "row_err", "suppress_bits", "params", "xform" };
        const outs = [_][*:0]const u8{ "upper", "tg_max_lower", "tg_ovf" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_vhead_bounds", iv, ov, BOUNDS_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        bounds_kernel = kern;
    }
    const dt = mlx.mlx_array_dtype(x);
    const num_tgs: c_int = @intCast((v + 3) / 4);
    const key: BoundsKey = .{
        .m = @intCast(m),
        .v = v,
        .k = k,
        .bits = bits,
        .round_bf16 = @intFromBool(round_bf16),
        .dt = dt,
    };
    const cfg = bounds_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @intCast(m), @intCast(v) }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @intCast(m), num_tgs }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @intCast(m), num_tgs }, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_tgs * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M", @intCast(m)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", @intCast(k)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUND_BF16", @intFromBool(round_bf16)));
        try bounds_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ x, x_norm, q_w, q_s, q_b, row_err, suppress_bits, params, xform };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, bounds_kernel.?, iv, cfg, s));
    var r: BoundsOut = .{ .upper = mlx.mlx_array_new(), .tg_max_lower = mlx.mlx_array_new(), .tg_ovf = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(r.upper);
        _ = mlx.mlx_array_free(r.tg_max_lower);
        _ = mlx.mlx_array_free(r.tg_ovf);
    }
    try mlx.check(mlx.mlx_vector_array_get(&r.upper, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&r.tg_max_lower, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&r.tg_ovf, outs, 2));
    return r;
}

pub fn collectApply(
    upper: mlx.mlx_array,
    tg_max_lower: mlx.mlx_array,
    tg_ovf: mlx.mlx_array,
    m: usize,
    s: mlx.mlx_stream,
) !CollectOut {
    if (collect_kernel == null) {
        const ins = [_][*:0]const u8{ "upper", "tg_max_lower", "tg_ovf" };
        const outs = [_][*:0]const u8{ "surv_ids", "surv_cnt", "overflow" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_vhead_collect", iv, ov, COLLECT_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        collect_kernel = kern;
    }
    const key: CollectKey = .{ .m = @intCast(m) };
    const cfg = collect_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ @intCast(m), MAX_SURV }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(m)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(m)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @as(c_int, @intCast(m)) * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try collect_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ upper, tg_max_lower, tg_ovf };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, collect_kernel.?, iv, cfg, s));
    var r: CollectOut = .{ .surv_ids = mlx.mlx_array_new(), .surv_cnt = mlx.mlx_array_new(), .overflow = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(r.surv_ids);
        _ = mlx.mlx_array_free(r.surv_cnt);
        _ = mlx.mlx_array_free(r.overflow);
    }
    try mlx.check(mlx.mlx_vector_array_get(&r.surv_ids, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&r.surv_cnt, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&r.overflow, outs, 2));
    return r;
}

pub fn rescoreApply(
    x: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    lm_s: mlx.mlx_array,
    lm_b: mlx.mlx_array,
    surv_ids: mlx.mlx_array,
    surv_cnt: mlx.mlx_array,
    overflow_in: mlx.mlx_array,
    xform: mlx.mlx_array,
    m: usize,
    k: u32,
    src_fmt: SourceFormat,
    round_bf16: bool,
    s: mlx.mlx_stream,
) !LazyArgmax {
    if (rescore_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "lm_w", "lm_s", "lm_b", "surv_ids", "surv_cnt", "overflow_in", "xform" };
        const outs = [_][*:0]const u8{ "out_ids", "out_vals", "overflow_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_vhead_rescore", iv, ov, RESCORE_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        rescore_kernel = kern;
    }
    const dt = mlx.mlx_array_dtype(x);
    const key: RescoreKey = .{
        .m = @intCast(m),
        .k = k,
        .src_bits = @intFromEnum(src_fmt),
        .round_bf16 = @intFromBool(round_bf16),
        .dt = dt,
    };
    const cfg = rescore_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(m)}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(m)}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{@intCast(m)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @as(c_int, @intCast(m)) * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SRC_BITS", @intFromEnum(src_fmt)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", @intCast(k)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUND_BF16", @intFromBool(round_bf16)));
        try rescore_cfgs.put(std.heap.page_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ x, lm_w, lm_s, lm_b, surv_ids, surv_cnt, overflow_in, xform };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, rescore_kernel.?, iv, cfg, s));
    var r: LazyArgmax = .{ .ids = mlx.mlx_array_new(), .vals = mlx.mlx_array_new(), .overflow = mlx.mlx_array_new() };
    errdefer r.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&r.ids, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&r.vals, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&r.overflow, outs, 2));
    return r;
}

// ── Tests ──

test "VheadBitplane: bit-exact argmax parity across dense BF16, affine 8-bit, affine 6-bit, softcap ties, suppress, overflow, and NaN" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const V: u32 = 4096;
    const VALID_V: u32 = 4080;
    const K: u32 = 256;
    const M: usize = 4;

    var prng = std.Random.DefaultPrng.init(0x7EAD_B175);
    const rng = prng.random();
    const w_host = try testing.allocator.alloc(f32, V * K);
    defer testing.allocator.free(w_host);
    for (w_host) |*v| v.* = rng.floatNorm(f32) * 0.04;

    // Make row 1000 a suppressed giant logit, row 4090 an OOB padding giant logit,
    // rows 77 and 200 tight competitors, rows 500 and 501 saturated softcap tie.
    for (0..K) |k| {
        w_host[1000 * K + k] = 1.0;
        w_host[4090 * K + k] = 1.5;
        w_host[77 * K + k] = 0.25;
        w_host[200 * K + k] = 0.249;
        w_host[500 * K + k] = 4.0;
        w_host[501 * K + k] = 4.2;
    }

    const w_f32 = mlx.mlx_array_new_data(@ptrCast(w_host.ptr), &[_]c_int{ V, K }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32);
    var w_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf16);
    try mlx.check(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(w_bf16));

    // Build suppress mask masking row 1000.
    const sup_host = try testing.allocator.alloc(bool, V);
    defer testing.allocator.free(sup_host);
    @memset(sup_host, false);
    sup_host[1000] = true;
    const sup_arr = mlx.mlx_array_new_data(@ptrCast(sup_host.ptr), &[_]c_int{V}, 1, .bool_);
    defer _ = mlx.mlx_array_free(sup_arr);

    // 4 test activation rows:
    // row 0: aligned with row 77/200 (tests tight gap + suppressed 1000 + padding 4090 ignored)
    // row 1: huge positive vector (tests Muse-Spark softcap=20.0 saturation tie: 500 < 501 wins!)
    // row 2: random normal
    // row 3: NaN element (must set overflow[3] == 1!)
    var x_host: [M * K]f32 = undefined;
    for (0..K) |k| {
        x_host[0 * K + k] = 0.2 + rng.floatNorm(f32) * 0.05;
        x_host[1 * K + k] = 3.0;
        x_host[2 * K + k] = rng.floatNorm(f32) * 0.5;
        x_host[3 * K + k] = 0.1;
    }
    x_host[3 * K + 7] = std.math.nan(f32);
    const x_f32 = mlx.mlx_array_new_data(@ptrCast(&x_host), &[_]c_int{ M, K }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    // 1. Dense BF16 + Muse-Spark softcap=20.0, mult=0.17677 (4-bit coarse).
    {
        var vh = try VheadBitplane.build(s, w_bf16, .{}, .{}, .dense_16, 4, V, VALID_V, K, true, 0.17677, 20.0);
        defer vh.deinit();
        var got = (try vh.argmaxLazy(x_bf16, sup_arr, s)).?;
        defer got.deinit();
        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ got.ids, got.overflow }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        const ids = mlx.mlx_array_data_int32(got.ids).?[0..M];
        const ovf = mlx.mlx_array_data_uint32(got.overflow).?[0..M];
        try testing.expectEqual(@as(u32, 0), ovf[0]);
        try testing.expectEqual(@as(u32, 0), ovf[1]);
        try testing.expectEqual(@as(u32, 0), ovf[2]);
        try testing.expectEqual(@as(u32, 1), ovf[3]); // NaN row MUST overflow!

        // Compute exact reference via full matmul + BF16 round + mult + softcap + suppress + valid_vocab.
        var w_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_transpose(&w_t, w_bf16, s));
        var ref_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_raw);
        try mlx.check(mlx.mlx_matmul(&ref_raw, x_bf16, w_t, s));
        var ref_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_f32);
        try mlx.check(mlx.mlx_astype(&ref_f32, ref_raw, .float32, s));
        try mlx.check(mlx.mlx_array_eval(ref_f32));
        const rdata = mlx.mlx_array_data_float32(ref_f32).?;
        for (0..3) |m| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: i32 = 0;
            for (0..VALID_V) |r| {
                if (sup_host[r]) continue;
                const v_sc = 20.0 * std.math.tanh((rdata[m * V + r] * 0.17677) / 20.0);
                if (v_sc > best_v) {
                    best_v = v_sc;
                    best_i = @intCast(r);
                }
            }
            try testing.expectEqual(best_i, ids[m]);
        }
        // Row 1 must pick 500 (lowest ID among saturated 20.0f ties 500 & 501)!
        try testing.expectEqual(@as(i32, 500), ids[1]);
    }

    // 2. Affine 8-bit/gs64 (4-bit coarse) and Affine 6-bit/gs64 (3-bit coarse) parity.
    for ([_]struct { fmt: SourceFormat, sb: c_int, cb: u32 }{
        .{ .fmt = .affine_8, .sb = 8, .cb = 4 },
        .{ .fmt = .affine_6, .sb = 6, .cb = 3 },
    }) |arm| {
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, w_bf16, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(arm.sb), "affine", .{ .ctx = null }, s));
        var lw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lw);
        var ls = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ls);
        var lb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lb);
        try mlx.check(mlx.mlx_vector_array_get(&lw, qv, 0));
        try mlx.check(mlx.mlx_vector_array_get(&ls, qv, 1));
        try mlx.check(mlx.mlx_vector_array_get(&lb, qv, 2));
        try mlx.check(mlx.mlx_eval(qv));

        var vh = try VheadBitplane.build(s, lw, ls, lb, arm.fmt, arm.cb, V, VALID_V, K, true, 1.0, 0.0);
        defer vh.deinit();
        var got = (try vh.argmaxLazy(x_bf16, sup_arr, s)).?;
        defer got.deinit();
        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ got.ids, got.overflow }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        const ids = mlx.mlx_array_data_int32(got.ids).?[0..M];
        const ovf = mlx.mlx_array_data_uint32(got.overflow).?[0..M];
        try testing.expectEqual(@as(u32, 1), ovf[3]);

        var ref_q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_q);
        try mlx.check(mlx.mlx_quantized_matmul(&ref_q, x_bf16, lw, ls, lb, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(arm.sb), "affine", s));
        var ref_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_f32);
        try mlx.check(mlx.mlx_astype(&ref_f32, ref_q, .float32, s));
        try mlx.check(mlx.mlx_array_eval(ref_f32));
        const rdata = mlx.mlx_array_data_float32(ref_f32).?;
        for (0..3) |m| {
            try testing.expectEqual(@as(u32, 0), ovf[m]);
            var best_v: f32 = -std.math.inf(f32);
            var best_i: i32 = 0;
            for (0..VALID_V) |r| {
                if (sup_host[r]) continue;
                if (rdata[m * V + r] > best_v) {
                    best_v = rdata[m * V + r];
                    best_i = @intCast(r);
                }
            }
            try testing.expectEqual(best_i, ids[m]);
        }
    }

    // 3. Adversarial all-equal rows (> MAX_SURV survivors) MUST set overflow == 1!
    {
        var w_zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_zero);
        try mlx.check(mlx.mlx_zeros(&w_zero, &[_]c_int{ V, K }, 2, .bfloat16, s));
        var vh = try VheadBitplane.build(s, w_zero, .{}, .{}, .dense_16, 4, V, V, K, true, 1.0, 0.0);
        defer vh.deinit();
        var got = (try vh.argmaxLazy(x_bf16, null, s)).?;
        defer got.deinit();
        try mlx.check(mlx.mlx_array_eval(got.overflow));
        try testing.expectEqual(@as(u32, 1), mlx.mlx_array_data_uint32(got.overflow).?[0]);
    }
}

test "VheadBitplane: pipelined AR overflow breaker disables after MAX_PIPELINED_OVF" {
    var vh: VheadBitplane = .{};
    try testing.expect(vh.pipelinedArAllowed());
    vh.notePipelinedOverflow();
    try testing.expect(vh.pipelinedArAllowed());
    vh.notePipelinedOverflow();
    try testing.expect(!vh.pipelinedArAllowed());
    vh.pipelined_ovf_count = std.math.maxInt(u32);
    vh.notePipelinedOverflow();
    try testing.expect(!vh.pipelinedArAllowed());
}
