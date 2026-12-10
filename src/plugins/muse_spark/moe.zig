//! Muse Spark Latent MoE block (256 experts, top-8, 4096 -> 4096 -> 4096, 3-bit affine g64).
//! - Path A (M == 1): register-direct affine gate+up+PreciseSwiGLU + down (1-expert bindViews) -> SLC -> post_expert_norm_combine.
//! - Path B (M >= 2, affine served by rows_fused): route pack (moeRoutePackOrder for M >= 32, argsort+inverse for 2..31) ->
//!   coalesced rows_qmv / rows_fused (1-expert bindViews, exact FP32 PreciseSwiGLU) -> indexed post_expert_norm_combine (zero unsort copy).
//! - Path C (dense fixtures / non-affine / CPU): gatherExpertMm / gather_mm + PreciseSwiGLU + post_expert_norm_combine.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const device = @import("../../mlx/device.zig");
const bases = @import("../../sdk/bases/bases.zig");
const moe_affine4 = @import("../../sdk/blocks/moe/moe_affine4.zig");
const rows_fused = @import("../../sdk/blocks/moe/rows_fused.zig");
const verify_kernels = @import("../../sdk/blocks/moe/verify_kernels.zig");
const experts_mod = @import("../../sdk/blocks/moe/experts.zig");
const kernels = @import("kernels.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = bases.blocks.linear.Linear;
const Bank = bases.blocks.moe.Bank;

pub const LayerMoe = struct {
    /// Router weight kept UNTRANSPOSED `[E, H]` F32 so `x @ W.T` takes MLX's fast `gemv` at M=1.
    gate_w: Array,
    gate_bias: Array,
    pre_proj: Linear,
    pre_norm: Array,
    gate_bank: Bank,
    up_bank: Bank,
    down_bank: Bank,
    /// Optional 1-expert Metal binding views so 5.6 GB expert banks do not force per-layer CB commits.
    views: ?moe_affine4.Views = null,
    post_expert_norm: Array,
    post_proj: Linear,
    num_experts: u32,
    top_k: u32,
    moe_hidden: u32,
    moe_inter: u32,
    router_multiplier: f32,
    route_scale: f32,
    rms_norm_eps: f32,
    post_norm_eps: f32,
};

const ROUTER_SCORE_EPS: f32 = 1e-15;

pub fn forward(m: *const LayerMoe, parent: *Graph, ffn_in: Array) !Array {
    var sc = parent.scope();
    defer sc.deinit();
    const g = &sc;
    const s = g.s;
    const sh = ops.shape(ffn_in);
    const b_dim = sh[0];
    const s_dim = sh[1];
    const h_dim = sh[2];
    const n_toks = b_dim * s_dim;
    const flat_in = try g.reshape(ffn_in, &.{ n_toks, h_dim });

    // 1. Router: F32 matmul against UNTRANSPOSED [E, H] via zero-copy transpose view.
    const in_f32 = try g.astype(flat_in, .float32);
    const gw_t = try g.transpose(m.gate_w, &.{ 1, 0 });
    const logits = try g.matmul(in_f32, gw_t);

    const routed = if (try kernels.expertRouting(s, logits, m.gate_bias, @intCast(m.top_k), m.router_multiplier, ROUTER_SCORE_EPS, m.route_scale)) |rw| blk: {
        var r1 = rw[1];
        errdefer if (r1.ctx != null) {
            _ = mlx.mlx_array_free(r1);
        };
        const a0 = try g.adopt(rw[0]);
        const r1_in = r1;
        r1 = .{ .ctx = null };
        const a1 = try g.adopt(r1_in);
        break :blk [2]Array{ a0, a1 };
    } else try kernels.expertRoutingFallback(g, logits, m.gate_bias, @intCast(m.top_k), m.router_multiplier, ROUTER_SCORE_EPS, m.route_scale);
    const inds = routed[0]; // [N, K] u32
    const weights = routed[1]; // [N, K] f32

    // 2. Pre-expert bottleneck: 8192 -> 4096 + RMSNorm.
    const pre_out = try m.pre_proj.forward(g, flat_in);
    const moe_in = try g.rmsNorm(pre_out, m.pre_norm, m.rms_norm_eps);

    // 3. Experts + post_expert_norm_combine -> [N, moe_hidden].
    const combined = try runExperts(m, g, moe_in, inds, weights, n_toks);

    // 4. Post-expert up-projection: 4096 -> 8192.
    const post_flat = try m.post_proj.forward(g, combined);
    return parent.keep(try g.reshape(post_flat, &.{ b_dim, s_dim, h_dim }));
}

pub const MoePlan = enum { direct, qmv4, mma8, mma16 };

/// Selects the optimal affine MoE dispatch for `(n_toks, top_k, num_e, k_dim)` on non-NAX Apple Silicon:
/// - `direct`: M == 1, or ultra-sparse 2..4 rows where almost every route hits a unique expert (zero sort/tile/unsort).
/// - `qmv4`: narrow shapes (`k_dim < 2048`) with sparse routes (`<= 192` and `<= E/2`).
/// - `mma16`: verify / small-batch (`M <= 16`) and dense prefill (`M > 256`).
/// - `mma8`: moderate multi-agent batches (`16 < M <= 256`) where `MAX_TM = 1` halves register/Ps pressure.
pub fn selectMoePlan(n_toks: c_int, top_k: c_int, num_e: usize, k_dim: c_int, qmv_ok: bool) MoePlan {
    const routes: usize = @intCast(n_toks * top_k);
    if (n_toks == 1 or (n_toks <= 4 and num_e >= 128 and routes * 4 <= num_e)) return .direct;
    if (qmv_ok and k_dim < 2048 and routes <= 192 and routes * 2 <= num_e) return .qmv4;
    if (n_toks > 16 and n_toks <= 256) return .mma8;
    return .mma16;
}

fn runExperts(m: *const LayerMoe, g: *Graph, moe_in: Array, inds: Array, weights: Array, n_toks: c_int) !Array {
    const s = g.s;
    const dt = ops.dtype(moe_in);
    const top_k: c_int = @intCast(m.top_k);
    const num_e: usize = @intCast(m.num_experts);
    const k_dim: c_int = @intCast(m.moe_hidden);
    const n_dim: c_int = @intCast(m.moe_inter);
    const bits = m.gate_bank.qp.bits;
    const gs = m.gate_bank.qp.group_size;
    const affine_uniform = m.gate_bank.s.ctx != null and m.up_bank.s.ctx != null and m.down_bank.s.ctx != null and
        m.gate_bank.b.ctx != null and m.up_bank.b.ctx != null and m.down_bank.b.ctx != null and
        m.gate_bank.qp.mode == .affine and m.up_bank.qp.mode == .affine and m.down_bank.qp.mode == .affine and
        m.up_bank.qp.bits == bits and m.down_bank.qp.bits == bits and
        m.up_bank.qp.group_size == gs and m.down_bank.qp.group_size == gs;

    const qmv_ok = rows_fused.qmvServes(bits, gs, @intCast(n_dim), @intCast(k_dim), num_e) and
        rows_fused.qmvServes(bits, gs, @intCast(k_dim), @intCast(n_dim), num_e);
    const plan = selectMoePlan(n_toks, top_k, num_e, k_dim, qmv_ok);

    // Path A: Register-direct affine decode kernels (M == 1 or ultra-sparse 2..4 rows, zero sort/tile overhead).
    if (plan == .direct and affine_uniform and kernels.moeDecodeServes(dt, bits, gs, k_dim, n_dim) and kernels.moeDecodeServes(dt, bits, gs, n_dim, k_dim)) {
        const gw = if (m.views) |v| v.gate else moe_affine4.Bank{ .w = m.gate_bank.w, .s = m.gate_bank.s, .b = m.gate_bank.b };
        const uw = if (m.views) |v| v.up else moe_affine4.Bank{ .w = m.up_bank.w, .s = m.up_bank.s, .b = m.up_bank.b };
        const dw = if (m.views) |v| v.down else moe_affine4.Bank{ .w = m.down_bank.w, .s = m.down_bank.s, .b = m.down_bank.b };
        if (try kernels.moeDecodeGateUp(s, moe_in, gw.w, gw.s, gw.b, uw.w, uw.s, uw.b, inds, k_dim, n_dim, bits, gs, top_k, n_toks)) |act_raw| {
            const act = try g.adopt(act_raw);
            if (try kernels.moeDecodeDown(s, act, dw.w, dw.s, dw.b, inds, n_dim, k_dim, bits, gs, top_k, n_toks)) |dn_raw| {
                const dn = try g.adopt(dn_raw);
                if (try kernels.postExpertNormCombine(s, dn, weights, m.post_expert_norm, null, n_toks, top_k, k_dim, m.post_norm_eps)) |comb| {
                    return g.adopt(comb);
                }
                return kernels.postExpertNormCombineFallback(g, dn, weights, m.post_expert_norm, n_toks, top_k, k_dim, m.post_norm_eps);
            }
        }
    }

    // Path B: M >= 2 sorted coalesced affine MoE via rows_fused (non-NAX Apple Silicon).
    if (n_toks >= 2 and affine_uniform and mlx.streamIsGpu(s) and !mlx.cudaAvailable() and !device.naxAvailable() and
        rows_fused.serves(bits, gs, @intCast(n_dim), @intCast(k_dim), num_e) and
        rows_fused.serves(bits, gs, @intCast(k_dim), @intCast(n_dim), num_e))
    {
        const packed_routes = try packRoutes(g, inds, n_toks, top_k, num_e);
        const use_qmv = plan == .qmv4;
        const base_bm: c_int = switch (plan) {
            .qmv4 => rows_fused.QMV_BM,
            .mma8 => 8,
            .direct, .mma16 => rows_fused.TILE_BM,
        };
        // 3-bit 4096x4096 latent MoE avoids register spill with tn=2 and promotes to BM=32 at avg>=32.
        const wide = if (use_qmv)
            rows_fused.WidePlan{ .bm = rows_fused.QMV_BM }
        else
            rows_fused.selectWideTile(@intCast(n_toks * top_k), num_e, @intCast(k_dim), @intCast(n_dim), @intCast(k_dim), base_bm, 2);
        var tiles = try rows_fused.buildTiles(s, packed_routes.eid, num_e, wide.bm);
        defer tiles.deinit();

        const g_bank: rows_fused.Bank = .{
            .w = m.gate_bank.w,
            .s = m.gate_bank.s,
            .b = m.gate_bank.b,
            .bits = bits,
            .gs = gs,
            .v_w = if (m.views) |v| v.gate.w else .{},
            .v_s = if (m.views) |v| v.gate.s else .{},
            .v_b = if (m.views) |v| v.gate.b else .{},
        };
        const u_bank: rows_fused.Bank = .{
            .w = m.up_bank.w,
            .s = m.up_bank.s,
            .b = m.up_bank.b,
            .bits = bits,
            .gs = gs,
            .v_w = if (m.views) |v| v.up.w else .{},
            .v_s = if (m.views) |v| v.up.s else .{},
            .v_b = if (m.views) |v| v.up.b else .{},
        };
        const d_bank: rows_fused.Bank = .{
            .w = m.down_bank.w,
            .s = m.down_bank.s,
            .b = m.down_bank.b,
            .bits = bits,
            .gs = gs,
            .v_w = if (m.views) |v| v.down.w else .{},
            .v_s = if (m.views) |v| v.down.s else .{},
            .v_b = if (m.views) |v| v.down.b else .{},
        };

        const act_opt = if (use_qmv)
            try rows_fused.qmvGateUp(s, moe_in, g_bank, u_bank, packed_routes.xrow, tiles, .{})
        else
            try rows_fused.fusedGateUp(s, moe_in, g_bank, u_bank, packed_routes.xrow, tiles, .{ .wk = wide.wk, .wm = wide.wm, .wn = wide.wn, .tn = wide.tn });
        if (act_opt) |act_raw| {
            const act = try g.adopt(act_raw);
            const dn_opt = if (use_qmv)
                try rows_fused.qmvDown(s, act, d_bank, tiles)
            else
                try rows_fused.fusedDownOpts(s, act, d_bank, tiles, .{ .wk = wide.wk, .wm = wide.wm, .wn = wide.wn, .tn = wide.tn });
            if (dn_opt) |dn_raw| {
                const dn_sorted = try g.adopt(dn_raw);
                if (try kernels.postExpertNormCombine(s, dn_sorted, weights, m.post_expert_norm, packed_routes.inverse, n_toks, top_k, k_dim, m.post_norm_eps)) |comb| {
                    return g.adopt(comb);
                }
                const dn_unsorted = try g.take(dn_sorted, packed_routes.inverse, 0);
                return kernels.postExpertNormCombineFallback(g, dn_unsorted, weights, m.post_expert_norm, n_toks, top_k, k_dim, m.post_norm_eps);
            }
        }
    }

    // Path C: Dense / non-affine / NAX / small-fixture fallback.
    const flat_inds = try g.reshape(inds, &.{n_toks * top_k});
    const x_exp = try g.reshape(moe_in, &.{ n_toks, 1, 1, k_dim });
    const rhs = try g.reshape(flat_inds, &.{ n_toks, top_k });

    const gate_out = try bankMm(g, x_exp, &m.gate_bank, rhs);
    const up_out = try bankMm(g, x_exp, &m.up_bank, rhs);
    // PreciseSwiGLU: (silu(gate.f32) * up.f32).astype(dt).
    const gf = try g.astype(gate_out, .float32);
    const uf = try g.astype(up_out, .float32);
    const act = try g.astype(try g.mul(try g.mul(gf, try g.sigmoid(gf)), uf), dt);
    const dn = try bankMm(g, act, &m.down_bank, rhs);
    const dn_2d = try g.reshape(dn, &.{ n_toks * top_k, k_dim });

    if (try kernels.postExpertNormCombine(s, dn_2d, weights, m.post_expert_norm, null, n_toks, top_k, k_dim, m.post_norm_eps)) |comb| {
        return g.adopt(comb);
    }
    return kernels.postExpertNormCombineFallback(g, dn_2d, weights, m.post_expert_norm, n_toks, top_k, k_dim, m.post_norm_eps);
}

const PackedRoutes = struct {
    eid: Array, // [R] u32 sorted expert ids
    xrow: Array, // [R] u32 token index per sorted route
    inverse: Array, // [R] u32 sorted position for each original route (tok * K + k)
};

fn packRoutes(g: *Graph, inds: Array, n_toks: c_int, top_k: c_int, num_e: usize) !PackedRoutes {
    const routes = n_toks * top_k;
    const flat = try g.reshape(inds, &.{routes});
    if (n_toks >= 32) {
        if (try verify_kernels.moeRoutePackOrder(g.s, flat, top_k, @intCast(num_e))) |po| {
            _ = mlx.mlx_array_free(po.order);
            var lhs = po.lhs;
            var inv = po.inverse;
            errdefer {
                if (lhs.ctx != null) _ = mlx.mlx_array_free(lhs);
                if (inv.ctx != null) _ = mlx.mlx_array_free(inv);
            }
            const eid = try g.adopt(po.sorted);
            const lhs_in = lhs;
            lhs = .{ .ctx = null };
            const xrow = try g.adopt(lhs_in);
            const inv_in = inv;
            inv = .{ .ctx = null };
            const inverse = try g.adopt(inv_in);
            return .{ .eid = eid, .xrow = xrow, .inverse = inverse };
        }
    }
    // Small-M path (2 <= M < 32, including all DFlash2 verify steps): argsort + take + inverse argsort.
    const order = try g.call(mlx.mlx_argsort_axis, .{ flat, @as(c_int, 0) }); // [R] u32
    const eid = try g.astype(try g.take(flat, order, 0), .uint32);
    const tk_arr = try g.scalar(@floatFromInt(top_k), .int32);
    const xrow = try g.astype(try g.call(mlx.mlx_floor_divide, .{ try g.astype(order, .int32), tk_arr }), .uint32);
    const inverse = try g.astype(try g.call(mlx.mlx_argsort_axis, .{ order, @as(c_int, 0) }), .uint32);
    return .{ .eid = eid, .xrow = xrow, .inverse = inverse };
}

fn bankMm(g: *Graph, x: Array, bank: *const Bank, rhs: Array) !Array {
    if (bank.s.ctx == null) {
        // Dense bank loaded by Reader.bank is [E, in, out] (transposed by native.loadInto).
        // MLX CPU gather_mm supports float32 only; GPU supports bf16/f16/f32 natively.
        if (!mlx.streamIsGpu(g.s) and ops.dtype(x) != .float32) {
            const dt = ops.dtype(x);
            const y = try g.call(mlx.mlx_gather_mm, .{ try g.astype(x, .float32), try g.astype(bank.w, .float32), Array{ .ctx = null }, rhs, false });
            return g.astype(y, dt);
        }
        return g.call(mlx.mlx_gather_mm, .{ x, bank.w, Array{ .ctx = null }, rhs, false });
    }
    var out = mlx.mlx_array_new();
    experts_mod.gatherExpertMm(&out, x, bank.w, bank.s, bank.b, Array{ .ctx = null }, rhs, bank.qp.bits, bank.qp.group_size, bank.qp.mode, false, g.s) catch |e| {
        _ = mlx.mlx_array_free(out);
        return e;
    };
    return g.adopt(out);
}

test "muse_spark moe: selectMoePlan picks direct / mma16 / mma8 across 816B regimes" {
    const testing = std.testing;
    // 816B production shape (E=256, K=4096, top_k=8):
    try testing.expectEqual(MoePlan.direct, selectMoePlan(1, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.direct, selectMoePlan(4, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma16, selectMoePlan(8, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma16, selectMoePlan(16, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma8, selectMoePlan(64, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma8, selectMoePlan(128, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma8, selectMoePlan(256, 8, 256, 4096, true));
    try testing.expectEqual(MoePlan.mma16, selectMoePlan(1024, 8, 256, 4096, true));
    // Narrow shape still allows qmv4 when sparse.
    try testing.expectEqual(MoePlan.qmv4, selectMoePlan(8, 8, 256, 512, true));
}
