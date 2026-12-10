//! GLM-5.3-Flash's kernel contract: fused mHC collapse+RMSNorm (`collapse_norm`), batched pooled indexer keys
//! (`pooled_slots`), `KB=32` latent decode attention (`latent_decode`), and the batched sparse DSA pipeline
//! (`dec_score_slots`, `topk_expand_slots`, `sparse_latent_decode`). Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../deepseek_v4/contract_kit.zig");
const d41c = @import("../deepseek_v41/contract.zig");
const glm5 = @import("glm5_next.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;
const Iv = d41c.Iv;
const u = d41c.u;
const nan = kit.nan;
const inf = kit.inf;
const maxN = kit.maxN;
const act: mlx.mlx_dtype = .bfloat16;

const HC: usize = @intCast(glm5.HC);
const MIX: usize = (2 + HC) * HC;
const ITERS: usize = 20;
const HC_EPS: f64 = 1e-6;
const NORM_EPS: f64 = 1e-6;
const KPOOL: usize = 4;
const DH: usize = 128;
const IH: usize = 32;
const R: usize = 512;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn outAt(k: anytype, e: spec.Elem, off: usize, i: usize) f64 {
    return spec.read(e, k.rig.outputBytes()[off..], i);
}

fn depthOne(_: Shape) usize {
    return 1;
}

fn depthIdx(s: Shape) usize {
    return s.k + IH;
}

fn depthAttn(_: Shape) usize {
    return R + 64;
}

// ── collapse_norm: Sinkhorn gates + 4-stream collapse + RMSNorm ──

fn glm5SplitRow(mix: []const f64, scale: []const f64, base: []const f64, eps: f64, pre: []f64, post: []f64, comb: []f64) void {
    for (0..HC) |j| {
        const pz = mix[j] * scale[0] + base[j];
        const oz = mix[HC + j] * scale[1] + base[HC + j];
        pre[j] = 1.0 / (1.0 + @exp(-pz)) + eps;
        post[j] = 2.0 / (1.0 + @exp(-oz));
    }
    var r: [HC * HC]f64 = undefined;
    for (0..HC) |a| {
        var mx = -inf;
        var v: [HC]f64 = undefined;
        for (0..HC) |b| {
            v[b] = mix[2 * HC + a * HC + b] * scale[2] + base[2 * HC + a * HC + b];
            mx = maxN(mx, v[b]);
        }
        var rs: f64 = 0;
        for (0..HC) |b| {
            r[a * HC + b] = @exp(v[b] - mx);
            rs += r[a * HC + b];
        }
        for (0..HC) |b| r[a * HC + b] = r[a * HC + b] / (rs + eps) + eps;
    }
    for (0..ITERS) |iter| {
        if (iter > 0) {
            for (0..HC) |a| {
                var rs: f64 = 0;
                for (0..HC) |b| rs += r[a * HC + b];
                for (0..HC) |b| r[a * HC + b] /= (rs + eps);
            }
        }
        for (0..HC) |b| {
            var cs: f64 = 0;
            for (0..HC) |a| cs += r[a * HC + b];
            for (0..HC) |a| r[a * HC + b] /= (cs + eps);
        }
    }
    @memcpy(comb, &r);
}

fn collapseNormDt(h: []const f64, hmag: []const f64, w: []const f64, eps: f64, dt: mlx.mlx_dtype, point: bool, out: []Iv) void {
    const D = h.len;
    const elem: spec.Elem = if (dt == .float16) .f16 else .bf16;
    var lo: f64 = 0;
    var hi: f64 = 0;
    for (h, hmag, out) |v, m, *o| {
        o.* = if (point) Iv.pt(spec.roundTo(elem, v)) else Iv.of(v, spec.gamma(2 * HC, u) * m).round(dt);
        const a = if (o.lo <= 0 and o.hi >= 0) 0 else @min(@abs(o.lo), @abs(o.hi));
        const b = @max(@abs(o.lo), @abs(o.hi));
        lo += a * a;
        hi += b * b;
    }
    const g = if (point) 0 else spec.gamma(@floatFromInt(D), u);
    const df: f64 = @floatFromInt(D);
    var inv = Iv{ .lo = 1 / @sqrt(hi * (1 + g) / df + eps), .hi = 1 / @sqrt(lo * (1 - g) / df + eps) };
    if (!point) inv = inv.widen(2 * u, 0);
    const r: f64 = if (point) 0 else u;
    for (out, w) |*o, wd| o.* = o.mul(inv).widen(r, 0).round(dt).mul(Iv.pt(wd)).widen(r, 0).round(dt);
}

const CollapseNorm = struct {
    pub const Params = struct { dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 4 != 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(s.rows * 256), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, ci(s.rows), ci(s.n) }, p.dt);
        g.out(&.{ 1, ci(s.rows), HC }, .float32);
        g.out(&.{ 1, ci(s.rows), HC, HC }, .float32);
        g.dtype("T", p.dt);
        g.dtype("U", p.dt);
        g.int("HC", HC);
        g.int("ITERS", ITERS);
        g.int("D", s.n);
        g.int("EPS_INT", 1000);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const L = k.shape.rows;
        const D = k.shape.n;
        const x = try k.add(k.p.dt, &.{ 1, L, HC, D });
        const mixes = try k.add(.float32, &.{ 1, L, MIX });
        const scale = try k.add(.float32, &.{3});
        const base = try k.add(.float32, &.{MIX});
        const nw = try k.add(k.p.dt, &.{D});
        const ne = try k.add(.float32, &.{1});
        kit.uniform(rng, x, -2, 2);
        kit.uniform(rng, mixes, -2, 2);
        kit.uniform(rng, scale, 0.5, 1.5);
        kit.uniform(rng, base, -0.5, 0.5);
        kit.uniform(rng, nw, 0.5, 1.5);
        ne[0] = NORM_EPS;
        if (f == .nonfinite) kit.plantRows(x, L, HC * D);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (s.n + HC + HC * HC);
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const L = k.shape.rows;
        const D = k.shape.n;
        const a = k.scratch();
        const h = try a.alloc(f64, D);
        defer a.free(h);
        const hm = try a.alloc(f64, D);
        defer a.free(hm);
        const iv = try a.alloc(Iv, D);
        defer a.free(iv);
        var pre: [HC]f64 = undefined;
        var post: [HC]f64 = undefined;
        var comb: [HC * HC]f64 = undefined;
        for (0..L) |l| {
            glm5SplitRow(k.in(1)[l * MIX ..][0..MIX], k.in(2), k.in(3), HC_EPS, &pre, &post, &comb);
            for (0..D) |d| {
                h[d] = 0;
                hm[d] = 0;
                for (0..HC) |j| {
                    const t = pre[j] * k.in(0)[(l * HC + j) * D + d];
                    h[d] += t;
                    hm[d] += @abs(t);
                }
            }
            collapseNormDt(h, hm, k.in(4), NORM_EPS, k.p.dt, true, iv);
            for (iv, 0..) |r, d| out[l * D + d] = r.lo;
            @memcpy(out[L * D + l * HC ..][0..HC], &post);
            @memcpy(out[L * D + L * HC + l * HC * HC ..][0 .. HC * HC], &comb);
        }
        @memset(mag, 0);
    }

    pub fn check(k: anytype, at: spec.Gate) !?[]const u8 {
        const L = k.shape.rows;
        const D = k.shape.n;
        const a = k.scratch();
        const h = try a.alloc(f64, D);
        defer a.free(h);
        const hm = try a.alloc(f64, D);
        defer a.free(hm);
        const iv = try a.alloc(Iv, D);
        defer a.free(iv);
        var pre: [HC]f64 = undefined;
        var post: [HC]f64 = undefined;
        var comb: [HC * HC]f64 = undefined;
        const off_post = 2 * L * D;
        const off_comb = off_post + 4 * L * HC;
        for (0..L) |l| {
            glm5SplitRow(k.in(1)[l * MIX ..][0..MIX], k.in(2), k.in(3), HC_EPS, &pre, &post, &comb);
            for (0..HC) |j| {
                const gp = outAt(k, .f32, off_post, l * HC + j);
                if (if (at == .nonfinite) spec.classOf(gp) != spec.classOf(post[j]) else !(@abs(gp - post[j]) <= 1e-4 * @abs(post[j]) + 1e-6))
                    return std.fmt.bufPrint(&k.msg, "row {d} post {d} got {e} want {e}", .{ l, j, gp, post[j] }) catch "post";
            }
            for (0..HC * HC) |j| {
                const gc = outAt(k, .f32, off_comb, l * HC * HC + j);
                if (if (at == .nonfinite) spec.classOf(gc) != spec.classOf(comb[j]) else !(@abs(gc - comb[j]) <= 5e-4 * @abs(comb[j]) + 1e-5))
                    return std.fmt.bufPrint(&k.msg, "row {d} comb {d} got {e} want {e}", .{ l, j, gc, comb[j] }) catch "comb";
            }
            for (0..D) |d| {
                h[d] = 0;
                hm[d] = 0;
                for (0..HC) |j| {
                    const t = pre[j] * k.in(0)[(l * HC + j) * D + d];
                    h[d] += t;
                    hm[d] += @abs(t);
                }
            }
            // Account for fast::exp in pre gates (~1e-4 relative on pre) and f32 norm+weight rounding.
            for (h, hm) |*hv, *hmv| {
                _ = hv;
                hmv.* = hmv.* * 2048.0;
            }
            collapseNormDt(h, hm, k.in(4), NORM_EPS, k.p.dt, at == .nonfinite, iv);
            const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
            const tol: f64 = if (k.p.dt == .float16) 0x1p-9 else 0x1p-7;
            for (iv, 0..) |r, d| {
                const g = outAt(k, elem, 0, l * D + d);
                const ok = if (at == .nonfinite) spec.classOf(g) == spec.classOf(r.lo) else r.widen(tol, 1e-5).has(g);
                if (!ok) return std.fmt.bufPrint(&k.msg, "row {d} normed {d} is {e} outside [{e}, {e}]", .{ l, d, g, r.lo, r.hi }) catch "normed";
            }
        }
        return null;
    }
};

// ── pooled_slots: per-slot KPOOL softmax key pooling ──

const PooledSlots = struct {
    pub const Params = struct { dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > glm5.LATENT_DECODE_SLOTS or s.k != DH) return null;
        var g = metal.Geometry{ .grid = .{ DH, ci(s.rows), 1 }, .tg = .{ DH, 1, 1 } };
        g.out(&.{ ci(s.rows), 2 * DH }, p.dt);
        g.dtype("T", p.dt);
        g.int("KPOOL", KPOOL);
        g.int("DH", DH);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const C = k.shape.rows;
        const rows = try k.add(k.p.dt, &.{ C, 2 * DH });
        const ape = try k.add(.float32, &.{ KPOOL, DH });
        const meta = try k.add(.int32, &.{1 + glm5.LATENT_DECODE_SLOTS});
        kit.uniform(rng, rows, -2, 2);
        kit.uniform(rng, ape, -0.5, 0.5);
        @memset(meta, 0);
        for (0..C) |i| {
            // Mix pool-completing (pos % 4 == 3) and non-completing positions.
            meta[1 + i] = if (i % 2 == 0) 7 else 5;
        }
        for (0..glm5.LATENT_DECODE_SLOTS) |i| {
            const p = try k.add(k.p.dt, &.{ if (i < C) 8 else 1, 2 * DH });
            kit.uniform(rng, p, -2, 2);
        }
        if (f == .nonfinite) kit.plantRows(rows, C, 2 * DH);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * 2 * DH;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const C = k.shape.rows;
        const rows = k.in(0);
        const ape = k.in(1);
        const meta = k.in(2);
        for (0..C) |i| {
            const pos: usize = @intFromFloat(meta[1 + i]);
            const prev = k.in(3 + i);
            const crow = rows[i * 2 * DH ..][0 .. 2 * DH];
            const orow = out[i * 2 * DH ..][0 .. 2 * DH];
            const mrow = mag[i * 2 * DH ..][0 .. 2 * DH];
            for (0..DH) |d| {
                orow[d] = crow[d];
                mrow[d] = 0;
                if ((pos + 1) % KPOOL != 0) {
                    orow[DH + d] = crow[DH + d];
                    mrow[DH + d] = 0;
                    continue;
                }
                var lg: [KPOOL]f64 = undefined;
                var kv: [KPOOL]f64 = undefined;
                var mx = -inf;
                for (0..KPOOL) |j| {
                    const q = pos - KPOOL + 1 + j;
                    const src = if (q == pos) crow else prev[q * 2 * DH ..][0 .. 2 * DH];
                    kv[j] = src[d];
                    lg[j] = src[DH + d] + ape[j * DH + d];
                    mx = maxN(mx, lg[j]);
                }
                var sum: f64 = 0;
                for (0..KPOOL) |j| {
                    lg[j] = @exp(lg[j] - mx);
                    sum += lg[j];
                }
                var acc: f64 = 0;
                var mg: f64 = 0;
                for (0..KPOOL) |j| {
                    const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
                    const w = spec.roundTo(elem, lg[j] / sum);
                    const term = spec.roundTo(elem, w * kv[j]);
                    acc += term;
                    mg += @abs(term);
                }
                orow[DH + d] = acc;
                mrow[DH + d] = mg;
            }
        }
    }
};

// ── latent_decode: KB=32 direct 8-SG latent attention (full blocks + scalar tail) ──

const LatentDecode = struct {
    pub const Params = struct { scale: f64 = 0.05, dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > glm5.LATENT_DECODE_SLOTS or s.n == 0 or s.n % 16 != 0 or s.k == 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(256 * (s.n / 16)), ci(s.rows), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.n), ci(s.rows), R }, p.dt);
        g.dtype("T", p.dt);
        g.int("H", s.n);
        g.int("R", R);
        g.int("C", s.rows);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const C = k.shape.rows;
        const H = k.shape.n;
        const len = k.shape.k;
        const q = try k.add(k.p.dt, &.{ C, H, R });
        const meta = try k.add(.int32, &.{3 + glm5.LATENT_DECODE_SLOTS});
        kit.uniform(rng, q, -1.5, 1.5);
        @memset(meta, 0);
        const sb: i32 = @bitCast(@as(f32, @floatCast(k.p.scale)));
        meta[0] = @floatFromInt(sb);
        meta[1] = @floatFromInt(C);
        meta[2] = 0;
        for (0..C) |i| meta[3 + i] = @floatFromInt(len);
        for (0..glm5.LATENT_DECODE_SLOTS) |i| {
            const ks = try k.add(k.p.dt, &.{ if (i < C) len else 1, R });
            kit.uniform(rng, ks, -1.5, 1.5);
        }
        if (f == .nonfinite) kit.plantRows(q, C * H, R);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.n * s.rows * R;
    }

    fn slotHead(k: anytype, c: usize, h: usize, point: bool, out: []Iv) !void {
        const H = k.shape.n;
        const len = k.shape.k;
        const q = k.in(0)[(c * H + h) * R ..][0..R];
        const ks = k.in(2 + c);
        const a = k.scratch();
        const scores = try a.alloc(f64, len);
        defer a.free(scores);
        const dscores = try a.alloc(f64, len);
        defer a.free(dscores);
        var mx = -inf;
        var serr: f64 = 0;
        for (0..len) |t| {
            var dot: f64 = 0;
            var mg: f64 = 0;
            for (0..R) |r| {
                const p = q[r] * ks[t * R + r];
                dot += p;
                mg += @abs(p);
            }
            scores[t] = dot * k.p.scale;
            dscores[t] = spec.gamma(R, u) * mg * k.p.scale + 2 * u * @abs(scores[t]);
            mx = maxN(mx, scores[t]);
            serr = @max(serr, dscores[t]);
        }
        var l_sum: f64 = 0;
        var lerr: f64 = 0;
        var acc: [R]f64 = @splat(0);
        var err: [R]f64 = @splat(0);
        const nf: f64 = @floatFromInt(len);
        for (0..len) |t| {
            const w = @exp(scores[t] - mx);
            const r_p = 2 * dscores[t] + 2 * serr + (@abs(scores[t] - mx) + nf + 16) * u;
            const r_pv = r_p + 0x1p-7; // Ps rounds softmax weights to bf16
            l_sum += w;
            lerr += w * r_p;
            for (0..R) |r| {
                const term = w * ks[t * R + r];
                acc[r] += term;
                err[r] += @abs(term) * r_pv;
            }
        }
        const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
        for (out, acc, err) |*x, av, e| {
            const v = av / l_sum;
            x.* = if (point) Iv.pt(spec.roundTo(elem, v)) else Iv.of(v, (e + @abs(v) * lerr) / l_sum + 16 * u * @abs(v)).round(k.p.dt);
        }
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const C = k.shape.rows;
        const H = k.shape.n;
        var iv: [R]Iv = undefined;
        for (0..H) |h| for (0..C) |c| {
            try slotHead(k, c, h, true, &iv);
            for (iv, 0..) |r, d| out[(h * C + c) * R + d] = r.lo;
        };
        @memset(mag, 0);
    }

    pub fn check(k: anytype, at: spec.Gate) !?[]const u8 {
        const C = k.shape.rows;
        const H = k.shape.n;
        var iv: [R]Iv = undefined;
        const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
        for (0..H) |h| for (0..C) |c| {
            try slotHead(k, c, h, at == .nonfinite, &iv);
            for (iv, 0..) |r, d| {
                const got = outAt(k, elem, 0, (h * C + c) * R + d);
                const ok = if (at == .nonfinite) spec.classOf(got) == spec.classOf(r.lo) else r.has(got);
                if (!ok) return std.fmt.bufPrint(&k.msg, "head {d} slot {d} ch {d} is {e} outside [{e}, {e}]", .{ h, c, d, got, r.lo, r.hi }) catch "latent";
            }
        };
        return null;
    }
};

// ── dec_score_slots: batched DSA indexer scores ──

const DecScoreSlots = struct {
    pub const Params = struct { dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > glm5.SPARSE_DECODE_SLOTS or s.n == 0 or s.k != DH) return null;
        const per_tg: usize = @intCast(glm5.DEC_SCORE_SGS * glm5.DEC_SCORE_PPS);
        var g = metal.Geometry{ .grid = .{ glm5.DEC_SCORE_SGS * 32, ci((s.n + per_tg - 1) / per_tg), ci(s.rows) }, .tg = .{ glm5.DEC_SCORE_SGS * 32, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n) }, .float32);
        g.dtype("T", p.dt);
        g.int("DH", DH);
        g.int("KPOOL", KPOOL);
        g.int("SGS", glm5.DEC_SCORE_SGS);
        g.int("PPS", glm5.DEC_SCORE_PPS);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const C = k.shape.rows;
        const p_max = k.shape.n;
        const q = try k.add(k.p.dt, &.{ 1, C, IH, DH });
        const w = try k.add(.float32, &.{ 1, C, IH });
        const meta = try k.add(.int32, &.{3 + glm5.SPARSE_DECODE_SLOTS});
        kit.uniform(rng, q, -2, 2);
        kit.uniform(rng, w, -0.5, 0.5);
        @memset(meta, 0);
        meta[0] = 0;
        meta[1] = @floatFromInt(p_max);
        for (0..C) |i| {
            const p_i = @max(@as(usize, 1), p_max -| (i % 3));
            meta[3 + i] = @floatFromInt(p_i * KPOOL - 1);
        }
        for (0..glm5.SPARSE_DECODE_SLOTS) |i| {
            const rows_c = if (i < C) p_max * KPOOL else KPOOL;
            const cache = try k.add(k.p.dt, &.{ rows_c, 2 * DH });
            kit.uniform(rng, cache, -2, 2);
            if (f == .nonfinite and i < C) {
                for (0..p_max) |p| {
                    const base = (p * KPOOL + KPOOL - 1) * 2 * DH + DH;
                    if (p == 0) cache[base + 3] = nan;
                    if (p == 1 and p_max > 1) cache[base + 5] = inf;
                    if (p == 2 and p_max > 2) cache[base + 7] = -inf;
                }
            }
            if (f == .stress and i < C) {
                @memset(w[i * IH ..][0..IH], 1);
                @memset(q[i * IH * DH ..][0 .. IH * DH], 0);
                const xs = try k.scratch().alloc(f64, DH);
                defer k.scratch().free(xs);
                const ks = try k.scratch().alloc(f64, p_max * DH);
                defer k.scratch().free(ks);
                try d41c.stressDot(rng, xs, ks, p_max, DH, 256, 256, k.scratch());
                @memcpy(q[i * IH * DH ..][0..DH], xs);
                for (0..p_max) |p| {
                    const dst = cache[(p * KPOOL + KPOOL - 1) * 2 * DH + DH ..][0..DH];
                    for (dst, ks[p * DH ..][0..DH]) |*o, v| o.* = -v;
                }
            }
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const C = k.shape.rows;
        const p_max = k.shape.n;
        const q = k.in(0);
        const w = k.in(1);
        const meta = k.in(2);
        const t = try k.scratch().alloc(f64, DH);
        defer k.scratch().free(t);
        var hterms: [IH]f64 = undefined;
        for (0..C) |s| {
            const qpos: usize = @intFromFloat(meta[3 + s]);
            const P = (qpos + 1) / KPOOL;
            const cache = k.in(3 + s);
            for (0..p_max) |p| {
                const oi = s * p_max + p;
                if (p >= P) {
                    out[oi] = -@as(f64, std.math.floatMax(f32));
                    mag[oi] = 0;
                    continue;
                }
                const pooled = cache[(p * KPOOL + KPOOL - 1) * 2 * DH + DH ..][0..DH];
                var m: f64 = 0;
                for (0..IH) |h| {
                    var dm: f64 = 0;
                    for (0..DH) |d| {
                        t[d] = q[(s * IH + h) * DH + d] * pooled[d];
                        dm += @abs(t[d]);
                    }
                    const dot = sum.of(t);
                    const relu = if (std.math.isNan(dot)) nan else @max(dot, 0);
                    hterms[h] = w[s * IH + h] * relu;
                    m += @abs(w[s * IH + h]) * (dm + @abs(dot));
                }
                out[oi] = sum.of(&hterms);
                mag[oi] = m;
            }
        }
    }
};

// ── topk_expand_slots: batched 4-pass radix top-k + chronological pool-to-token expansion ──

fn scoreKey(v: f64) u32 {
    const b: u32 = @bitCast(@as(f32, @floatCast(v)));
    return if (b & 0x80000000 != 0) ~b else b | 0x80000000;
}

const TopkExpandSlots = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > glm5.SPARSE_DECODE_SLOTS or s.n == 0 or s.n > s.k) return null;
        const topk_w = s.n * KPOOL;
        const tail_w = KPOOL - 1;
        const out_w = topk_w + tail_w;
        var g = metal.Geometry{ .grid = .{ 256, ci(s.rows), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(out_w) }, .int32);
        g.int("SEL_K", s.n);
        g.int("KPOOL", KPOOL);
        g.int("TOPK_W", topk_w);
        g.int("TAIL_W", tail_w);
        g.int("OUT_W", out_w);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const C = k.shape.rows;
        const p_max = k.shape.k;
        const scores = try k.add(.float32, &.{ C, p_max });
        const meta = try k.add(.int32, &.{1 + C});
        for (scores) |*v| v.* = @as(f64, @floatFromInt(rng.intRangeAtMost(i32, -30, 30))) * 0.25;
        meta[0] = @floatFromInt(p_max);
        for (0..C) |i| {
            const p_i = @max(k.shape.n, p_max -| (i % 3));
            meta[1 + i] = @floatFromInt(p_i * KPOOL + (i % KPOOL));
        }
        if (f == .nonfinite) kit.plantRows(scores, C, p_max);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (s.n * KPOOL + KPOOL - 1);
    }

    fn wantRow(k: anytype, slot: usize, out: []i32) !void {
        const p_max = k.shape.k;
        const sel_k = k.shape.n;
        const topk_w = sel_k * KPOOL;
        const out_w = topk_w + KPOOL - 1;
        const qpos: usize = @intFromFloat(k.in(1)[1 + slot]);
        const P = (qpos + 1) / KPOOL;
        const sc = k.in(0)[slot * p_max ..][0..P];
        const keys = try k.scratch().alloc(u32, P);
        defer k.scratch().free(keys);
        for (keys, sc) |*q, v| q.* = scoreKey(v);
        const sorted = try k.scratch().dupe(u32, keys);
        defer k.scratch().free(sorted);
        std.mem.sort(u32, sorted, {}, std.sort.desc(u32));
        const thr = sorted[sel_k - 1];
        var gt: usize = 0;
        for (keys) |q| gt += @intFromBool(q > thr);
        var ties = sel_k - gt;
        var o: usize = 0;
        for (keys, 0..) |q, i| {
            if (q > thr or (q == thr and ties > 0)) {
                if (q == thr) ties -= 1;
                for (0..KPOOL) |c| out[o * KPOOL + c] = @intCast(i * KPOOL + c);
                o += 1;
            }
        }
        const tail_count = (qpos + 1) % KPOOL;
        for (topk_w..out_w) |col| {
            const t = col - topk_w;
            out[col] = if (t < tail_count) @intCast(qpos + 1 - tail_count + t) else -1;
        }
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const out_w = k.shape.n * KPOOL + KPOOL - 1;
        const w = try k.scratch().alloc(i32, out_w);
        defer k.scratch().free(w);
        for (0..k.shape.rows) |s| {
            try wantRow(k, s, w);
            for (w, 0..) |v, c| out[s * out_w + c] = @floatFromInt(v);
        }
        @memset(mag, 0);
    }

    pub fn check(k: anytype, _: spec.Gate) !?[]const u8 {
        const out_w = k.shape.n * KPOOL + KPOOL - 1;
        const w = try k.scratch().alloc(i32, out_w);
        defer k.scratch().free(w);
        for (0..k.shape.rows) |s| {
            try wantRow(k, s, w);
            for (w, 0..) |v, c| {
                const g = std.mem.readInt(i32, k.rig.outputBytes()[4 * (s * out_w + c) ..][0..4], .little);
                if (g != v) return std.fmt.bufPrint(&k.msg, "slot {d} col {d} got {d} want {d}", .{ s, c, g, v }) catch "topk";
            }
        }
        return null;
    }
};

// ── sparse_latent_decode: 8-SG sparse gather-free latent decode attention ──

const SparseLatentDecode = struct {
    pub const Params = struct { scale: f64 = 0.05, klen: usize = 96, dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > glm5.SPARSE_DECODE_SLOTS or s.n == 0 or s.n % 16 != 0 or s.k == 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(256 * (s.n / 16)), ci(s.rows), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.n), ci(s.rows), R }, p.dt);
        g.dtype("T", p.dt);
        g.int("H", s.n);
        g.int("R", R);
        g.int("C", s.rows);
        g.int("OUT_W", s.k);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const C = k.shape.rows;
        const H = k.shape.n;
        const out_w = k.shape.k;
        const klen = k.p.klen;
        const q = try k.add(k.p.dt, &.{ C, H, R });
        const sel = try k.add(.int32, &.{ C, out_w });
        const meta = try k.add(.int32, &.{2 + glm5.SPARSE_DECODE_SLOTS});
        kit.uniform(rng, q, -1.5, 1.5);
        for (0..C) |s| for (0..out_w) |c| {
            sel[s * out_w + c] = if (c % 17 == 15) -1 else @floatFromInt((c * 7 + s * 3) % klen);
        };
        @memset(meta, 0);
        const sb: i32 = @bitCast(@as(f32, @floatCast(k.p.scale)));
        meta[0] = @floatFromInt(sb);
        meta[1] = 0;
        for (0..C) |i| meta[2 + i] = @floatFromInt(klen);
        for (0..glm5.SPARSE_DECODE_SLOTS) |i| {
            const ks = try k.add(k.p.dt, &.{ if (i < C) klen else 1, R });
            kit.uniform(rng, ks, -1.5, 1.5);
        }
        if (f == .nonfinite) kit.plantRows(q, C * H, R);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.n * s.rows * R;
    }

    fn slotHead(k: anytype, c: usize, h: usize, point: bool, out: []Iv) !void {
        const H = k.shape.n;
        const out_w = k.shape.k;
        const klen = k.p.klen;
        const q = k.in(0)[(c * H + h) * R ..][0..R];
        const sel = k.in(1)[c * out_w ..][0..out_w];
        const ks = k.in(3 + c);
        const a = k.scratch();
        const scores = try a.alloc(f64, out_w);
        defer a.free(scores);
        const dscores = try a.alloc(f64, out_w);
        defer a.free(dscores);
        const idx = try a.alloc(?usize, out_w);
        defer a.free(idx);
        var mx = -inf;
        var serr: f64 = 0;
        for (0..out_w) |t| {
            const s = sel[t];
            if (s < 0 or s >= @as(f64, @floatFromInt(klen))) {
                idx[t] = null;
                scores[t] = -inf;
                dscores[t] = 0;
                continue;
            }
            const ki: usize = @intFromFloat(s);
            idx[t] = ki;
            var dot: f64 = 0;
            var mg: f64 = 0;
            for (0..R) |r| {
                const p = q[r] * ks[ki * R + r];
                dot += p;
                mg += @abs(p);
            }
            scores[t] = dot * k.p.scale;
            dscores[t] = spec.gamma(R, u) * mg * k.p.scale + 2 * u * @abs(scores[t]);
            mx = maxN(mx, scores[t]);
            serr = @max(serr, dscores[t]);
        }
        var l_sum: f64 = 0;
        var lerr: f64 = 0;
        var acc: [R]f64 = @splat(0);
        var err: [R]f64 = @splat(0);
        const nf: f64 = @floatFromInt(out_w);
        for (0..out_w) |t| {
            const ki = idx[t] orelse continue;
            const w = @exp(scores[t] - mx);
            const r_p = 2 * dscores[t] + 2 * serr + (@abs(scores[t] - mx) + nf + 16) * u;
            const r_pv = r_p + 0x1p-7;
            l_sum += w;
            lerr += w * r_p;
            for (0..R) |r| {
                const term = w * ks[ki * R + r];
                acc[r] += term;
                err[r] += @abs(term) * r_pv;
            }
        }
        const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
        for (out, acc, err) |*x, av, e| {
            const v = av / l_sum;
            x.* = if (point) Iv.pt(spec.roundTo(elem, v)) else Iv.of(v, (e + @abs(v) * lerr) / l_sum + 16 * u * @abs(v)).round(k.p.dt);
        }
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const C = k.shape.rows;
        const H = k.shape.n;
        var iv: [R]Iv = undefined;
        for (0..H) |h| for (0..C) |c| {
            try slotHead(k, c, h, true, &iv);
            for (iv, 0..) |r, d| out[(h * C + c) * R + d] = r.lo;
        };
        @memset(mag, 0);
    }

    pub fn check(k: anytype, at: spec.Gate) !?[]const u8 {
        const C = k.shape.rows;
        const H = k.shape.n;
        var iv: [R]Iv = undefined;
        const elem: spec.Elem = if (k.p.dt == .float16) .f16 else .bf16;
        for (0..H) |h| for (0..C) |c| {
            try slotHead(k, c, h, at == .nonfinite, &iv);
            for (iv, 0..) |r, d| {
                const got = outAt(k, elem, 0, (h * C + c) * R + d);
                const ok = if (at == .nonfinite) spec.classOf(got) == spec.classOf(r.lo) else r.has(got);
                if (!ok) return std.fmt.bufPrint(&k.msg, "head {d} slot {d} ch {d} is {e} outside [{e}, {e}]", .{ h, c, d, got, r.lo, r.hi }) catch "sparse_latent";
            }
        };
        return null;
    }
};

// ── indexer_simd: portable simdgroup_matrix prefill indexer scoring ──

const IndexerSimd = struct {
    pub const Params = struct { heads: usize = IH, before: usize = 8, dt: mlx.mlx_dtype = .bfloat16 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.k != DH or p.heads == 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(((s.n + 31) / 32) * 128), ci((s.rows + 31) / 32), 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ 1, ci(s.rows), ci(s.n) }, .float32);
        g.dtype("T", p.dt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const S = k.shape.rows;
        const P = k.shape.n;
        const H = k.p.heads;
        const q = try k.add(k.p.dt, &.{ 1, S, H, DH });
        const pk = try k.add(k.p.dt, &.{ 1, P, DH });
        const w = try k.add(.float32, &.{ 1, S, H });
        const params = try k.add(.int32, &.{6});
        kit.uniform(rng, q, -2.0, 2.0);
        kit.uniform(rng, pk, -2.0, 2.0);
        kit.uniform(rng, w, -0.5, 0.5);
        params[0] = @floatFromInt(S);
        params[1] = @floatFromInt(P);
        params[2] = @floatFromInt(k.p.before);
        params[3] = @floatFromInt(P);
        params[4] = KPOOL;
        params[5] = @floatFromInt(H);
        if (f == .nonfinite) kit.plantRows(q, S * H, DH);
        if (f == .stress) {
            @memset(w, 1);
            @memset(q, 0);
            const xs = try k.scratch().alloc(f64, DH);
            defer k.scratch().free(xs);
            try d41c.stressDot(rng, xs, pk, P, DH, 256, 256, k.scratch());
            for (pk) |*v| v.* = -v.*;
            for (0..S) |s| @memcpy(q[s * H * DH ..][0..DH], xs);
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const S = k.shape.rows;
        const P = k.shape.n;
        const H = k.p.heads;
        const q = k.in(0);
        const pk = k.in(1);
        const w = k.in(2);
        const before: usize = @intFromFloat(k.in(3)[2]);
        const flt_max: f64 = @floatCast(std.math.floatMax(f32));
        const t = try k.scratch().alloc(f64, DH);
        defer k.scratch().free(t);
        const hterms = try k.scratch().alloc(f64, H);
        defer k.scratch().free(hterms);
        for (0..S) |s| for (0..P) |p| {
            const idx = s * P + p;
            if ((p + 1) * KPOOL - 1 > before + s) {
                out[idx] = -flt_max;
                mag[idx] = 0;
                continue;
            }
            var acc_m: f64 = 0;
            for (0..H) |h| {
                const qr = q[(s * H + h) * DH ..][0..DH];
                const kr = pk[p * DH ..][0..DH];
                var dm: f64 = 0;
                for (0..DH) |d| {
                    t[d] = qr[d] * kr[d];
                    dm += @abs(t[d]);
                }
                const dot = sum.of(t);
                const wh = w[s * H + h];
                const rv = if (std.math.isNan(dot)) nan else @max(dot, 0.0);
                hterms[h] = rv * wh;
                acc_m += @abs(wh) * (dm + @abs(dot));
            }
            out[idx] = sum.of(hterms);
            mag[idx] = acc_m;
        };
    }
};

// ── launches & registration ──

const collapse_norm_l = metal.Launch{
    .name = "glm5_hc_collapse_norm",
    .inputs = &.{ "x_in", "mixes", "scale", "base", "nw", "norm_eps" },
    .outputs = &.{ "normed", "post", "comb" },
    .source = glm5.COLLAPSE_NORM_SOURCE,
    .header = glm5.GATES_HEADER,
    .tg_bytes = (HC + 8) * 4,
    .m1 = 928,
    .m2 = 928,
};

const pooled_slots_l = metal.Launch{
    .name = "glm5_dsa_pooled_slots",
    .inputs = &glm5.POOLED_SLOTS_INPUTS,
    .outputs = &.{"out"},
    .source = glm5.POOLED_SLOTS_SOURCE,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 928,
    .m2 = 928,
};

const latent_decode_l = metal.Launch{
    .name = "glm5_latent_decode",
    .inputs = &glm5.LATENT_DECODE_INPUTS,
    .outputs = &.{"out"},
    .source = glm5.LATENT_DECODE_SOURCE,
    .contiguous = false,
    .tg_bytes = 16 * 32 * 4 + 16 * 32 * 2 + 2 * 16 * 4,
    .m1 = 512,
    .m2 = 512,
};

const dec_score_slots_l = metal.Launch{
    .name = "glm5_dsa_dec_score_slots",
    .inputs = &glm5.DEC_SCORE_SLOTS_INPUTS,
    .outputs = &.{"out"},
    .source = glm5.DEC_SCORE_SLOTS_SOURCE,
    .contiguous = false,
    .tg_bytes = (DH * IH + @as(u32, @intCast(glm5.DEC_SCORE_SGS)) * DH) * 4,
    .m1 = 512,
    .m2 = 512,
};

const topk_expand_slots_l = metal.Launch{
    .name = "glm5_dsa_topk_expand_slots",
    .inputs = &.{ "scores", "meta" },
    .outputs = &.{"out"},
    .source = glm5.TOPK_EXPAND_SLOTS_SOURCE,
    .header = glm5.TOPK_EXPAND_HEADER,
    .contiguous = false,
    .tg_bytes = (256 + 3 + 16) * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const sparse_latent_decode_l = metal.Launch{
    .name = "glm5_sparse_latent_decode",
    .inputs = &glm5.SPARSE_LATENT_INPUTS,
    .outputs = &.{"out"},
    .source = glm5.SPARSE_LATENT_DECODE_SOURCE,
    .contiguous = false,
    .tg_bytes = 16 * (R + 8) * 2 + 16 * 4 + 2 * 16 * 16 * 4 + 16 * 16 * 2 + 2 * 16 * 4,
    .m1 = 512,
    .m2 = 512,
};

const indexer_simd_l = metal.Launch{
    .name = "msv_glm5_indexer_simd",
    .inputs = &.{ "q", "k", "w", "params" },
    .outputs = &.{"out"},
    .source = glm5.INDEXER_SIMD_SOURCE,
    .contiguous = true,
    .tg_bytes = 32 * (DH + 8) * 2 * 2 + 32 * 4,
    .m1 = 1024,
    .m2 = 1024,
};

pub fn register(set: *kc.Set) !void {
    const attn_nan: spec.Nan = .{ .stated = "classes as float64 gives them; outputs within the intervals of the online softmax's roundings" };
    try kit.add(set, CollapseNorm, &collapse_norm_l, .{}, .{
        .name = "glm5 collapse_norm (Sinkhorn + 4-stream collapse + RMSNorm)",
        .accum = .none,
        .depth = depthOne,
        .out = .bf16,
        .nan = .{ .stated = "classes as float64 gives them; normed rows within the intervals of their roundings" },
        .served = &.{ .{ .rows = 1, .n = 512, .k = HC }, .{ .rows = 8, .n = 256, .k = HC } },
    });
    try kit.add(set, PooledSlots, &pooled_slots_l, .{}, .{
        .name = "glm5 pooled_slots (batched KPOOL key pooling)",
        .accum = .none,
        .depth = depthOne,
        .ops = 8,
        .mids = 2,
        .out = .bf16,
        .served = &.{ .{ .rows = 2, .n = 1, .k = DH }, .{ .rows = 4, .n = 1, .k = DH } },
    });
    try kit.add(set, LatentDecode, &latent_decode_l, .{}, .{
        .name = "glm5 latent_decode (KB=32 direct 8-SG + scalar tail)",
        .accum = .none,
        .depth = depthAttn,
        .out = .bf16,
        .nan = attn_nan,
        .served = &.{ .{ .rows = 2, .n = 16, .k = 64 }, .{ .rows = 3, .n = 16, .k = 45 } },
    });
    try kit.add(set, DecScoreSlots, &dec_score_slots_l, .{}, .{
        .name = "glm5 dec_score_slots (batched sparse DSA indexer)",
        .accum = .f32,
        .depth = depthIdx,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 32 }, .{} },
        .served = &.{ .{ .rows = 2, .n = 64, .k = DH }, .{ .rows = 3, .n = 48, .k = DH } },
    });
    try kit.add(set, TopkExpandSlots, &topk_expand_slots_l, .{}, .{
        .name = "glm5 topk_expand_slots (batched radix top-k + expansion)",
        .accum = .none,
        .depth = depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN takes its order key's place, matching reference selection" },
        .served = &.{ .{ .rows = 2, .n = 16, .k = 64 }, .{ .rows = 3, .n = 16, .k = 48 } },
    });
    try kit.add(set, SparseLatentDecode, &sparse_latent_decode_l, .{}, .{
        .name = "glm5 sparse_latent_decode (8-SG gather-free sparse attention)",
        .accum = .none,
        .depth = depthAttn,
        .out = .bf16,
        .nan = attn_nan,
        .served = &.{ .{ .rows = 2, .n = 16, .k = 67 }, .{ .rows = 3, .n = 16, .k = 32 } },
    });
    // float16 arms for the T-templated kernels.
    try kit.add(set, CollapseNorm, &collapse_norm_l, .{ .dt = .float16 }, .{
        .name = "glm5 collapse_norm f16 (Sinkhorn + 4-stream collapse + RMSNorm)",
        .accum = .none,
        .depth = depthOne,
        .out = .f16,
        .nan = .{ .stated = "classes as float64 gives them; normed rows within the intervals of their roundings" },
        .served = &.{.{ .rows = 4, .n = 256, .k = HC }},
    });
    try kit.add(set, PooledSlots, &pooled_slots_l, .{ .dt = .float16 }, .{
        .name = "glm5 pooled_slots f16 (batched KPOOL key pooling)",
        .accum = .none,
        .depth = depthOne,
        .ops = 8,
        .mids = 2,
        .out = .f16,
        .served = &.{.{ .rows = 2, .n = 1, .k = DH }},
    });
    try kit.add(set, LatentDecode, &latent_decode_l, .{ .dt = .float16 }, .{
        .name = "glm5 latent_decode f16 (KB=32 direct 8-SG + scalar tail)",
        .accum = .none,
        .depth = depthAttn,
        .out = .f16,
        .nan = attn_nan,
        .served = &.{.{ .rows = 2, .n = 16, .k = 45 }},
    });
    try kit.add(set, DecScoreSlots, &dec_score_slots_l, .{ .dt = .float16 }, .{
        .name = "glm5 dec_score_slots f16 (batched sparse DSA indexer)",
        .accum = .f32,
        .depth = depthIdx,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 32 }, .{} },
        .served = &.{.{ .rows = 2, .n = 48, .k = DH }},
    });
    try kit.add(set, SparseLatentDecode, &sparse_latent_decode_l, .{ .dt = .float16 }, .{
        .name = "glm5 sparse_latent_decode f16 (8-SG gather-free sparse attention)",
        .accum = .none,
        .depth = depthAttn,
        .out = .f16,
        .nan = attn_nan,
        .served = &.{.{ .rows = 2, .n = 16, .k = 67 }},
    });
    try kit.add(set, IndexerSimd, &indexer_simd_l, .{}, .{
        .name = "glm5 indexer_simd (portable simdgroup_matrix prefill indexer)",
        .accum = .f32,
        .depth = depthIdx,
        .out = .f32,
        .tiles = .{ .{ .size = 32 }, .{ .size = 32 }, .{} },
        .served = &.{ .{ .rows = 12, .n = 48, .k = DH }, .{ .rows = 35, .n = 67, .k = DH } },
    });
    try kit.add(set, IndexerSimd, &indexer_simd_l, .{ .dt = .float16 }, .{
        .name = "glm5 indexer_simd f16 (portable simdgroup_matrix prefill indexer)",
        .accum = .f32,
        .depth = depthIdx,
        .out = .f32,
        .tiles = .{ .{ .size = 32 }, .{ .size = 32 }, .{} },
        .served = &.{.{ .rows = 12, .n = 48, .k = DH }},
    });
}

// ── drift guard ──

test "kernel contract glm5: declared launches match their shipped wrappers, byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    // 0. collapse_norm
    {
        const L = 4;
        const D = 256;
        var rig = metal.Rig.init(a);
        defer rig.deinit();
        var prng = std.Random.DefaultPrng.init(5);
        const rng = prng.random();
        const x_v = try a.alloc(f64, L * HC * D);
        defer a.free(x_v);
        const fn_v = try a.alloc(f64, MIX * HC * D);
        defer a.free(fn_v);
        var sc_v: [3]f64 = undefined;
        var bs_v: [MIX]f64 = undefined;
        var nw_v: [D]f64 = undefined;
        kit.uniform(rng, x_v, -2, 2);
        kit.uniform(rng, fn_v, -0.02, 0.02);
        kit.uniform(rng, &sc_v, 0.5, 1.5);
        kit.uniform(rng, &bs_v, -0.5, 0.5);
        kit.uniform(rng, &nw_v, 0.5, 1.5);
        const stream = try rig.input(act, &.{ 1, L, HC, D }, x_v);
        const fn_rows = try rig.input(.float32, &.{ MIX, HC * D }, fn_v);
        const scale = try rig.input(.float32, &.{3}, &sc_v);
        const base = try rig.input(.float32, &.{MIX}, &bs_v);
        const nw = try rig.input(act, &.{D}, &nw_v);
        const ne = try rig.input(.float32, &.{1}, &.{NORM_EPS});
        const got = try glm5.collapseNorm(s, stream, fn_rows, scale, base, nw, ITERS, @floatCast(HC_EPS), @floatCast(NORM_EPS));
        defer {
            var tmp = got;
            tmp.deinit();
        }
        // Compute mixes the exact way collapseNorm does (f32 astype -> rms_norm -> matmul), then launch collapse_norm_l.
        var y_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_f);
        try mlx.check(mlx.mlx_astype(&y_f, stream, .float32, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, y_f, &[_]c_int{ 1, L, HC * D }, 3, s));
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{HC * D}, 1, .float32, s));
        var z_n = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_n);
        try mlx.check(mlx.mlx_fast_rms_norm(&z_n, flat, ones, @floatCast(NORM_EPS), s));
        var fnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fnt);
        try mlx.check(mlx.mlx_transpose(&fnt, fn_rows, s));
        var mix = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mix);
        try mlx.check(mlx.mlx_matmul(&mix, z_n, fnt, s));
        try rig.launch(&collapse_norm_l, CollapseNorm.geometry(.{}, .{ .rows = L, .n = D, .k = HC }).?, &.{ stream, mix, scale, base, nw, ne });
        const ours = try a.dupe(u8, rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try rig.bytesOf(&.{ got.x, got.post, got.comb }), ours);
    }
    // 1. pooled_slots
    {
        var c = kit.Case(PooledSlots).init(a, &pooled_slots_l, .{});
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 3, .n = 1, .k = DH }, .random, 7));
        try c.run();
        const ours = try a.dupe(u8, c.outBytes());
        defer a.free(ours);
        const pos = [_]u32{ 7, 5, 7 };
        const ix = glm5.Indexer{ .heads = IH, .head_dim = DH, .topk = 64, .kpool = KPOOL };
        var outs: [1]mlx.mlx_array = undefined;
        const made = try glm5.withPooledKeysSlots(s, c.args[0], c.args[3..6], &pos, c.args[1], ix, &outs);
        defer for (outs[0..made]) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try std.testing.expectEqual(@as(usize, 1), made);
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{outs[0]}), ours);
    }
    // 2. latent_decode (tail len=45 exercises both KB=32 MMA and scalar tail)
    {
        var c = kit.Case(LatentDecode).init(a, &latent_decode_l, .{});
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 3, .n = 16, .k = 45 }, .random, 7));
        try c.run();
        const ours = try a.dupe(u8, c.outBytes());
        defer a.free(ours);
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, c.args[0], &[_]c_int{ 1, 3, 16, R }, 4, s));
        var q_abs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_abs);
        try mlx.check(mlx.mlx_transpose_axes(&q_abs, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        const got = try glm5.latentDecode(s, q_abs, c.args[2..5], 0.05);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), ours);
    }
    // 3. sparseLatentDecodeSlots (chains dec_score_slots -> topk_expand_slots -> sparse_latent_decode)
    {
        const C = 2;
        const H = 16;
        const P_MAX = 24;
        const SEL_K = 16;
        const KLEN = P_MAX * KPOOL + 2;
        var rig = metal.Rig.init(a);
        defer rig.deinit();
        var prng = std.Random.DefaultPrng.init(9);
        const rng = prng.random();
        const q_v = try a.alloc(f64, C * H * R);
        defer a.free(q_v);
        const qi_v = try a.alloc(f64, C * IH * DH);
        defer a.free(qi_v);
        const w_v = try a.alloc(f64, C * IH);
        defer a.free(w_v);
        const k_v = try a.alloc(f64, C * KLEN * R);
        defer a.free(k_v);
        const ic_v = try a.alloc(f64, C * KLEN * 2 * DH);
        defer a.free(ic_v);
        kit.uniform(rng, q_v, -1.5, 1.5);
        kit.uniform(rng, qi_v, -1.5, 1.5);
        kit.uniform(rng, w_v, -0.5, 0.5);
        kit.uniform(rng, k_v, -1.5, 1.5);
        kit.uniform(rng, ic_v, -1.5, 1.5);
        const q = try rig.input(act, &.{ C, H, R }, q_v);
        const qi = try rig.input(act, &.{ 1, C, IH, DH }, qi_v);
        const w_raw = try rig.input(.float32, &.{ 1, C, IH }, w_v);
        const dh_sc = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, DH)));
        defer _ = mlx.mlx_array_free(dh_sc);
        var w_sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_sc);
        try mlx.check(mlx.mlx_multiply(&w_sc, w_raw, dh_sc, s));
        var ks: [C]mlx.mlx_array = undefined;
        var ics: [C]mlx.mlx_array = undefined;
        for (0..C) |i| {
            ks[i] = try rig.input(act, &.{ KLEN, R }, k_v[i * KLEN * R ..][0 .. KLEN * R]);
            ics[i] = try rig.input(act, &.{ KLEN, 2 * DH }, ic_v[i * KLEN * 2 * DH ..][0 .. KLEN * 2 * DH]);
        }
        const pos = [_]u32{ KLEN - 1, KLEN - 2 };
        var sc_meta: [3 + glm5.SPARSE_DECODE_SLOTS]f64 = @splat(0);
        sc_meta[1] = P_MAX;
        for (0..C) |i| sc_meta[3 + i] = @floatFromInt(pos[i]);
        const sc_meta_a = try rig.input(.int32, &.{sc_meta.len}, &sc_meta);
        var sc_ins: [3 + glm5.SPARSE_DECODE_SLOTS]mlx.mlx_array = undefined;
        sc_ins[0] = qi;
        sc_ins[1] = w_sc;
        sc_ins[2] = sc_meta_a;
        for (0..glm5.SPARSE_DECODE_SLOTS) |i| sc_ins[3 + i] = ics[@min(i, C - 1)];
        try rig.launch(&dec_score_slots_l, DecScoreSlots.geometry(.{}, .{ .rows = C, .n = P_MAX, .k = DH }).?, &sc_ins);
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_array_set(&scores, rig.output(0)));
        const tk_meta = [_]f64{ P_MAX, @floatFromInt(pos[0]), @floatFromInt(pos[1]) };
        const tk_meta_a = try rig.input(.int32, &.{3}, &tk_meta);
        try rig.launch(&topk_expand_slots_l, TopkExpandSlots.geometry(.{}, .{ .rows = C, .n = SEL_K, .k = P_MAX }).?, &.{ scores, tk_meta_a });
        var sel = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sel);
        try mlx.check(mlx.mlx_array_set(&sel, rig.output(0)));
        var at_meta: [2 + glm5.SPARSE_DECODE_SLOTS]f64 = @splat(0);
        const sb: i32 = @bitCast(@as(f32, 0.05));
        at_meta[0] = @floatFromInt(sb);
        for (0..C) |i| at_meta[2 + i] = KLEN;
        const at_meta_a = try rig.input(.int32, &.{at_meta.len}, &at_meta);
        var at_ins: [3 + glm5.SPARSE_DECODE_SLOTS]mlx.mlx_array = undefined;
        at_ins[0] = q;
        at_ins[1] = sel;
        at_ins[2] = at_meta_a;
        for (0..glm5.SPARSE_DECODE_SLOTS) |i| at_ins[3 + i] = ks[@min(i, C - 1)];
        const out_w = SEL_K * KPOOL + KPOOL - 1;
        try rig.launch(&sparse_latent_decode_l, SparseLatentDecode.geometry(.{}, .{ .rows = C, .n = H, .k = out_w }).?, &at_ins);
        const ours = try a.dupe(u8, rig.outputBytes());
        defer a.free(ours);
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q, &[_]c_int{ 1, C, H, R }, 4, s));
        var q_abs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_abs);
        try mlx.check(mlx.mlx_transpose_axes(&q_abs, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        const ix = glm5.Indexer{ .heads = IH, .head_dim = DH, .topk = SEL_K * KPOOL, .kpool = KPOOL };
        const got = try glm5.sparseLatentDecodeSlots(s, q_abs, qi, w_raw, &ks, &ics, &pos, ix, 0.05);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqualSlices(u8, try rig.bytesOf(&.{got}), ours);
    }
    // 4. indexer_simd
    {
        var c = kit.Case(IndexerSimd).init(a, &indexer_simd_l, .{});
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 12, .n = 48, .k = DH }, .random, 11));
        try c.run();
        const ours = try a.dupe(u8, c.outBytes());
        defer a.free(ours);
        const got = (try glm5.indexerScoresSimd(s, c.args[0], c.args[2], c.args[1], 8, KPOOL)).?;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), ours);
    }
}

test "kernel contract glm5: every registered kernel passes gates 1-4" {
    if (!@import("builtin").os.tag.isDarwin() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(set.kernels.items.len, t.passed);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}
