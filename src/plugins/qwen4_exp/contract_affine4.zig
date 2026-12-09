//! moe_affine4's two decode dispatches in the kernel contract: gate+up+SwiGLU over a token's top-k affine-4 experts
//! (plus the ungated shared expert's slices) and the score-weighted down sum (plus the gated or ungated shared
//! expert). Each output is held to float64 on the kernels' own formula, a group's `s * dot(q, x) + b * sum(x)`, with
//! its chain of roundings priced; chained, the two launches are `moe_affine4.decode`'s bytes. Rows are the top-k (one
//! token); gate+up: n = the expert width, k = hidden; down: n = hidden, k = the expert width.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const host = @import("../../sdk/testing/kernel_contract/host.zig");
const fa = @import("../../sdk/blocks/mlp/fused_activations.zig");
const moe_affine4 = @import("../../sdk/blocks/moe/moe_affine4.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const DT: mlx.mlx_dtype = .bfloat16;
const GS: usize = 64;
const UT: f64 = 0x1p-8;
const FLOOR: f64 = 0x1p-133;

const gateup_in = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" };
const downred_in = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "scores", "sdown", "glog", "sd_q", "sd_scales", "sd_biases" };
const launches = [2]metal.Launch{
    .{ .name = "mlxserve_moe_a4_gateup", .inputs = &gateup_in, .outputs = &.{"y"}, .source = moe_affine4.GATEUP_SOURCE, .header = moe_affine4.DOT16, .tg_bytes = 0, .m1 = 576, .m2 = 576 },
    .{ .name = "mlxserve_moe_a4_downred", .inputs = &downred_in, .outputs = &.{"y"}, .source = moe_affine4.DOWNRED_SOURCE, .header = moe_affine4.DOT16, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 },
};

pub const Part = enum { gateup, downred };
/// The layer's shared expert: none, gated (pre-computed down row + logit added in epilogue),
/// ungated (one extra slice through both kernels), or fused_gated (one extra slice with independent
/// bit-width, sigmoid-gated in downred epilogue).
pub const Shared = enum { none, gated, ungated, fused_gated };

pub const Affine4 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    part: Part,
    shared: Shared,
    bits: u32 = 4,
    sh_bits: u32 = 4,
    sh_gs: u32 = GS,
    kl_override: ?c_int = null,
    toks: usize = 1,
    /// Fill both dispatches' inputs (the drift guard chains them).
    both: bool = false,
    sp: spec.Spec = undefined,
    /// gate, up, down; then the fused shared expert's gate, up, down.
    banks: [6]host.Affine = @splat(.{ .bits = 4, .gs = GS, .n = 0, .k = 0 }),
    shape: Shape = undefined,
    x: []f64 = &.{},
    act: []f64 = &.{},
    inds: []f64 = &.{},
    scores: []f64 = &.{},
    sdown: []f64 = &.{},
    glog: []f64 = &.{},
    table: []f64 = &.{},
    dv: []f64 = &.{},
    dm: []f64 = &.{},
    gu: [15]mlx.mlx_array = undefined,
    dn: [11]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    pub fn init(a: std.mem.Allocator, part: Part, shared: Shared, bits: u32) Affine4 {
        return initToks(a, part, shared, bits, 1);
    }

    pub fn initToks(a: std.mem.Allocator, part: Part, shared: Shared, bits: u32, toks: usize) Affine4 {
        return initFull(a, part, shared, bits, bits, toks);
    }

    pub fn initFull(a: std.mem.Allocator, part: Part, shared: Shared, bits: u32, sh_bits: u32, toks: usize) Affine4 {
        return initFullGs(a, part, shared, bits, sh_bits, GS, null, toks);
    }

    pub fn initFullGs(a: std.mem.Allocator, part: Part, shared: Shared, bits: u32, sh_bits: u32, sh_gs: u32, kl_override: ?c_int, toks: usize) Affine4 {
        var bks: [6]host.Affine = @splat(.{ .bits = bits, .gs = GS, .n = 0, .k = 0 });
        for (bks[3..6]) |*b| {
            b.bits = sh_bits;
            b.gs = sh_gs;
        }
        return .{
            .rig = metal.Rig.init(a),
            .launch = &launches[@backingInt(part)],
            .part = part,
            .shared = shared,
            .bits = bits,
            .sh_bits = sh_bits,
            .sh_gs = sh_gs,
            .kl_override = kl_override,
            .toks = toks,
            .banks = bks,
        };
    }

    pub fn deinit(self: *Affine4) void {
        const a = self.rig.a;
        self.rig.deinit();
        for (&self.banks) |*b| b.deinit(a);
        self.freeVecs();
        a.free(self.table);
    }

    fn freeVecs(self: *Affine4) void {
        const a = self.rig.a;
        for ([_]*[]f64{ &self.x, &self.act, &self.inds, &self.scores, &self.sdown, &self.glog, &self.dv, &self.dm }) |p| {
            a.free(p.*);
            p.* = &.{};
        }
    }

    /// Fused shared slices: one expert width (SE = 1) for ungated or fused_gated.
    fn se(self: *const Affine4) usize {
        return @intFromBool(self.shared == .ungated or self.shared == .fused_gated);
    }

    fn hiddenOf(part: Part, shape: Shape) usize {
        return if (part == .gateup) shape.k else shape.n;
    }

    fn interOf(part: Part, shape: Shape) usize {
        return if (part == .gateup) shape.n else shape.k;
    }

    /// The wrapper's dispatch: ROWS output rows per simdgroup, SGS per threadgroup; gate+up's z the slots, down's TOKS.
    fn geometryOf(self: *const Affine4, part: Part, shape: Shape) ?metal.Geometry {
        const h = hiddenOf(part, shape);
        const i = interOf(part, shape);
        const rows_per_sg = moe_affine4.ROWS;
        const sgs = moe_affine4.SGS;
        const unit: usize = @intCast(rows_per_sg * sgs);
        if (shape.rows == 0 or h % 16 != 0 or i % 16 != 0 or h % GS != 0 or i % GS != 0 or h % self.sh_gs != 0 or i % self.sh_gs != 0 or h % unit != 0 or i % unit != 0) return null;
        const topk: c_int = @intCast(shape.rows);
        const toks: c_int = @intCast(self.toks);
        const ch: c_int = @intCast(h);
        const ci: c_int = @intCast(i);
        const s: c_int = @intCast(self.se());
        const si: c_int = s * ci;
        const gu_z: c_int = toks * (topk + s);
        const sh_bits: c_int = if (s > 0) @intCast(self.sh_bits) else @intCast(self.bits);
        const sh_gs: c_int = if (s > 0) @intCast(self.sh_gs) else GS;
        const kl: c_int = self.kl_override orelse moe_affine4.downRedKl(ci, ch, si, device.naxAvailable());
        var g: metal.Geometry = undefined;
        if (part == .gateup) {
            g = .{ .grid = .{ 32, @divExact(ci, rows_per_sg), gu_z }, .tg = .{ 32, sgs, 1 } };
            g.out(&.{ gu_z, ci }, DT);
        } else {
            const groups = @divExact(@as(c_int, 32), kl);
            if (@rem(ch, rows_per_sg * groups * sgs) != 0) return null;
            g = .{ .grid = .{ 32, @divExact(ch, rows_per_sg * groups), toks }, .tg = .{ 32, sgs, 1 } };
            if (toks == 1) g.out(&.{ch}, DT) else g.out(&.{ toks, ch }, DT);
        }
        g.dtype("T", DT);
        g.int("ROWS", rows_per_sg);
        if (part == .gateup) {
            g.int("K", ch);
            g.int("N", ci);
            g.int("GS", GS);
            g.int("TOPK", topk);
            g.int("SE", s);
            g.int("TOKS", toks);
            g.int("BITS", self.bits);
            g.int("SH_BITS", sh_bits);
            g.int("SH_GS", sh_gs);
        } else {
            g.int("I", ci);
            g.int("H", ch);
            g.int("GS", GS);
            g.int("TOPK", topk);
            g.int("TOKS", toks);
            g.int("SHARED", @intFromBool(self.shared == .gated));
            g.int("SI", si);
            g.int("BITS", self.bits);
            g.int("SH_BITS", sh_bits);
            g.int("SH_GS", sh_gs);
            g.int("SH_GATED", @intFromBool(self.shared == .fused_gated));
            g.int("KL", kl);
        }
        return g;
    }

    pub fn geometry(self: *const Affine4, shape: Shape) ?metal.Geometry {
        return self.geometryOf(self.part, shape);
    }

    fn slots(self: *const Affine4) usize {
        return self.toks * (self.shape.rows + self.se());
    }

    pub fn prepare(self: *Affine4, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        self.freeVecs();
        if (self.table.len == 0) self.table = try host.read(a, try fa.swigluSigTable(self.rig.stream(), DT, std.heap.c_allocator), self.rig.stream());
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const topk = shape.rows;
        const h = hiddenOf(self.part, shape);
        const i = interOf(self.part, shape);
        const stress = fill == .stress;
        const up = self.part == .gateup or self.both;
        const down = self.part == .downred or self.both;
        if (up) for (self.banks[0..2]) |*b| try b.fill(a, rng, topk * i, h, DT, stress);
        if (down) try self.banks[2].fill(a, rng, topk * h, i, DT, stress);
        if (self.shared == .ungated or self.shared == .fused_gated) {
            if (up) for (self.banks[3..5]) |*b| try b.fill(a, rng, i, h, DT, stress);
            if (down) try self.banks[5].fill(a, rng, h, i, DT, stress);
        }
        self.x = try a.alloc(f64, self.toks * h);
        self.act = try a.alloc(f64, self.slots() * i);
        if (stress) {
            stressX(rng, self.x, h);
            stressX(rng, self.act, i);
        } else {
            // Positive under the non-finite fill: an infinite weight then gives one signed infinity however its
            // group's x is split over the lanes (mixed-sign partial sums would make it NaN on some splits only).
            const lo: f64 = if (fill == .nonfinite) 0.25 else -2;
            host.uniformInto(rng, self.x, lo, 2, DT);
            host.uniformInto(rng, self.act, lo, 2, DT);
        }
        self.inds = try a.alloc(f64, self.toks * topk);
        for (0..self.toks) |t| {
            const slice = self.inds[t * topk ..][0..topk];
            for (slice, 0..) |*v, j| v.* = @floatFromInt(j);
            rng.shuffle(f64, slice);
        }
        self.scores = try a.alloc(f64, self.toks * topk);
        for (self.scores) |*v| v.* = if (stress) 1 else host.rt(DT, 0.05 + 0.25 * rng.float(f64));
        self.sdown = try a.alloc(f64, self.toks * h);
        for (self.sdown) |*v| v.* = if (stress) 0 else host.rt(DT, -1 + 2 * rng.float(f64));
        self.glog = try a.alloc(f64, self.toks);
        for (self.glog) |*v| v.* = host.rt(DT, -3 + 6 * rng.float(f64));
        if (fill == .nonfinite) {
            // NaN in a scale, +Inf and -Inf in a bias, each in its own slot's own output row's first group:
            // one output each goes non-finite (gate+up: that slot's row; down: that row of the sum).
            const bk = if (self.part == .gateup) [3]usize{ 0, 1, 0 } else [3]usize{ 2, 2, 2 };
            const n = shape.n;
            const k = shape.k;
            for (0..3) |e| {
                const r = self.expert(e) * n + e;
                const g = r * (k / GS);
                switch (e) {
                    0 => self.banks[bk[e]].scales[g] = std.math.nan(f64),
                    1 => self.banks[bk[e]].biases[g] = std.math.inf(f64),
                    else => self.banks[bk[e]].biases[g] = -std.math.inf(f64),
                }
            }
            if (self.shared == .fused_gated) {
                const sbk: usize = if (self.part == .gateup) 3 else 5;
                const sgrp = k / self.sh_gs;
                self.banks[sbk].scales[3 * sgrp] = std.math.nan(f64);
                self.banks[sbk].biases[4 * sgrp] = std.math.inf(f64);
                if (self.part == .downred and self.toks > 1) self.glog[self.toks - 1] = std.math.nan(f64);
            }
        }
        try self.bind();
        return true;
    }

    fn bank3(rig: *metal.Rig, b: *const host.Affine, lead: ?usize, n: usize, k: usize) ![3]mlx.mlx_array {
        const ci: c_int = @intCast(n);
        const wpr: c_int = @intCast(k * b.bits / 32);
        const gpr: c_int = @intCast(k / b.gs);
        var w: [3]mlx.mlx_array = undefined;
        if (lead) |e| {
            const ce: c_int = @intCast(e);
            w[0] = try rig.input(.uint32, &.{ ce, ci, wpr }, b.words);
            w[1] = try rig.input(DT, &.{ ce, ci, gpr }, b.scales);
            w[2] = try rig.input(DT, &.{ ce, ci, gpr }, b.biases);
        } else {
            w[0] = try rig.input(.uint32, &.{ ci, wpr }, b.words);
            w[1] = try rig.input(DT, &.{ ci, gpr }, b.scales);
            w[2] = try rig.input(DT, &.{ ci, gpr }, b.biases);
        }
        return w;
    }

    /// The inputs in each kernel's order, bound as the wrapper binds them: absent shared operands are the routed
    /// banks again (gate+up's, down's) and the scores (the gated expert's row and logit), which the kernels never read.
    fn bind(self: *Affine4) !void {
        const rig = &self.rig;
        rig.reset();
        const topk = self.shape.rows;
        const toks = self.toks;
        const h = hiddenOf(self.part, self.shape);
        const i = interOf(self.part, self.shape);
        const ci: c_int = @intCast(i);
        const ind = if (toks == 1)
            try rig.input(.uint32, &.{@intCast(topk)}, self.inds)
        else
            try rig.input(.uint32, &.{ @intCast(toks), @intCast(topk) }, self.inds);
        const has_fused_sh = self.shared == .ungated or self.shared == .fused_gated;
        if (self.part == .gateup or self.both) {
            const g = try bank3(rig, &self.banks[0], topk, i, h);
            const u = try bank3(rig, &self.banks[1], topk, i, h);
            const sg = if (has_fused_sh) try bank3(rig, &self.banks[3], null, i, h) else g;
            const su = if (has_fused_sh) try bank3(rig, &self.banks[4], null, i, h) else u;
            const xin = if (toks == 1) try rig.input(DT, &.{@intCast(h)}, self.x) else try rig.input(DT, &.{ @intCast(toks), @intCast(h) }, self.x);
            self.gu = .{ xin, g[0], g[1], g[2], u[0], u[1], u[2], ind, try rig.input(DT, &.{65536}, self.table), sg[0], sg[1], sg[2], su[0], su[1], su[2] };
        }
        if (self.part == .downred or self.both) {
            const d = try bank3(rig, &self.banks[2], topk, h, i);
            const sd = if (has_fused_sh) try bank3(rig, &self.banks[5], null, h, i) else d;
            const scores = if (toks == 1)
                try rig.input(DT, &.{@intCast(topk)}, self.scores)
            else
                try rig.input(DT, &.{ @intCast(toks), @intCast(topk) }, self.scores);
            const gated = self.shared == .gated;
            const needs_glog = gated or self.shared == .fused_gated;
            const sdown = if (gated) (if (toks == 1) try rig.input(DT, &.{@intCast(h)}, self.sdown) else try rig.input(DT, &.{ @intCast(toks), @intCast(h) }, self.sdown)) else scores;
            const glog = if (needs_glog) try rig.input(DT, &.{@intCast(toks)}, self.glog) else scores;
            self.dn = .{ try rig.input(DT, &.{ @intCast(self.slots()), ci }, self.act), d[0], d[1], d[2], ind, scores, sdown, glog, sd[0], sd[1], sd[2] };
        }
    }

    pub fn run(self: *Affine4) !void {
        const g = self.geometry(self.shape).?;
        if (self.part == .gateup) try self.rig.launch(self.launch, g, &self.gu) else try self.rig.launch(self.launch, g, &self.dn);
    }

    pub fn count(self: *const Affine4) usize {
        return if (self.part == .gateup) self.slots() * self.shape.n else self.toks * self.shape.n;
    }

    fn expert(self: *const Affine4, e: usize) usize {
        return @intFromFloat(self.inds[e]);
    }

    /// Row `r` of `b` against `x` on the kernels' formula: per group `s * sum(q x) + b * sum(x)`, and its magnitude.
    fn rowDot(b: *const host.Affine, r: usize, x: []const f64) [2]f64 {
        var v: f64 = 0;
        var m: f64 = 0;
        for (0..b.k / b.gs) |gi| {
            var qx: f64 = 0;
            var qm: f64 = 0;
            var xs: f64 = 0;
            var xm: f64 = 0;
            for (gi * b.gs..(gi + 1) * b.gs) |i| {
                const q: f64 = @floatFromInt(b.codes[r * b.k + i]);
                qx += q * x[i];
                qm += @abs(q * x[i]);
                xs += x[i];
                xm += @abs(x[i]);
            }
            const s = b.scales[r * (b.k / b.gs) + gi];
            const bb = b.biases[r * (b.k / b.gs) + gi];
            v += s * qx + bb * xs;
            m += @abs(s) * qm + @abs(bb) * xm;
        }
        return .{ v, m };
    }

    /// Every slot's dot products (gate and up, or down per slot plus the ungated shared row), once a prepare.
    fn dots(self: *Affine4) !void {
        if (self.dv.len > 0) return;
        const a = self.rig.a;
        const n = self.shape.n;
        const k = self.shape.k;
        const topk = self.shape.rows;
        const nb: usize = if (self.part == .gateup) 2 else 1;
        self.dv = try a.alloc(f64, nb * self.slots() * n);
        self.dm = try a.alloc(f64, nb * self.slots() * n);
        const stride = topk + self.se();
        for (0..nb) |bi| for (0..self.slots()) |s| for (0..n) |j| {
            const tok = s / stride;
            const e = s % stride;
            const sh = e >= topk;
            const at = (bi * self.slots() + s) * n + j;
            const d = if (self.part == .gateup)
                rowDot(&self.banks[bi + @as(usize, if (sh) 3 else 0)], if (sh) j else self.expert(tok * topk + e) * n + j, self.x[tok * k ..][0..k])
            else
                rowDot(&self.banks[if (sh) 5 else 2], if (sh) j else self.expert(tok * topk + e) * n + j, self.act[s * k ..][0..k]);
            self.dv[at] = d[0];
            self.dm[at] = d[1];
        };
    }

    fn silu(v: f64) f64 {
        return v / (1 + @exp(-v));
    }

    /// The outputs on dot products `dv`: with `exact`, the float64 function and each output's allowance (gate 3);
    /// else the kernel's own rounding chain after its sums (gates 1 and 4).
    fn epilogue(self: *const Affine4, dv: []const f64, dm: []const f64, exact: bool, want: []f64, allow: []f64) void {
        const n = self.shape.n;
        const dep = self.sp.depth(self.shape);
        if (self.part == .gateup) {
            const sn = self.slots() * n;
            for (want, allow, 0..) |*y, *l, at| {
                if (!exact) {
                    const gt = host.rt(DT, dv[at]);
                    y.* = host.rt(DT, gt * self.table[spec.toBf16(@floatCast(gt))]) * host.rt(DT, dv[sn + at]);
                    l.* = 0;
                    continue;
                }
                const g = dv[at];
                const u = dv[sn + at];
                const sg = silu(g);
                y.* = sg * u;
                // Each sum's error and its rounding to T; SiLU's slope is at most 1.1; the table's rounding and the
                // product's; the final multiply's.
                const eg = gamma32(dep) * dm[at];
                const eu = gamma32(dep) * dm[sn + at];
                const dg = eg + UT * (@abs(g) + eg);
                const du = eu + UT * (@abs(u) + eu);
                const ds = 1.1 * dg + 2 * UT * (@abs(sg) + 1.1 * dg);
                const work = @abs(u) * ds + (@abs(sg) + ds) * du;
                l.* = work + UT * (@abs(y.*) + work) + FLOOR;
            }
            return;
        }
        const topk = self.shape.rows;
        const stride = topk + self.se();
        for (0..self.toks) |tok| for (0..n) |j| {
            const out_idx = tok * n + j;
            const y = &want[out_idx];
            const l = &allow[out_idx];
            var v: f64 = 0;
            var mag: f64 = 0;
            for (0..topk) |e| {
                const s = tok * stride + e;
                const sc_i = tok * topk + e;
                v += self.scores[sc_i] * dv[s * n + j];
                mag += @abs(self.scores[sc_i]) * dm[s * n + j];
            }
            if (self.shared == .ungated) {
                const sh_s = tok * stride + topk;
                v += dv[sh_s * n + j];
                mag += dm[sh_s * n + j];
            }
            const ev = gamma32(dep) * mag;
            if (self.shared == .fused_gated) {
                const sh_s = tok * stride + topk;
                const sv = dv[sh_s * n + j];
                const smag = dm[sh_s * n + j];
                const esv = gamma32(dep) * smag;
                const sig = 1 / (1 + @exp(-self.glog[tok]));
                if (!exact) {
                    y.* = host.rt(DT, v) + host.rt(DT, host.rt(DT, sig) * host.rt(DT, sv));
                    l.* = 0;
                    continue;
                }
                y.* = v + sig * sv;
                const dsig = UT * sig + 0x1p-20;
                const dsd = esv + UT * (@abs(sv) + esv);
                const work = ev + UT * (@abs(v) + ev) + @abs(sv) * dsig + sig * dsd + UT * (@abs(sig * sv) + @abs(sv) * dsig + sig * dsd) + 0x1p-24 * (@abs(v) + @abs(sig * sv));
                l.* = work + UT * (@abs(y.*) + work) + FLOOR;
                continue;
            }
            if (self.shared != .gated) {
                y.* = v;
                l.* = ev + UT * (@abs(v) + ev) + FLOOR;
                continue;
            }
            const sig = 1 / (1 + @exp(-self.glog[tok]));
            const sd = self.sdown[out_idx];
            if (!exact) {
                y.* = host.rt(DT, v) + host.rt(DT, host.rt(DT, sig) * sd);
                l.* = 0;
                continue;
            }
            y.* = v + sig * sd;
            // T(v), the sigmoid (precise exp, then T), its product with the shared row, the f32 add, the output.
            const dsig = UT * sig + 0x1p-20;
            const work = ev + UT * (@abs(v) + ev) + @abs(sd) * dsig + UT * @abs(sig * sd) + 0x1p-24 * (@abs(v) + @abs(sig * sd));
            l.* = work + UT * (@abs(y.*) + work) + FLOOR;
        };
    }

    /// The kernel's rounding chain on exact sums (gate 4).
    pub fn reference(self: *Affine4, want: []f64, mag: []f64) !void {
        try self.dots();
        self.epilogue(self.dv, self.dm, false, want, mag);
    }

    /// fp32 sums of the integer stress terms are exact in any order; fp16 and bf16 sums are run for the first 32
    /// outputs of every slot: a lower bound on their miss.
    pub fn simulate(self: *Affine4, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.dots();
        const a = self.rig.a;
        const scratch = try a.alloc(f64, out.len);
        defer a.free(scratch);
        if (acc == .f32) {
            for (self.dm) |m| if (m >= 0x1p24) return error.StressPastExact;
            return self.epilogue(self.dv, self.dm, false, out, scratch);
        }
        const dv = try a.dupe(f64, self.dv);
        defer a.free(dv);
        const n = self.shape.n;
        const k = self.shape.k;
        const topk = self.shape.rows;
        const t = try a.alloc(f64, k);
        defer a.free(t);
        const nb: usize = if (self.part == .gateup) 2 else 1;
        const stride = topk + self.se();
        for (0..nb) |bi| for (0..self.slots()) |s| for (0..n) |j| {
            const tok = s / stride;
            const e = s % stride;
            const sh = e >= topk;
            const b = &self.banks[if (self.part == .gateup) bi + @as(usize, if (sh) 3 else 0) else if (sh) 5 else 2];
            const r = if (sh) j else self.expert(tok * topk + e) * n + j;
            const xr = if (self.part == .gateup) self.x[tok * k ..][0..k] else self.act[s * k ..][0..k];
            for (t, xr, 0..) |*o, v, i| {
                const q: f64 = @floatFromInt(b.codes[r * k + i]);
                o.* = v * (q * b.scales[(r * k + i) / b.gs] + b.biases[(r * k + i) / b.gs]);
            }
            dv[(bi * self.slots() + s) * n + j] = spec.sumIn(acc, order, t);
        };
        self.epilogue(dv, self.dm, false, out, scratch);
    }

    /// Gate 1 on the kernel's chain, gate 3 against the float64 function within each output's allowance.
    pub fn check(self: *Affine4, at: spec.Gate) !?[]const u8 {
        try self.dots();
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        self.epilogue(self.dv, self.dm, at == .shapes, buf[0..n], buf[n .. 2 * n]);
        const out = self.rig.outputBytes();
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(.bf16, out, i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }

    /// Both dispatches through the declared launches, then `moe_affine4.decode` on the same inputs: the bytes of
    /// the weighted down sum, ours and the wrapper's.
    pub fn chained(self: *Affine4) ![2][]const u8 {
        const a = self.rig.a;
        const gshape: Shape = .{ .rows = self.shape.rows, .n = interOf(self.part, self.shape), .k = hiddenOf(self.part, self.shape) };
        const dshape: Shape = .{ .rows = self.shape.rows, .n = gshape.k, .k = gshape.n };
        try self.rig.launch(&launches[0], self.geometryOf(.gateup, gshape).?, &self.gu);
        var act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act);
        try mlx.check(mlx.mlx_array_set(&act, self.rig.output(0)));
        var dn = self.dn;
        dn[0] = act;
        try self.rig.launch(&launches[1], self.geometryOf(.downred, dshape).?, &dn);
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);
        const gu = self.gu;
        const B = moe_affine4.Bank;
        const shared: ?moe_affine4.Shared = if (self.shared == .gated) .{ .down = dn[6], .logit = dn[7] } else null;
        const ungated: ?moe_affine4.Ungated = if (self.shared == .ungated) .{ .gate = B{ .w = gu[9], .s = gu[10], .b = gu[11] }, .up = B{ .w = gu[12], .s = gu[13], .b = gu[14] }, .down = B{ .w = dn[8], .s = dn[9], .b = dn[10] } } else null;
        const prev_kl = moe_affine4.downred_kl_override;
        if (self.kl_override) |ov| moe_affine4.downred_kl_override = ov;
        defer moe_affine4.downred_kl_override = prev_kl;
        const y = if (self.shared == .fused_gated)
            (try moe_affine4.decodeFused(self.rig.stream(), gu[0], B{ .w = gu[1], .s = gu[2], .b = gu[3] }, B{ .w = gu[4], .s = gu[5], .b = gu[6] }, B{ .w = dn[1], .s = dn[2], .b = dn[3] }, null, .{ .gate = B{ .w = gu[9], .s = gu[10], .b = gu[11] }, .up = B{ .w = gu[12], .s = gu[13], .b = gu[14] }, .down = B{ .w = dn[8], .s = dn[9], .b = dn[10] }, .group_size = self.sh_gs, .logit = dn[7] }, gu[7], dn[5], gu[8], GS)) orelse return error.Declined
        else if (self.toks == 1)
            (try moe_affine4.decode(self.rig.stream(), gu[0], B{ .w = gu[1], .s = gu[2], .b = gu[3] }, B{ .w = gu[4], .s = gu[5], .b = gu[6] }, B{ .w = dn[1], .s = dn[2], .b = dn[3] }, null, shared, ungated, gu[7], dn[5], gu[8], GS)) orelse return error.Declined
        else
            (try moe_affine4.decodeRows(self.rig.stream(), gu[0], B{ .w = gu[1], .s = gu[2], .b = gu[3] }, B{ .w = gu[4], .s = gu[5], .b = gu[6] }, B{ .w = dn[1], .s = dn[2], .b = dn[3] }, null, shared, gu[7], dn[5], gu[8], GS)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

fn gamma32(d: usize) f64 {
    return spec.gamma(@floatFromInt(d), 0x1p-24);
}

/// Mirrored integer rows (`host.mirroredWide`) with the second half reversed: lane-strided partial sums leave fp16's
/// grid while the whole row stays a small integer.
fn stressX(rng: std.Random, v: []f64, k: usize) void {
    host.mirroredWide(rng, v, k);
    const h = k / 2;
    for (0..v.len / k) |r| std.mem.reverse(f64, v[r * k + h ..][0 .. k - h]);
}

/// A row's sums: its K terms behind the dequant and the product, the top-k slots and the simdgroup's sum.
fn depth(shape: Shape) usize {
    return shape.k + shape.rows + 8;
}

fn specOf(comptime name: []const u8, served: []const Shape) spec.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        // n: whole groups; k: one pass of the 32 lanes over 16 values, in whole groups.
        .tiles = .{ .{}, .{ .size = GS, .step = GS, .min = GS }, .{ .size = 512, .step = GS, .min = GS } },
        .served = served,
    };
}

fn add(set: *kc.Set, comptime name: []const u8, part: Part, shared: Shared, bits: u32, served: []const Shape) !void {
    try addToks(set, name, part, shared, bits, 1, served);
}

fn addToks(set: *kc.Set, comptime name: []const u8, part: Part, shared: Shared, bits: u32, toks: usize, served: []const Shape) !void {
    var k = Affine4.initToks(set.a, part, shared, bits, toks);
    k.sp = specOf(name, served);
    try set.add(Affine4, k, k.sp, null);
}

/// Flash Next: top-10 of 640-wide experts over hidden 2560, a gated shared expert; the ungated arm (Flint) on a
/// smaller layer; 3-bit affine on Qwen3-Coder-30B-A3B (top-8 of 768-wide experts over hidden 2048).
pub fn register(set: *kc.Set) !void {
    try add(set, "moe_affine4 gate+up bf16 (top-10, 640 x 2560)", .gateup, .none, 4, &.{.{ .rows = 10, .n = 640, .k = 2560 }});
    try add(set, "moe_affine4 gate+up bf16 (top-6 + an ungated shared slice)", .gateup, .ungated, 4, &.{.{ .rows = 6, .n = 256, .k = 1024 }});
    try add(set, "moe_affine4 down+reduce bf16 (top-10, a gated shared expert)", .downred, .gated, 4, &.{.{ .rows = 10, .n = 2560, .k = 640 }});
    try add(set, "moe_affine4 down+reduce bf16 (top-10, no shared expert)", .downred, .none, 4, &.{.{ .rows = 10, .n = 2560, .k = 640 }});
    try add(set, "moe_affine4 down+reduce bf16 (top-6 + an ungated shared slice)", .downred, .ungated, 4, &.{.{ .rows = 6, .n = 1024, .k = 256 }});
    try add(set, "moe_affine4 gate+up bf16 3-bit (top-8, 768 x 2048)", .gateup, .none, 3, &.{.{ .rows = 8, .n = 768, .k = 2048 }});
    try add(set, "moe_affine4 gate+up bf16 3-bit (top-6 + an ungated shared slice)", .gateup, .ungated, 3, &.{.{ .rows = 6, .n = 256, .k = 1024 }});
    try add(set, "moe_affine4 down+reduce bf16 3-bit (top-8, no shared expert)", .downred, .none, 3, &.{.{ .rows = 8, .n = 2048, .k = 768 }});
    try add(set, "moe_affine4 down+reduce bf16 3-bit (top-6 + an ungated shared slice)", .downred, .ungated, 3, &.{.{ .rows = 6, .n = 1024, .k = 256 }});
    // Qwen4-35B-A3B's 8-bit pack: top-8 of 512-wide experts over hidden 2048, a gated shared expert; the other widths.
    try add(set, "moe_affine4 gate+up bf16 8-bit (top-8, 512 x 2048)", .gateup, .none, 8, &.{.{ .rows = 8, .n = 512, .k = 2048 }});
    try add(set, "moe_affine4 down+reduce bf16 8-bit (top-8, a gated shared expert)", .downred, .gated, 8, &.{.{ .rows = 8, .n = 2048, .k = 512 }});
    inline for (.{ 2, 5, 6 }) |b| {
        try add(set, std.fmt.comptimePrint("moe_affine4 gate+up bf16 {d}-bit (top-8, 512 x 2048)", .{b}), .gateup, .none, b, &.{.{ .rows = 8, .n = 512, .k = 2048 }});
        try add(set, std.fmt.comptimePrint("moe_affine4 down+reduce bf16 {d}-bit (top-8, a gated shared expert)", .{b}), .downred, .gated, b, &.{.{ .rows = 8, .n = 2048, .k = 512 }});
    }
    // Multi-row verify/small-batch arm (TOKS=4): every served width, with and without gated shared expert.
    try addToks(set, "moe_affine4 down+reduce bf16 4-bit (4 rows, top-8, no shared expert)", .downred, .none, 4, 4, &.{.{ .rows = 8, .n = 2048, .k = 512 }});
    inline for (.{ 2, 3, 4, 5, 6, 8 }) |b| {
        try addToks(set, std.fmt.comptimePrint("moe_affine4 gate+up bf16 {d}-bit (4 rows, top-8, 512 x 2048)", .{b}), .gateup, .none, b, 4, &.{.{ .rows = 8, .n = 512, .k = 2048 }});
        try addToks(set, std.fmt.comptimePrint("moe_affine4 down+reduce bf16 {d}-bit (4 rows, top-8, a gated shared expert)", .{b}), .downred, .gated, b, 4, &.{.{ .rows = 8, .n = 2048, .k = 512 }});
    }
    // Fused mixed-width gated shared expert (explicit KL=8 independent of host GPU + mixed SH_GS=32).
    inline for (.{ 1, 4 }) |toks| {
        var kg = Affine4.initFullGs(set.a, .gateup, .fused_gated, 4, 8, if (toks == 4) 32 else GS, 8, toks);
        kg.sp = specOf(std.fmt.comptimePrint("moe_affine4 gate+up bf16 4+8b fused shared ({d} rows, 640 x 2560)", .{toks}), &.{.{ .rows = 10, .n = 640, .k = 2560 }});
        try set.add(Affine4, kg, kg.sp, null);
        var kd = Affine4.initFullGs(set.a, .downred, .fused_gated, 4, 8, if (toks == 4) 32 else GS, 8, toks);
        kd.sp = specOf(std.fmt.comptimePrint("moe_affine4 down+reduce bf16 4+8b fused shared KL=8 ({d} rows, 2560 x 640)", .{toks}), &.{.{ .rows = 10, .n = 2560, .k = 640 }});
        try set.add(Affine4, kd, kd.sp, null);
    }
}

// ── tests ──

test "kernel contract qwen4_exp: the affine-4 launches, chained, are moe_affine4.decode's bytes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    for ([_]u32{ 4, 3, 8, 2, 5, 6 }) |bits| for ([_]Shared{ .none, .gated, .ungated }) |sh| {
        var k = Affine4.init(a, .gateup, sh, bits);
        defer k.deinit();
        k.both = true;
        k.sp = specOf("t", &.{.{ .rows = 6, .n = 256, .k = 1024 }});
        try std.testing.expect(try k.prepare(.{ .rows = 6, .n = 256, .k = 1024 }, .random, 11 + bits));
        const got = try k.chained();
        defer a.free(got[0]);
        try std.testing.expectEqualSlices(u8, got[1], got[0]);
    };
    for ([_]Shared{ .none, .gated }) |sh| {
        var k = Affine4.initToks(a, .gateup, sh, 4, 4);
        defer k.deinit();
        k.both = true;
        k.sp = specOf("t", &.{.{ .rows = 6, .n = 256, .k = 1024 }});
        try std.testing.expect(try k.prepare(.{ .rows = 6, .n = 256, .k = 1024 }, .random, 41));
        const got = try k.chained();
        defer a.free(got[0]);
        try std.testing.expectEqualSlices(u8, got[1], got[0]);
    }
    for ([_]usize{ 1, 4 }) |toks| {
        var k = Affine4.initFullGs(a, .gateup, .fused_gated, 4, 8, if (toks == 4) 32 else GS, 8, toks);
        defer k.deinit();
        k.both = true;
        k.sp = specOf("t", &.{.{ .rows = 10, .n = 640, .k = 2560 }});
        try std.testing.expect(try k.prepare(.{ .rows = 10, .n = 640, .k = 2560 }, .random, 71 + toks));
        const got = try k.chained();
        defer a.free(got[0]);
        try std.testing.expectEqualSlices(u8, got[1], got[0]);
    }
}
