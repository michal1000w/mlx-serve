//! Muse Spark 5-gate kernel contracts:
//! 1. `msv_muse_qk_norm_rope` (NoPE & traditional-RoPE, solo & batched offsets, Q/K/V direct [B,H,S,D])
//! 2. `msv_muse_rms_norm_sigmoid_gate` (per-head RMSNorm * sigmoid(gate) with int64 strided x + offset qkvg)
//! 3. `msv_muse_pre_norm` (streaming FP32 -> bf16 pre-norm)
//! 4. `msv_muse_norm_add_norm` (plain & POST_SCALE InputScaleRMSNorm, streaming FP32 residual + next pre-norm)
//! 5. `msv_muse_expert_routing` (precise sigmoid + bias + deterministic top-K + all-NaN clamp)
//! 6. `msv_muse_post_expert_norm_combine` (direct & indexed via inv_perm, sequential k loop)
//! 7. `msv_muse_moe_gateup` & `msv_muse_moe_down` (2/3/4/5/6/8-bit affine g32/64/128, PreciseSwiGLU, nonfinite fallback)
//! Listed in `sdk/testing/kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const kernels = @import("kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

const EPS: f32 = 1e-5;
const POST_EPS: f32 = 1e-8;
const Q_SCALE: f32 = 5.4730064863875;
const ROPE_THETA: f32 = 500000.0;
const OUT_MULT: f32 = 0.17677669529663687;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn depthD(s: Shape) usize {
    return s.k;
}

fn depthOne(_: Shape) usize {
    return 1;
}

// ── Launch descriptors (M1/M2 limits calibrated via offline metal-tt) ──

const qk_launch = metal.Launch{
    .name = "msv_muse_qk_norm_rope",
    .inputs = &.{ "qkvg", "params", "scale", "eps", "offset", "log2_base" },
    .outputs = &.{ "q_out", "k_out", "v_out" },
    .source = kernels.QK_NORM_ROPE_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const gate_launch = metal.Launch{
    .name = "msv_muse_rms_norm_sigmoid_gate",
    .inputs = &.{ "x", "qkvg", "params", "eps" },
    .outputs = &.{"out"},
    .source = kernels.RMS_NORM_SIGMOID_GATE_SOURCE,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const pre_norm_launch = metal.Launch{
    .name = "msv_muse_pre_norm",
    .inputs = &.{ "stream", "pre_w", "pre_eps" },
    .outputs = &.{"normed"},
    .source = kernels.PRE_NORM_SOURCE,
    .tg_bytes = 64,
    .m1 = 1024,
    .m2 = 1024,
};

const nan_launch = metal.Launch{
    .name = "msv_muse_norm_add_norm",
    .inputs = &.{ "branch", "stream", "alpha", "beta", "post_w", "post_eps", "pre_w", "pre_eps" },
    .outputs = &.{ "new_stream", "normed" },
    .source = kernels.NORM_ADD_NORM_SOURCE,
    .tg_bytes = 64,
    .m1 = 1024,
    .m2 = 1024,
};

const route_launch = metal.Launch{
    .name = "msv_muse_expert_routing",
    .inputs = &.{ "logits", "bias", "params", "scalars" },
    .outputs = &.{ "inds", "weights" },
    .source = kernels.EXPERT_ROUTING_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const combine_launch = metal.Launch{
    .name = "msv_muse_post_expert_norm_combine",
    .inputs = &.{ "experts", "weights", "norm_w", "inv_perm", "eps" },
    .outputs = &.{"out"},
    .source = kernels.POST_EXPERT_COMBINE_SOURCE,
    .tg_bytes = 64,
    .m1 = 1024,
    .m2 = 1024,
};

const moe_gu_launch = metal.Launch{
    .name = "msv_muse_moe_gateup",
    .inputs = &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds" },
    .outputs = &.{"y"},
    .source = kernels.MOE_GATEUP_SOURCE,
    .header = kernels.MOE_DECODE_HEADER,
    .tg_bytes = 0,
    .m1 = 576,
    .m2 = 576,
};

const moe_dn_launch = metal.Launch{
    .name = "msv_muse_moe_down",
    .inputs = &.{ "x", "wd_q", "d_scales", "d_biases", "inds" },
    .outputs = &.{"y"},
    .source = kernels.MOE_DOWN_SOURCE,
    .header = kernels.MOE_DECODE_HEADER,
    .tg_bytes = 0,
    .m1 = 640,
    .m2 = 640,
};

// ── 1. QK-Norm (+ RoPE) + V extract ──

const QkContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &qk_launch,
    arena: std.heap.ArenaAllocator,
    use_rope: bool,
    batched: bool,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    hq: usize = 8,
    hk: usize = 2,
    qkvg: []f64 = &.{},
    offs: []i32 = &.{},
    args: [6]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, use_rope: bool, batched: bool, dt: mlx.mlx_dtype) QkContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .use_rope = use_rope, .batched = batched, .dt = dt };
    }
    pub fn deinit(self: *QkContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const QkContract, sh: Shape) ?metal.Geometry {
        if (sh.k < 2 or sh.k % 2 != 0) return null;
        const b: usize = if (self.batched) sh.rows else 1;
        const s: usize = if (self.batched) 1 else sh.rows;
        const tot: c_int = @intCast(b * s * (self.hq + 2 * self.hk) * 32);
        var g = metal.Geometry{ .grid = .{ tot, 1, 1 }, .tg = .{ @min(@as(c_int, 256), @max(@as(c_int, 32), tot)), 1, 1 } };
        g.out(&.{ ci(b), ci(self.hq), ci(s), ci(sh.k) }, self.dt);
        g.out(&.{ ci(b), ci(self.hk), ci(s), ci(sh.k) }, self.dt);
        g.out(&.{ ci(b), ci(self.hk), ci(s), ci(sh.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", sh.k);
        g.int("HQ", self.hq);
        g.int("HK", self.hk);
        g.int("USE_ROPE", @intFromBool(self.use_rope));
        g.int("OFFSET_STRIDE", @intFromBool(self.batched and b > 1));
        return g;
    }
    pub fn prepare(self: *QkContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        const b: usize = if (self.batched) sh.rows else 1;
        const s: usize = if (self.batched) 1 else sh.rows;
        const row_w = 2 * (self.hq + self.hk) * sh.k;
        self.qkvg = try a.alloc(f64, b * s * row_w);
        switch (fill) {
            .stress => {
                for (self.qkvg) |*v| {
                    const mag_i: i32 = @intCast(32 + rng.uintLessThan(u32, 33));
                    v.* = @floatFromInt(if (rng.boolean()) mag_i else -mag_i);
                }
            },
            .random, .nonfinite => host.uniformInto(rng, self.qkvg, -2.0, 2.0, self.dt),
        }
        if (fill == .nonfinite) host.plant(self.qkvg, b * s * (self.hq + self.hk), sh.k);
        self.offs = try a.alloc(i32, b);
        for (self.offs, 0..) |*o, i| o.* = @intCast(7 + i * 13);
        const pdata = [_]f64{ @floatFromInt(b), @floatFromInt(s) };
        const odata = try a.alloc(f64, b);
        for (self.offs, odata) |o, *dst| dst.* = @floatFromInt(o);
        const l2b = if (self.use_rope) @log2(@as(f64, ROPE_THETA)) else 0.0;
        self.args = .{
            try self.rig.input(self.dt, &.{ ci(b), ci(s), ci(row_w) }, self.qkvg),
            try self.rig.input(.int32, &.{2}, &pdata),
            try self.rig.scalar(Q_SCALE),
            try self.rig.scalar(EPS),
            try self.rig.input(.int32, &.{ci(b)}, odata),
            try self.rig.scalar(@floatCast(l2b)),
        };
        return true;
    }
    pub fn run(self: *QkContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const QkContract) usize {
        return self.shape.rows * (self.hq + 2 * self.hk) * self.shape.k;
    }
    pub fn reference(self: *QkContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *QkContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *QkContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const b = if (self.batched) self.shape.rows else 1;
        const s = if (self.batched) 1 else self.shape.rows;
        const d = self.shape.k;
        const row_w = 2 * (self.hq + self.hk) * d;
        const q_len = b * self.hq * s * d;
        const k_len = b * self.hk * s * d;
        const l2b = @log2(@as(f64, ROPE_THETA));
        const sq_terms = try self.arena.allocator().alloc(f64, d);
        for (0..b) |bi| for (0..s) |si| {
            const tok = bi * s + si;
            const src_base = tok * row_w;
            const pos: f64 = @floatFromInt(@as(i64, @intCast(si)) + @as(i64, self.offs[bi]));
            for (0..self.hq + self.hk) |h| {
                const is_q = h < self.hq;
                var sq: f64 = 0;
                for (0..d) |j| {
                    const v = self.qkvg[src_base + h * d + j];
                    sq_terms[j] = v * v;
                    sq += sq_terms[j];
                }
                if (acc) |ac| sq = spec.sumIn(ac, order, sq_terms);
                const rstd = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + @as(f64, EPS));
                const dst_base = if (is_q)
                    ((bi * self.hq + h) * s + si) * d
                else
                    q_len + ((bi * self.hk + (h - self.hq)) * s + si) * d;
                for (0..d / 2) |p| {
                    var y0 = host.rt(self.dt, self.qkvg[src_base + h * d + 2 * p] * rstd);
                    var y1 = host.rt(self.dt, self.qkvg[src_base + h * d + 2 * p + 1] * rstd);
                    if (is_q) {
                        y0 = host.rt(self.dt, y0 * @as(f64, Q_SCALE));
                        y1 = host.rt(self.dt, y1 * @as(f64, Q_SCALE));
                    }
                    if (self.use_rope) {
                        const inv_f = std.math.exp2(-(@as(f64, @floatFromInt(p)) / @as(f64, @floatFromInt(d / 2))) * l2b);
                        const th = pos * inv_f;
                        const c = @cos(th);
                        const sn = @sin(th);
                        const r0 = y0 * c - y1 * sn;
                        const r1 = y1 * c + y0 * sn;
                        y0 = host.rt(self.dt, r0);
                        y1 = host.rt(self.dt, r1);
                    }
                    want[dst_base + 2 * p] = y0;
                    want[dst_base + 2 * p + 1] = y1;
                    if (mag) |m| {
                        m[dst_base + 2 * p] = @max(@abs(y0), @abs(y1)) + 1.0;
                        m[dst_base + 2 * p + 1] = @max(@abs(y0), @abs(y1)) + 1.0;
                    }
                }
            }
            for (0..self.hk) |vh| {
                const dst_base = q_len + k_len + ((bi * self.hk + vh) * s + si) * d;
                for (0..d) |j| {
                    const v = self.qkvg[src_base + (self.hq + self.hk + vh) * d + j];
                    want[dst_base + j] = v;
                    if (mag) |m| m[dst_base + j] = @abs(v);
                }
            }
        };
    }
};

// ── 2. RMSNorm * sigmoid(gate) ──

const GateContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &gate_launch,
    arena: std.heap.ArenaAllocator,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    hq: usize = 8,
    hk: usize = 2,
    x: []f64 = &.{},
    qkvg: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) GateContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .dt = dt };
    }
    pub fn deinit(self: *GateContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const GateContract, sh: Shape) ?metal.Geometry {
        const tot: c_int = @intCast(sh.rows * self.hq * 32);
        var g = metal.Geometry{ .grid = .{ tot, 1, 1 }, .tg = .{ @min(@as(c_int, 256), @max(@as(c_int, 32), tot)), 1, 1 } };
        g.out(&.{ 1, ci(sh.rows), ci(self.hq * sh.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", sh.k);
        return g;
    }
    pub fn prepare(self: *GateContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        const l = sh.rows;
        const d = sh.k;
        const row_w = 2 * (self.hq + self.hk) * d;
        const gate_off = (self.hq + 2 * self.hk) * d;
        self.x = try a.alloc(f64, self.hq * l * d);
        self.qkvg = try a.alloc(f64, l * row_w);
        switch (fill) {
            .stress => {
                for (self.x) |*v| {
                    const mag_i: i32 = @intCast(32 + rng.uintLessThan(u32, 33));
                    v.* = @floatFromInt(if (rng.boolean()) mag_i else -mag_i);
                }
                @memset(self.qkvg, 0);
            },
            .random, .nonfinite => {
                host.uniformInto(rng, self.x, -2.0, 2.0, self.dt);
                host.uniformInto(rng, self.qkvg, -3.0, 3.0, self.dt);
            },
        }
        if (fill == .nonfinite) host.plant(self.x, self.hq * l, d);
        const pdata = [_]f64{ @floatFromInt(row_w), @floatFromInt(gate_off) };
        self.args = .{
            try self.rig.input(self.dt, &.{ 1, ci(self.hq), ci(l), ci(d) }, self.x),
            try self.rig.input(self.dt, &.{ 1, ci(l), ci(row_w) }, self.qkvg),
            try self.rig.input(.int32, &.{2}, &pdata),
            try self.rig.scalar(EPS),
        };
        return true;
    }
    pub fn run(self: *GateContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const GateContract) usize {
        return self.shape.rows * self.hq * self.shape.k;
    }
    pub fn reference(self: *GateContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *GateContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *GateContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const l = self.shape.rows;
        const d = self.shape.k;
        const row_w = 2 * (self.hq + self.hk) * d;
        const gate_off = (self.hq + 2 * self.hk) * d;
        const sq_terms = try self.arena.allocator().alloc(f64, d);
        for (0..l) |li| for (0..self.hq) |h| {
            var sq: f64 = 0;
            for (0..d) |j| {
                const v = self.x[(h * l + li) * d + j];
                sq_terms[j] = v * v;
                sq += sq_terms[j];
            }
            if (acc) |ac| sq = spec.sumIn(ac, order, sq_terms);
            const rstd = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + @as(f64, EPS));
            for (0..d) |j| {
                const v = self.x[(h * l + li) * d + j];
                const gv = self.qkvg[li * row_w + gate_off + h * d + j];
                const sig = 1.0 / (1.0 + @exp(-gv));
                const r = v * rstd * sig;
                want[(li * self.hq + h) * d + j] = host.rt(self.dt, r);
                if (mag) |m| m[(li * self.hq + h) * d + j] = @abs(r) + 1.0;
            }
        };
    }
};

// ── 3. Streaming pre_norm & norm_add_norm ──

const PreNormContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &pre_norm_launch,
    arena: std.heap.ArenaAllocator,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    stream: []f64 = &.{},
    w: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) PreNormContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .dt = dt };
    }
    pub fn deinit(self: *PreNormContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const PreNormContract, sh: Shape) ?metal.Geometry {
        const tg = kernels.rowThreads(ci(sh.k));
        var g = metal.Geometry{ .grid = .{ ci(sh.rows) * tg, 1, 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ 1, ci(sh.rows), ci(sh.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", sh.k);
        g.int("TG", tg);
        return g;
    }
    pub fn prepare(self: *PreNormContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        self.stream = try a.alloc(f64, sh.rows * sh.k);
        self.w = try a.alloc(f64, sh.k);
        switch (fill) {
            .stress => {
                for (self.stream) |*v| {
                    const mag_i: i32 = @intCast(8 + rng.uintLessThan(u32, 17));
                    v.* = @floatFromInt(if (rng.boolean()) mag_i else -mag_i);
                }
                @memset(self.w, 1.0);
            },
            .random, .nonfinite => {
                host.uniformInto(rng, self.stream, -2.0, 2.0, .float32);
                host.uniformInto(rng, self.w, 0.5, 1.5, self.dt);
            },
        }
        if (fill == .nonfinite) host.plant(self.stream, sh.rows, sh.k);
        self.args = .{
            try self.rig.input(.float32, &.{ 1, ci(sh.rows), ci(sh.k) }, self.stream),
            try self.rig.input(self.dt, &.{ci(sh.k)}, self.w),
            try self.rig.scalar(EPS),
        };
        return true;
    }
    pub fn run(self: *PreNormContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const PreNormContract) usize {
        return self.shape.rows * self.shape.k;
    }
    pub fn reference(self: *PreNormContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *PreNormContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *PreNormContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const sq_terms = try self.arena.allocator().alloc(f64, self.shape.k);
        for (0..self.shape.rows) |r| {
            var sq: f64 = 0;
            for (0..self.shape.k) |d| {
                const v = self.stream[r * self.shape.k + d];
                sq_terms[d] = v * v;
                sq += sq_terms[d];
            }
            if (acc) |ac| sq = spec.sumIn(ac, order, sq_terms);
            const rstd = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(self.shape.k)) + @as(f64, EPS));
            for (0..self.shape.k) |d| {
                const v = self.stream[r * self.shape.k + d] * rstd * self.w[d];
                want[r * self.shape.k + d] = host.rt(self.dt, v);
                if (mag) |m| m[r * self.shape.k + d] = @abs(v) + 1.0;
            }
        }
    }
};

const NanContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &nan_launch,
    arena: std.heap.ArenaAllocator,
    post_scale: bool,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    branch: []f64 = &.{},
    stream: []f64 = &.{},
    alpha: []f64 = &.{},
    beta: []f64 = &.{},
    post_w: []f64 = &.{},
    pre_w: []f64 = &.{},
    args: [8]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, post_scale: bool, dt: mlx.mlx_dtype) NanContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .post_scale = post_scale, .dt = dt };
    }
    pub fn deinit(self: *NanContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const NanContract, sh: Shape) ?metal.Geometry {
        const tg = kernels.rowThreads(ci(sh.k));
        var g = metal.Geometry{ .grid = .{ ci(sh.rows) * tg, 1, 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ 1, ci(sh.rows), ci(sh.k) }, .float32);
        g.out(&.{ 1, ci(sh.rows), ci(sh.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", sh.k);
        g.int("TG", tg);
        g.int("POST_SCALE", @intFromBool(self.post_scale));
        return g;
    }
    pub fn prepare(self: *NanContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        const n = sh.rows * sh.k;
        self.branch = try a.alloc(f64, n);
        self.stream = try a.alloc(f64, n);
        self.alpha = try a.alloc(f64, sh.k);
        self.beta = try a.alloc(f64, sh.k);
        self.post_w = try a.alloc(f64, sh.k);
        self.pre_w = try a.alloc(f64, sh.k);
        switch (fill) {
            .stress => {
                for (self.branch, self.stream) |*bv, *sv| {
                    const m1: i32 = @intCast(8 + rng.uintLessThan(u32, 17));
                    const m2: i32 = @intCast(8 + rng.uintLessThan(u32, 17));
                    bv.* = @floatFromInt(if (rng.boolean()) m1 else -m1);
                    sv.* = @floatFromInt(if (rng.boolean()) m2 else -m2);
                }
                @memset(self.alpha, 1);
                @memset(self.beta, 0.5);
                @memset(self.post_w, 1);
                @memset(self.pre_w, 1);
            },
            .random, .nonfinite => {
                host.uniformInto(rng, self.branch, -2.0, 2.0, self.dt);
                host.uniformInto(rng, self.stream, -2.0, 2.0, .float32);
                host.uniformInto(rng, self.alpha, 0.5, 1.0, .float32);
                host.uniformInto(rng, self.beta, 0.1, 0.9, .float32);
                host.uniformInto(rng, self.post_w, 0.5, 1.5, self.dt);
                host.uniformInto(rng, self.pre_w, 0.5, 1.5, self.dt);
            },
        }
        if (fill == .nonfinite) host.plant(self.branch, sh.rows, sh.k);
        self.args = .{
            try self.rig.input(self.dt, &.{ 1, ci(sh.rows), ci(sh.k) }, self.branch),
            try self.rig.input(.float32, &.{ 1, ci(sh.rows), ci(sh.k) }, self.stream),
            try self.rig.input(.float32, &.{ci(sh.k)}, self.alpha),
            try self.rig.input(.float32, &.{ci(sh.k)}, self.beta),
            try self.rig.input(if (self.post_scale) self.dt else .float32, &.{ci(sh.k)}, if (self.post_scale) self.post_w else self.alpha),
            try self.rig.scalar(POST_EPS),
            try self.rig.input(self.dt, &.{ci(sh.k)}, self.pre_w),
            try self.rig.scalar(EPS),
        };
        return true;
    }
    pub fn run(self: *NanContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const NanContract) usize {
        return 2 * self.shape.rows * self.shape.k;
    }
    pub fn reference(self: *NanContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *NanContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *NanContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const n = self.shape.rows * self.shape.k;
        const sq_terms = try self.arena.allocator().alloc(f64, self.shape.k);
        for (0..self.shape.rows) |r| {
            var sq1: f64 = 0;
            for (0..self.shape.k) |d| {
                var v = self.branch[r * self.shape.k + d];
                if (self.post_scale) v = host.rt(self.dt, host.rt(self.dt, self.post_w[d]) * v);
                sq_terms[d] = v * v;
                sq1 += sq_terms[d];
            }
            if (acc) |ac| sq1 = spec.sumIn(ac, order, sq_terms);
            const rstd1 = 1.0 / @sqrt(sq1 / @as(f64, @floatFromInt(self.shape.k)) + @as(f64, POST_EPS));
            var sq2: f64 = 0;
            for (0..self.shape.k) |d| {
                var v = self.branch[r * self.shape.k + d];
                if (self.post_scale) v = host.rt(self.dt, host.rt(self.dt, self.post_w[d]) * v);
                const nv = host.rt(self.dt, v * rstd1);
                const s = self.alpha[d] * self.stream[r * self.shape.k + d] + self.beta[d] * nv;
                want[r * self.shape.k + d] = s;
                if (mag) |m| m[r * self.shape.k + d] = @abs(self.alpha[d] * self.stream[r * self.shape.k + d]) + @abs(self.beta[d] * nv) + 1.0;
                sq_terms[d] = s * s;
                sq2 += sq_terms[d];
            }
            if (acc) |ac| sq2 = spec.sumIn(ac, order, sq_terms);
            const rstd2 = 1.0 / @sqrt(sq2 / @as(f64, @floatFromInt(self.shape.k)) + @as(f64, EPS));
            for (0..self.shape.k) |d| {
                const v = want[r * self.shape.k + d] * rstd2 * self.pre_w[d];
                want[n + r * self.shape.k + d] = host.rt(self.dt, v);
                if (mag) |m| m[n + r * self.shape.k + d] = @abs(v) + 1.0;
            }
        }
    }
};

// ── 4. Expert routing ──

const RouteContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &route_launch,
    arena: std.heap.ArenaAllocator,
    top_k: usize,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    bias: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, top_k: usize) RouteContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .top_k = top_k };
    }
    pub fn deinit(self: *RouteContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const RouteContract, sh: Shape) ?metal.Geometry {
        if (sh.k < self.top_k) return null;
        const tot: c_int = @intCast(sh.rows * 32);
        var g = metal.Geometry{ .grid = .{ tot, 1, 1 }, .tg = .{ @min(@as(c_int, 256), @max(@as(c_int, 32), tot)), 1, 1 } };
        g.out(&.{ ci(sh.rows), ci(self.top_k) }, .uint32);
        g.out(&.{ ci(sh.rows), ci(self.top_k) }, .float32);
        g.int("E", sh.k);
        g.int("K", self.top_k);
        return g;
    }
    pub fn prepare(self: *RouteContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        self.logits = try a.alloc(f64, sh.rows * sh.k);
        self.bias = try a.alloc(f64, sh.k);
        switch (fill) {
            .stress => {
                host.intsInto(rng, self.logits, -4, 4);
                @memset(self.bias, 0);
            },
            .random, .nonfinite => {
                host.uniformInto(rng, self.logits, -5.0, 5.0, .float32);
                host.uniformInto(rng, self.bias, -0.1, 0.1, .float32);
            },
        }
        if (fill == .nonfinite) {
            host.plant(self.logits, sh.rows, sh.k);
            // Also plant an all-NaN row to exercise the all-NaN winner index OOB clamp.
            if (sh.rows >= 5) @memset(self.logits[(sh.rows - 1) * sh.k .. sh.rows * sh.k], std.math.nan(f64));
        }
        const pdata = [_]f64{@floatFromInt(sh.rows)};
        const sdata = [_]f64{ OUT_MULT, 1e-15, 1.0 };
        self.args = .{
            try self.rig.input(.float32, &.{ ci(sh.rows), ci(sh.k) }, self.logits),
            try self.rig.input(.float32, &.{ci(sh.k)}, self.bias),
            try self.rig.input(.int32, &.{1}, &pdata),
            try self.rig.input(.float32, &.{3}, &sdata),
        };
        return true;
    }
    pub fn run(self: *RouteContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const RouteContract) usize {
        return 2 * self.shape.rows * self.top_k;
    }
    pub fn check(self: *RouteContract, at: spec.Gate) !?[]const u8 {
        const bytes = self.rig.outputBytes();
        const n = self.shape.rows * self.top_k;
        const e = self.shape.k;
        const a = self.arena.allocator();
        const want = try a.alloc(f64, 2 * n);
        const mag = try a.alloc(f64, 2 * n);
        try self.reference(want, mag);
        const w_off = n * 4;

        for (0..self.shape.rows) |r| {
            var row_nonfinite = false;
            for (0..e) |j| if (!std.math.isFinite(self.logits[r * e + j])) {
                row_nonfinite = true;
                break;
            };
            for (0..self.top_k) |k| {
                const idx = r * self.top_k + k;
                const got_id: u32 = @intFromFloat(spec.read(.u32, bytes, idx));
                if (got_id >= e) return "routing index out of bounds";
                const got_w = spec.read(.f32, bytes[w_off..], idx);
                if (at == .shapes or !row_nonfinite) {
                    const want_id: u32 = @intFromFloat(want[idx]);
                    if (got_id != want_id) return "routing index disagrees with float64 reference";
                    if (!std.math.isFinite(got_w) or @abs(got_w - want[n + idx]) > 1e-4)
                        return "routing weight disagrees with float64 reference";
                }
            }
        }
        return null;
    }
    pub fn reference(self: *RouteContract, want: []f64, mag: []f64) !void {
        const n = self.shape.rows;
        const e = self.shape.k;
        const a = self.arena.allocator();
        const scores = try a.alloc(f64, e);
        const biased = try a.alloc(f64, e);
        for (0..n) |r| {
            for (0..e) |j| {
                const x = self.logits[r * e + j] * @as(f64, OUT_MULT);
                const y = 1.0 / (1.0 + @exp(@abs(x)));
                scores[j] = if (x < 0) y else 1.0 - y;
                biased[j] = scores[j] + self.bias[j];
            }
            var total: f64 = 0;
            var picked_w: [16]f64 = undefined;
            for (0..self.top_k) |k| {
                var best: f64 = -std.math.inf(f64);
                var best_e: usize = e;
                for (0..e) |j| {
                    if (biased[j] > best or (biased[j] == best and j < best_e)) {
                        best = biased[j];
                        best_e = j;
                    }
                }
                const winner = @min(best_e, e - 1);
                want[r * self.top_k + k] = @floatFromInt(winner);
                mag[r * self.top_k + k] = 0;
                picked_w[k] = scores[winner];
                biased[winner] = -std.math.inf(f64);
                total += picked_w[k];
            }
            for (0..self.top_k) |k| {
                const wv = picked_w[k] / (total + 1e-15);
                want[n * self.top_k + r * self.top_k + k] = wv;
                mag[n * self.top_k + r * self.top_k + k] = @abs(wv) + 1.0;
            }
        }
    }
};

// ── 5. Post-expert InputScaleRMSNorm + combine (direct & indexed) ──

const CombineContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &combine_launch,
    arena: std.heap.ArenaAllocator,
    indexed: bool,
    top_k: usize,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    experts: []f64 = &.{},
    weights: []f64 = &.{},
    norm_w: []f64 = &.{},
    inv_perm: []usize = &.{},
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, indexed: bool, top_k: usize, dt: mlx.mlx_dtype) CombineContract {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .indexed = indexed, .top_k = top_k, .dt = dt };
    }
    pub fn deinit(self: *CombineContract) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const CombineContract, sh: Shape) ?metal.Geometry {
        const tg = kernels.rowThreads(ci(sh.k));
        var g = metal.Geometry{ .grid = .{ ci(sh.rows) * tg, 1, 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ ci(sh.rows), ci(sh.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", sh.k);
        g.int("K", self.top_k);
        g.int("TG", tg);
        g.int("INDEXED", @intFromBool(self.indexed));
        return g;
    }
    pub fn prepare(self: *CombineContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        const r_tot = sh.rows * self.top_k;
        self.experts = try a.alloc(f64, r_tot * sh.k);
        self.weights = try a.alloc(f64, r_tot);
        self.norm_w = try a.alloc(f64, sh.k);
        self.inv_perm = try a.alloc(usize, r_tot);
        for (self.inv_perm, 0..) |*p, i| p.* = if (self.indexed) (r_tot - 1 - i) else i;
        switch (fill) {
            .stress => {
                for (self.experts) |*v| {
                    const mag_i: i32 = @intCast(8 + rng.uintLessThan(u32, 17));
                    v.* = @floatFromInt(if (rng.boolean()) mag_i else -mag_i);
                }
                @memset(self.weights, 0.125);
                @memset(self.norm_w, 1.0);
            },
            .random, .nonfinite => {
                host.uniformInto(rng, self.experts, -2.0, 2.0, self.dt);
                host.uniformInto(rng, self.weights, 0.05, 0.3, .float32);
                host.uniformInto(rng, self.norm_w, 0.5, 1.5, self.dt);
            },
        }
        if (fill == .nonfinite) {
            // Plant into distinct tokens (0, top_k, 2*top_k, 3*top_k) so each token tests one nonfinite class independently.
            const d = sh.k;
            const n_tok = @min(sh.rows, 4);
            var planted_rows = try a.alloc(f64, n_tok * d);
            for (0..n_tok) |t| @memcpy(planted_rows[t * d ..][0..d], self.experts[self.inv_perm[t * self.top_k] * d ..][0..d]);
            host.plant(planted_rows, n_tok, d);
            for (0..n_tok) |t| @memcpy(self.experts[self.inv_perm[t * self.top_k] * d ..][0..d], planted_rows[t * d ..][0..d]);
        }
        const perm_f = try a.alloc(f64, r_tot);
        for (self.inv_perm, perm_f) |p, *dst| dst.* = @floatFromInt(p);
        self.args = .{
            try self.rig.input(self.dt, &.{ ci(r_tot), ci(sh.k) }, self.experts),
            try self.rig.input(.float32, &.{ ci(sh.rows), ci(self.top_k) }, self.weights),
            try self.rig.input(self.dt, &.{ci(sh.k)}, self.norm_w),
            try self.rig.input(.uint32, &.{ci(r_tot)}, perm_f),
            try self.rig.scalar(POST_EPS),
        };
        return true;
    }
    pub fn run(self: *CombineContract) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }
    pub fn count(self: *const CombineContract) usize {
        return self.shape.rows * self.shape.k;
    }
    pub fn reference(self: *CombineContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *CombineContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *CombineContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const d = self.shape.k;
        @memset(want, 0);
        if (mag) |m| @memset(m, 0);
        const sq_terms = try self.arena.allocator().alloc(f64, d);
        for (0..self.shape.rows) |r| {
            for (0..self.top_k) |k| {
                const route = self.inv_perm[r * self.top_k + k];
                var sq: f64 = 0;
                for (0..d) |j| {
                    const v = self.experts[route * d + j] * self.norm_w[j];
                    sq_terms[j] = v * v;
                    sq += sq_terms[j];
                }
                if (acc) |ac| sq = spec.sumIn(ac, order, sq_terms);
                const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(d)) + @as(f64, POST_EPS));
                const ew = host.rt(self.dt, self.weights[r * self.top_k + k]);
                for (0..d) |j| {
                    const v = self.experts[route * d + j] * self.norm_w[j];
                    const term = v * inv * ew;
                    want[r * d + j] += term;
                    if (mag) |m| m[r * d + j] += @abs(term);
                }
            }
            for (0..d) |j| want[r * d + j] = host.rt(self.dt, want[r * d + j]);
        }
    }
};

// ── 6. Register-direct affine MoE decode gate+up & down (all 2/3/4/5/6/8-bit widths) ──

const MoeContract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    is_down: bool,
    bits: u32,
    gs: usize,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    x: []f64 = &.{},
    inds: []usize = &.{},
    g_aff: host.Affine,
    u_aff: host.Affine,
    args_gu: [8]mlx.mlx_array = undefined,
    args_dn: [5]mlx.mlx_array = undefined,

    const E: usize = 8;
    const TOPK: usize = 4;

    fn init(a: std.mem.Allocator, is_down: bool, bits: u32, gs: usize, dt: mlx.mlx_dtype) MoeContract {
        return .{
            .rig = metal.Rig.init(a),
            .launch = if (is_down) &moe_dn_launch else &moe_gu_launch,
            .arena = .init(a),
            .is_down = is_down,
            .bits = bits,
            .gs = gs,
            .dt = dt,
            .g_aff = .{ .bits = bits, .gs = gs, .n = 0, .k = 0 },
            .u_aff = .{ .bits = bits, .gs = gs, .n = 0, .k = 0 },
        };
    }
    pub fn deinit(self: *MoeContract) void {
        self.g_aff.deinit(self.rig.a);
        self.u_aff.deinit(self.rig.a);
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const MoeContract, sh: Shape) ?metal.Geometry {
        if (!kernels.moeDecodeServes(self.dt, self.bits, @intCast(self.gs), ci(sh.k), ci(sh.n))) return null;
        var g = metal.Geometry{
            .grid = .{ 32, @intCast(sh.n / @as(usize, @intCast(kernels.MOE_ROWS))), @intCast(sh.rows * TOPK) },
            .tg = .{ 32, kernels.moeSgs(self.bits, @intCast(self.gs), ci(sh.k)), 1 },
        };
        g.out(&.{ ci(sh.rows * TOPK), ci(sh.n) }, self.dt);
        g.dtype("T", self.dt);
        g.int("ROWS", kernels.MOE_ROWS);
        g.int("K", sh.k);
        g.int("N", sh.n);
        g.int("GS", self.gs);
        g.int("BITS", self.bits);
        g.int("TOPK", TOPK);
        return g;
    }
    pub fn prepare(self: *MoeContract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = sh;
        const x_rows = if (self.is_down) sh.rows * TOPK else sh.rows;
        self.x = try a.alloc(f64, x_rows * sh.k);
        self.inds = try a.alloc(usize, sh.rows * TOPK);
        for (self.inds, 0..) |*id, i| id.* = (i * 3 + 1) % E;
        const stress = fill == .stress;
        try self.g_aff.fill(self.rig.a, rng, E * sh.n, sh.k, self.dt, stress);
        if (stress) {
            reflectCodes(self.g_aff.codes, E * sh.n, sh.k);
            self.rig.a.free(self.g_aff.words);
            self.g_aff.words = &.{};
            self.g_aff.words = try host.packAffine(self.rig.a, self.g_aff.codes, E * sh.n, sh.k, self.bits);
        }
        if (!self.is_down) {
            try self.u_aff.fill(self.rig.a, rng, E * sh.n, sh.k, self.dt, stress);
            if (stress) {
                reflectCodes(self.u_aff.codes, E * sh.n, sh.k);
                self.rig.a.free(self.u_aff.words);
                self.u_aff.words = &.{};
                self.u_aff.words = try host.packAffine(self.rig.a, self.u_aff.codes, E * sh.n, sh.k, self.bits);
            }
        }
        switch (fill) {
            .stress => stressX(rng, self.x, sh.k),
            .random, .nonfinite => host.uniformInto(rng, self.x, -1.5, 1.5, self.dt),
        }
        if (fill == .nonfinite) host.plant(self.x, x_rows, sh.k);
        const inds_f = try a.alloc(f64, sh.rows * TOPK);
        for (self.inds, inds_f) |id, *dst| dst.* = @floatFromInt(id);
        const wpr = sh.k * self.bits / 32;
        const spr = sh.k / self.gs;
        if (self.is_down) {
            self.args_dn = .{
                try self.rig.input(self.dt, &.{ ci(x_rows), ci(sh.k) }, self.x),
                try self.rig.input(.uint32, &.{ ci(E), ci(sh.n), ci(wpr) }, self.g_aff.words),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.g_aff.scales),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.g_aff.biases),
                try self.rig.input(.uint32, &.{ ci(sh.rows), ci(TOPK) }, inds_f),
            };
        } else {
            self.args_gu = .{
                try self.rig.input(self.dt, &.{ ci(x_rows), ci(sh.k) }, self.x),
                try self.rig.input(.uint32, &.{ ci(E), ci(sh.n), ci(wpr) }, self.g_aff.words),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.g_aff.scales),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.g_aff.biases),
                try self.rig.input(.uint32, &.{ ci(E), ci(sh.n), ci(wpr) }, self.u_aff.words),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.u_aff.scales),
                try self.rig.input(self.dt, &.{ ci(E), ci(sh.n), ci(spr) }, self.u_aff.biases),
                try self.rig.input(.uint32, &.{ ci(sh.rows), ci(TOPK) }, inds_f),
            };
        }
        return true;
    }
    pub fn run(self: *MoeContract) !void {
        const g = self.geometry(self.shape).?;
        if (self.is_down) {
            try self.rig.launch(self.launch, g, &self.args_dn);
        } else {
            try self.rig.launch(self.launch, g, &self.args_gu);
        }
    }
    pub fn count(self: *const MoeContract) usize {
        return self.shape.rows * TOPK * self.shape.n;
    }
    pub fn reference(self: *MoeContract, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }
    pub fn simulate(self: *MoeContract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
    fn outputsIn(self: *MoeContract, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.arena.allocator();
        const w = try a.alloc(f64, self.shape.k);
        const wmag = try a.alloc(f64, self.shape.k);
        const wu = try a.alloc(f64, self.shape.k);
        const umag = try a.alloc(f64, self.shape.k);
        const terms_g = try a.alloc(f64, self.shape.k);
        const terms_u = try a.alloc(f64, self.shape.k);
        for (0..self.shape.rows) |t| for (0..TOPK) |e| {
            const z = t * TOPK + e;
            const x_row = if (self.is_down) z else t;
            const ex = self.inds[z];
            for (0..self.shape.n) |r| {
                self.g_aff.row(ex * self.shape.n + r, w, wmag);
                var ag: f64 = 0;
                var mg: f64 = 0;
                for (0..self.shape.k) |j| {
                    const xv = self.x[x_row * self.shape.k + j];
                    terms_g[j] = w[j] * xv;
                    ag += terms_g[j];
                    mg += wmag[j] * @abs(xv);
                }
                if (acc) |ac| ag = spec.sumIn(ac, order, terms_g);
                if (self.is_down) {
                    want[z * self.shape.n + r] = host.rt(self.dt, ag);
                    if (mag) |m| m[z * self.shape.n + r] = mg;
                } else {
                    self.u_aff.row(ex * self.shape.n + r, wu, umag);
                    var au: f64 = 0;
                    var mu: f64 = 0;
                    for (0..self.shape.k) |j| {
                        const xv = self.x[x_row * self.shape.k + j];
                        terms_u[j] = wu[j] * xv;
                        au += terms_u[j];
                        mu += umag[j] * @abs(xv);
                    }
                    if (acc) |ac| au = spec.sumIn(ac, order, terms_u);
                    const sig = 1.0 / (1.0 + @exp(-ag));
                    const act = ag * sig * au;
                    want[z * self.shape.n + r] = host.rt(self.dt, act);
                    if (mag) |m| m[z * self.shape.n + r] = @abs(act) + mg * @abs(au) + mu * @abs(ag) + 1.0;
                }
            }
        };
    }
};

fn reflectCodes(codes: []u8, rows: usize, k: usize) void {
    for (0..rows) |r| {
        const c = codes[r * k ..][0..k];
        for (32..40) |j| c[j] &= 1;
        for (0..k / 2) |j| c[k - 1 - j] = c[j];
    }
}

fn stressX(rng: std.Random, v: []f64, k: usize) void {
    host.mirroredWide(rng, v, k);
    const h = k / 2;
    for (0..v.len / k) |r| std.mem.reverse(f64, v[r * k + h ..][0 .. k - h]);
}

fn countNanFirst(s: Shape) usize {
    return s.rows * s.k;
}

fn countRouteInds(s: Shape) usize {
    return s.rows * 8;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;

    const norm_sums: spec.Sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" };

    // 1. qk_norm_rope (NoPE + RoPE solo + RoPE batched)
    inline for (.{
        .{ "muse_spark qk_norm (NoPE bf16)", false, false, mlx.mlx_dtype.bfloat16 },
        .{ "muse_spark qk_norm_rope (solo bf16)", true, false, mlx.mlx_dtype.bfloat16 },
        .{ "muse_spark qk_norm_rope (batched bf16)", true, true, mlx.mlx_dtype.bfloat16 },
    }) |c| {
        try set.add(QkContract, QkContract.init(a, c[1], c[2], c[3]), .{
            .name = c[0],
            .out = host.elemOf(c[3]),
            .accum = .f32,
            .ops = 8,
            .mids = 2,
            .depth = depthD,
            .sums = norm_sums,
            .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{ .size = 64, .step = 2, .min = 2 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 64 }, .{ .rows = 8, .n = 1, .k = 64 }, .{ .rows = 4, .n = 1, .k = 32 }, .{ .rows = 2, .n = 1, .k = 72 } },
        }, null);
    }

    // 2. rms_norm_sigmoid_gate
    {
        try set.add(GateContract, GateContract.init(a, .bfloat16), .{
            .name = "muse_spark rms_norm_sigmoid_gate (bf16)",
            .out = .bf16,
            .accum = .f32,
            .ops = 8,
            .depth = depthD,
            .sums = norm_sums,
            .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{ .size = 32, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 64 }, .{ .rows = 8, .n = 1, .k = 64 }, .{ .rows = 3, .n = 1, .k = 34 } },
        }, null);
    }

    // 3. pre_norm & norm_add_norm (plain & POST_SCALE, including D=8192 and ragged D=131)
    {
        try set.add(PreNormContract, PreNormContract.init(a, .bfloat16), .{
            .name = "muse_spark pre_norm (bf16)",
            .out = .bf16,
            .accum = .f32,
            .ops = 6,
            .mids = 1,
            .depth = depthD,
            .sums = norm_sums,
            .tiles = .{ .{ .size = 4, .step = 1, .min = 1 }, .{}, .{ .size = 512, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 8192 }, .{ .rows = 4, .n = 1, .k = 256 }, .{ .rows = 3, .n = 1, .k = 131 } },
        }, null);
    }
    inline for (.{
        .{ "muse_spark norm_add_norm (plain bf16)", false },
        .{ "muse_spark norm_add_norm (post_scale bf16)", true },
    }) |c| {
        try set.add(NanContract, NanContract.init(a, c[1], .bfloat16), .{
            .name = c[0],
            .out = .bf16,
            .outs = &.{ .{ .elem = .f32, .count = countNanFirst }, .{ .elem = .bf16, .count = countNanFirst } },
            .accum = .f32,
            .ops = 12,
            .mids = 2,
            .depth = depthD,
            .sums = norm_sums,
            .tiles = .{ .{ .size = 4, .step = 1, .min = 1 }, .{}, .{ .size = 512, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 8192 }, .{ .rows = 4, .n = 1, .k = 256 }, .{ .rows = 3, .n = 1, .k = 131 } },
        }, null);
    }

    // 4. expert_routing (E=256 and ragged E=17)
    {
        try set.add(RouteContract, RouteContract.init(a, 8), .{
            .name = "muse_spark expert_routing (top-8 f32)",
            .out = .f32,
            .outs = &.{ .{ .elem = .u32, .count = countRouteInds }, .{ .elem = .f32, .count = countRouteInds } },
            .accum = .none,
            .ops = 8,
            .depth = depthOne,
            .nan = .{ .stated = "NaN logits clamp winner index to [0, E-1] by design (all-NaN OOB guard)" },
            .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{ .size = 32, .step = 1, .min = 8 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 256 }, .{ .rows = 8, .n = 1, .k = 256 }, .{ .rows = 3, .n = 1, .k = 17 } },
        }, null);
    }

    // 5. post_expert_norm_combine (direct & indexed)
    inline for (.{
        .{ "muse_spark post_expert_norm_combine (direct bf16)", false },
        .{ "muse_spark post_expert_norm_combine (indexed bf16)", true },
    }) |c| {
        try set.add(CombineContract, CombineContract.init(a, c[1], 8, .bfloat16), .{
            .name = c[0],
            .out = .bf16,
            .accum = .f32,
            .ops = 16,
            .mids = 1,
            .depth = depthD,
            .sums = norm_sums,
            .tiles = .{ .{ .size = 4, .step = 1, .min = 1 }, .{}, .{ .size = 512, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 4096 }, .{ .rows = 4, .n = 1, .k = 256 }, .{ .rows = 3, .n = 1, .k = 131 } },
        }, null);
    }

    // 6. Register-direct affine MoE decode gate+up & down across all served widths (2/3/4/5/6/8-bit, g32/64/128)
    inline for (.{
        .{ 3, 64 },
        .{ 4, 64 },
        .{ 2, 64 },
        .{ 5, 64 },
        .{ 6, 64 },
        .{ 8, 64 },
        .{ 3, 32 },
        .{ 3, 128 },
    }) |bg| {
        const moe_shapes: []const Shape = if (bg[0] == 3)
            &.{ .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 2, .n = 32, .k = 512 } }
        else
            &.{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 2, .n = 32, .k = 512 } };
        const moe_tiles: [3]spec.Tile = .{
            .{ .size = 2, .step = 1, .min = 1 },
            .{ .size = 16, .step = 8, .min = 8 },
            .{ .size = 512, .step = bg[1], .min = bg[1] },
        };
        try set.add(MoeContract, MoeContract.init(a, false, bg[0], bg[1], .bfloat16), .{
            .name = std.fmt.comptimePrint("muse_spark moe_gateup ({d}-bit g{d} bf16)", .{ bg[0], bg[1] }),
            .out = .bf16,
            .accum = .f32,
            .ops = 8,
            .depth = depthD,
            .tiles = moe_tiles,
            .served = moe_shapes,
        }, null);

        try set.add(MoeContract, MoeContract.init(a, true, bg[0], bg[1], .bfloat16), .{
            .name = std.fmt.comptimePrint("muse_spark moe_down ({d}-bit g{d} bf16)", .{ bg[0], bg[1] }),
            .out = .bf16,
            .accum = .f32,
            .ops = 4,
            .depth = depthD,
            .tiles = moe_tiles,
            .served = moe_shapes,
        }, null);
    }
}

test "muse_spark contract: all Muse Spark Metal kernels pass gates 1-5" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var bad5: usize = 0;
    const gate5_fn = @import("../../sdk/testing/kernel_contract/registry.zig").gate5;
    for (set.kernels.items) |k| bad5 += try gate5_fn(a, k, &out);
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    try std.testing.expectEqual(@as(usize, 0), bad5);

    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY muse_spark contract: {d}/{d} kernels pass gates 1-4\n", .{ t.passed, t.kernels });
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}

fn arrayBytes(a: std.mem.Allocator, arr: mlx.mlx_array, s: mlx.mlx_stream) ![]u8 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const nb = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    const buf = try a.alloc(u8, nb);
    const ptr: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c));
    @memcpy(buf, ptr[0..nb]);
    return buf;
}

test "muse_spark contract: shipped kernels.zig wrappers match contract launches byte-for-byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();

    // 1. qkNormRopeV
    {
        var c = QkContract.init(a, true, false, .bfloat16);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 64 }, .random, 101));
        try c.run();
        const got = (try kernels.qkNormRopeV(s, c.args[0], ci(c.hq), ci(c.hk), 64, Q_SCALE, EPS, true, ROPE_THETA, c.args[4])).?;
        defer for (got) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const want = c.rig.outputBytes();
        var off: usize = 0;
        for (got) |x| {
            const b = try arrayBytes(a, x, s);
            defer a.free(b);
            try std.testing.expectEqualSlices(u8, want[off..][0..b.len], b);
            off += b.len;
        }
    }
    // 2. rmsNormSigmoidGate
    {
        var c = GateContract.init(a, .bfloat16);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 64 }, .random, 102));
        try c.run();
        const got = (try kernels.rmsNormSigmoidGate(s, c.args[0], c.args[1], ci((c.hq + 2 * c.hk) * 64), EPS)).?;
        defer _ = mlx.mlx_array_free(got);
        const b = try arrayBytes(a, got, s);
        defer a.free(b);
        try std.testing.expectEqualSlices(u8, c.rig.outputBytes(), b);
    }
    // 3. preNorm
    {
        var c = PreNormContract.init(a, .bfloat16);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 256 }, .random, 103));
        try c.run();
        const got = (try kernels.preNorm(s, c.args[0], c.args[1], EPS, .bfloat16)).?;
        defer _ = mlx.mlx_array_free(got);
        const b = try arrayBytes(a, got, s);
        defer a.free(b);
        try std.testing.expectEqualSlices(u8, c.rig.outputBytes(), b);
    }
    // 4. normAddNorm (post_scale)
    {
        var c = NanContract.init(a, true, .bfloat16);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 256 }, .random, 104));
        try c.run();
        const got = (try kernels.normAddNorm(s, c.args[0], c.args[1], c.args[2], c.args[3], c.args[4], POST_EPS, c.args[6], EPS)).?;
        defer for (got) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const want = c.rig.outputBytes();
        var off: usize = 0;
        for (got) |x| {
            const b = try arrayBytes(a, x, s);
            defer a.free(b);
            try std.testing.expectEqualSlices(u8, want[off..][0..b.len], b);
            off += b.len;
        }
    }
    // 5. expertRouting
    {
        var c = RouteContract.init(a, 8);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 256 }, .random, 105));
        try c.run();
        const got = (try kernels.expertRouting(s, c.args[0], c.args[1], 8, OUT_MULT, 1e-15, 1.0)).?;
        defer for (got) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const want = c.rig.outputBytes();
        var off: usize = 0;
        for (got) |x| {
            const b = try arrayBytes(a, x, s);
            defer a.free(b);
            try std.testing.expectEqualSlices(u8, want[off..][0..b.len], b);
            off += b.len;
        }
    }
    // 6. postExpertNormCombine (indexed)
    {
        var c = CombineContract.init(a, true, 8, .bfloat16);
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 2, .n = 1, .k = 256 }, .random, 106));
        try c.run();
        const got = (try kernels.postExpertNormCombine(s, c.args[0], c.args[1], c.args[2], c.args[3], 2, 8, 256, POST_EPS)).?;
        defer _ = mlx.mlx_array_free(got);
        const b = try arrayBytes(a, got, s);
        defer a.free(b);
        try std.testing.expectEqualSlices(u8, c.rig.outputBytes(), b);
    }
    // 7. moeDecodeGateUp (3-bit 32w-u32 path at K=1024) & moeDecodeDown
    {
        var gu = MoeContract.init(a, false, 3, 64, .bfloat16);
        defer gu.deinit();
        try std.testing.expect(try gu.prepare(.{ .rows = 1, .n = 64, .k = 1024 }, .random, 107));
        try gu.run();
        const got = (try kernels.moeDecodeGateUp(s, gu.args_gu[0], gu.args_gu[1], gu.args_gu[2], gu.args_gu[3], gu.args_gu[4], gu.args_gu[5], gu.args_gu[6], gu.args_gu[7], 1024, 64, 3, 64, MoeContract.TOPK, 1)).?;
        defer _ = mlx.mlx_array_free(got);
        const b = try arrayBytes(a, got, s);
        defer a.free(b);
        try std.testing.expectEqualSlices(u8, gu.rig.outputBytes(), b);
    }
    {
        var dn = MoeContract.init(a, true, 3, 64, .bfloat16);
        defer dn.deinit();
        try std.testing.expect(try dn.prepare(.{ .rows = 1, .n = 64, .k = 1024 }, .random, 108));
        try dn.run();
        const got = (try kernels.moeDecodeDown(s, dn.args_dn[0], dn.args_dn[1], dn.args_dn[2], dn.args_dn[3], dn.args_dn[4], 1024, 64, 3, 64, MoeContract.TOPK, 1)).?;
        defer _ = mlx.mlx_array_free(got);
        const b = try arrayBytes(a, got, s);
        defer a.free(b);
        try std.testing.expectEqualSlices(u8, dn.rig.outputBytes(), b);
    }
}
