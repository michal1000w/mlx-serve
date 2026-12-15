const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const w8 = @import("w8.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const launch: metal.Launch = .{
    .name = w8.name,
    .inputs = w8.inputs,
    .outputs = w8.outputs,
    .source = w8.source,
    .header = w8.header,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
    .caps = &.{
        .{ .rows = 4, .n = 9, .k = 8192, .m1 = 576, .m2 = 576 },
        .{ .rows = 5, .n = 9, .k = 8192, .m1 = 640, .m2 = 640 },
        .{ .rows = 8, .n = 9, .k = 8192, .m1 = 576, .m2 = 576 },
    },
};

const major_launch: metal.Launch = .{
    .name = w8.major_name,
    .inputs = w8.inputs,
    .outputs = w8.outputs,
    .source = w8.major_source,
    .header = w8.major_header,
    .tg_bytes = (8 * 16 + 16 * 64 + 8 * 64) * @sizeOf(f32),
    .m1 = 128,
    .m2 = 128,
};

const Contract = struct {
    rig: metal.Rig,
    logits: bool = false,
    major: enum { none, partial, direct } = .none,
    major_mode: w8.MajorMode = .standard,
    dense: bool = false,
    unsigned_codes: bool = false,
    launch: *const metal.Launch = &launch,
    sh: Shape = undefined,
    args: [3]mlx.mlx_array = undefined,
    x: []f64 = &.{},
    q: []f64 = &.{},
    scale: []f64 = &.{},

    pub fn deinit(c: *Contract) void {
        c.rig.a.free(c.x);
        c.rig.a.free(c.q);
        c.rig.a.free(c.scale);
        c.rig.deinit();
    }

    pub fn geometry(c: *const Contract, sh: Shape) ?metal.Geometry {
        const gx = w8.gridX(sh.n) orelse return null;
        const rows = std.math.cast(c_int, sh.rows) orelse return null;
        const k = std.math.cast(c_int, sh.k) orelse return null;
        if (rows == 0 or k == 0) return null;
        if (c.major != .none) {
            const n = std.math.cast(c_int, sh.n) orelse return null;
            const direct = c.major == .direct;
            const geom = w8.majorGeometry(rows, k, n, direct, c.major_mode) orelse return null;
            var g: metal.Geometry = .{
                .grid = geom.grid,
                .tg = .{ geom.threads, 1, 1 },
            };
            g.int("K", k);
            g.int("N", n);
            g.int("TILE_N", geom.tile_n);
            g.int("SLICE_K", w8.major_slice_k);
            g.flag("DIRECT", direct);
            g.flag("SINGLE", geom.single);
            g.int("MR", geom.row_tiles);
            if (direct) g.out(&.{ rows, n }, .bfloat16) else g.out(&.{ w8.majorParts(k), rows, n }, .float32);
            return g;
        }
        const tile = w8.rowTile(rows, k, c.dense);
        var g: metal.Geometry = .{ .grid = .{ gx, w8.rowGroups(rows, tile), 1 }, .tg = .{ w8.threads, 1, 1 } };
        g.int("K", k);
        g.int("N", sh.n);
        g.int("TAIL", w8.lastRows(rows, tile));
        g.int("R", tile);
        g.flag("DENSE", c.dense);
        g.out(&.{ rows, @intCast(sh.n) }, if (c.logits) .float32 else .bfloat16);
        return g;
    }

    pub fn prepare(c: *Contract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(sh) == null) return false;
        const a = c.rig.a;
        const x = try a.alloc(f64, sh.rows * sh.k);
        errdefer a.free(x);
        const q = try a.alloc(f64, sh.n * sh.k);
        errdefer a.free(q);
        const scale = try a.alloc(f64, if (c.major != .none) sh.k else if (c.dense) 0 else sh.n);
        errdefer a.free(scale);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
        for (q) |*v| v.* = if (c.dense)
            spec.roundTo(.bf16, rng.float(f64) * 2 - 1)
        else
            @floatFromInt(rng.int(i8));
        for (scale, 0..) |*v, i| v.* = @as(f64, @floatFromInt(1 + i % 7)) / 128;
        switch (fill) {
            .random => {},
            .nonfinite => {
                const special = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64) };
                for (special[0..@min(sh.rows, special.len)], 0..) |v, r| x[r * sh.k] = v;
                if (sh.rows >= 4 and sh.k >= 2) x[3 * sh.k + 1] = -std.math.inf(f64);
            },
            .stress => {
                // Large mirrored integer terms surround small ones.
                // Every intermediate sum is exactly representable in FP32.
                @memset(x, 8);
                @memset(q, 0);
                const partition_len = if (c.major == .none) sh.k else w8.major_slice_k;
                var start: usize = 0;
                while (start < sh.k) : (start += partition_len) {
                    const h = @min(sh.k - start, partition_len) / 2;
                    const few = @min(h, 32);
                    for (0..sh.n) |col| {
                        for (0..h - few) |i| {
                            q[c.weightIndex(sh, col, start + i)] = 127;
                            q[c.weightIndex(sh, col, start + h + i)] = -127;
                        }
                        for (h - few..h) |i| q[c.weightIndex(sh, col, start + i)] = 1;
                    }
                }
            },
        }

        c.rig.reset();
        const activation = try c.rig.input(.bfloat16, &.{ @intCast(sh.rows), @intCast(sh.k) }, x);
        const packed_codes = if (c.unsigned_codes) try a.dupe(f64, q) else q;
        defer if (c.unsigned_codes) a.free(packed_codes);
        if (c.unsigned_codes) for (packed_codes) |*v| {
            v.* += 128;
        };
        const args = [3]mlx.mlx_array{
            activation,
            try c.rig.input(if (c.dense) .bfloat16 else if (c.unsigned_codes) .uint8 else .int8, if (c.major == .none) &.{ @intCast(sh.n), @intCast(sh.k) } else &.{ @intCast(sh.k), @intCast(sh.n) }, packed_codes),
            if (c.dense) activation else try c.rig.input(.float32, &.{@intCast(scale.len)}, scale),
        };
        a.free(c.x);
        a.free(c.q);
        a.free(c.scale);
        c.x = x;
        c.q = q;
        c.scale = scale;
        c.sh = sh;
        c.args = args;
        return true;
    }

    pub fn run(c: *Contract) !void {
        try c.rig.launch(c.launch, c.geometry(c.sh).?, &c.args);
    }

    pub fn count(c: *const Contract) usize {
        const base = c.sh.rows * c.sh.n;
        return if (c.major == .partial) base * @as(usize, @intCast(w8.majorParts(@intCast(c.sh.k)))) else base;
    }

    fn weightIndex(c: *const Contract, sh: Shape, col: usize, k: usize) usize {
        return if (c.major == .none) col * sh.k + k else k * sh.n + col;
    }

    fn terms(c: *const Contract, idx: usize, t: []f64) f64 {
        const col = idx % c.sh.n;
        const row = idx / c.sh.n % c.sh.rows;
        const xx = c.x[row * c.sh.k ..][0..c.sh.k];
        if (c.major != .none) {
            @memset(t, 0);
            const split = idx / (c.sh.rows * c.sh.n);
            const first = if (c.major == .partial) split * w8.major_slice_k else 0;
            const last = if (c.major == .partial) @min(c.sh.k, first + w8.major_slice_k) else c.sh.k;
            for (first..last) |i| t[i] = spec.roundTo(.f32, xx[i] * c.scale[i]) * c.q[c.weightIndex(c.sh, col, i)];
            return 1;
        }
        const qq = c.q[col * c.sh.k ..][0..c.sh.k];
        for (t, xx, qq) |*v, x, q| v.* = x * q;
        return if (c.dense) 1 else c.scale[col];
    }

    pub fn reference(c: *const Contract, want: []f64, mag: []f64) !void {
        const t = try c.rig.a.alloc(f64, c.sh.k);
        defer c.rig.a.free(t);
        for (want, mag, 0..) |*y, *m, i| {
            const scale = c.terms(i, t);
            var sum: f64 = 0;
            var abs_sum: f64 = 0;
            for (t) |v| {
                sum += v;
                abs_sum += @abs(v);
            }
            y.* = sum * scale;
            m.* = abs_sum * @abs(scale);
        }
    }

    pub fn simulate(c: *const Contract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const t = try c.rig.a.alloc(f64, c.sh.k);
        defer c.rig.a.free(t);
        for (out, 0..) |*y, i| {
            const scale = c.terms(i, t);
            y.* = spec.sumIn(acc, order, t) * scale;
        }
    }
};

fn depth(sh: Shape) usize {
    if (sh.k % 512 == 0) return sh.k / 256 + 8;
    if (sh.k % 4 == 0) return (sh.k + 127) / 128 + 7;
    return (sh.k + w8.lanes - 1) / w8.lanes + 5;
}

const major_sum_launch: metal.Launch = .{
    .name = w8.major_sum_name,
    .inputs = w8.major_sum_inputs,
    .outputs = w8.outputs,
    .source = w8.major_sum_source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const MajorSum = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &major_sum_launch,
    sh: Shape = undefined,
    input: mlx.mlx_array = undefined,
    partials: []f64 = &.{},

    pub fn deinit(c: *MajorSum) void {
        c.rig.a.free(c.partials);
        c.rig.deinit();
    }

    pub fn geometry(_: *const MajorSum, sh: Shape) ?metal.Geometry {
        const elements = std.math.cast(c_int, sh.rows * sh.n) orelse return null;
        if (elements <= 0 or elements > std.math.maxInt(c_int) - w8.major_threads) return null;
        const gx = (@divTrunc(elements - 1, w8.major_threads) + 1) * w8.major_threads;
        var g: metal.Geometry = .{ .grid = .{ gx, 1, 1 }, .tg = .{ w8.major_threads, 1, 1 } };
        g.out(&.{ @intCast(sh.rows), @intCast(sh.n) }, .bfloat16);
        return g;
    }

    pub fn prepare(c: *MajorSum, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        const stride = sh.rows * sh.n;
        const a = c.rig.a;
        const partials = try a.alloc(f64, stride * sh.k);
        errdefer a.free(partials);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..sh.k) |part| {
            const values = partials[part * stride ..][0..stride];
            for (values) |*v| v.* = switch (fill) {
                .random, .nonfinite => spec.roundTo(.f32, rng.float(f64) * 2 - 1),
                .stress => if (part % 4 == 0) 65536 else if (part % 4 == 2) -65536 else 1,
            };
        }
        if (fill == .nonfinite) {
            const special = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            for (special[0..@min(stride, special.len)], 0..) |v, i| partials[i] = v;
        }
        c.rig.reset();
        c.input = try c.rig.input(.float32, &.{ @intCast(sh.k), @intCast(sh.rows), @intCast(sh.n) }, partials);
        a.free(c.partials);
        c.partials = partials;
        c.sh = sh;
        return true;
    }

    pub fn run(c: *MajorSum) !void {
        try c.rig.launch(c.launch, c.geometry(c.sh).?, &.{c.input});
    }

    pub fn count(c: *const MajorSum) usize {
        return c.sh.rows * c.sh.n;
    }

    pub fn reference(c: *const MajorSum, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            w.* = 0;
            m.* = 0;
            for (0..c.sh.k) |p| {
                const v = c.partials[p * c.count() + i];
                w.* += v;
                m.* += @abs(v);
            }
        }
    }

    pub fn simulate(c: *const MajorSum, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const terms = try c.rig.a.alloc(f64, c.sh.k);
        defer c.rig.a.free(terms);
        for (out, 0..) |*v, i| {
            for (terms, 0..) |*term, p| term.* = c.partials[p * c.count() + i];
            v.* = spec.sumIn(acc, order, terms);
        }
    }
};

fn majorSumDepth(sh: Shape) usize {
    return sh.k;
}

fn majorPartialDepth(sh: Shape) usize {
    return @min(sh.k, w8.major_slice_k) + 1;
}

fn majorDirectDepth(sh: Shape) usize {
    return majorPartialDepth(sh) + @as(usize, @intCast(w8.majorParts(@intCast(sh.k))));
}

pub fn register(set: *kc.Set) !void {
    const Mode = struct { name: []const u8, logits: bool, dense: bool = false, unsigned_codes: bool = false };
    inline for ([_]Mode{
        .{ .name = "ergo packed signed W8", .logits = false },
        .{ .name = "ergo W8 logits", .logits = true },
        .{ .name = "ergo shared unsigned W8 logits", .logits = true, .unsigned_codes = true },
        .{ .name = "ergo dense BF16 logits", .logits = true, .dense = true },
    }) |mode| try set.add(Contract, .{ .rig = metal.Rig.init(set.a), .logits = mode.logits, .dense = mode.dense, .unsigned_codes = mode.unsigned_codes }, .{
        .name = mode.name,
        .accum = .f32,
        .depth = depth,
        .ops = if (mode.dense) 0 else 1,
        .out = if (mode.logits) .f32 else .bf16,
        .tiles = .{ .{ .size = 4 }, .{ .size = 4 }, .{ .size = 32 } },
        .served = &.{
            .{ .rows = 1, .n = 9, .k = 8192 },
            .{ .rows = 4, .n = 13, .k = 73 },
            .{ .rows = 5, .n = 7, .k = 512 },
            .{ .rows = 8, .n = 11, .k = 132 },
            .{ .rows = 9, .n = 13, .k = 8192 },
            .{ .rows = 32, .n = 7, .k = 8192 },
        },
        .sums = .{ .bf16 = 0, .why = "A pairwise tree can preserve the stress terms exactly." },
    }, null);
    inline for (.{ false, true }) |direct| try set.add(
        Contract,
        .{ .rig = metal.Rig.init(set.a), .major = if (direct) .direct else .partial, .launch = &major_launch },
        .{
            .name = if (direct) "ergo input-major W8 direct" else "ergo input-major W8 partials",
            .accum = .f32,
            .depth = if (direct) majorDirectDepth else majorPartialDepth,
            .out = if (direct) .bf16 else .f32,
            .tiles = .{ .{ .size = 8 }, .{ .size = 32 }, .{ .size = w8.major_slice_k } },
            .served = &.{
                .{ .rows = 1, .n = 9, .k = 8192 },
                .{ .rows = 9, .n = 137, .k = 283 },
                .{ .rows = 65, .n = 13, .k = 512 },
            },
            .sums = .{ .bf16 = 0, .f16 = 0, .why = "Paired integer terms can sum exactly in a lower-precision pairing." },
        },
        null,
    );
    const Specialized = struct { mode: w8.MajorMode, name: []const u8, rows: usize };
    inline for ([_]Specialized{
        .{ .mode = .single, .name = "ergo input-major W8 single row", .rows = 1 },
        .{ .mode = .nine, .name = "ergo input-major W8 nine rows", .rows = 9 },
    }) |mode| try set.add(
        Contract,
        .{ .rig = metal.Rig.init(set.a), .major = .partial, .major_mode = mode.mode, .launch = &major_launch },
        .{
            .name = mode.name,
            .accum = .f32,
            .depth = majorPartialDepth,
            .out = .f32,
            .tiles = .{ .{ .size = 8 }, .{ .size = 32 }, .{ .size = w8.major_slice_k } },
            .served = &.{
                .{ .rows = mode.rows, .n = 132, .k = 256 },
                .{ .rows = mode.rows, .n = 256, .k = 512 },
            },
            .sums = .{ .bf16 = 0, .f16 = 0, .why = "Paired integer terms can sum exactly in a lower-precision pairing." },
        },
        null,
    );
    try set.add(MajorSum, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "ergo input-major W8 sum",
        .accum = .f32,
        .depth = majorSumDepth,
        .out = .bf16,
        .tiles = .{ .{ .size = 8 }, .{ .size = 128 }, .{ .size = 32 } },
        .served = &.{
            .{ .rows = 1, .n = 9, .k = 32 },
            .{ .rows = 9, .n = 137, .k = 2 },
        },
        .sums = .{ .bf16 = 0, .f16 = 0, .why = "The BF16 store can hide order-dependent differences." },
    }, null);
}

test "ergo W8 wrapper matches the contract launch with BF16 scales and rank-three input" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var c: Contract = .{ .rig = metal.Rig.init(a) };
    defer c.deinit();
    var g = Graph.init(a, c.rig.stream());
    defer g.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = 6, .n = 11, .k = 512 }, .random, 11));
    try c.run();
    const x = try g.reshape(c.args[0], &.{ 2, 3, 512 });
    const scale = try g.astype(c.args[2], .bfloat16);
    const y = try w8.linear(&g, x, c.args[1], scale);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 3, 11 }, mlx.getShape(y));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    const expected = try a.dupe(u8, c.rig.outputBytes());
    defer a.free(expected);
    try std.testing.expectEqualSlices(u8, expected, try c.rig.bytesOf(&.{y}));
}

test "ergo W8 nine-row verifier matches individual projections from offset views" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const rows = 9;
    const k = 8192;
    const columns = 7;
    var c: Contract = .{ .rig = metal.Rig.init(t.allocator) };
    defer c.deinit();
    var g = Graph.init(t.allocator, c.rig.stream());
    defer g.deinit();
    try t.expect(try c.prepare(.{ .rows = rows, .n = columns, .k = k }, .random, 11));

    const x = try offsetInput(&g, c.args[0], rows, k);
    const q = try offsetInput(&g, c.args[1], columns, k);
    inline for ([_]bool{ false, true }) |logits| {
        const project = if (logits) w8.linearF32 else w8.linear;
        const all = try project(&g, x, q, c.args[2]);
        var single: [rows]mlx.mlx_array = undefined;
        for (&single, 0..) |*out, row| {
            const r: c_int = @intCast(row);
            out.* = try project(&g, try g.sliceAxis(x, 0, r, r + 1), q, c.args[2]);
        }
        const expected = try t.allocator.dupe(u8, try c.rig.bytesOf(&.{try g.concat(&single, 0)}));
        defer t.allocator.free(expected);
        try t.expectEqualSlices(u8, expected, try c.rig.bytesOf(&.{all}));
    }
}

fn offsetInput(g: *Graph, input: mlx.mlx_array, rows: c_int, columns: c_int) !mlx.mlx_array {
    const count = rows * columns;
    const flat = try g.reshape(input, &.{count});
    const padded = try g.concat(&.{ try g.sliceAxis(flat, 0, 0, 1), flat }, 0);
    try mlx.check(mlx.mlx_array_eval(padded));
    return g.reshape(try g.sliceAxis(padded, 0, 1, count + 1), &.{ rows, columns });
}

test "Ergo input-major W8 applies per-input scales and preserves verify bytes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const rows = 9;
    const k = 283;
    const n = 137;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var g = Graph.init(t.allocator, rig.stream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(7341);
    const rng = prng.random();
    var x: [rows * k]f64 = undefined;
    var q: [k * n]f64 = undefined;
    var scale: [k]f64 = undefined;
    for (&x) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
    for (&q) |*v| v.* = @floatFromInt(rng.int(i8));
    for (&scale) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 0.125);
    const xs = try rig.input(.bfloat16, &.{ rows, k }, &x);
    const qs = try rig.input(.int8, &.{ k, n }, &q);
    const ss = try rig.input(.float32, &.{k}, &scale);
    const all = try w8.inputMajor(&g, try g.reshape(xs, &.{ 1, rows, k }), qs, ss);
    try t.expectEqualSlices(c_int, &.{ 1, rows, n }, mlx.getShape(all));
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(all));
    var separate: [rows]mlx.mlx_array = undefined;
    for (&separate, 0..) |*out, rr| {
        const r: c_int = @intCast(rr);
        out.* = try w8.inputMajor(&g, try g.sliceAxis(xs, 0, r, r + 1), qs, ss);
    }
    var repeated: [8]mlx.mlx_array = undefined;
    @memset(&repeated, xs);
    const direct_x = try g.concat(&repeated, 0);
    const direct = try w8.inputMajor(&g, direct_x, qs, ss);
    const direct_head = try g.sliceAxis(direct, 0, 0, rows);
    const expected = try t.allocator.dupe(u8, try rig.bytesOf(&.{try g.concat(&separate, 0)}));
    defer t.allocator.free(expected);
    try t.expectEqualSlices(u8, expected, try rig.bytesOf(&.{direct_head}));
    const actual = try rig.bytesOf(&.{all});
    try t.expectEqualSlices(u8, expected, actual);
    for (0..rows) |row| {
        for (0..n) |col| {
            var sum: f64 = 0;
            var magnitude: f64 = 0;
            for (0..k) |i| {
                const term = spec.roundTo(.f32, x[row * k + i] * scale[i]) * q[i * n + col];
                sum += term;
                magnitude += @abs(term);
            }
            const result = spec.read(.bf16, actual, row * n + col);
            try t.expect(@abs(result - sum) <= @abs(sum) / 256 + magnitude * 0.00002);
        }
    }
}

test "Ergo 8192-wide W8 decode and verify match the original projection bytes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const width = 8192;
    const rows = 9;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var g = Graph.init(t.allocator, rig.stream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11829);
    const rng = prng.random();
    const activations = try t.allocator.alloc(f32, rows * width);
    defer t.allocator.free(activations);
    for (activations) |*value| value.* = rng.float(f32) * 2 - 1;
    const codes = try t.allocator.alloc(i8, width * width);
    defer t.allocator.free(codes);
    for (codes) |*value| value.* = rng.int(i8);
    var scales: [width]f32 = undefined;
    for (&scales) |*value| value.* = rng.float(f32) * 0.125;

    const x = try g.astype(try g.fromSlice(f32, activations, &.{ rows, width }), .bfloat16);
    const q = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ width, width }, 2, .int8));
    const scale = try g.fromSlice(f32, &scales, &.{width});
    const first = try g.sliceAxis(x, 0, 0, 5);
    const rest = try g.sliceAxis(x, 0, 5, rows);
    const first_reference = try w8.inputMajor(&g, first, q, scale);
    const rest_reference = try w8.inputMajor(&g, rest, q, scale);
    const reference = try g.concat(&.{ first_reference, rest_reference }, 0);
    const decoded = try w8.inputMajor(&g, try g.sliceAxis(x, 0, 0, 1), q, scale);
    const verified = try w8.inputMajor(&g, x, q, scale);
    const expected = try t.allocator.dupe(u8, try rig.bytesOf(&.{reference}));
    defer t.allocator.free(expected);
    try t.expectEqualSlices(u8, expected[0 .. width * @sizeOf(u16)], try rig.bytesOf(&.{decoded}));
    try t.expectEqualSlices(u8, expected, try rig.bytesOf(&.{verified}));
}
