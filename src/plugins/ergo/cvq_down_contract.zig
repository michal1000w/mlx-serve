const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const down = @import("cvq_down.zig");
const trellis = @import("trellis.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;
const launch: metal.Launch = .{
    .name = down.name,
    .inputs = down.inputs,
    .outputs = down.outputs,
    .source = down.source,
    .header = down.header,
    .tg_bytes = down.shared_bytes,
    .m1 = 1024,
    .m2 = 1024,
};

const slab_count = down.slab_count;
const rates = [_]u32{ 4, 5, 6, 7, 8 };
const entries = [_]usize{ 0, 3, 127 };
const code_bytes = 65536 * (4 + 5 + 6 + 7 + 8);

const Contract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    sh: Shape = undefined,
    args: [6]mlx.mlx_array = undefined,
    codes: []u8 = &.{},
    lut: [256]i8 = undefined,
    live: [rates.len][entries.len]f64 = undefined,
    fill: spec.Fill = .random,

    pub fn deinit(c: *Contract) void {
        c.rig.a.free(c.codes);
        c.rig.deinit();
    }

    pub fn geometry(_: *const Contract, sh: Shape) ?metal.Geometry {
        if (sh.k != 4096 or sh.n == 0 or sh.n > 8192 or sh.n % 256 != 0) return null;
        const rows = std.math.cast(c_int, sh.rows) orelse return null;
        if (rows < 1) return null;
        const n: c_int = @intCast(sh.n);
        const threads = down.launchThreads(n, rows);
        var geo: metal.Geometry = .{ .grid = .{ down.gridX(n, threads), rows, down.parts }, .tg = .{ threads, 1, 1 } };
        geo.int("WIDTH", n);
        geo.int("SLABS_PER_SPLIT", slab_count / down.parts);
        geo.out(&.{ down.parts, rows, n }, .float32);
        return geo;
    }

    pub fn prepare(c: *Contract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(sh) == null) return false;
        const a = c.rig.a;
        const codes = try a.alloc(u8, code_bytes);
        errdefer a.free(codes);
        const xs = try a.alloc(f64, sh.rows * sh.k);
        defer a.free(xs);
        @memset(xs, 0);
        const ids = try a.alloc(f64, sh.rows);
        defer a.free(ids);
        @memset(ids, 0);

        var random = std.Random.DefaultPrng.init(seed);
        const rng = random.random();
        rng.bytes(codes);
        var lut: [256]i8 = undefined;
        for (&lut, 0..) |*x, i| x.* = @intCast(@as(i32, @intCast(i)) - 128);

        var slabs: [slab_count * 4]u32 = @splat(0);
        var scale: [4096]f64 = @splat(0.125);
        var live: [rates.len][entries.len]f64 = undefined;
        var offset: u32 = 0;
        for (rates, 0..) |rate, slab| {
            const row_bytes = 512 * rate;
            slabs[slab * 4 ..][0..4].* = .{ offset, 0, rate, 0 };
            for (entries, 0..) |neuron, i| {
                const value: f64 = switch (fill) {
                    .random => spec.roundTo(.f32, rng.float(f64)),
                    .nonfinite => if (i == 0) std.math.nan(f64) else 1,
                    .stress => if (i == 1) 1 else 2048,
                };
                live[slab][i] = value;
                for (0..sh.rows) |row| xs[row * sh.k + slab * 128 + neuron] = value;
            }
            if (fill == .stress) {
                // Equal opposing codes surround the small terms in GPU accumulation order.
                const source = codes[offset..][0..row_bytes];
                @memcpy(codes[offset + 127 * row_bytes ..][0..row_bytes], source);
                scale[slab * 128 + 127] = -0.125;
            }
            offset += 128 * row_bytes;
        }

        c.rig.reset();
        c.args = .{
            try c.rig.input(.float32, &.{ @intCast(sh.rows), 4096 }, xs),
            try c.rig.input(.uint32, &.{@intCast(sh.rows)}, ids),
            try c.rig.inputRaw(.int8, &.{256}, std.mem.asBytes(&lut)),
            try c.rig.inputRaw(.uint8, &.{code_bytes}, codes),
            try c.rig.inputRaw(.uint32, &.{ 1, 32, 4 }, std.mem.asBytes(&slabs)),
            try c.rig.input(.float32, &.{ 1, 4096 }, &scale),
        };
        a.free(c.codes);
        c.codes = codes;
        c.lut = lut;
        c.live = live;
        c.sh = sh;
        c.fill = fill;
        return true;
    }

    pub fn run(c: *Contract) !void {
        try c.rig.launch(&launch, c.geometry(c.sh).?, &c.args);
    }

    pub fn count(c: *const Contract) usize {
        return down.parts * c.sh.rows * c.sh.n;
    }

    fn terms(c: *const Contract, index: usize, terms_out: []f64) []f64 {
        const slabs_per_split = slab_count / down.parts;
        const split = index / (c.sh.rows * c.sh.n);
        const col = index % c.sh.n;
        var offset: usize = 0;
        var n: usize = 0;
        for (rates, 0..) |rate, slab| {
            const row_bytes = 512 * @as(usize, rate);
            if (slab / slabs_per_split == split) {
                for (entries, 0..) |neuron, i| {
                    const row = c.codes[offset + neuron * row_bytes ..][0..row_bytes];
                    const q = trellis.pair(row, &c.lut, rate, col / 2);
                    const signed_scale: f64 = if (c.fill == .stress and i == 2) -0.125 else 0.125;
                    terms_out[n] = c.live[slab][i] * signed_scale * @as(f64, @floatFromInt(q[col % 2]));
                    n += 1;
                }
            }
            offset += 128 * row_bytes;
        }
        return terms_out[0..n];
    }

    pub fn reference(c: *const Contract, out: []f64, mag: []f64) !void {
        var scratch: [rates.len * entries.len]f64 = undefined;
        for (out, mag, 0..) |*y, *m, i| {
            const ts = c.terms(i, &scratch);
            y.* = spec.sumIn(.none, .sequential, ts);
            m.* = 0;
            for (ts) |t| m.* += @abs(t);
        }
    }

    pub fn simulate(c: *const Contract, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var scratch: [rates.len * entries.len]f64 = undefined;
        for (out, 0..) |*y, i| y.* = spec.sumIn(acc, order, c.terms(i, &scratch));
    }
};

fn depth(_: Shape) usize {
    return rates.len * entries.len;
}

pub fn register(set: *kc.Set) !void {
    try set.add(Contract, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "ergo sparse CVQ down",
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = .f32,
        .tiles = .{ .{ .size = 8 }, .{ .size = 256 }, .{} },
        .served = &.{
            .{ .rows = 1, .n = 8192, .k = 4096 },
            .{ .rows = 8, .n = 8192, .k = 4096 },
            .{ .rows = 4, .n = 512, .k = 4096 },
            .{ .rows = 9, .n = 256, .k = 4096 },
        },
    }, null);
}

test "Ergo CVQ down matches the contract launch with two-dimensional code storage" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const rows = 8;
    var c: Contract = .{ .rig = metal.Rig.init(a) };
    defer c.deinit();
    var g = ops.Graph.init(a, c.rig.stream());
    defer g.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = rows, .n = down.width, .k = 4096 }, .random, 11));
    try c.run();
    const reduced = try g.sum(c.rig.output(0), 0, false);
    const expected = try a.dupe(u8, try c.rig.bytesOf(&.{reduced}));
    defer a.free(expected);
    const x = try g.reshape(c.args[0], &.{ 1, rows, 4096 });
    const ids = try g.reshape(c.args[1], &.{ 1, rows });
    const codes = try g.reshape(c.args[3], &.{ code_bytes / 65536, 65536 });
    const output = try down.project(&g, x, ids, c.args[2], .{ .codes = codes, .slabs = c.args[4], .scale = c.args[5] });
    try std.testing.expectEqualSlices(u8, expected, try c.rig.bytesOf(&.{output}));
}

test "Ergo CVQ down wrapper and contract select the single-token geometry" {
    const t = std.testing;
    const c: Contract = .{ .rig = metal.Rig.init(t.allocator) };
    const one = c.geometry(.{ .rows = 8, .n = 8192, .k = 4096 }).?;
    try t.expectEqual(@as(c_int, 128), one.tg[0]);
    try t.expectEqual(@as(c_int, 512), one.grid[0]);
    const verify = c.geometry(.{ .rows = 72, .n = 8192, .k = 4096 }).?;
    try t.expectEqual(@as(c_int, 64), verify.tg[0]);
    const short = c.geometry(.{ .rows = 8, .n = 256, .k = 4096 }).?;
    try t.expectEqual(@as(c_int, 64), short.tg[0]);
}
