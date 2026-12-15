const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const up = @import("cvq_up.zig");
const trellis = @import("trellis.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;
const Array = ops.Array;

const launch: metal.Launch = .{
    .name = up.name,
    .inputs = up.inputs,
    .outputs = up.outputs,
    .source = up.source,
    .header = up.header,
    .tg_bytes = 0,
    .m1 = up.threads,
    .m2 = up.threads,
};

const expert_count = 8;
const patterns = 16;
const slabs_per_expert = up.output_width / up.slab_rows;
const rates = [_]usize{ 5, 6, 7, 8 };
const Fixture = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    sh: Shape = undefined,
    args: [6]Array = undefined,
    x: []f64 = &.{},
    picks: []u32 = &.{},
    decoded: []i8 = &.{},
    corrupt: bool = false,

    pub fn deinit(c: *Fixture) void {
        c.rig.a.free(c.x);
        c.rig.a.free(c.picks);
        c.rig.a.free(c.decoded);
        c.rig.deinit();
    }

    pub fn geometry(_: *const Fixture, sh: Shape) ?metal.Geometry {
        if (sh.k != up.input_width or sh.n != up.output_width) return null;
        const rows = std.math.cast(c_int, sh.rows) orelse return null;
        const grid = up.grid(rows) orelse return null;
        var geo: metal.Geometry = .{ .grid = grid, .tg = .{ up.threads, 1, 1 } };
        geo.out(&.{ rows, up.top_k, up.output_width }, .float32);
        return geo;
    }

    fn rateIndex(expert: usize, slab: usize) usize {
        return (expert + slab) % rates.len;
    }

    fn neuronScale(expert: usize, neuron: usize) f64 {
        return @as(f64, @floatFromInt(17 + (expert * 3 + neuron) % 13)) / 4096;
    }

    pub fn prepare(c: *Fixture, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(sh) == null) return false;
        const a = c.rig.a;
        const x = try a.alloc(f64, sh.rows * up.input_width);
        errdefer a.free(x);
        const picks = try a.alloc(u32, sh.rows * up.top_k);
        errdefer a.free(picks);
        const decoded = try a.alloc(i8, rates.len * patterns * up.input_width);
        errdefer a.free(decoded);
        const codes = try a.alloc(u8, (5 + 6 + 7 + 8) * 65536 + 3);
        defer a.free(codes);
        const scales = try a.alloc(f64, expert_count * up.output_width);
        defer a.free(scales);
        const slabs = try a.alloc(u32, expert_count * slabs_per_expert * 4);
        defer a.free(slabs);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 2 - 1);
        switch (fill) {
            .random => {},
            .nonfinite => {
                const special = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64) };
                for (special[0..@min(sh.rows, special.len)], 0..) |v, r| x[r * up.input_width] = v;
                if (sh.rows >= 4) x[3 * up.input_width + 1] = -std.math.inf(f64);
            },
            .stress => {
                @memset(x, 1);
                for (0..sh.rows) |r| x[r * up.input_width] = 255;
            },
        }
        for (picks, 0..) |*id, pos| id.* = @intCast((pos * 3 + pos / up.top_k + 2) % expert_count);
        var lut: [256]i8 = undefined;
        for (&lut, 0..) |*v, i| v.* = @intCast(@as(i16, @intCast(i)) - 128);
        for (scales, 0..) |*v, i| v.* = neuronScale(i / up.output_width, i % up.output_width);

        var offsets: [rates.len]usize = undefined;
        var offset: usize = 3; // Exercise byte addresses which have no word alignment.
        @memset(codes[0..offset], 0);
        for (rates, 0..) |rate, band| {
            const row_bytes = 512 * rate;
            offsets[band] = offset;
            const slab = codes[offset..][0 .. up.slab_rows * row_bytes];
            rng.bytes(slab[0 .. patterns * row_bytes]);
            for (patterns..up.slab_rows) |row| {
                @memcpy(slab[row * row_bytes ..][0..row_bytes], slab[(row % patterns) * row_bytes ..][0..row_bytes]);
            }
            for (0..patterns) |row| {
                const code = slab[row * row_bytes ..][0..row_bytes];
                const weights = decoded[(band * patterns + row) * up.input_width ..][0..up.input_width];
                for (0..up.input_width / 2) |pair| weights[pair * 2 ..][0..2].* = trellis.pair(code, &lut, @intCast(rate), pair);
            }
            offset += slab.len;
        }
        for (0..expert_count) |expert| {
            for (0..slabs_per_expert) |slab| {
                const band = rateIndex(expert, slab);
                slabs[(expert * slabs_per_expert + slab) * 4 ..][0..4].* = .{ @intCast(offsets[band]), 0, @intCast(rates[band]), 0 };
            }
        }
        if (c.corrupt) {
            const idx = picks[0] * slabs_per_expert * 4;
            slabs[idx] = std.math.maxInt(u32);
            slabs[idx + 4 + 2] = 9;
            slabs[idx + 8 + 1] = 1;
            slabs[idx + 12 + 3] = 1;
            slabs[idx + 16] = @intCast(codes.len - 128);
            picks[1] = expert_count;
        }

        c.rig.reset();
        const rows: c_int = @intCast(sh.rows);
        const args: [6]Array = .{
            try c.rig.input(.float32, &.{ rows, up.input_width }, x),
            try c.rig.inputRaw(.uint32, &.{ rows, up.top_k }, std.mem.sliceAsBytes(picks)),
            try c.rig.inputRaw(.int8, &.{256}, std.mem.asBytes(&lut)),
            try c.rig.inputRaw(.uint8, &.{@intCast(codes.len)}, codes),
            try c.rig.inputRaw(.uint32, &.{ expert_count, slabs_per_expert, 4 }, std.mem.sliceAsBytes(slabs)),
            try c.rig.input(.float32, &.{ expert_count, up.output_width }, scales),
        };
        a.free(c.x);
        a.free(c.picks);
        a.free(c.decoded);
        c.x = x;
        c.picks = picks;
        c.decoded = decoded;
        c.sh = sh;
        c.args = args;
        return true;
    }

    pub fn count(c: *const Fixture) usize {
        return c.sh.rows * up.top_k * up.output_width;
    }

    pub fn run(c: *Fixture) !void {
        try c.rig.launch(c.launch, c.geometry(c.sh).?, &c.args);
    }

    fn project(c: *const Fixture, want: []f64, mag: ?[]f64, acc: spec.Accum, order: spec.Order) void {
        const d = spec.gamma(@floatFromInt(depth(c.sh)), spec.unit(.f32));
        for (0..c.sh.rows) |row| {
            const act = c.x[row * up.input_width ..][0..up.input_width];
            var dots: [rates.len * patterns]f64 = undefined;
            var mags: [rates.len * patterns]f64 = undefined;
            for (&dots, &mags, 0..) |*dot, *magnitude, pat| {
                const decoded = c.decoded[pat * up.input_width ..][0..up.input_width];
                var terms: [up.input_width]f64 = undefined;
                var abs_sum: f64 = 0;
                for (act, decoded, &terms) |x, q, *term| {
                    term.* = x * @as(f64, @floatFromInt(q));
                    abs_sum += @abs(term.*);
                }
                dot.* = spec.sumIn(acc, order, &terms);
                magnitude.* = abs_sum;
            }
            for (0..up.top_k) |pick| {
                const expert = c.picks[row * up.top_k + pick];
                for (0..up.output_width) |neuron| {
                    const gain = neuronScale(expert, neuron);
                    const pat = rateIndex(expert, neuron / up.slab_rows) * patterns + neuron % patterns;
                    const x = dots[pat] * gain;
                    const positive = if (x <= 0) 0 else x;
                    const idx = (row * up.top_k + pick) * up.output_width + neuron;
                    want[idx] = positive * positive;
                    if (mag) |m| {
                        const bound = mags[pat] * gain;
                        m[idx] = bound * (2 * positive + d * bound);
                    }
                }
            }
        }
    }

    pub fn reference(c: *const Fixture, want: []f64, mag: []f64) !void {
        c.project(want, mag, .none, .sequential);
    }

    pub fn simulate(c: *const Fixture, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        c.project(out, null, acc, order);
    }
};

fn depth(_: Shape) usize {
    return 25;
}

pub fn register(set: *kc.Set) !void {
    try set.add(Fixture, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "ergo packed CVQ up",
        .accum = .f32,
        .depth = depth,
        .ops = 2,
        .out = .f32,
        .tiles = .{ .{ .size = 4 }, .{}, .{} },
        .served = &.{
            .{ .rows = 1, .n = up.output_width, .k = up.input_width },
            .{ .rows = 8, .n = up.output_width, .k = up.input_width },
        },
    }, null);
}

test "Ergo CVQ up matches the contract launch with two-dimensional code storage" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var c: Fixture = .{ .rig = metal.Rig.init(a) };
    defer c.deinit();
    var g = ops.Graph.init(a, c.rig.stream());
    defer g.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = 1, .n = up.output_width, .k = up.input_width }, .random, 11));
    try c.run();
    const expected = try a.dupe(u8, c.rig.outputBytes());
    defer a.free(expected);
    const codes = try g.reshape(c.args[3], &.{ 1, @intCast(mlx.mlx_array_size(c.args[3])) });
    const output = try up.project(&g, c.args[0], c.args[1], c.args[2], .{ .codes = codes, .slabs = c.args[4], .scale = c.args[5] });
    try std.testing.expectEqualSlices(u8, expected, try c.rig.bytesOf(&.{output}));
}

test "Ergo CVQ up marks invalid slab ranges and expert IDs without reading them" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var c: Fixture = .{ .rig = metal.Rig.init(a), .corrupt = true };
    defer c.deinit();
    var g = ops.Graph.init(a, c.rig.stream());
    defer g.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = 1, .n = up.output_width, .k = up.input_width }, .random, 11));
    const output = try up.project(&g, c.args[0], c.args[1], c.args[2], .{ .codes = c.args[3], .slabs = c.args[4], .scale = c.args[5] });
    try ops.eval(output);
    const values = mlx.mlx_array_data_float32(output).?[0..c.count()];
    for (values[0 .. 5 * up.slab_rows]) |v| try std.testing.expect(std.math.isNan(v));
    for (values[5 * up.slab_rows .. up.output_width]) |v| try std.testing.expect(std.math.isFinite(v));
    for (values[up.output_width .. 2 * up.output_width]) |v| try std.testing.expect(std.math.isNan(v));
}
