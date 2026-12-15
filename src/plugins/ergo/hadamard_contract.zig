const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const h = @import("hadamard.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const launch: metal.Launch = .{
    .name = h.name,
    .inputs = h.inputs,
    .outputs = h.outputs,
    .source = h.source,
    .tg_bytes = h.block_size * @sizeOf(f32),
    .m1 = 1024,
    .m2 = 1024,
};

const Contract = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    sh: Shape = undefined,
    input: mlx.mlx_array = undefined,
    x: []f64 = &.{},

    pub fn deinit(c: *Contract) void {
        c.rig.a.free(c.x);
        c.rig.deinit();
    }

    pub fn geometry(_: *const Contract, sh: Shape) ?metal.Geometry {
        if (sh.k != h.block_size or sh.n == 0 or sh.n % h.block_size != 0) return null;
        const rows = std.math.cast(c_int, sh.rows) orelse return null;
        const cols = std.math.cast(c_int, sh.n) orelse return null;
        const elements = std.math.mul(usize, sh.rows, sh.n) catch return null;
        const gx = h.gridX(elements) orelse return null;
        var geo: metal.Geometry = .{ .grid = .{ gx, 1, 1 }, .tg = .{ h.threads, 1, 1 } };
        geo.out(&.{ rows, cols }, .float32);
        return geo;
    }

    pub fn prepare(c: *Contract, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(sh) == null) return false;
        const a = c.rig.a;
        const x = try a.alloc(f64, sh.rows * sh.n);
        errdefer a.free(x);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 2 - 1);
        switch (fill) {
            .random => {},
            .nonfinite => {
                const special = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64) };
                const n = @min(x.len / h.block_size, special.len);
                for (special[0..n], 0..) |v, b| x[b * h.block_size + 1] = v;
                if (n == 4) x[3 * h.block_size + 3] = -std.math.inf(f64);
            },
            .stress => {
                @memset(x, 1);
                // The first butterfly loses a unit in either narrow accumulator.
                for (0..x.len / h.block_size) |b| x[b * h.block_size] = 2048;
            },
        }

        c.rig.reset();
        const input = try c.rig.input(.float32, &.{ @intCast(sh.rows), @intCast(sh.n) }, x);
        a.free(c.x);
        c.x = x;
        c.sh = sh;
        c.input = input;
        return true;
    }

    pub fn run(c: *Contract) !void {
        try c.rig.launch(c.launch, c.geometry(c.sh).?, &.{c.input});
    }

    pub fn count(c: *const Contract) usize {
        return c.x.len;
    }

    fn butterfly(c: *const Contract, out: []f64, round: ?spec.Elem) void {
        @memcpy(out, c.x);
        for (0..out.len / h.block_size) |b| {
            const row = out[b * h.block_size ..][0..h.block_size];
            var half: usize = 1;
            while (half < h.block_size) : (half *= 2) {
                var off: usize = 0;
                while (off < h.block_size) : (off += 2 * half) {
                    for (0..half) |i| {
                        const left = off + i;
                        const right = left + half;
                        const sum = row[left] + row[right];
                        const diff = row[left] - row[right];
                        row[left] = if (round) |e| spec.roundTo(e, sum) else sum;
                        row[right] = if (round) |e| spec.roundTo(e, diff) else diff;
                    }
                }
            }
            for (row) |*y| y.* /= 32;
        }
    }

    pub fn reference(c: *const Contract, want: []f64, mag: []f64) !void {
        c.butterfly(want, null);
        for (0..mag.len / h.block_size) |b| {
            const start = b * h.block_size;
            var abs_sum: f64 = 0;
            for (c.x[start..][0..h.block_size]) |v| abs_sum += @abs(v);
            @memset(mag[start..][0..h.block_size], abs_sum / 32);
        }
    }

    pub fn simulate(c: *const Contract, acc: spec.Accum, _: spec.Order, out: []f64) !void {
        // Each coordinate uses the kernel's fixed pairing tree.
        const elem: ?spec.Elem = switch (acc) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .none => null,
        };
        c.butterfly(out, elem);
    }
};

fn depth(_: Shape) usize {
    return 10;
}

pub fn register(set: *kc.Set) !void {
    try set.add(Contract, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "ergo H1024 Walsh-Hadamard",
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        .tiles = .{ .{ .size = 8 }, .{ .size = 2048, .step = 1024, .min = 1024 }, .{} },
        .served = &.{
            .{ .rows = 1, .n = 8192, .k = 1024 },
            .{ .rows = 8, .n = 8192, .k = 1024 },
            .{ .rows = 64, .n = 8192, .k = 1024 },
        },
    }, null);
}

test "Ergo H1024 wrapper matches the contract launch" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var c: Contract = .{ .rig = metal.Rig.init(a) };
    defer c.deinit();
    var g = Graph.init(a, c.rig.stream());
    defer g.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = 1, .n = 8192, .k = 1024 }, .random, 11));
    try c.run();
    const expected = try a.dupe(u8, c.rig.outputBytes());
    defer a.free(expected);
    const y = try h.transform(&g, c.input);
    try std.testing.expectEqualSlices(u8, expected, try c.rig.bytesOf(&.{y}));
}
