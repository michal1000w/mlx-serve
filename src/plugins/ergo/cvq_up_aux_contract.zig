const std = @import("std");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const grouped = @import("cvq_up_grouped.zig");
const up = @import("cvq_up.zig");
const mlx = @import("../../mlx/ffi.zig");
const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const plan_launch: metal.Launch = .{
    .name = grouped.plan_name,
    .inputs = grouped.plan_inputs,
    .outputs = up.outputs,
    .source = grouped.plan_source,
    .tg_bytes = (256 + 9) * @sizeOf(u32),
    .min_gen = 15,
    .m1 = 288,
    .m2 = 288,
};
const lanes_launch: metal.Launch = .{
    .name = grouped.lanes_name,
    .inputs = grouped.lanes_inputs,
    .outputs = up.outputs,
    .source = grouped.lanes_source,
    .tg_bytes = 0,
    .min_gen = 15,
    .m1 = up.threads,
    .m2 = up.threads,
};
const experts = 256;
const Fixture = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    shape: Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    want: []f64 = &.{},

    pub fn deinit(c: *Fixture) void {
        c.rig.a.free(c.want);
        c.rig.deinit();
    }

    pub fn geometry(c: *const Fixture, sh: Shape) ?metal.Geometry {
        if (sh.rows == 0 or sh.rows > 32 or sh.n != up.output_width or sh.k != up.input_width) return null;
        const rows: c_int = @intCast(sh.rows);
        if (c.launch == &plan_launch) {
            const threads = grouped.planThreads(experts);
            var g: metal.Geometry = .{ .grid = .{ threads, 1, 1 }, .tg = .{ threads, 1, 1 } };
            g.int("TILE", 2);
            g.out(&.{ 1, grouped.planWidth(rows, experts, 2) }, .uint32);
            return g;
        }
        var g: metal.Geometry = .{ .grid = grouped.lanesGrid(rows), .tg = .{ up.threads, 1, 1 } };
        g.out(&.{ rows, up.input_width }, .float32);
        return g;
    }

    pub fn prepare(c: *Fixture, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(sh) == null) return false;
        c.rig.reset();
        const a = c.rig.a;
        const rows: c_int = @intCast(sh.rows);
        c.shape = sh;
        var rng_state = std.Random.DefaultPrng.init(seed);
        const rng = rng_state.random();
        if (c.launch == &plan_launch) {
            const slots = sh.rows * up.top_k;
            var ids: [32 * up.top_k]u32 = undefined;
            for (ids[0..slots]) |*id| id.* = rng.intRangeLessThan(u32, 0, experts + 4);
            var scales: [experts]f64 = @splat(1);
            c.args[0] = try c.rig.inputRaw(.uint32, &.{ rows, up.top_k }, std.mem.sliceAsBytes(ids[0..slots]));
            c.args[1] = try c.rig.input(.float32, &.{experts}, &scales);
            const want = try a.alloc(f64, @intCast(grouped.planWidth(rows, experts, 2)));
            @memset(want, std.math.maxInt(u32));
            var cursor: usize = 1;
            for (0..experts + 1) |expert| {
                const start = cursor;
                for (ids[0..slots], 0..) |id, slot| if (@min(id, experts) == expert) {
                    want[cursor] = @floatFromInt(slot);
                    cursor += 1;
                };
                if ((cursor - start) % 2 != 0) cursor += 1;
            }
            want[0] = @floatFromInt((cursor - 1) / 2);
            a.free(c.want);
            c.want = want;
        } else {
            const x = try a.alloc(f64, sh.rows * up.input_width);
            defer a.free(x);
            for (x) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 2 - 1);
            if (fill == .nonfinite) {
                x[0] = std.math.nan(f64);
                x[1] = std.math.inf(f64);
                x[2] = -std.math.inf(f64);
            }
            c.args[0] = try c.rig.input(.float32, &.{ rows, up.input_width }, x);
            const want = try a.alloc(f64, x.len);
            for (0..sh.rows) |row| {
                for (0..512) |group| {
                    for (0..8) |pair| {
                        const original = row * up.input_width + group * 16 + pair * 2;
                        const transposed = row * up.input_width + ((group / 32 * 8 + pair) * 32 + group % 32) * 2;
                        want[transposed .. transposed + 2][0..2].* = x[original..][0..2].*;
                    }
                }
            }
            a.free(c.want);
            c.want = want;
        }
        return true;
    }

    pub fn run(c: *Fixture) !void {
        const nargs: usize = if (c.launch == &plan_launch) 2 else 1;
        try c.rig.launch(c.launch, c.geometry(c.shape).?, c.args[0..nargs]);
    }

    pub fn count(c: *const Fixture) usize {
        return c.want.len;
    }

    pub fn reference(c: *const Fixture, want: []f64, mag: []f64) !void {
        @memcpy(want, c.want);
        @memset(mag, 0);
    }

    pub fn check(c: *Fixture, _: kc.gates.Gate) !?[]const u8 {
        const ty: spec.Elem = if (c.launch == &plan_launch) .u32 else .f32;
        for (c.want, 0..) |want, i| {
            const got = spec.read(ty, c.rig.outputBytes(), i);
            if (got != want and !(std.math.isNan(got) and std.math.isNan(want))) return "mapping differs from the CPU permutation";
        }
        return null;
    }
};

fn depth(_: Shape) usize {
    return 0;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ &plan_launch, &lanes_launch }) |selected| {
        try set.add(Fixture, .{ .rig = metal.Rig.init(set.a), .launch = selected }, .{
            .name = if (selected == &plan_launch) "ergo CVQ pair plan" else "ergo CVQ lane permutation",
            .accum = .none,
            .depth = depth,
            .out = if (selected == &plan_launch) .u32 else .f32,
            .served = &.{
                .{ .rows = 9, .n = up.output_width, .k = up.input_width },
                .{ .rows = 32, .n = up.output_width, .k = up.input_width },
            },
        }, null);
    }
}
