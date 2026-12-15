const std = @import("std");
const mlx = @import("ffi.zig");
const system = @import("../sdk/util/system.zig");

pub const Check = struct {
    verified_generation: u64,

    pub fn verify(self: *Check, generation: u64, context: anytype, verifyWiring: anytype) !void {
        if (self.verified_generation == generation) return;
        try verifyWiring(context);
        self.verified_generation = generation;
    }
};

pub fn footprint(memory: system.MlxMemory, resources: usize, page: usize) u64 {
    // The Metal set accounts allocation sizes, while MLX bills buffer lengths.
    // Leave room for its 1 MiB heap and up to one page of padding per resource.
    return memory.active +| memory.pool +| (1 << 20) +| (resources *| page);
}

pub fn require(target: ?usize, accepted: usize, active: u64) !void {
    if (active == 0 or (target orelse 0) < active or accepted < active) return error.InsufficientMemory;
}

pub const LoadCapacity = struct {
    target: ?usize,
    accepted: usize,
    active: u64,
    footprint: u64,

    pub fn requireAdditional(self: LoadCapacity, additional: u64) !void {
        try requireGrowth(self.target, self.accepted, self.footprint, additional);
    }

    pub fn submit(self: LoadCapacity, s: mlx.mlx_stream) !void {
        try submitPlaced(s, self.target orelse return error.InsufficientMemory, self.accepted, self.active);
    }
};

pub fn maxLoadCapacity() !LoadCapacity {
    const policy = mlx.applyWiredPolicy();
    if (policy.mode != .max) return error.ErgoRequiresMaxWiring;
    const memory = system.memoryNow();
    const resources = mlx.metalResourceLimit();
    if (resources == 0) return error.InsufficientMemory;
    return .{
        .target = policy.target,
        .accepted = mlx.wired_limit_shared.get().load(.acquire),
        .active = memory.active,
        .footprint = footprint(memory, resources, std.heap.pageSize()),
    };
}

fn requireGrowth(target: ?usize, accepted: usize, current: u64, additional: u64) !void {
    try require(target, accepted, current +| additional);
}

test "Ergo draft allocations require wiring for live weights and the next allocation" {
    const t = std.testing;
    const mib = 1 << 20;
    const live = 200 * 1024 * mib;
    const draft_bytes = 2177 * mib;
    const remaining = 2048 * mib;
    try t.expectError(error.InsufficientMemory, requireGrowth(live + remaining, live + remaining, live, draft_bytes));
    try t.expectError(error.InsufficientMemory, requireGrowth(live + draft_bytes, live + remaining, live, draft_bytes));
    try requireGrowth(live + draft_bytes, live + draft_bytes, live, draft_bytes);
}

pub fn confirm(target: usize, accepted: usize, active: u64, wired: usize, payload: u64) !void {
    try require(target, accepted, active);
    if (wired < @max(active, payload)) return error.InsufficientMemory;
}

extern fn dsv41_wired_size() usize;

pub fn verify(s: mlx.mlx_stream, target: usize, payload: u64) !usize {
    if (comptime @import("builtin").os.tag != .macos) return error.InsufficientMemory;
    _ = mlx.mlx_clear_cache();
    const memory = system.memoryNow();
    const resources = mlx.metalResourceLimit();
    if (resources == 0) return error.InsufficientMemory;
    const accepted = mlx.wired_limit_shared.get().load(.acquire);
    try require(target, accepted, footprint(memory, resources, std.heap.pageSize()));
    if (!mlx.rebuildWiredSet(accepted)) return error.InsufficientMemory;
    const wired = dsv41_wired_size();
    try confirm(target, accepted, memory.active, wired, payload);
    try submit(s);
    return wired;
}

pub fn submitPlaced(s: mlx.mlx_stream, target: usize, accepted: usize, active: u64) !void {
    if (comptime @import("builtin").os.tag != .macos) return error.InsufficientMemory;
    try confirm(target, accepted, active, dsv41_wired_size(), 0);
    try submit(s);
}

pub fn submit(s: mlx.mlx_stream) !void {
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_add(&o, one, one, s));
    try mlx.check(mlx.mlx_array_eval(o));
}
test "Ergo residency: an accepted limit cannot substitute for placed buffers" {
    const t = @import("std").testing;
    try t.expectError(error.InsufficientMemory, confirm(1234, 1234, 1024, 1023, 0));
    try t.expectError(error.InsufficientMemory, confirm(1234, 1023, 1024, 1024, 0));
    try t.expectError(error.InsufficientMemory, confirm(1234, 1234, 1024, 1024, 1100));
    try confirm(1234, 1234, 1024, 1024, 0);
}
