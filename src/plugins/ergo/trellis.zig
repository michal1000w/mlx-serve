const std = @import("std");

const slab_count = 8192;
const descriptor_words = 4;
const slab_rate_bytes = 65536;
const state_bits = 15;
const pairs_per_row = 4096;
const hash_multiplier: u32 = 0x9E3779B1;

/// Every descriptor is [offset_lo, offset_hi, rate, reserved], in bytes.
pub fn validate(slabs: []const u32, code_bytes: usize, min_rate: u32) !void {
    if (slabs.len != slab_count * descriptor_words or min_rate == 0 or min_rate > 8)
        return error.InvalidSlabLayout;

    var end: u64 = 0;
    for (0..slab_count) |i| {
        const offsets = slabs[i * descriptor_words ..][0..descriptor_words];
        const start = (@as(u64, offsets[1]) << 32) | offsets[0];
        const rate = offsets[2];
        if (start != end or rate < min_rate or rate > 8 or offsets[3] != 0)
            return error.InvalidSlabLayout;
        end += @as(u64, rate) * slab_rate_bytes;
    }
    if (end != code_bytes) return error.InvalidSlabLayout;
}

/// Scalar reference for one neuron row. Read the 15-bit window ending at
/// this symbol, continuing across Hadamard blocks and zero-padding only at
/// the start of the row.
pub fn pair(row: []const u8, lut: []const i8, rate: u32, idx: usize) [2]i8 {
    std.debug.assert(rate >= 1 and rate <= 8);
    std.debug.assert(idx < pairs_per_row and row.len == pairs_per_row * rate / 8 and lut.len == 256);

    const end = (idx + 1) * rate;
    const start = end -| state_bits;
    const padding = state_bits -| end;
    var state: u32 = 0;
    for (start..end) |bit| {
        const value = (row[bit / 8] >> @as(u3, @truncate(bit))) & 1;
        state |= @as(u32, value) << @as(u5, @intCast(bit - start + padding));
    }
    const hash = state *% hash_multiplier;
    return .{ lut[hash >> 24], lut[(hash >> 16) & 255] };
}

test "Ergo trellis selects top two hash bytes and zero-pads history at the row start" {
    var lut: [256]i8 = undefined;
    for (&lut, 0..) |*val, i| val.* = @intCast(@as(i16, @intCast(i)) - 128);

    const want = [5][6][2]i8{
        .{ .{ 59, 77 }, .{ 87, 10 }, .{ -94, 60 }, .{ -26, -94 }, .{ 100, 5 }, .{ -119, -90 } },
        .{ .{ 60, -45 }, .{ -108, -50 }, .{ 12, -31 }, .{ 43, 109 }, .{ 91, -116 }, .{ -28, -71 } },
        .{ .{ -34, -87 }, .{ -46, 54 }, .{ -41, 78 }, .{ -115, -12 }, .{ 21, -72 }, .{ 63, -52 } },
        .{ .{ 47, -108 }, .{ 115, -103 }, .{ 65, -13 }, .{ -18, 124 }, .{ 13, 43 }, .{ -102, -34 } },
        .{ .{ 87, 10 }, .{ 109, 42 }, .{ 12, 96 }, .{ -109, 43 }, .{ 95, -104 }, .{ -11, -15 } },
    };
    var data: [4096]u8 = undefined;
    for (&data, 0..) |*byte, i| byte.* = @truncate(17 + i * 29 + (i >> 4));
    for (4..9) |rate| {
        const row = data[0 .. rate * 512];
        for ([_]usize{ 0, 1, 7, 511, 512, 4095 }, want[rate - 4]) |idx, expected| {
            try std.testing.expectEqual(expected, pair(row, &lut, @intCast(rate), idx));
        }
    }
}

test "Ergo trellis validates contiguous slab offsets and exact code extent" {
    const t = std.testing;
    const slabs = try t.allocator.alloc(u32, 8192 * 4);
    defer t.allocator.free(slabs);
    var total: usize = 0;
    for (0..8192) |i| {
        const rate: u32 = if (i % 2 == 0) 5 else 8;
        slabs[i * 4 ..][0..4].* = .{ @truncate(total), @intCast(total >> 32), rate, 0 };
        total += rate * 65536;
    }
    try validate(slabs, total, 5);
    try t.expectError(error.InvalidSlabLayout, validate(slabs[0 .. slabs.len - 1], total, 5));
    try t.expectError(error.InvalidSlabLayout, validate(slabs, total - 1, 5));
    try t.expectError(error.InvalidSlabLayout, validate(slabs, total + 1, 5));
    try t.expectError(error.InvalidSlabLayout, validate(slabs, total, 6));
    for ([_]usize{ 4, 5, 6, 7 }, [_]u32{ 1, 1, 9, 1 }) |idx, value| {
        const saved = slabs[idx];
        slabs[idx] = value;
        try t.expectError(error.InvalidSlabLayout, validate(slabs, total, 5));
        slabs[idx] = saved;
    }
    try validate(slabs, total, 5);
}
