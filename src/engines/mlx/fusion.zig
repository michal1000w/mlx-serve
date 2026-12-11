//! Fusion: the MLX engine with agent-fleet prefix scheduling, a per-model engine choice (`engine: "fusion"`).
//! Agents that share a long prefix (a system prompt, tool schemas, a document) compute it once: a prefill that
//! shares a prefix with another request (queued, prefilling or decoding) or a cached entry ends a chunk where the
//! shared part ends, checkpoints it and commits that prefix to the hot cache at once, so every sibling prefilled
//! after it restores the shared part instead of computing it (inferd's fan-out and branch-point snapshots).
//! Pure: no MLX, so the host's `/v1/models` rows and the scheduler read the same rules.

const std = @import("std");
/// The model types Fusion serves: Qwen4 and GLM-5.3-Flash (hybrids, cut at an SSM checkpoint) and DeepSeek-V4.1
/// (module-owned state, snapshotted by its plugin at the cut).
const served_types = [_][]const []const u8{
    &@import("../../plugins/qwen4_exp/config.zig").model_types,
    &@import("../../plugins/glm5_next/config.zig").model_types,
    &@import("../../plugins/deepseek_v41/config.zig").model_types,
};

pub fn supportsModelType(model_type: []const u8) bool {
    for (served_types) |types| for (types) |t| if (std.mem.eql(u8, t, model_type)) return true;
    return false;
}

/// Shared tokens worth a cut, a commit or a wait: below this a prefill of the shared part costs less than the
/// commit's KV copy and a follower's extra admission tick.
pub const MIN_SHARED: usize = 512;

/// Cuts land on this grid, so siblings whose shared prefixes differ by a few tokens converge on one entry.
pub const CUT_ALIGN: usize = 64;

/// Length of the common prefix of `a` and `b`.
pub fn lcp(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) i += 1;
    return i;
}

/// Tokens two prompts share as cache state: their common prefix, clamped where their media differ (state at and
/// after a media item is keyed on its pixels, `mediaSharedBound`'s answer `media_bound`).
pub fn sharedTokens(a: []const u32, b: []const u32, media_bound: usize) usize {
    return @min(lcp(a, b), media_bound);
}

/// Where a prefill that restored `restored` tokens should cut and commit the prefix it shares with its siblings
/// (`best_shared`: the longest `sharedTokens` over other requests' prompts and cached entries' tokens): that length
/// floored to `CUT_ALIGN`, when it lies at least `MIN_SHARED` past `restored` and no later than `limit` (the last
/// position the prefill checkpoints: the prompt end less its snapshot backoff). Null: nothing worth sharing.
pub fn sharedCut(best_shared: usize, restored: usize, limit: usize) ?usize {
    const cut = @min(best_shared, limit) / CUT_ALIGN * CUT_ALIGN;
    if (cut < restored + MIN_SHARED) return null;
    return cut;
}

/// Which share a prefill cuts at: the one its in-flight siblings hold (`live_best`) when that is worth a cut, so the
/// fleet's prefix is committed even when a cached entry shares more; else the cached entries' (`cached_best`).
pub fn pickCut(live_best: usize, cached_best: usize, restored: usize, limit: usize) ?usize {
    return sharedCut(live_best, restored, limit) orelse sharedCut(cached_best, restored, limit);
}

/// Where a prefill cuts at its prompt's leading-block end (`Slot.prefix_boundary`), exact (siblings part right there),
/// when it lies at least `MIN_SHARED` past `restored` and within `limit`. Independent of Fusion.
pub fn boundaryCut(boundary: usize, restored: usize, limit: usize) ?usize {
    if (boundary < restored + MIN_SHARED or boundary > limit) return null;
    return boundary;
}

/// The leading-block cut relative to a prefill loop over `[0, loop_end)` that starts at `offset`; null when the loop
/// runs as one chunk (alone or in a batched prefill group): splitting that forward costs every cold prompt more than
/// its siblings save.
pub fn boundaryInLoop(cut: ?usize, offset: usize, loop_end: usize, one_chunk: bool) ?usize {
    const c = cut orelse return null;
    if (one_chunk) return null;
    return if (c > offset and c - offset < loop_end) c - offset else null;
}

/// A share's cut moved up to the leading-block end (`boundaryCut`'s answer) the share covers, so the committed
/// prefix is the whole block rather than the block floored to `CUT_ALIGN`.
/// A share shorter than the block still cuts on the grid: a block can then hold two branch entries.
pub fn snapCut(cut: ?usize, best_shared: usize, boundary: ?usize) ?usize {
    const c = cut orelse return null;
    const b = boundary orelse return c;
    return if (c < b and b <= best_shared) b else c;
}

/// A prefill chunk `[pos, end)` that would run past `cut` (positions relative to this prefill) ends at the cut, so
/// the state there can be checkpointed; a chunk that starts at or past it is unchanged.
pub fn chunkEndAtCut(pos: usize, end: usize, cut: ?usize) usize {
    const c = cut orelse return end;
    return if (pos < c and c < end) c else end;
}

const testing = std.testing;

test "fusion: serves the qwen4 family, GLM-5.3-Flash and DeepSeek-V4.1" {
    for ([_][]const u8{ "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4", "qwen4_text", "qwen4_exp_text", "glm5_next", "glm5_next_text", "deepseek_v41" }) |t|
        try testing.expect(supportsModelType(t));
    for ([_][]const u8{ "qwen3_5_moe", "gemma4", "", "qwen4_moe_x", "deepseek_v4", "glm_moe_dsa" }) |t| try testing.expect(!supportsModelType(t));
}

fn seq(comptime n: usize, base: u32) [n]u32 {
    var a: [n]u32 = undefined;
    for (&a, 0..) |*v, i| v.* = base + @as(u32, @intCast(i));
    return a;
}

test "fusion: shared tokens stop where media differ" {
    const a = [_]u32{ 1, 2, 3, 4, 5 };
    const b = [_]u32{ 1, 2, 3, 9, 5 };
    try testing.expectEqual(@as(usize, 3), sharedTokens(&a, &b, std.math.maxInt(usize)));
    try testing.expectEqual(@as(usize, 2), sharedTokens(&a, &b, 2));
    try testing.expectEqual(@as(usize, 5), sharedTokens(&a, &a, std.math.maxInt(usize)));
    try testing.expectEqual(@as(usize, 0), sharedTokens(&a, &.{}, std.math.maxInt(usize)));
}

test "fusion: the cut is the shared length on the grid, past the restore by MIN_SHARED, within the checkpoint range" {
    try testing.expectEqual(@as(?usize, 1280), sharedCut(1300, 0, 1990));
    try testing.expectEqual(@as(?usize, 1280), sharedCut(1300, 768, 1990));
    try testing.expectEqual(@as(?usize, null), sharedCut(1300, 769, 1990)); // under MIN_SHARED past the restore
    try testing.expectEqual(@as(?usize, 1088), sharedCut(1300, 0, 1100)); // capped by the checkpoint limit
    try testing.expectEqual(@as(?usize, null), sharedCut(0, 0, 1990)); // no sibling
    try testing.expectEqual(@as(?usize, 1984), sharedCut(5000, 0, 1990)); // an identical prompt: up to the limit
    try testing.expectEqual(@as(?usize, null), sharedCut(511, 0, 4000));
    try testing.expectEqual(@as(?usize, 512), sharedCut(512, 0, 4000));
}

test "fusion: a leading-block cut is exact, past the restore by MIN_SHARED, within the checkpoint range" {
    try testing.expectEqual(@as(?usize, 9788), boundaryCut(9788, 0, 10300));
    try testing.expectEqual(@as(?usize, 9788), boundaryCut(9788, 8192, 10300));
    try testing.expectEqual(@as(?usize, null), boundaryCut(9788, 9300, 10300)); // the restore already covers it
    try testing.expectEqual(@as(?usize, null), boundaryCut(9788, 0, 9700)); // past the last checkpoint position
    try testing.expectEqual(@as(?usize, null), boundaryCut(0, 0, 10300));
}

test "fusion: the leading-block cut lands inside a multi-chunk loop only" {
    try testing.expectEqual(@as(?usize, 1593), boundaryInLoop(9785, 8192, 2100, false));
    try testing.expectEqual(@as(?usize, 9785), boundaryInLoop(9785, 0, 10300, false));
    try testing.expectEqual(@as(?usize, null), boundaryInLoop(900, 0, 1940, true)); // one chunk: no split
    try testing.expectEqual(@as(?usize, null), boundaryInLoop(9785, 9785, 600, false)); // at the restore
    try testing.expectEqual(@as(?usize, null), boundaryInLoop(null, 0, 10300, false));
}

test "fusion: a share's cut moves up to a leading-block end it covers" {
    try testing.expectEqual(@as(?usize, 9785), snapCut(9728, 9788, 9785));
    try testing.expectEqual(@as(?usize, 9728), snapCut(9728, 9780, 9785)); // the share stops short of the block
    try testing.expectEqual(@as(?usize, 12032), snapCut(12032, 12050, 9785)); // a share past the block keeps its cut
    try testing.expectEqual(@as(?usize, 9728), snapCut(9728, 9788, null));
    try testing.expectEqual(@as(?usize, null), snapCut(null, 0, 9785));
}

test "fusion: a live sibling's share wins over a longer cached one; the cache alone still cuts" {
    // An agent's older entry shares 6000 tokens, its fleet a 4000-token system prompt: the fleet's prefix is cut.
    try testing.expectEqual(@as(?usize, 3968), pickCut(4000, 6000, 3000, 8000));
    try testing.expectEqual(@as(?usize, 5952), pickCut(3200, 6000, 3000, 8000));
    try testing.expectEqual(@as(?usize, null), pickCut(0, 0, 0, 8000));
}

test "fusion: a chunk that crosses the cut ends at it; others are unchanged" {
    try testing.expectEqual(@as(usize, 4096), chunkEndAtCut(0, 4096, null));
    try testing.expectEqual(@as(usize, 1280), chunkEndAtCut(0, 4096, 1280));
    try testing.expectEqual(@as(usize, 4096), chunkEndAtCut(1280, 4096, 1280)); // starts at the cut
    try testing.expectEqual(@as(usize, 4096), chunkEndAtCut(0, 4096, 4096)); // the chunk already ends there
    try testing.expectEqual(@as(usize, 6000), chunkEndAtCut(4096, 6000, 1280)); // past it
}
