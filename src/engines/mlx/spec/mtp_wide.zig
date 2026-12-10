//! Wide batched MTP controller (`N = 9..128` on `qwen4_exp`): uniform-depth online throughput guard
//! comparing wide batched MTP against plain batched decode per `(n_bucket, kv_bucket)` cell, plus
//! RAM-safe transient capture row ceiling.

const std = @import("std");
const testing = std.testing;
const MTP_GROUP_ROWS_MAX = @import("mtp/round.zig").MTP_GROUP_ROWS_MAX;
const Planner = @import("mtp_group_planner.zig");

pub const N_SIZE_BUCKETS: usize = 4;
pub const N_KV_BUCKETS: usize = 9;
pub const MIN_PLAIN_SAMPLES: u32 = 2;
pub const MIN_SPEC_SAMPLES: u32 = 3;
pub const FAST_ABORT_SAMPLES: u32 = 2;
pub const FAST_ABORT_RATIO: f32 = 1.10;
pub const WARMUP_SPEC_TICKS: u8 = 1;
pub const COOLDOWN_TICKS: u16 = 32;
pub const MAX_COOLDOWN_TICKS: u16 = 256;
pub const PROBE_ROUNDS: u8 = 2;
pub const WIN_MARGIN: f32 = 1.00;
pub const EWMA_ALPHA: f32 = 0.25;

pub const Decision = union(enum) {
    plain,
    speculate: u8,
};

pub fn sizeBucket(n: usize) ?usize {
    if (n <= Planner.MAX_ROWS or n > MTP_GROUP_ROWS_MAX) return null;
    if (n <= 16) return 0;
    if (n <= 32) return 1;
    if (n <= 64) return 2;
    return 3;
}

pub fn defaultDepthFor(n: usize) u8 {
    return if (n <= 32) 3 else 2;
}

/// Pure RAM-safe row ceiling for wide batched MTP verify transient buffers (compact GDN prework
/// when `wide_verify_readonly` is true, else `spec_state_seq`, plus joined verify logits workspace).
pub fn maxRowsForMemory(
    working_set: u64,
    active_bytes: u64,
    gdn_layers: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    ssm_elem_bytes: usize,
    vocab: usize,
    depth: u8,
    wide_verify_readonly: bool,
) usize {
    if (working_set == 0) return 0;
    const width: u64 = @as(u64, depth) + 1;
    const ssm_bytes: u64 = if (wide_verify_readonly) blk: {
        const conv_dim: u64 = 2 * @as(u64, hk) * @as(u64, dk) + @as(u64, hv) * @as(u64, dv);
        const prework_per_layer: u64 = width * (@as(u64, hk) * @as(u64, dk) * 4 + @as(u64, hv) * @as(u64, dv) * 4 + @as(u64, hv) * 8) + (3 + width) * conv_dim * 2;
        break :blk @as(u64, gdn_layers) * prework_per_layer + 512 * 1024;
    } else @as(u64, gdn_layers) * @as(u64, hv) * @as(u64, dk) * @as(u64, dv) * @as(u64, ssm_elem_bytes) * width;
    const vocab_bytes: u64 = @as(u64, vocab) * 16 * width;
    const per_slot = ssm_bytes + vocab_bytes;
    if (per_slot == 0) return MTP_GROUP_ROWS_MAX;
    const pct_cap = working_set * 15 / 100;
    const budget: u64 = if (active_bytes > 0)
        if (working_set > active_bytes) @min(pct_cap, (working_set - active_bytes) / 3) else 0
    else
        pct_cap;
    const max_rows: u64 = budget / per_slot;
    return @intCast(@min(max_rows, MTP_GROUP_ROWS_MAX));
}

pub const Cell = struct {
    plain_ms_per_tok: f32 = 0,
    plain_samples: u32 = 0,
    spec_ms_per_tok: f32 = 0,
    spec_samples: u32 = 0,
    /// Monotonic count of cold-JIT warmup spec ticks absorbed per cell; never reset on cooldown expiry.
    spec_warmup_seen: u8 = 0,
    cooldown: u16 = 0,
    /// Current cooldown duration; doubles up to `MAX_COOLDOWN_TICKS` on repeated failed re-probes.
    cooldown_cap: u16 = COOLDOWN_TICKS,
    probe_left: u8 = 0,
};

pub const WideMtpController = struct {
    cells: [N_SIZE_BUCKETS][N_KV_BUCKETS]Cell = @splat(@splat(.{})),

    pub fn decide(self: *WideMtpController, n_bucket: usize, kv_bucket: usize, depth: u8) Decision {
        if (n_bucket >= N_SIZE_BUCKETS or kv_bucket >= N_KV_BUCKETS or depth == 0) return .plain;
        const c = &self.cells[n_bucket][kv_bucket];
        if (c.plain_samples < MIN_PLAIN_SAMPLES) return .plain;
        if (c.cooldown > 0) {
            c.cooldown -= 1;
            if (c.cooldown == 0) {
                // Cooldown elapsed: re-probe immediately with fresh spec statistics.
                c.spec_samples = 0;
                c.spec_ms_per_tok = 0;
                c.probe_left = PROBE_ROUNDS;
                return .{ .speculate = depth };
            }
            return .plain;
        }
        if (c.probe_left > 0) return .{ .speculate = depth };
        const clear_loss = c.spec_samples >= FAST_ABORT_SAMPLES and c.spec_ms_per_tok > c.plain_ms_per_tok * FAST_ABORT_RATIO;
        const steady_loss = c.spec_samples >= MIN_SPEC_SAMPLES and c.spec_ms_per_tok > c.plain_ms_per_tok * WIN_MARGIN;
        if (clear_loss or steady_loss) {
            c.cooldown = c.cooldown_cap;
            c.cooldown_cap = @min(c.cooldown_cap *| 2, MAX_COOLDOWN_TICKS);
            return .plain;
        }
        return .{ .speculate = depth };
    }

    pub fn observePlain(self: *WideMtpController, n_bucket: usize, kv_bucket: usize, wall_ms: f32, emitted_tokens: usize) void {
        if (n_bucket >= N_SIZE_BUCKETS or kv_bucket >= N_KV_BUCKETS or emitted_tokens == 0) return;
        if (!std.math.isFinite(wall_ms) or wall_ms <= 0) return;
        const mpt = wall_ms / @as(f32, @floatFromInt(emitted_tokens));
        const c = &self.cells[n_bucket][kv_bucket];
        if (c.plain_samples == 0) {
            c.plain_ms_per_tok = mpt;
        } else {
            c.plain_ms_per_tok = c.plain_ms_per_tok * (1.0 - EWMA_ALPHA) + mpt * EWMA_ALPHA;
        }
        c.plain_samples +|= 1;
    }

    pub fn observeSpec(self: *WideMtpController, n_bucket: usize, kv_bucket: usize, wall_ms: f32, emitted_tokens: u64) void {
        if (n_bucket >= N_SIZE_BUCKETS or kv_bucket >= N_KV_BUCKETS or emitted_tokens == 0) return;
        if (!std.math.isFinite(wall_ms) or wall_ms <= 0) return;
        const c = &self.cells[n_bucket][kv_bucket];
        if (c.spec_warmup_seen < WARMUP_SPEC_TICKS) {
            c.spec_warmup_seen += 1;
            return;
        }
        const mpt = wall_ms / @as(f32, @floatFromInt(emitted_tokens));
        if (c.spec_samples == 0) {
            c.spec_ms_per_tok = mpt;
        } else {
            c.spec_ms_per_tok = c.spec_ms_per_tok * (1.0 - EWMA_ALPHA) + mpt * EWMA_ALPHA;
        }
        c.spec_samples +|= 1;
        if (c.probe_left > 0) {
            c.probe_left -= 1;
            if (c.probe_left == 0) {
                if (c.spec_ms_per_tok > c.plain_ms_per_tok * WIN_MARGIN) {
                    c.cooldown = c.cooldown_cap + 1;
                    c.cooldown_cap = @min(c.cooldown_cap *| 2, MAX_COOLDOWN_TICKS);
                } else {
                    c.cooldown_cap = COOLDOWN_TICKS;
                }
            }
        } else if (c.spec_samples >= MIN_SPEC_SAMPLES and c.spec_ms_per_tok <= c.plain_ms_per_tok * WIN_MARGIN) {
            c.cooldown_cap = COOLDOWN_TICKS;
        }
    }
};

// ── tests ──

test "wide mtp controller: baselines plain, engages spec when faster, falls back with backoff and re-probes" {
    var ctrl: WideMtpController = .{};
    const nb = sizeBucket(64).?;
    const kb: usize = 2;

    // Needs MIN_PLAIN_SAMPLES before speculating.
    try testing.expectEqual(Decision.plain, ctrl.decide(nb, kb, 2));
    ctrl.observePlain(nb, kb, 40.0, 64); // 0.625 ms/tok
    try testing.expectEqual(Decision.plain, ctrl.decide(nb, kb, 2));
    ctrl.observePlain(nb, kb, 40.0, 64); // 0.625 ms/tok
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));

    // Cold-JIT warmup ticks are absorbed without poisoning spec EWMA or triggering cooldown.
    for (0..WARMUP_SPEC_TICKS) |_| {
        try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
        ctrl.observeSpec(nb, kb, 250.0, 64); // 3.9 ms/tok cold JIT spike
    }
    try testing.expectEqual(@as(u32, 0), ctrl.cells[nb][kb].spec_samples);
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));

    // Healthy speculation (0.3125 ms/tok = 2x faster) stays speculative.
    for (0..5) |_| {
        try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
        ctrl.observeSpec(nb, kb, 50.0, 160);
    }

    // Acceptance collapse (0.9375 ms/tok > plain 0.625) triggers initial cooldown of COOLDOWN_TICKS.
    for (0..8) |_| ctrl.observeSpec(nb, kb, 60.0, 64);
    try testing.expectEqual(Decision.plain, ctrl.decide(nb, kb, 2));
    for (0..COOLDOWN_TICKS - 1) |_| {
        try testing.expectEqual(Decision.plain, ctrl.decide(nb, kb, 2));
    }
    // Cooldown elapsed: re-probe does NOT re-skip warmup ticks; failed re-probe doubles cooldown to 2*COOLDOWN_TICKS.
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
    ctrl.observeSpec(nb, kb, 60.0, 64);
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
    ctrl.observeSpec(nb, kb, 60.0, 64);
    for (0..COOLDOWN_TICKS * 2) |_| {
        try testing.expectEqual(Decision.plain, ctrl.decide(nb, kb, 2));
    }
    // Next re-probe succeeds when acceptance recovers: stays speculative and resets cooldown_cap.
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
    ctrl.observeSpec(nb, kb, 45.0, 160);
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
    ctrl.observeSpec(nb, kb, 45.0, 160);
    try testing.expectEqual(Decision{ .speculate = 2 }, ctrl.decide(nb, kb, 2));
    try testing.expectEqual(COOLDOWN_TICKS, ctrl.cells[nb][kb].cooldown_cap);
}

test "maxRowsForMemory: allows full 128 on 512 GiB M3 Ultra and clamps safely on 64 GiB Mac" {
    const gib: u64 = 1024 * 1024 * 1024;
    // Qwen4-35B geometry: 30 GDN layers, hk=16, hv=32, dk=128, dv=128, f32 (4B), V=248320, depth=2 (width=3).
    const ultra = maxRowsForMemory(420 * gib, 30 * gib, 30, 16, 32, 128, 128, 4, 248320, 2, false);
    try testing.expectEqual(@as(usize, MTP_GROUP_ROWS_MAX), ultra);

    // 64 GiB Mac (48 GiB working set) with 24 GiB active model+KV:
    // fallback `state_seq` path -> ~36 rows; read-only compact prework path -> full 128 rows.
    const small_seq = maxRowsForMemory(48 * gib, 24 * gib, 30, 16, 32, 128, 128, 4, 248320, 2, false);
    try testing.expect(small_seq >= 24 and small_seq <= 48);
    const small_ro = maxRowsForMemory(48 * gib, 24 * gib, 30, 16, 32, 128, 128, 4, 248320, 2, true);
    try testing.expectEqual(@as(usize, MTP_GROUP_ROWS_MAX), small_ro);

    // Exhausted memory yields 0 rows (falls back to plain decode).
    const full = maxRowsForMemory(48 * gib, 48 * gib, 30, 16, 32, 128, 128, 4, 248320, 2, true);
    try testing.expectEqual(@as(usize, 0), full);
}
