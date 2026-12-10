//! Admission of pending requests: the live-memory hold and the single-flight pending tick.

const std = @import("std");
const system = @import("../../../sdk/util/system.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const holdsForMemory = @import("../batching/verdict.zig").holdsForMemory;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const liveDecodingCount = @import("../batching/verdict.zig").liveDecodingCount;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("../scheduler.zig");
const prefill_rows = @import("../batched/prefill_rows.zig");

/// Cold bill against live memory; the gated arch runs its own warm pass inside `runPrefill`.
pub fn slotHoldsForMemory(sch: *Scheduler, slot: *Slot) bool {
    const cfg = slot.model.config orelse return false;
    if (cfg.longCtxGated()) return false;
    if (slot.model.transformer == null) return false;
    const numbers_fn = scheduler_mod.prefill_admission_numbers orelse return false;
    // Prefill hosting a nested admission and earlier members of a joint prefill_rows group hold live claims too.
    const group_n: usize = if (prefill_rows.active) |g| g.n else 0;
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null) + group_n;
    if (live == 0) sch.promise_ledger = .{};
    const bill = numbers_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp);
    // A sibling joining an open prefill_rows group shares the first member's prefill scratch; bill only its decode state.
    const joining_group = group_n > 0 and prefill_rows.forSlot(slot) != null;
    const needed = if (joining_group) blk: {
        const decode_fn = scheduler_mod.prefill_admission_decode_bytes orelse break :blk bill[0];
        break :blk @min(bill[0], decode_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp));
    } else bill[0];
    const active_now = system.memoryNow().active;
    const fits = admissionFits(needed, bill[1], sch.promise_ledger.outstanding(active_now), sch.gen_reserve_bytes, live);
    if (!holdsForMemory(fits, live > 0 or sch.gen_reserve_bytes > 0)) {
        if (slot.memory_promised == 0) {
            slot.memory_promised = needed;
            sch.promise_ledger.admit(needed, active_now);
        }
        return false;
    }
    if (!slot.memory_hold_logged) {
        slot.memory_hold_logged = true;
        log.info("[admission] held: {d} tokens do not fit beside {d} live request(s) and {d} MB of media job; waiting for one to finish\n", .{ slot.full_prompt.len, live, sch.gen_reserve_bytes >> 20 });
    }
    return true;
}

/// Drops a slot's one-time prefill-scratch promise once `runPrefill` returns `.decoding`, keeping only its
/// per-slot un-materialized decode state until `promiseMaterialized`.
pub fn trimPromiseToResident(sch: *Scheduler, slot: *Slot) void {
    if (slot.memory_promised == 0) return;
    const cfg = slot.model.config orelse return;
    const decode_fn = scheduler_mod.prefill_admission_decode_bytes orelse return;
    const keep = @min(slot.memory_promised, decode_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp));
    if (keep < slot.memory_promised) {
        sch.promise_ledger.release(slot.memory_promised - keep);
        slot.memory_promised = keep;
    }
}

pub fn releasePromise(sch: *Scheduler, slot: *Slot) void {
    sch.promise_ledger.release(slot.memory_promised);
    slot.memory_promised = 0;
}

/// One pending-drain candidate (or live decoding slot), reduced to what
/// admission needs: an opaque model identity + the exclusive-decode bit.
pub const AdmitCand = struct { model: usize, exclusive: bool };

/// FIFO admission for one drain tick. An EXCLUSIVE candidate admits only if
/// no EXCLUSIVE `active` slot (live decoding) holds its model and no earlier
/// admitted exclusive candidate claimed it this tick
/// (a same-tick sibling is not in `decoding` yet — the claim covers the
/// window). Non-exclusive candidates always admit — no head-of-line
/// blocking behind a held exclusive request. Writes admitted candidate
/// indices to `out` (queue order preserved), returns the count. Held
/// candidates stay where they are and retry next tick; no release
/// bookkeeping exists — the busy signal IS presence in `decoding`.
pub fn admitPendingTick(cands: []const AdmitCand, active: []const AdmitCand, out: []usize) usize {
    var n: usize = 0;
    outer: for (cands, 0..) |c, i| {
        if (n >= out.len) break;
        if (c.exclusive) {
            for (active) |a| if (a.exclusive and a.model == c.model) continue :outer;
            for (out[0..n]) |j| {
                if (cands[j].exclusive and cands[j].model == c.model) continue :outer;
            }
        }
        out[n] = i;
        n += 1;
    }
    return n;
}

// ── tests ──

test "admitPendingTick: per-slot exclusivity (qwen4 MTP slot) blocks only its own class" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    // An MTP candidate beside a live PLAIN slot on the same model admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
    // An MTP candidate beside a live MTP slot holds.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // A plain candidate beside a live MTP slot admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
}

test "admitPendingTick: exclusive single-flight FIFO contract" {
    const A: usize = 0xA0;
    const B: usize = 0xB0;
    var out: [16]usize = undefined;

    // Held while a live slot on the same exclusive model is decoding — the
    // dsv4 class: a second admitted slot deinit+rebuilds the module-owned
    // dec_state at cache.step==0 and both requests then interleave on it.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // Admits once no live slot holds the model.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Two exclusive candidates on the SAME model in one tick: only the
    // first admits — the tick-claim covers slots not yet in `decoding`.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = A, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Distinct exclusive models admit independently.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = B, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
        try testing.expectEqual(@as(usize, 1), out[1]);
    }
}

test "admitPendingTick: non-exclusive concurrency and queue order preserved" {
    const A: usize = 0xA0;
    const L: usize = 0x10;
    var out: [16]usize = undefined;

    // Non-exclusive candidates (laguna/hy3: per-slot state) admit freely
    // even beside live slots — their serial-tick interleave is safe.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = L, .exclusive = false }};
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &active, &out));
    }
    // A held exclusive candidate must not head-of-line-block a later
    // candidate on another model (requests for OTHER models keep flowing).
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
        try testing.expectEqual(@as(usize, 1), out[0]);
    }
    // `out` caps the admitted count (mirrors to_prefill's 16), in order.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        var small: [2]usize = undefined;
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &small));
        try testing.expectEqual(@as(usize, 0), small[0]);
        try testing.expectEqual(@as(usize, 1), small[1]);
    }
}

test "prefillDecodePromiseBytes & trimPromiseToResident: drops cold prefill scratch and fits 128 32k GLM/DSV41 slots" {
    const model_mod = @import("../../../sdk/config/model.zig");
    const prefill_chunk = @import("prefill_chunk.zig");
    const glm5_cfg = @import("bills_test.zig").glm5TestConfig();
    const gb: u64 = 1 << 30;
    const dense_kv = @import("../transformer.zig").KVQuantConfig.dense;

    // GLM-5.3-Flash at 32k: per-slot decode promise stays under 1.65 GiB (128 slots < 218 GiB headroom).
    const glm_dec = prefill_chunk.prefillDecodePromiseBytes(&glm5_cfg, 32_768, 128, dense_kv, false);
    const glm_cold = prefill_chunk.prefillNeededAtChunk(&glm5_cfg, 32_768, 128, 16, 16_384, .{});
    try testing.expect(glm_dec > 0 and glm_dec < glm_cold);
    try testing.expect(glm_dec <= (165 * gb) / 100);

    // DeepSeek-V4.1-Flash at 32k: per-slot decode promise stays under 300 MiB (no 512 MiB per-process floor).
    var dsv41 = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 40,
        .num_attention_heads = 64,
        .num_key_value_heads = 1,
        .head_dim = 512,
        .hidden_size = 5120,
        .moe_intermediate_size = 2304,
        .max_position_embeddings = 1_048_576,
    };
    const dsv_dec = prefill_chunk.prefillDecodePromiseBytes(&dsv41, 32_768, 128, dense_kv, false);
    const dsv_cold = prefill_chunk.prefillNeededAtChunk(&dsv41, 32_768, 128, 16, 8192, .{});
    try testing.expect(dsv_dec > 0 and dsv_dec < dsv_cold);
    try testing.expect(dsv_dec <= 300 << 20);

    // Unknown arch returns 0.
    const empty_cfg = model_mod.ModelConfig{ .num_attention_heads = 0 };
    try testing.expectEqual(@as(u64, 0), prefill_chunk.prefillDecodePromiseBytes(&empty_cfg, 32_768, 128, dense_kv, false));

    // trimPromiseToResident shrinks promise_ledger without underflow or growth.
    const saved_decode = scheduler_mod.prefill_admission_decode_bytes;
    defer scheduler_mod.prefill_admission_decode_bytes = saved_decode;
    scheduler_mod.prefill_admission_decode_bytes = &prefill_chunk.prefillDecodePromiseBytes;

    var sch: Scheduler = undefined;
    sch.queue_mu = .init;
    sch.io = testing.io;
    sch.promise_ledger = .{};
    var lm: @import("../../../host/registry/registry.zig").LoadedModel = undefined;
    var glm_mut = glm5_cfg;
    lm.config = &glm_mut;
    var slot: Slot = undefined;
    slot.model = &lm;
    var prompt_one = [_]u32{0};
    slot.full_prompt = &prompt_one;
    slot.max_tokens = 128;
    slot.cache.config = dense_kv;
    slot.enable_mtp = false;
    slot.memory_promised = 20 * gb;
    sch.promise_ledger.admit(20 * gb, 100 * gb);
    // Verify trim with 1-token prompt shrinks 20 GiB down to 1-token decode promise.
    trimPromiseToResident(&sch, &slot);
    const want_keep = prefill_chunk.prefillDecodePromiseBytes(&glm5_cfg, 1, 128, dense_kv, false);
    try testing.expectEqual(want_keep, slot.memory_promised);
    try testing.expectEqual(want_keep, sch.promise_ledger.outstanding(100 * gb));
    // Re-trimming when already below decode promise never grows memory_promised.
    slot.memory_promised = 1024;
    sch.promise_ledger = .{};
    sch.promise_ledger.admit(1024, 100 * gb);
    trimPromiseToResident(&sch, &slot);
    try testing.expectEqual(@as(u64, 1024), slot.memory_promised);
    try testing.expectEqual(@as(u64, 1024), sch.promise_ledger.outstanding(100 * gb));

    // Active prefill_rows group: joining member does not reset promise_ledger and bills decode promise, not cold scratch.
    const saved_nums = scheduler_mod.prefill_admission_numbers;
    defer scheduler_mod.prefill_admission_numbers = saved_nums;
    const Stubs = struct {
        fn nums(_: *const model_mod.ModelConfig, _: usize, _: u32, _: @import("../transformer.zig").KVQuantConfig, _: bool) [2]u64 {
            return .{ 25 << 30, 100 << 30 };
        }
        fn noop(_: *anyopaque) void {}
    };
    scheduler_mod.prefill_admission_numbers = &Stubs.nums;
    var dummy_xfm: @import("../transformer.zig").Transformer = undefined;
    lm.transformer = &dummy_xfm;
    sch.decoding = .empty;
    sch.boundary_outer = null;
    sch.gen_reserve_bytes = 0;
    sch.promise_ledger = .{};
    sch.promise_ledger.admit(25 * gb, @import("../../../sdk/util/system.zig").memoryNow().active);
    var slot2 = slot;
    slot2.memory_promised = 0;
    slot2.memory_hold_logged = false;
    var members = [_]*Slot{ &slot, &slot2 };
    var grp: prefill_rows.Group = .{ .members = &members, .rest = &Stubs.noop, .rest_ctx = @ptrCast(&slot), .n = 1 };
    const saved_active = prefill_rows.active;
    prefill_rows.active = &grp;
    defer prefill_rows.active = saved_active;
    try testing.expect(!slotHoldsForMemory(&sch, &slot2));
    try testing.expectEqual(want_keep, slot2.memory_promised);
    // Ledger kept slot 1's 25 GiB promise plus slot 2's incremental decode promise (never reset to 0).
    try testing.expectEqual(25 * gb + want_keep, sch.promise_ledger.promised);
}
