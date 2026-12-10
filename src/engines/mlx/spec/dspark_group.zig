//! DeepSeek-V4.1 DSpark rounds for several slots of one model at once: each slot drafts (its context's continuation,
//! or the stages, every slot's block in one pass), the group's verify rows are priced together
//! (`dflash_policy.chooseGroupRows`), one batched verify runs them, and each slot accepts under its own sampling and
//! keeps its accepted prefix. A slot alone ticks its solo round (`nextDspark`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dsv41_mod = @import("../../../plugins/deepseek_v41/deepseek_v41.zig");
const dflash_policy = @import("dflash/policy.zig");
const intree = @import("../plugin/intree.zig");
const modules = @import("../modules/call.zig");
const dspark = @import("dspark.zig");
const Generator = @import("../generate/generator.zig").Generator;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Transformer = @import("../transformer.zig").Transformer;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const finishSlot = @import("../finish.zig").finishSlot;
const runSingleDecodeTick = @import("../decode.zig").runSingleDecodeTick;
const loopGuardTick = @import("../loop_stop.zig").loopGuardTick;
const publishSpeculativeBlock = @import("wiring.zig").publishSpeculativeBlock;
const slotSpecMode = @import("wiring.zig").slotSpecMode;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const dsparkCopyLen = @import("verify.zig").dsparkCopyLen;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const sampleRows = @import("../sampling/lazy.zig").sampleRows;

/// Slots one group round carries: up to 64 concurrent agents benefit from ragged DSpark group drafting;
/// larger crowds (`> 64`) route to compiled plain batched decode (`splitCrowds`), and TP caps at `region_rows`.
pub const MAX_SLOTS: usize = 64;
/// Maximum total verify rows (`sum(1 + drafts[k])`) in one DSpark group round.
pub const MAX_VERIFY_ROWS: usize = 256;

/// Effective DSpark group slot cap for `xfm`: tensor-parallel models cap at `region_rows` (16), single-host at `MAX_SLOTS`.
pub fn maxSlotsFor(xfm: *const Transformer) usize {
    const m = intree.dsv41(xfm) orelse return MAX_SLOTS;
    return if (m.tp != null) dsv41_mod.region_rows else MAX_SLOTS;
}

/// Whether `xfm` is a tensor-parallel DeepSeek-V4.1 model (whose batched decode also caps at `region_rows`, so crowds
/// wider than `region_rows` must stay in `runDsparkGroups` to chunk cleanly instead of joining `batchable_buf`).
pub fn isTensorParallel(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    return m.tp != null;
}

/// Whether `xfm` runs DSpark group rounds: a DeepSeek-V4.1 module with its stages that batches its states (resident,
/// unpaired). Its DSpark slots keep drafting beside company instead of yielding to the plain batch.
pub fn groupable(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    // An exact model's DSpark slots join no group round, whose verify and accept run the batched kernels. With company
    // they yield to the plain batch after `COMPANY_YIELD_TICKS` (prefill_interleave), as any slot that does not group:
    // exact covers one request at a time.
    return m.dspark != null and m.pair == null and m.streamed == null and !dsv41_mod.exactServes(m);
}

/// Whether `xfm` keeps every request solo under exact (`MLX_SERVE_DSV41_EXACT=solo`, `dsv41.exactSolo`): the scheduler
/// batches none of its decode and its DSpark slots keep drafting beside company.
pub fn exactSolo(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    return dsv41_mod.exactSolo(m);
}

/// Whether `slot` ticks DSpark rounds on a groupable model.
pub fn slotGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    if (gen.spec_disabled_runtime or slotSpecMode(slot, gen) != .dspark) return false;
    return groupable(slot.model.transformer orelse return false);
}

/// The decode tick's DSpark slots on groupable models: one group round per model, `MAX_SLOTS` slots at a time; a slot
/// alone ticks solo.
pub fn runDsparkGroups(sch: *Scheduler, slots: []*Slot) !void {
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        const cap = if (slots[start].model.transformer) |xfm| maxSlotsFor(xfm) else MAX_SLOTS;
        var g0 = start;
        while (g0 < end) {
            const sub = slots[g0..@min(end, g0 + cap)];
            if (sub.len == 1) try runSingleDecodeTick(sch, sub[0]) else try runGroupTick(sch, sub);
            g0 += sub.len;
        }
        start = end;
    }
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runGroupTickInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] DSpark group round aborted: MLX failure mid-generation ({s}) — failing these requests, the server keeps serving\n", .{@errorName(mlx_err)});
        for (group) |slot| slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runGroupTickInner(sch: *Scheduler, group: []*Slot) !void {
    var live: [MAX_SLOTS]*Slot = undefined;
    var gens: [MAX_SLOTS]*Generator = undefined;
    var allocs: [MAX_SLOTS]std.mem.Allocator = undefined;
    var n: usize = 0;
    for (group) |slot| {
        const gen = &slot.legacy_gen.?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        const entry = enter(gen, slot.allocator) catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        switch (entry) {
            .ready => {
                live[n] = slot;
                gens[n] = gen;
                allocs[n] = slot.allocator;
                n += 1;
            },
            .emitted => |tok| publishSpeculativeBlock(sch, slot, gen, &.{tok}),
            .done => finishSlot(sch, slot, gen.finish_reason),
        }
    }
    if (n == 0) return;
    if (n == 1) return runSingleDecodeTick(sch, live[0]);
    const results = try sch.allocator.alloc(DrafterStepResult, n);
    defer sch.allocator.free(results);
    try modules.call("dspark_group_round", .{ gens[0..n], allocs[0..n], results });
    for (live[0..n], gens[0..n], results) |slot, gen, r| {
        defer slot.allocator.free(r.tokens);
        publishSpeculativeBlock(sch, slot, gen, r.tokens);
    }
}

const Entry = union(enum) { ready, emitted: u32, done };

/// `nextDspark`'s way in: a pipelined token still in flight is published first (the slot joins the next round), a
/// stopped request ends; else the slot stands at the spec invariant.
fn enter(gen: *Generator, allocator: std.mem.Allocator) !Entry {
    gen.clearDsv41DraftAhead();
    if (gen.done) return .done;
    if (specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return error.SpecDecodeUnsupported;
    if (gen.has_pending_logits or gen.has_pending_token) switch (try gen.drainPipelineForSpec(allocator)) {
        .drained => |tok| return .{ .emitted = tok },
        .stopped => return .done,
        .already_clean, .stay_disabled => return error.PipelineHalfState,
    };
    if (try gen.checkStop()) return .done;
    return .ready;
}

const Kind = enum { plain, copy, stage };

/// One DSpark round for each of `gens` (slots of one DeepSeek-V4.1 model, each at the spec invariant): its drafts, the
/// verify rows the group's pricing buys, one batched verify, its accept under its own sampling, its kept prefix.
/// `out[k]` is `gens[k]`'s committed block, its tokens owned through `allocs[k]`.
pub fn moduleGroupRound(gens: []const *Generator, allocs: []const std.mem.Allocator, out: []DrafterStepResult) !void {
    const n = gens.len;
    const xfm = gens[0].xfm;
    const mdl = intree.dsv41(xfm).?;
    const gpa = allocs[0];
    var ctxs: [MAX_SLOTS]*ForwardCtx = undefined;
    for (gens, ctxs[0..n]) |g, *c| c.* = &g.ctx;
    var states: [MAX_SLOTS]*dsv41_mod.State = undefined;
    var ids: [MAX_SLOTS]u64 = undefined;
    if (!intree.dsv41States(xfm, ctxs[0..n], states[0..n], ids[0..n])) return error.Dsv41BatchUnsupported;

    // Drafts: the context's continuation where it holds one, else the stages for every slot that drafts, in one pass.
    var kinds: [MAX_SLOTS]Kind = undefined;
    const drafts = try gpa.alloc(dsv41_mod.DsparkDraft, n);
    defer gpa.free(drafts);
    var caps: [MAX_SLOTS]u32 = undefined;
    var suffix: [MAX_SLOTS]u32 = @splat(0);
    var made: usize = 0;
    defer for (drafts[0..made]) |*d| d.deinit(gpa);
    var staged: [MAX_SLOTS]usize = undefined;
    var n_stage: usize = 0;
    // Group-level drafting gate: all non-copy slots draft together (sharing one batched stage pass) or the whole
    // group runs a clean plain batched step when drafting does not beat plain throughput.
    const group_draft = xfm.dspark_group_drafting.shouldDraft();
    for (gens, 0..) |gen, k| {
        const t1 = gen.next_token_id;
        caps[k] = capAcceptedForTokenBudget(std.math.maxInt(u32), gen.completion_tokens, gen.max_tokens);
        const idx = try gen.mtpLookupIndex(allocs[k]);
        const found = idx.matchBest(t1, @intCast(dsv41_mod.maxVerifyDrafts(mdl)));
        const copy = dsparkCopyLen(found, gen.max_tokens -| gen.completion_tokens -| 1, mdl.ds_block);
        const stage = copy == 0 and group_draft;
        kinds[k] = if (copy > 0) .copy else if (stage) .stage else .plain;
        if (stage) {
            staged[n_stage] = k;
            n_stage += 1;
        }
        const ids_k = try gpa.alloc(u32, copy + 1);
        ids_k[0] = t1;
        if (copy > 0) {
            @memcpy(ids_k[1..], found.?.draft[0..copy]);
            suffix[k] = found.?.suffix;
        }
        drafts[k] = .{ .ids = ids_k, .len = copy, .logits = &.{}, .confidence = &.{} };
        made += 1;
    }
    var draft_ms: f32 = 0;
    if (n_stage > 0) {
        const draft_watch = io_util.Stopwatch.init(gens[0].timer.io);
        defer draft_ms = msOf(draft_watch.read());
        var sts: [MAX_SLOTS]*dsv41_mod.State = undefined;
        var t1s: [MAX_SLOTS]u32 = undefined;
        var sids: [MAX_SLOTS]u64 = undefined;
        for (staged[0..n_stage], 0..) |k, i| {
            sts[i] = states[k];
            sids[i] = ids[k];
            t1s[i] = gens[k].next_token_id;
        }
        const blocks = try gpa.alloc(dsv41_mod.DsparkDraft, n_stage);
        defer gpa.free(blocks);
        try dsv41_mod.dsparkDraftBatched(mdl, gpa, sts[0..n_stage], sids[0..n_stage], t1s[0..n_stage], false, blocks);
        for (staged[0..n_stage], blocks) |k, b| {
            drafts[k].deinit(gpa);
            drafts[k] = b;
        }
    }

    // The rows the group buys: each slot's drafts priced by the model-wide calibrated acceptance (shared across all
    // slots in the group so new requests do not start uncalibrated), never past its token budget.
    const cold_calib = xfm.dspark_group_obs < 16;
    const probs = try gpa.alloc([dflash_policy.MAX_DRAFTS]f32, n);
    defer gpa.free(probs);
    var p: [MAX_SLOTS][]const f32 = undefined;
    for (gens, drafts[0..n], kinds[0..n], 0..) |gen, d, kind, k| {
        const avail = @min(d.len, caps[k], dflash_policy.MAX_DRAFTS);
        for (probs[k][0..avail], 0..) |*o, j| o.* = switch (kind) {
            .stage => blk: {
                const raw = xfm.dspark_group_calib.probability(dspark.sigmoid(d.confidence[j]));
                // Before the first 16 observations arrive, probe the first 2 positions so calibration receives data.
                break :blk if (cold_calib and j < 2) @max(raw, 0.80) else raw;
            },
            .copy => if (gen.dspark_pol) |*pol| pol.copy.probability(suffix[k]) else 1,
            .plain => unreachable,
        };
        p[k] = probs[k][0..avail];
    }
    const wide_cost = &xfm.dspark_wide_cost;
    // Cap a one-time cold draft compile so round 0 never starves calibration by choosing 0 drafts for every slot.
    const capped_draft_ms = @min(draft_ms, wide_cost.ms(n, n) * 0.5);
    var rows_k: [MAX_SLOTS]u32 = undefined;
    _ = chooseWideGroupRows(p[0..n], wide_cost, capped_draft_ms, rows_k[0..n]);
    var chunks: [MAX_SLOTS][]const u32 = undefined;
    var rows: usize = 0;
    for (drafts[0..n], rows_k[0..n], chunks[0..n]) |*d, b, *ch| {
        d.len = b;
        ch.* = d.ids[0 .. b + 1];
        rows += b + 1;
    }

    const draw_params = try gpa.alloc(SamplingParams, n);
    defer gpa.free(draw_params);

    // One verify: a round that verifies no draft is the group's plain step, with nothing to roll back.
    const verify_watch = io_util.Stopwatch.init(gens[0].timer.io);
    const drafted = rows > n;
    const logits = try dsv41_mod.extendBatched(mdl, gpa, states[0..n], ids[0..n], chunks[0..n], drafted);
    defer _ = mlx.mlx_array_free(logits);
    var verify_open = drafted;
    errdefer if (verify_open) for (states[0..n]) |st| st.dropVerify();
    // Each slot's accept on its own rows. A slot's `t1` alone draws its next token with the others' in one batch, as the
    // plain batched tick does.
    var greedy = false;
    for (gens, rows_k[0..n]) |g, b| greedy = greedy or (b > 0 and !g.dspark_stochastic);
    const best: []const i32 = if (greedy) try argmaxRows(gpa, logits, mdl.s) else &.{};
    defer gpa.free(best);
    var accepted: [MAX_SLOTS]u32 = @splat(0);
    var next: [MAX_SLOTS]u32 = undefined;
    var draw_rows: [MAX_SLOTS]mlx.mlx_array = undefined;
    var draw_slot: [MAX_SLOTS]usize = undefined;
    var n_draw: usize = 0;
    defer for (draw_rows[0..n_draw]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var off: usize = 0;
    for (gens, chunks[0..n], 0..) |gen, ch, k| {
        defer off += ch.len;
        if (ch.len == 1) {
            const row = try rowsOf(logits, off, 1, mdl.vocab, mdl.s);
            defer _ = mlx.mlx_array_free(row);
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, row, &[_]c_int{ 1, 1, @intCast(mdl.vocab) }, 3, mdl.s));
            draw_rows[n_draw] = r;
            draw_params[n_draw] = gen.sampling;
            draw_slot[n_draw] = k;
            n_draw += 1;
        } else if (gen.dspark_stochastic) {
            const rows_l = try rowsOf(logits, off, ch.len, mdl.vocab, mdl.s);
            defer _ = mlx.mlx_array_free(rows_l);
            const v = try dspark.stochasticVerdict(gen, rows_l, ch, mdl.vocab, caps[k], null, dspark.draftRule(gen.dspark_typical, kinds[k] == .copy));
            accepted[k] = v.accepted;
            next[k] = v.next_token;
        } else {
            var a: u32 = 0;
            while (a + 1 < ch.len and @as(u32, @intCast(best[off + a])) == ch[a + 1]) a += 1;
            accepted[k] = @min(a, caps[k]);
            next[k] = @intCast(best[off + accepted[k]]);
        }
    }
    if (n_draw > 0) {
        var drawn: [MAX_SLOTS]i32 = undefined;
        try sampleRows(drawn[0..n_draw], draw_rows[0..n_draw], draw_params[0..n_draw], mdl.s);
        for (draw_slot[0..n_draw], drawn[0..n_draw], draw_params[0..n_draw]) |k, t, sp| {
            next[k] = @intCast(t);
            gens[k].sampling.draw = sp.draw;
        }
    }
    const verify_ms = msOf(verify_watch.read());
    wide_cost.sample(n, rows, verify_ms);

    // Roll back unaccepted draft positions and commit all kept main rows to DSpark windows in one batched pass.
    if (drafted) {
        var keep_ns: [MAX_SLOTS]usize = undefined;
        for (0..n) |k| keep_ns[k] = accepted[k] + 1;
        verify_open = false;
        try dsv41_mod.finishVerifyBatched(mdl, gpa, states[0..n], keep_ns[0..n]);
    }

    // Commit each slot's accepted block and update the shared group calibration + per-slot stats.
    var done: usize = 0;
    errdefer for (out[0..done], allocs[0..done]) |r, a| a.free(r.tokens);
    var accepted_tot: u64 = 0;
    for (gens, states[0..n], drafts[0..n], kinds[0..n], 0..) |gen, st, d, kind, k| {
        const tokens = try allocs[k].dupe(u32, d.ids[0 .. accepted[k] + 1]);
        out[k] = (try gen.commitDsparkRound(allocs[k], .{ .tokens = tokens, .accepted = accepted[k], .next_token = next[k] }, st.n)).?;
        done += 1;
        accepted_tot += accepted[k];
        switch (kind) {
            .stage => {
                for (d.confidence[0..d.len], 0..) |c, j| {
                    if (j > accepted[k]) break;
                    const sig = dspark.sigmoid(c);
                    xfm.dspark_group_calib.observe(sig, j < accepted[k]);
                    xfm.dspark_group_obs += 1;
                    if (gen.dspark_pol) |*pol| pol.calib.observe(sig, j < accepted[k]);
                }
                gen.dspark_stats.record(@intCast(d.len), accepted[k]);
            },
            .copy => {
                gen.dspark_copies += 1;
                gen.dspark_copy_drafted += d.len;
                gen.dspark_copy_accepted += accepted[k];
                if (gen.dspark_pol) |*pol| pol.copy.observe(suffix[k], @intCast(d.len), accepted[k]);
            },
            .plain => gen.dspark_plain += 1,
        }
        gen.dspark_group_rounds += 1;
    }
    // Group-level drafting feedback: compare total emitted tokens * plain_ms/tok against total round wall time.
    // Once warm, pass uncapped `draft_ms` so backoff accurately trips if wide drafting becomes slower than plain AR.
    if (n_stage > 0) {
        const plain_ms = wide_cost.ms(n, n);
        const emitted: f32 = @floatFromInt(n + accepted_tot);
        const gain_ms = emitted * (plain_ms / @as(f32, @floatFromInt(n)));
        const recorded_draft_ms = if (cold_calib) capped_draft_ms else draft_ms;
        xfm.dspark_group_drafting.record(gain_ms, recorded_draft_ms + verify_ms);
    }
}

/// Greedy marginal-gain verify-row chooser for wide DSpark groups (`1..MAX_SLOTS` slots, up to `MAX_VERIFY_ROWS` total).
/// Picks the prefix of each slot's drafts maximizing expected `tokens / (draft_ms + verify_ms)` (with `draft_ms = 0` at
/// plain `r == n`, so drafting must beat plain decode including its own forward cost).
pub fn chooseWideGroupRows(p: []const []const f32, cost: *const dflash_policy.WideGroupCost, draft_ms: f32, drafts: []u32) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= MAX_SLOTS);
    var alive: [MAX_SLOTS]f32 = @splat(1);
    var next_pos: [MAX_SLOTS]u32 = @splat(0);
    var picks: [MAX_VERIFY_ROWS]u16 = undefined;
    var tokens: [MAX_VERIFY_ROWS + 1]f32 = undefined;
    tokens[n] = @floatFromInt(n);
    var r: usize = n;
    const cap_r = @min(MAX_VERIFY_ROWS, n * (1 + dflash_policy.MAX_DRAFTS));
    while (r < cap_r) {
        var pick: ?usize = null;
        var gain: f32 = 0;
        for (p, 0..) |pk, k| {
            if (next_pos[k] >= pk.len) continue;
            const g = alive[k] * (if (pk[next_pos[k]] >= 0) @min(pk[next_pos[k]], 1) else 0);
            if (g > gain) {
                pick = k;
                gain = g;
            }
        }
        const k = pick orelse break;
        alive[k] = gain;
        next_pos[k] += 1;
        picks[r - n] = @intCast(k);
        r += 1;
        tokens[r] = tokens[r - 1] + gain;
    }
    const d_ms = if (std.math.isFinite(draft_ms) and draft_ms > 0) draft_ms else 0;
    var best_rate: f32 = tokens[n] / cost.ms(n, n);
    for (n + 1..r + 1) |rr| {
        const rate = tokens[rr] / (d_ms + cost.ms(n, rr));
        if (rate > best_rate) best_rate = rate;
    }
    var chosen: usize = n;
    for (n..r + 1) |rr| {
        const denom = if (rr == n) cost.ms(n, n) else d_ms + cost.ms(n, rr);
        if (tokens[rr] / denom >= best_rate * 0.995) {
            chosen = rr;
            break;
        }
    }
    @memset(drafts[0..n], 0);
    for (picks[0 .. chosen - n]) |k| drafts[k] += 1;
    return tokens[chosen];
}

/// Rows [lo, lo + n) of `logits` `[R, V]` (caller frees).
fn rowsOf(logits: mlx.mlx_array, lo: usize, n: usize, vocab: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, logits, &[_]c_int{ @intCast(lo), 0 }, 2, &[_]c_int{ @intCast(lo + n), @intCast(vocab) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return o;
}

/// Every row's argmax of `logits` `[R, V]` on the host (caller frees).
fn argmaxRows(gpa: std.mem.Allocator, logits: mlx.mlx_array, s: mlx.mlx_stream) ![]i32 {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, s));
    var am32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am32);
    try mlx.check(mlx.mlx_astype(&am32, am, .int32, s));
    try mlx.check(mlx.mlx_array_eval(am32));
    const data = mlx.mlx_array_data_int32(am32) orelse return error.NoData;
    return gpa.dupe(i32, data[0..mlx.mlx_array_size(am32)]);
}

fn msOf(ns: u64) f32 {
    return @as(f32, @floatFromInt(ns)) / std.time.ns_per_ms;
}

const testing = std.testing;

test "chooseWideGroupRows: chooses multi-row drafts at N=16 and N=32 when confident, plain when weak, respects MAX_VERIFY_ROWS" {
    var cost: dflash_policy.WideGroupCost = .{};
    // High confidence across 32 slots: chooses >= 2 drafts/slot despite 25ms draft cost.
    const sure = [_]f32{ 0.90, 0.85, 0.80, 0.70, 0.60 };
    var p32: [32][]const f32 = undefined;
    for (&p32) |*pk| pk.* = &sure;
    var d32: [32]u32 = undefined;
    const tok32 = chooseWideGroupRows(&p32, &cost, 25.0, &d32);
    var sum32: usize = 0;
    for (d32) |d| sum32 += d;
    try testing.expect(sum32 >= 32);
    try testing.expect(32 + sum32 <= MAX_VERIFY_ROWS);
    try testing.expect(tok32 > 60.0);

    // Weak confidence across 32 slots: falls back to 0 drafts (plain decode).
    const weak = [_]f32{ 0.10, 0.05, 0.05, 0.05, 0.05 };
    for (&p32) |*pk| pk.* = &weak;
    const tok_weak = chooseWideGroupRows(&p32, &cost, 25.0, &d32);
    for (d32) |d| try testing.expectEqual(@as(u32, 0), d);
    try testing.expectApproxEqAbs(@as(f32, 32.0), tok_weak, 1e-4);

    // N=16 confident: drafts >= 2/slot.
    var p16: [16][]const f32 = undefined;
    for (&p16) |*pk| pk.* = &sure;
    var d16: [16]u32 = undefined;
    _ = chooseWideGroupRows(&p16, &cost, 12.0, &d16);
    for (d16) |d| try testing.expect(d >= 2);

    // Poisoned probability respects prefix NaN cutoff and caps total verify rows at MAX_VERIFY_ROWS.
    const poisoned = [_]f32{ 0.95, std.math.nan(f32), 0.99, 0.99, 0.99 };
    for (&p32) |*pk| pk.* = &sure;
    p32[0] = &poisoned;
    _ = chooseWideGroupRows(&p32, &cost, 20.0, &d32);
    var sum_p: usize = 0;
    for (d32) |d| sum_p += d;
    try testing.expect(32 + sum_p <= MAX_VERIFY_ROWS);
    try testing.expect(d32[0] <= 1);
}

test "WideGroupCost: saturates with rows and adapts online without blowing up on stalls" {
    var cost: dflash_policy.WideGroupCost = .{};
    // Marginal row cost drops sharply as MoE experts saturate (128 -> 256 cheaper/row than 2 -> 16).
    try testing.expect(cost.marginalRowMs(128, 384) < cost.marginalRowMs(2, 16));
    cost.sample(128, 384, 0.8 * dflash_policy.WideGroupCost.prior(128, 384));
    try testing.expectApproxEqAbs(@as(f32, 0.8), cost.scale, 1e-3);
    cost.sample(128, 384, std.math.nan(f32));
    cost.sample(128, 384, 1e9);
    try testing.expect(cost.scale <= 1.05);
}

test "chooseWideGroupRows: scales to N=64 within MAX_VERIFY_ROWS with ragged frontier priority" {
    var cost: dflash_policy.WideGroupCost = .{};
    const high = [_]f32{ 0.92, 0.88, 0.82, 0.72, 0.60 };
    const low = [_]f32{ 0.25, 0.10, 0.05, 0.05, 0.05 };

    // N=64 mixed confidence: high-confidence slots get more drafts than low-confidence slots; total <= MAX_VERIFY_ROWS.
    var p64: [64][]const f32 = undefined;
    for (0..64) |k| p64[k] = if (k < 32) &high else &low;
    var d64: [64]u32 = undefined;
    const tok64 = chooseWideGroupRows(&p64, &cost, 18.0, &d64);
    var sum64: usize = 0;
    var hi_sum: usize = 0;
    var lo_sum: usize = 0;
    for (d64, 0..) |d, k| {
        sum64 += d;
        if (k < 32) hi_sum += d else lo_sum += d;
    }
    try testing.expect(64 + sum64 <= MAX_VERIFY_ROWS);
    try testing.expect(hi_sum > lo_sum);
    try testing.expect(tok64 > 80.0);

    // N=64 confident: drafts within MAX_VERIFY_ROWS=256, and falls back to 0 drafts when draft_ms is prohibitive.
    for (&p64) |*pk| pk.* = &high;
    const tok64_all = chooseWideGroupRows(&p64, &cost, 20.0, &d64);
    var sum64_all: usize = 0;
    for (d64) |d| sum64_all += d;
    try testing.expect(sum64_all >= 64);
    try testing.expect(64 + sum64_all <= MAX_VERIFY_ROWS);
    try testing.expect(tok64_all > 120.0);

    const tok64_slow = chooseWideGroupRows(&p64, &cost, 5000.0, &d64);
    for (d64) |d| try testing.expectEqual(@as(u32, 0), d);
    try testing.expectApproxEqAbs(@as(f32, 64.0), tok64_slow, 1e-4);
}

test "maxSlotsFor: returns region_rows for TP models and MAX_SLOTS otherwise" {
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    try testing.expectEqual(MAX_SLOTS, maxSlotsFor(&xfm));
    try testing.expectEqual(@as(usize, 64), MAX_SLOTS);
    try testing.expectEqual(@as(usize, 256), MAX_VERIFY_ROWS);
    try testing.expectEqual(@as(usize, 16), dsv41_mod.region_rows);
}
