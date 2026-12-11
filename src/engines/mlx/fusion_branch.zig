//! Fusion on a live prefill: where a slot cuts (its siblings: queued, prefilling and decoding requests of the same
//! model and cache key, and the hot cache's entries) and the hook that commits the shared prefix at the cut.
//! The rules themselves are `fusion.zig`.

const std = @import("std");
const fusion = @import("fusion.zig");
const log = @import("../../sdk/util/log.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const BranchAt = @import("generate/options.zig").BranchAt;
const SSM_SNAPSHOT_BACKOFF = @import("generate/prefill_chunk.zig").SSM_SNAPSHOT_BACKOFF;
const Scheduler = @import("scheduler.zig").Scheduler;
const publishHotCacheResidency = @import("cache/budget.zig").publishHotCacheResidency;
const Slot = @import("slot.zig").Slot;
const plugin_abi = @import("../../abi/plugin.zig");
const plugin_driver = @import("plugin/driver.zig");
const plugin_settle = @import("plugin/settle.zig");
const mlx = @import("../../mlx/ffi.zig");

/// Does `slot` run Fusion's rules: its model was loaded with the Fusion engine and its prefix is cacheable in RAM.
pub fn active(slot: *const Slot) bool {
    const cfg = slot.model.config orelse return false;
    const hc = slot.prefix_cache orelse return false;
    return cfg.fusion and hc.ram_enabled and !slot.skip_prefix_cache and slot.cache_variant == 0;
}

/// Could `other`'s state serve `slot`: same model, tool template and KV layout.
fn sibling(slot: *const Slot, other: *const Slot) bool {
    return other != slot and other.model == slot.model and other.has_tools == slot.has_tools and
        !other.skip_prefix_cache and other.cache_variant == 0 and std.meta.eql(other.cache.config, slot.cache.config);
}

fn sharedWith(slot: *const Slot, other: *const Slot) usize {
    if (!sibling(slot, other)) return 0;
    return fusion.sharedTokens(slot.full_prompt, other.full_prompt, prefix_cache_mod.mediaSharedBound(slot.media, other.media));
}

/// In-flight siblings sharing `slot`'s prompt: the longest share and how many share at least `at` tokens. A decoding
/// sibling counts: it marks a live fleet whose next agents arrive before any of them finishes and commits.
const Siblings = struct { best: usize = 0, at_least: usize = 0 };

fn siblings(sch: *Scheduler, slot: *const Slot, at: usize) Siblings {
    var out: Siblings = .{};
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const lists = [_][]const *Slot{ sch.pending.items, sch.prefilling[sch.prefilling_from..sch.n_prefilling], sch.decoding.items };
    for (lists) |list| for (list) |other| {
        const n = sharedWith(slot, other);
        out.best = @max(out.best, n);
        out.at_least += @intFromBool(n > 0 and n >= at);
    };
    return out;
}

/// The module-owned binding a slot's state lives in (DeepSeek-V4.1), when its plugin hands over branch snapshots.
fn moduleBinding(slot: *const Slot) ?prefix_cache_mod.ModuleBinding {
    const xfm = slot.model.transformer orelse return null;
    const b = prefix_cache_mod.ModuleBinding.forVariant(xfm, slot.cache_variant) orelse return null;
    return if (plugin_driver.auxBranches(xfm)) b else null;
}

fn pluginSlot(slot: *Slot) u32 {
    return plugin_settle.slotId(slot.model.transformer.?.plugin.?, &slot.ctx);
}

/// Where `slot`, having just restored `restored` tokens, should cut its prefill (absolute); null when Fusion is off
/// for it or nothing it shares is worth a cut. A module-owned state is cut on its live siblings only (its cached
/// entries already restore through a cut of their own, `ModuleMatch.cut`), and its plugin is armed to keep the state
/// exact there.
pub fn cutFor(sch: *Scheduler, slot: *Slot, restored: usize) ?usize {
    if (!active(slot)) return null;
    const hc = slot.prefix_cache.?;
    if (prefix_cache_mod.ModuleBinding.forVariant(slot.model.transformer orelse return null, slot.cache_variant) != null) {
        if (moduleBinding(slot) == null) return null;
        // The plugin's own capture sits at the prompt's last token; a branch lies strictly before it.
        const cut = fusion.pickCut(siblings(sch, slot, std.math.maxInt(usize)).best, 0, restored, slot.full_prompt.len -| 2) orelse return null;
        if (!plugin_driver.auxBranchArm(slot.model.transformer.?, pluginSlot(slot), cut)) return null;
        return cut;
    }
    // The chunk loop checkpoints strictly before the prompt end less the final forward's window.
    const limit = slot.full_prompt.len -| (SSM_SNAPSHOT_BACKOFF + 2);
    const cached = hc.longestSharedPrefix(slot.full_prompt, slot.has_tools, slot.media, slot.cache.config);
    const live = siblings(sch, slot, std.math.maxInt(usize)).best;
    const best = if (fusion.sharedCut(live, restored, limit) != null) live else cached;
    return fusion.snapCut(fusion.pickCut(live, cached, restored, limit), best, boundaryCutFor(slot, restored));
}

/// Where `slot`, having restored `restored` tokens, also cuts its prefill: its prompt's leading-block end.
pub fn boundaryCutFor(slot: *Slot, restored: usize) ?usize {
    if (slot.prefix_cache == null) return null;
    const grouped = @import("batched/prefill_rows.zig").forSlot(slot) != null;
    return fusion.boundaryCut(slot.prefix_boundary, restored, slot.full_prompt.len -| (SSM_SNAPSHOT_BACKOFF + 2), grouped);
}

/// Whether `slot`'s cut is taken by its plugin (a module-owned state) rather than by the chunk loop's checkpoints.
pub fn cutByPlugin(slot: *const Slot) bool {
    return moduleBinding(slot) != null;
}

/// The chunk loop's `branch_hook`, called at the cut once its checkpoint is taken. When an in-flight sibling shares
/// the prefix by then (one may have arrived while this prefill ran), it commits `full_prompt[0..abs_pos]` as a branch
/// entry; without one the checkpoint alone serves later requests through this slot's finish commit, nothing copied.
pub const BranchCtx = struct {
    sch: *Scheduler,
    slot: *Slot,

    pub fn call(opaque_ctx: *anyopaque, at: BranchAt) void {
        const self: *BranchCtx = @ptrCast(@alignCast(opaque_ctx));
        const slot = self.slot;
        const live = siblings(self.sch, slot, at.abs_pos).at_least;
        log.info("[fusion] cut at {d} of {d} prompt tokens ({d} in-flight requests share it)\n", .{ at.abs_pos, slot.full_prompt.len, live });
        if (live == 0) return;
        const hc = slot.prefix_cache orelse return;
        if (moduleBinding(slot)) |binding| return commitModule(self.sch, slot, hc, binding, at.abs_pos);
        const xfm = slot.model.transformer orelse return;
        // A declined commit may still have evicted entries making room.
        defer publishHotCacheResidency(self.sch);
        const st = hc.commitBranch(&slot.cache, slot.full_prompt[0..at.abs_pos], slot.has_tools, slot.media, slot.cache_key, slot.restored_entry, at.cps, at.live, mtpAt(at), xfm.s) catch |err| {
            log.warn("[fusion] shared-prefix commit failed: {s}\n", .{@errorName(err)});
            return;
        };
        switch (st) {
            .ok => |n| log.info("[fusion] committed the shared prefix: {d} tokens\n", .{n}),
            else => log.info("[fusion] shared prefix at {d} not committed (already cached, over budget or no checkpoint)\n", .{at.abs_pos}),
        }
    }
};

/// The module arm of the commit: the plugin's snapshot at the cut, committed as a branch entry.
fn commitModule(sch: *Scheduler, slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, binding: prefix_cache_mod.ModuleBinding, abs_pos: usize) void {
    const had_error = mlx.errorPending();
    const snap = plugin_driver.auxBranchTake(binding.xfm, pluginSlot(slot)) orelse {
        mlx.dropLatchedErrorUnless(had_error);
        log.info("[fusion] shared prefix at {d} not committed (the model holds no state there)\n", .{abs_pos});
        return;
    };
    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(binding.xfm, snap, &info).isOk() or info.n != abs_pos or
        !std.mem.eql(u32, info.ids.slice(), slot.full_prompt[0..abs_pos]))
    {
        plugin_driver.auxFree(binding.xfm, snap);
        log.warn("[fusion] the model's branch snapshot does not stand at {d}; not committed\n", .{abs_pos});
        return;
    }
    defer publishHotCacheResidency(sch);
    const st = hc.commitModuleBranch(binding, snap, info.ids.slice(), info.prefix_key, slot.media, slot.has_tools, slot.cache.config, slot.cache_key) catch |err| {
        log.warn("[fusion] shared-prefix commit failed: {s}\n", .{@errorName(err)});
        return;
    };
    switch (st) {
        .ok => |c| log.info("[fusion] committed the shared prefix: {d} tokens\n", .{c.n}),
        .declined => log.info("[fusion] shared prefix at {d} not committed (already cached or over budget)\n", .{abs_pos}),
    }
}

/// The MTP history a branch entry carries, as the finish commit builds it: only one that runs up to the cut (a
/// follower adopts it on `base + rows == matched`), and for the qwen4 head only with its rows and step agreeing.
fn mtpAt(at: BranchAt) ?prefix_cache_mod.DflashCommit {
    const mc = at.mtp orelse return null;
    const rows = mc.step();
    if (rows == 0 or at.mtp_base + rows != at.abs_pos) return null;
    const head = mc.head();
    if (head) |t| if (t.qwen4_mtp.?.cache.step != t.qwen4_mtp.?.seq_offset) return null;
    return .{
        .cache = mc.kv() orelse return null,
        .base_pos = at.mtp_base,
        .head = if (head) |t| &t.qwen4_mtp.?.entry else null,
        .head_pos_base = if (head) |t| t.qwen4_mtp.?.pos_base else 0,
        .head_marks = if (head) |t| t.qwen4MtpMarks() else &.{},
    };
}
