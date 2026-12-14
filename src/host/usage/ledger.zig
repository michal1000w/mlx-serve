//! Lifetime token counts per served model and what the official API would have charged for them, persisted to
//! `~/.mlx-serve/usage.json`. A request counts once its prompt was prefilled, however it ended (finished,
//! cancelled, failed): those tokens were processed. Its price is fixed when it is counted, at the tier its own prompt
//! falls in. The file is the body `GET /v1/usage` answers, so the app reads it the same way while the server is down.
//!
//! Counts land in `pending` under `mutex`; `flush` merges them into the file under an advisory lock on
//! `usage.json.lock`, so two servers sharing a home add up instead of overwriting each other, and an idle one re-reads
//! the file when another changed it. A file from a newer server is never written or moved: counts stay in memory.

const std = @import("std");
const prices = @import("prices.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const crt = @import("../../sdk/util/crt.zig");
const formatIso8601 = io_util.formatIso8601;
const testing = std.testing;

pub const FILE_NAME = "usage.json";
const FILE_LIMIT: usize = 16 << 20;
const MODEL_ID_MAX: usize = 512;
const LOCK_TRIES = 20;
const LOCK_RETRY_MS: u32 = 50;

pub const Counts = struct {
    requests: u64 = 0,
    /// Prompt tokens the model computed (cached ones excluded).
    prompt: u64 = 0,
    /// Prompt tokens restored from the prefix cache.
    cached: u64 = 0,
    /// Generated tokens, reasoning included.
    completion: u64 = 0,
    cost: f64 = 0,

    fn add(self: *Counts, o: Counts) void {
        // Capped so a sum always reads back in (`count`), whatever rows a peer repeats.
        self.requests = @min(self.requests +| o.requests, COUNT_MAX);
        self.prompt = @min(self.prompt +| o.prompt, COUNT_MAX);
        self.cached = @min(self.cached +| o.cached, COUNT_MAX);
        self.completion = @min(self.completion +| o.completion, COUNT_MAX);
        self.cost = @min(self.cost + o.cost, std.math.floatMax(f64));
    }
};

/// Model id to counts; keys are owned by the table's allocator.
const Table = std.StringArrayHashMapUnmanaged(Counts);

fn addTo(gpa: std.mem.Allocator, t: *Table, model: []const u8, c: Counts) !void {
    if (t.getPtr(model)) |row| return row.add(c);
    const key = try gpa.dupe(u8, model);
    errdefer gpa.free(key);
    try t.put(gpa, key, c);
}

fn freeTable(gpa: std.mem.Allocator, t: *Table) void {
    for (t.keys()) |k| gpa.free(k);
    t.deinit(gpa);
    t.* = .empty;
}

/// An ISO-8601 instant, kept inline so recording never allocates for it.
const Stamp = struct {
    buf: [32]u8 = undefined,
    len: u8 = 0,

    fn of(s: []const u8) Stamp {
        var out: Stamp = .{ .len = @intCast(@min(s.len, 32)) };
        @memcpy(out.buf[0..out.len], s[0..out.len]);
        return out;
    }
    fn get(self: *const Stamp) ?[]const u8 {
        return if (self.len == 0) null else self.buf[0..self.len];
    }
};

pub const Ledger = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    book: *const prices.Book,
    /// The file; "" keeps the counts in memory only.
    path: []const u8,
    mutex: std.Io.Mutex = .init,
    /// What the file held at the last read or write.
    base: Table = .empty,
    base_since: Stamp = .{},
    /// Counted since then, not yet written.
    pending: Table = .empty,
    pending_since: Stamp = .{},
    /// One writer at a time in this process; the lock file orders processes. Guards the fields below too.
    write_mutex: std.Io.Mutex = .init,
    /// The file as last read or written, to notice another server's write.
    seen: ?Sig = null,
    /// The file belongs to a newer server: never written again by this one.
    newer: bool = false,
    /// The last write failed; the next failure is not logged again.
    failing: bool = false,
    /// A reset this server answered but could not write: the next write starts from an empty file.
    reset_owed: bool = false,
    /// Names the file on this machine, so a LAN sum counts two servers sharing it once.
    tally: [16]u8 = undefined,

    /// Reads the file; an unreadable one is moved aside and counting starts fresh.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, book: *const prices.Book, path: []const u8) Ledger {
        var self: Ledger = .{ .gpa = gpa, .io = io, .book = book, .path = path };
        _ = std.fmt.bufPrint(&self.tally, "{x:0>16}", .{tallyId(io, path)}) catch unreachable;
        if (path.len > 0) {
            // Seen only once read, so a read that failed is tried again.
            const sig = sigOf(io, path);
            if (self.readFile(&self.base)) |since| {
                self.base_since = since;
                self.seen = sig;
            } else |err| log.warn("[usage] {s} cannot be read for now ({s}); it is left in place\n", .{ path, @errorName(err) });
        }
        return self;
    }

    pub fn deinit(self: *Ledger) void {
        freeTable(self.gpa, &self.base);
        freeTable(self.gpa, &self.pending);
    }

    /// One request's final numbers. `prompt_tokens` includes `cached_tokens`; nothing is counted before a prefill.
    pub fn record(self: *Ledger, model: []const u8, prompt_tokens: u64, cached_tokens: u64, completion_tokens: u64) void {
        if (prompt_tokens == 0 or model.len == 0 or model.len > MODEL_ID_MAX) return;
        const cached = @min(cached_tokens, prompt_tokens);
        var c: Counts = .{ .requests = 1, .prompt = prompt_tokens - cached, .cached = cached, .completion = completion_tokens };
        if (self.book.lookup(model)) |e| c.cost = e.cost(c.prompt, c.cached, c.completion);
        var now: [32]u8 = undefined;
        const stamp = Stamp.of(formatIso8601(&now, io_util.nowMs(self.io)));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        addTo(self.gpa, &self.pending, model, c) catch |err| return log.warn("[usage] {s}: not counted ({s})\n", .{ model, @errorName(err) });
        if (self.base_since.len == 0 and self.pending_since.len == 0) self.pending_since = stamp;
    }

    /// The `/v1/usage` body: the file's counts plus those not yet written.
    pub fn render(self: *Ledger, gpa: std.mem.Allocator) ![]u8 {
        return self.renderKept(gpa, struct {
            pub fn allows(_: @This(), _: []const u8) bool {
                return true;
            }
        }{});
    }

    /// `render` with only the models `keep.allows(id)`: what a LAN peer is shown of a server sharing some models.
    pub fn renderKept(self: *Ledger, gpa: std.mem.Allocator, keep: anytype) ![]u8 {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var merged: Table = .empty;
        self.mutex.lockUncancelable(self.io);
        const since = if (self.base_since.len > 0) self.base_since else self.pending_since;
        const copied = copyInto(a, &merged, &self.base) and copyInto(a, &merged, &self.pending);
        self.mutex.unlock(self.io);
        if (!copied) return error.OutOfMemory;
        var i: usize = merged.count();
        while (i > 0) {
            i -= 1;
            if (!keep.allows(merged.keys()[i])) merged.swapRemoveAt(i);
        }
        return renderTable(gpa, self.book, &merged, since.get(), io_util.nowMs(self.io), &self.tally);
    }

    /// Writes what was counted since the last write, or with nothing to write re-reads a file another server
    /// changed. A failed write keeps the counts for the next one and is logged once per run of failures.
    pub fn flush(self: *Ledger) void {
        if (self.path.len == 0) return;
        self.write_mutex.lockUncancelable(self.io);
        defer self.write_mutex.unlock(self.io);
        self.persist(false) catch |err| {
            if (!self.failing) log.warn("[usage] could not write {s}: {s}; counts are kept and retried\n", .{ self.path, @errorName(err) });
            self.failing = true;
            return;
        };
        if (self.failing) log.info("[usage] {s} written again\n", .{self.path});
        self.failing = false;
    }

    /// Zeroes every count, on disk too, unless the file belongs to a newer server.
    pub fn reset(self: *Ledger) !void {
        self.write_mutex.lockUncancelable(self.io);
        defer self.write_mutex.unlock(self.io);
        if (self.path.len > 0 and !self.newer) {
            if (self.persist(true)) |_| {
                // A newer server's file found during the write leaves the counts to clear in memory.
                if (!self.newer) return;
            } else |err| {
                log.warn("[usage] reset could not write {s} ({s}); the next write starts from zero\n", .{ self.path, @errorName(err) });
                self.reset_owed = true;
            }
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        freeTable(self.gpa, &self.base);
        freeTable(self.gpa, &self.pending);
        self.base_since = .{};
        self.pending_since = .{};
    }

    /// Fills `out` from the file and returns its `since`; a newer server's file reads as empty and stops writes. A read
    /// that failed for a reason other than the content (I/O, memory) is an error, so the caller keeps its counts.
    fn readFile(self: *Ledger, out: *Table) error{Unreadable}!Stamp {
        return readOrMoveAside(self.gpa, self.io, self.path, out) catch |err| switch (err) {
            error.Unreadable => return error.Unreadable,
            error.NewerVersion => {
                if (!self.newer) log.warn("[usage] {s} was written by a newer mlx-serve; it is left as is and counts stay in memory\n", .{self.path});
                self.newer = true;
                return .{};
            },
        };
    }

    /// Called with `write_mutex` held.
    fn persist(self: *Ledger, reset_all: bool) !void {
        if (self.newer) return;
        if (!reset_all and !self.reset_owed and self.pendingEmpty()) return self.refresh();

        self.mutex.lockUncancelable(self.io);
        var taken = self.pending;
        const taken_since = self.pending_since;
        self.pending = .empty;
        self.pending_since = .{};
        self.mutex.unlock(self.io);
        defer freeTable(self.gpa, &taken);
        errdefer self.giveBack(&taken, taken_since);

        var disk: Table = .empty;
        errdefer freeTable(self.gpa, &disk);
        var since: Stamp = .{};
        {
            const lock = try self.lockFile();
            defer lock.close(self.io);

            since = try self.readFile(&disk);
            if (self.newer) {
                self.giveBack(&taken, taken_since);
                return;
            }
            if (reset_all or self.reset_owed) {
                freeTable(self.gpa, &disk);
                since = .{};
            }
            if (!reset_all) {
                for (taken.keys(), taken.values()) |k, v| try addTo(self.gpa, &disk, k, v);
                // Another server's reset can leave the file with no since while these counts carry none either.
                if (since.len == 0) since = taken_since;
                if (since.len == 0 and disk.count() > 0) {
                    var now: [32]u8 = undefined;
                    since = Stamp.of(formatIso8601(&now, io_util.nowMs(self.io)));
                }
            }
            const body = try renderTable(self.gpa, self.book, &disk, since.get(), io_util.nowMs(self.io), null);
            defer self.gpa.free(body);
            try writeAtomic(self.io, self.gpa, self.path, body);
            self.seen = sigOf(self.io, self.path);
            self.reset_owed = false;
        }

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        freeTable(self.gpa, &self.base);
        self.base = disk;
        self.base_since = since;
        if (reset_all) {
            freeTable(self.gpa, &self.pending);
            self.pending_since = .{};
        }
    }

    fn pendingEmpty(self: *Ledger) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.pending.count() == 0;
    }

    /// Takes in what another server wrote since this one last looked; costs a stat when nothing changed.
    fn refresh(self: *Ledger) !void {
        const now = sigOf(self.io, self.path);
        if (self.reset_owed or std.meta.eql(now, self.seen)) return;
        var disk: Table = .empty;
        var since: Stamp = .{};
        {
            const lock = try self.lockFile();
            defer lock.close(self.io);
            const sig = sigOf(self.io, self.path);
            // Seen only once read, so a read that failed is tried again.
            self.seen = null;
            since = try self.readFile(&disk);
            self.seen = sig;
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        freeTable(self.gpa, &self.base);
        self.base = disk;
        self.base_since = since;
    }

    fn lockFile(self: *Ledger) !std.Io.File {
        const dir = std.fs.path.dirname(self.path) orelse ".";
        try std.Io.Dir.cwd().createDirPath(self.io, dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const lock_path = try std.fmt.bufPrint(&buf, "{s}.lock", .{self.path});
        // Bounded, so a stuck holder fails the flush (its counts kept) instead of the flusher.
        for (0..LOCK_TRIES) |_| {
            return std.Io.Dir.cwd().createFile(self.io, lock_path, .{ .lock = .exclusive, .lock_nonblocking = true, .truncate = false }) catch |err| switch (err) {
                error.WouldBlock => {
                    crt.sleepMs(LOCK_RETRY_MS);
                    continue;
                },
                else => err,
            };
        }
        return error.LockTimeout;
    }

    /// Puts counts a failed write took back into `pending`.
    fn giveBack(self: *Ledger, taken: *const Table, since: Stamp) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (taken.keys(), taken.values()) |k, v| addTo(self.gpa, &self.pending, k, v) catch {};
        if (self.pending_since.len == 0) self.pending_since = since;
    }
};

fn copyInto(a: std.mem.Allocator, dst: *Table, src: *const Table) bool {
    for (src.keys(), src.values()) |k, v| addTo(a, dst, k, v) catch return false;
    return true;
}

fn writeAtomic(io: std.Io, gpa: std.mem.Allocator, path: []const u8, body: []const u8) !void {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
    defer gpa.free(tmp);
    const cwd = std.Io.Dir.cwd();
    {
        const f = try cwd.createFile(io, tmp, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, body);
        try f.sync(io);
    }
    try cwd.rename(tmp, cwd, path, io);
}

/// What tells one write of the file from another: each write renames a new file into place.
const Sig = struct { inode: std.Io.File.INode, size: u64, mtime: i96 };

fn sigOf(io: std.Io, path: []const u8) ?Sig {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return null;
    return .{ .inode = st.inode, .size = st.size, .mtime = st.mtime.nanoseconds };
}

/// Fills `out` from the file at `path` and returns its `since`. A missing file is empty; one from a newer server is
/// refused untouched; content that is not a tally renames it `<path>.bad-<unix seconds>` so the counts it held stay on
/// disk for a person to look at. A read that failed for any other reason leaves the file alone.
fn readOrMoveAside(gpa: std.mem.Allocator, io: std.Io, path: []const u8, out: *Table) error{ NewerVersion, Unreadable }!Stamp {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(FILE_LIMIT)) catch |err| switch (err) {
        error.FileNotFound => return .{},
        error.StreamTooLong => return moveAside(gpa, io, path, out, @errorName(err)),
        else => return error.Unreadable,
    };
    defer gpa.free(bytes);
    return parseInto(gpa, bytes, out) catch |err| switch (err) {
        error.NewerVersion => {
            freeTable(gpa, out);
            return error.NewerVersion;
        },
        error.OutOfMemory => {
            freeTable(gpa, out);
            return error.Unreadable;
        },
        error.NotJson, error.NotAnObject, error.NoVersion, error.BadSince, error.BadModels, error.BadRow => moveAside(gpa, io, path, out, @errorName(err)),
    };
}

fn moveAside(gpa: std.mem.Allocator, io: std.Io, path: []const u8, out: *Table, why: []const u8) Stamp {
    freeTable(gpa, out);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const aside = std.fmt.bufPrint(&buf, "{s}.bad-{d}", .{ path, io_util.nowSecs(io) }) catch return .{};
    const cwd = std.Io.Dir.cwd();
    cwd.rename(path, cwd, aside, io) catch |err| {
        log.warn("[usage] {s} is unreadable ({s}) and could not be moved aside ({s}); counting starts fresh\n", .{ path, why, @errorName(err) });
        return .{};
    };
    log.warn("[usage] {s} is unreadable ({s}); moved to {s}, counting starts fresh\n", .{ path, why, aside });
    return .{};
}

/// The file's counts; anything that is not a version-1 body is refused whole.
fn parseInto(gpa: std.mem.Allocator, bytes: []const u8, out: *Table) !Stamp {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.NotJson;
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.NotAnObject,
    };
    const version = switch (root.get("version") orelse return error.NoVersion) {
        .integer => |v| v,
        else => return error.NoVersion,
    };
    if (version > 1) return error.NewerVersion;
    if (version != 1) return error.NoVersion;
    const since: Stamp = switch (root.get("since") orelse .null) {
        .null => .{},
        .string => |s| if (s.len <= 32) Stamp.of(s) else return error.BadSince,
        else => return error.BadSince,
    };
    const rows = switch (root.get("models") orelse return since) {
        .array => |a| a.items,
        else => return error.BadModels,
    };
    errdefer freeTable(gpa, out);
    for (rows) |row| {
        const o = switch (row) {
            .object => |o| o,
            else => return error.BadRow,
        };
        const model = switch (o.get("model") orelse return error.BadRow) {
            .string => |s| s,
            else => return error.BadRow,
        };
        if (model.len == 0 or model.len > MODEL_ID_MAX) return error.BadRow;
        try addTo(gpa, out, model, .{
            .requests = try count(o, "requests"),
            .prompt = try count(o, "promptTokens"),
            .cached = try count(o, "cachedTokens"),
            .completion = try count(o, "completionTokens"),
            .cost = switch (o.get("cost") orelse std.json.Value{ .integer = 0 }) {
                .integer => |v| if (v >= 0 and v <= COST_MAX) @floatFromInt(v) else return error.BadRow,
                .float => |v| if (v >= 0 and v <= COST_MAX) v else return error.BadRow,
                else => return error.BadRow,
            },
        });
    }
    return since;
}

/// Past these a row is not a real tally (a hostile peer's, or a damaged file): `inf` would break the JSON.
const COST_MAX = 1e9;
const COUNT_MAX = 1_000_000_000_000_000;

fn count(o: std.json.ObjectMap, name: []const u8) !u64 {
    return switch (o.get(name) orelse return 0) {
        .integer => |v| if (v >= 0 and v <= COUNT_MAX) @intCast(v) else error.BadRow,
        else => error.BadRow,
    };
}

const Row = struct {
    model: []const u8,
    label: ?[]const u8,
    priced: bool,
    basis: ?[]const u8,
    provider: ?[]const u8,
    apiModel: ?[]const u8,
    source: ?[]const u8,
    note: ?[]const u8,
    requests: u64,
    promptTokens: u64,
    cachedTokens: u64,
    completionTokens: u64,
    cost: f64,
};

const Totals = struct {
    requests: u64 = 0,
    promptTokens: u64 = 0,
    cachedTokens: u64 = 0,
    completionTokens: u64 = 0,
    cost: f64 = 0,
    unpricedRequests: u64 = 0,
};

extern "c" fn gethostuuid(id: *[16]u8, wait: *const std.c.timespec) c_int;

/// This machine and `path`; a ledger with no file is its own.
fn tallyId(io: std.Io, path: []const u8) u64 {
    var h = std.hash.Wyhash.init(0);
    if (path.len == 0) {
        var r: [8]u8 = undefined;
        io.random(&r);
        h.update(&r);
    }
    var host: [16]u8 = @splat(0);
    if (comptime @import("builtin").os.tag == .macos) {
        _ = gethostuuid(&host, &.{ .sec = 1, .nsec = 0 });
    } else if (comptime @import("builtin").os.tag != .windows) {
        var buf: [std.posix.HOST_NAME_MAX]u8 = undefined;
        h.update(std.posix.gethostname(&buf) catch "");
    }
    h.update(&host);
    h.update(path);
    return h.final();
}

/// True when `bytes` is a usage report this server can read (a `/v1/usage` body or the file).
pub fn validReport(gpa: std.mem.Allocator, bytes: []const u8) bool {
    var t: Table = .empty;
    defer freeTable(gpa, &t);
    _ = parseInto(gpa, bytes, &t) catch return false;
    return true;
}

/// More rows than any one server's tally holds: a peer's report past this is refused.
pub const ROWS_MAX = 1024;

pub const Normalized = struct {
    body: []u8,
    /// Its `tally`, hex, up to 32 characters; a slice of `body`.
    tally: ?[]const u8,
};

/// A report as this server renders it: rows re-read (labels from `book`), totals recomputed, its `since` and `tally`
/// kept, anything else dropped. Null when it does not read or holds more than `ROWS_MAX` rows.
pub fn normalize(gpa: std.mem.Allocator, book: *const prices.Book, bytes: []const u8, now_ms: i64) !?Normalized {
    var t: Table = .empty;
    defer freeTable(gpa, &t);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch |err| return if (err == error.OutOfMemory) err else null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    if (parsed.value.object.get("models")) |m| if (m == .array and m.array.items.len > ROWS_MAX) return null;
    const since = parseInto(gpa, bytes, &t) catch |err| return if (err == error.OutOfMemory) err else null;
    const tally: ?[]const u8 = switch (parsed.value.object.get("tally") orelse .null) {
        .string => |x| if (x.len > 0 and x.len <= 32 and for (x) |c| {
            if (!std.ascii.isHex(c)) break false;
        } else true) x else null,
        else => null,
    };
    const body = try renderTable(gpa, book, &t, since.get(), now_ms, tally);
    // The rendered tally is the same hex string, found again in the body this returns.
    const at = if (tally) |x| std.mem.indexOf(u8, body, x) else null;
    return .{ .body = body, .tally = if (at) |i| body[i .. i + tally.?.len] else null };
}

/// One report summing `reports`, a row per price-book entry (a model with none keeps its own id), costs as each
/// server counted them. A report that does not read is left out; callers check `validReport` first.
pub fn combine(gpa: std.mem.Allocator, book: *const prices.Book, reports: []const []const u8, now_ms: i64) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var sum: Table = .empty;
    // The first model id seen for each price key names its row.
    var names: std.StringHashMapUnmanaged([]const u8) = .empty;
    for (reports) |bytes| {
        var t: Table = .empty;
        _ = parseInto(a, bytes, &t) catch continue;
        for (t.keys(), t.values()) |model, c| {
            const key = if (book.lookup(model)) |e| e.key else model;
            const name = try names.getOrPut(a, key);
            if (!name.found_existing) name.value_ptr.* = model;
            try addTo(a, &sum, name.value_ptr.*, c);
        }
    }
    return renderTable(gpa, book, &sum, null, now_ms, null);
}

/// Rows by cost, then requests, then id. Labels come from the book as it is now; costs from when each request ran.
fn renderTable(gpa: std.mem.Allocator, book: *const prices.Book, t: *const Table, since: ?[]const u8, now_ms: i64, tally: ?[]const u8) ![]u8 {
    const rows = try gpa.alloc(Row, t.count());
    defer gpa.free(rows);
    var totals: Totals = .{};
    for (t.keys(), t.values(), rows) |k, v, *r| {
        const e = book.lookup(k);
        r.* = .{
            .model = k,
            .label = if (e) |x| x.label else null,
            .priced = e != null,
            .basis = if (e) |x| x.basis else null,
            .provider = if (e) |x| x.provider else null,
            .apiModel = if (e) |x| x.apiModel else null,
            .source = if (e) |x| x.source else null,
            .note = if (e) |x| (if (x.note.len > 0) x.note else null) else null,
            .requests = v.requests,
            .promptTokens = v.prompt,
            .cachedTokens = v.cached,
            .completionTokens = v.completion,
            .cost = v.cost,
        };
        totals.requests +|= v.requests;
        totals.promptTokens +|= v.prompt;
        totals.cachedTokens +|= v.cached;
        totals.completionTokens +|= v.completion;
        totals.cost = @min(totals.cost + v.cost, std.math.floatMax(f64));
        if (e == null) totals.unpricedRequests +|= v.requests;
    }
    std.mem.sort(Row, rows, {}, struct {
        fn lt(_: void, a: Row, b: Row) bool {
            if (a.cost != b.cost) return a.cost > b.cost;
            if (a.requests != b.requests) return a.requests > b.requests;
            return std.mem.lessThan(u8, a.model, b.model);
        }
    }.lt);
    var updated: [32]u8 = undefined;
    return std.json.Stringify.valueAlloc(gpa, .{
        .version = @as(u32, 1),
        .tally = tally,
        .since = since,
        .updated = formatIso8601(&updated, now_ms),
        .currency = book.currency,
        .unit = book.unit,
        .checked = book.checked,
        .models = rows,
        .totals = totals,
    }, .{ .whitespace = .indent_2 });
}

const fixture_book =
    \\{"version":1,"checked":"2000-01-02","currency":"USD","unit":"per 1M tokens","models":[
    \\ {"key":"acme-7b","label":"Acme 7B","match":["acme-7b"],"provider":"Acme","apiModel":"acme-api","source":"https://acme.test","basis":"official","note":"a note",
    \\  "tiers":[{"promptTokensUpTo":1000,"input":1.0,"cachedInput":0.5,"output":2.0},{"input":10.0,"cachedInput":null,"output":20.0}]}]}
;

fn fixtureBook() !prices.Parsed {
    return prices.parse(testing.allocator, fixture_book);
}

fn renderParsed(l: *Ledger) !std.json.Parsed(std.json.Value) {
    const body = try l.render(testing.allocator);
    defer testing.allocator.free(body);
    return std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
}

fn rowOf(v: std.json.Value, model: []const u8) ?std.json.ObjectMap {
    for (v.object.get("models").?.array.items) |r| if (std.mem.eql(u8, r.object.get("model").?.string, model)) return r.object;
    return null;
}

fn tmpPath(tmp: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const dir = root[0..try tmp.dir.realPath(testing.io, &root)];
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ dir, FILE_NAME });
}

test "usage ledger: a request adds its split and its own tier's price; unpriced models count at no cost" {
    const book = try fixtureBook();
    defer book.deinit();
    var l = Ledger.init(testing.allocator, testing.io, &book.value, "");
    defer l.deinit();
    l.record("org/acme-7b-4bit", 1000, 400, 50); // tier 1: 600*1 + 400*0.5 + 50*2
    l.record("org/acme-7b-4bit", 2000, 0, 10); // tier 2: 2000*10 + 10*20
    l.record("org/acme-7b-4bit", 0, 0, 0); // never prefilled: not a request
    l.record("local-only", 10, 50, 5); // cached clamps to the prompt
    const p = try renderParsed(&l);
    defer p.deinit();
    const acme = rowOf(p.value, "org/acme-7b-4bit").?;
    try testing.expectEqual(@as(i64, 2), acme.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 2600), acme.get("promptTokens").?.integer);
    try testing.expectEqual(@as(i64, 400), acme.get("cachedTokens").?.integer);
    try testing.expectEqual(@as(i64, 60), acme.get("completionTokens").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 21100) / 1e6, acme.get("cost").?.float, 1e-12);
    try testing.expectEqualStrings("Acme 7B", acme.get("label").?.string);
    try testing.expectEqualStrings("a note", acme.get("note").?.string);
    const local = rowOf(p.value, "local-only").?;
    try testing.expect(!local.get("priced").?.bool);
    try testing.expect(local.get("label").? == .null);
    try testing.expectEqual(@as(i64, 0), local.get("promptTokens").?.integer);
    try testing.expectEqual(@as(i64, 10), local.get("cachedTokens").?.integer);
    const totals = p.value.object.get("totals").?.object;
    try testing.expectEqual(@as(i64, 3), totals.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 1), totals.get("unpricedRequests").?.integer);
    try testing.expect(p.value.object.get("since").? == .string);
    // The priced row sorts first.
    try testing.expectEqualStrings("org/acme-7b-4bit", p.value.object.get("models").?.array.items[0].object.get("model").?.string);
}

test "usage ledger: counts survive a restart through the file, and two ledgers on one file add up" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);

    var a = Ledger.init(testing.allocator, testing.io, &book.value, path);
    var b = Ledger.init(testing.allocator, testing.io, &book.value, path);
    a.record("acme-7b", 100, 0, 1);
    a.flush();
    b.record("acme-7b", 100, 0, 1);
    b.flush();
    a.flush(); // nothing pending: no write, nothing lost
    a.deinit();
    b.deinit();

    var c = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer c.deinit();
    const p = try renderParsed(&c);
    defer p.deinit();
    const row = rowOf(p.value, "acme-7b").?;
    try testing.expectEqual(@as(i64, 2), row.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 200), row.get("promptTokens").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 204) / 1e6, row.get("cost").?.float, 1e-12);
    try testing.expect(p.value.object.get("since").? == .string);
}

test "usage ledger: an unreadable file is moved aside and counting starts fresh" {
    const book = try fixtureBook();
    defer book.deinit();
    for ([_][]const u8{ "{not json", "[1,2]", "{\"version\":0,\"models\":[]}", "{\"version\":1,\"models\":[{\"model\":\"m\",\"requests\":-1}]}" }) |bad| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try tmpPath(&tmp, &pbuf);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = FILE_NAME, .data = bad });
        var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
        defer l.deinit();
        try testing.expectEqual(@as(usize, 0), l.base.count());
        try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, FILE_NAME, .{}));
        var it = try tmp.dir.openDir(testing.io, ".", .{ .iterate = true });
        defer it.close(testing.io);
        var walker = it.iterate();
        var aside: ?[]const u8 = null;
        var name_buf: [256]u8 = undefined;
        while (try walker.next(testing.io)) |e| if (std.mem.startsWith(u8, e.name, FILE_NAME ++ ".bad-")) {
            @memcpy(name_buf[0..e.name.len], e.name);
            aside = name_buf[0..e.name.len];
        };
        const kept = try tmp.dir.readFileAlloc(testing.io, aside.?, testing.allocator, .unlimited);
        defer testing.allocator.free(kept);
        try testing.expectEqualStrings(bad, kept);
        l.record("acme-7b", 10, 0, 0);
        l.flush();
        const p = try renderParsed(&l);
        defer p.deinit();
        try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    }
}

test "usage ledger: reset zeroes memory and file; a later count starts a new since" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    l.record("acme-7b", 10, 0, 0);
    l.flush();
    l.record("acme-7b", 10, 0, 0);
    try l.reset();
    {
        const p = try renderParsed(&l);
        defer p.deinit();
        try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
        try testing.expect(p.value.object.get("since").? == .null);
    }
    var again = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer again.deinit();
    try testing.expectEqual(@as(usize, 0), again.base.count());
}

test "usage ledger: concurrent records and flushes lose nothing" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    const per_thread = 500;
    const Worker = struct {
        fn run(ledger: *Ledger, model: []const u8) void {
            for (0..per_thread) |i| {
                ledger.record(model, 3, 1, 2);
                if (i % 100 == 0) ledger.flush();
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    const models = [_][]const u8{ "acme-7b", "acme-7b", "local-a", "local-b" };
    for (&threads, models) |*t, m| t.* = try std.Thread.spawn(.{}, Worker.run, .{ &l, m });
    for (threads) |t| t.join();
    l.flush();
    var fresh = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer fresh.deinit();
    const p = try renderParsed(&fresh);
    defer p.deinit();
    try testing.expectEqual(@as(i64, 2 * per_thread), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 2 * per_thread * 2), rowOf(p.value, "acme-7b").?.get("promptTokens").?.integer);
    try testing.expectEqual(@as(i64, per_thread), rowOf(p.value, "local-b").?.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 4 * per_thread), p.value.object.get("totals").?.object.get("requests").?.integer);
}

test "usage ledger: a newer server's file is never moved or written; counts stay in memory and reset clears them" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    const newer = "{\"version\":2,\"models\":[{\"model\":\"x\"}]}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = FILE_NAME, .data = newer });
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    for (0..3) |_| {
        l.record("acme-7b", 10, 0, 0);
        l.flush();
    }
    {
        const p = try renderParsed(&l);
        defer p.deinit();
        try testing.expectEqual(@as(i64, 3), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    }
    try l.reset();
    const p = try renderParsed(&l);
    defer p.deinit();
    try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
    const kept = try tmp.dir.readFileAlloc(testing.io, FILE_NAME, testing.allocator, .unlimited);
    defer testing.allocator.free(kept);
    try testing.expectEqualStrings(newer, kept);
    var it = try tmp.dir.openDir(testing.io, ".", .{ .iterate = true });
    defer it.close(testing.io);
    var walker = it.iterate();
    while (try walker.next(testing.io)) |e| try testing.expect(!std.mem.startsWith(u8, e.name, FILE_NAME ++ ".bad-"));
}

test "usage ledger: an idle ledger takes in another server's flush and its reset" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var a = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer a.deinit();
    var b = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer b.deinit();
    a.record("acme-7b", 10, 0, 0);
    a.flush();
    b.flush();
    {
        const p = try renderParsed(&b);
        defer p.deinit();
        try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    }
    try a.reset();
    b.flush();
    {
        const p = try renderParsed(&b);
        defer p.deinit();
        try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
    }
    // Counted before another server's reset, written after it: the file still says since when.
    a.record("acme-7b", 10, 0, 0);
    a.flush();
    b.flush();
    b.record("acme-7b", 10, 0, 0);
    try a.reset();
    b.flush();
    var c = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer c.deinit();
    const p = try renderParsed(&c);
    defer p.deinit();
    try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    try testing.expect(p.value.object.get("since").? == .string);
}

test "usage ledger: a home it cannot write keeps the counts for later" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "home", .data = "a file, not a folder" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const file = try tmpPath(&tmp, &pbuf);
    var hbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&hbuf, "{s}/home/{s}", .{ std.fs.path.dirname(file).?, FILE_NAME });
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    l.record("acme-7b", 10, 0, 0);
    l.flush();
    l.flush();
    try testing.expect(l.failing);
    {
        const p = try renderParsed(&l);
        defer p.deinit();
        try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
    }
    // A reset still clears what this server shows.
    try l.reset();
    const p = try renderParsed(&l);
    defer p.deinit();
    try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
}

test "usage ledger: a file it cannot read for now stays where it is, and the counts wait" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    // A read error that says nothing about the content (here: the name is a directory).
    try tmp.dir.createDirPath(testing.io, FILE_NAME);
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    l.record("acme-7b", 10, 0, 0);
    l.flush();
    try testing.expect(l.failing);
    var d = try tmp.dir.openDir(testing.io, FILE_NAME, .{});
    d.close(testing.io);
    var it = try tmp.dir.openDir(testing.io, ".", .{ .iterate = true });
    defer it.close(testing.io);
    var walker = it.iterate();
    while (try walker.next(testing.io)) |e| try testing.expect(!std.mem.startsWith(u8, e.name, FILE_NAME ++ ".bad-"));
    const p = try renderParsed(&l);
    defer p.deinit();
    try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
}

test "usage ledger: a lock held elsewhere fails the flush after a bounded wait and keeps the counts" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    l.record("acme-7b", 10, 0, 0);
    {
        const held = try tmp.dir.createFile(testing.io, FILE_NAME ++ ".lock", .{ .lock = .exclusive, .truncate = false });
        defer held.close(testing.io);
        l.flush();
        try testing.expect(l.failing);
        try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, FILE_NAME, .{}));
    }
    l.flush();
    try testing.expect(!l.failing);
    var again = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer again.deinit();
    const p = try renderParsed(&again);
    defer p.deinit();
    try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
}

test "usage ledger: a reset it could not write is still owed: the old tally never comes back" {
    const book = try fixtureBook();
    defer book.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var l = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer l.deinit();
    l.record("acme-7b", 10, 0, 0);
    l.flush();
    {
        const held = try tmp.dir.createFile(testing.io, FILE_NAME ++ ".lock", .{ .lock = .exclusive, .truncate = false });
        defer held.close(testing.io);
        try l.reset();
        const p = try renderParsed(&l);
        defer p.deinit();
        try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
    }
    l.flush(); // idle: must not read the old tally back in
    {
        var zeroed = Ledger.init(testing.allocator, testing.io, &book.value, path);
        defer zeroed.deinit();
        const p = try renderParsed(&zeroed);
        defer p.deinit();
        try testing.expectEqual(@as(usize, 0), p.value.object.get("models").?.array.items.len);
        try testing.expect(p.value.object.get("since").? == .null);
    }
    l.record("acme-7b", 10, 0, 0);
    l.flush();
    var fresh = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer fresh.deinit();
    const p = try renderParsed(&fresh);
    defer p.deinit();
    try testing.expectEqual(@as(i64, 1), rowOf(p.value, "acme-7b").?.get("requests").?.integer);
}

test "usage ledger: reports from several servers sum per price, a model with no price by its own id" {
    var book = try fixtureBook();
    defer book.deinit();
    const a =
        \\{"version":1,"since":null,"models":[{"model":"org/acme-7b-4bit","requests":2,"promptTokens":10,"cachedTokens":5,"completionTokens":3,"cost":0.5},
        \\ {"model":"local-only","requests":1,"promptTokens":1,"cachedTokens":0,"completionTokens":1,"cost":0}]}
    ;
    const b =
        \\{"version":1,"since":"2026-01-01T00:00:00Z","updated":"x","models":[{"model":"acme-7b","label":"old label","requests":3,"promptTokens":1,"cachedTokens":0,"completionTokens":7,"cost":0.25},
        \\ {"model":"Local-Only","requests":4,"promptTokens":0,"cachedTokens":0,"completionTokens":0,"cost":0}]}
    ;
    try testing.expect(validReport(testing.allocator, a));
    try testing.expect(!validReport(testing.allocator, "{\"version\":1,\"models\":[{\"model\":\"x\",\"requests\":-1}]}"));
    try testing.expect(!validReport(testing.allocator, "<html>"));
    const body = try combine(testing.allocator, &book.value, &.{ a, b }, 0);
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    const rows = p.value.object.get("models").?.array.items;
    try testing.expectEqual(@as(usize, 3), rows.len);
    const acme = rows[0].object;
    try testing.expectEqualStrings("Acme 7B", acme.get("label").?.string);
    try testing.expectEqual(@as(i64, 5), acme.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 10), acme.get("completionTokens").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 0.75), acme.get("cost").?.float, 1e-12);
    const totals = p.value.object.get("totals").?.object;
    try testing.expectEqual(@as(i64, 10), totals.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 5), totals.get("unpricedRequests").?.integer);
}

test "usage ledger: servers sharing one file name the same tally; another file, or none, names its own" {
    var book = try fixtureBook();
    defer book.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try tmpPath(&tmp, &pbuf);
    var a = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer a.deinit();
    var b = Ledger.init(testing.allocator, testing.io, &book.value, path);
    defer b.deinit();
    var m1 = Ledger.init(testing.allocator, testing.io, &book.value, "");
    defer m1.deinit();
    var m2 = Ledger.init(testing.allocator, testing.io, &book.value, "");
    defer m2.deinit();
    var names: [4][]const u8 = undefined;
    var parsed: [4]std.json.Parsed(std.json.Value) = undefined;
    for ([_]*Ledger{ &a, &b, &m1, &m2 }, 0..) |l, i| {
        parsed[i] = try renderParsed(l);
        names[i] = parsed[i].value.object.get("tally").?.string;
    }
    defer for (parsed) |p| p.deinit();
    try testing.expectEqualStrings(names[0], names[1]);
    try testing.expect(!std.mem.eql(u8, names[0], names[2]));
    try testing.expect(!std.mem.eql(u8, names[2], names[3]));
}

test "usage ledger: a view for a LAN peer keeps only the rows it is shown, totals included" {
    var book = try fixtureBook();
    defer book.deinit();
    var l = Ledger.init(testing.allocator, testing.io, &book.value, "");
    defer l.deinit();
    l.record("acme-7b", 10, 0, 1);
    l.record("private-model", 20, 0, 2);
    const OnlyAcme = struct {
        pub fn allows(_: @This(), id: []const u8) bool {
            return std.mem.eql(u8, id, "acme-7b");
        }
    };
    const body = try l.renderKept(testing.allocator, OnlyAcme{});
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    try testing.expectEqual(@as(usize, 1), p.value.object.get("models").?.array.items.len);
    try testing.expect(rowOf(p.value, "private-model") == null);
    try testing.expectEqual(@as(i64, 1), p.value.object.get("totals").?.object.get("requests").?.integer);
}

test "usage ledger: a cost or count past any real tally is refused, and sums stay finite JSON" {
    var book = try fixtureBook();
    defer book.deinit();
    const huge = "{\"version\":1,\"models\":[{\"model\":\"x\",\"requests\":1,\"cost\":1e308}]}";
    try testing.expect(!validReport(testing.allocator, huge));
    try testing.expect(!validReport(testing.allocator, "{\"version\":1,\"models\":[{\"model\":\"x\",\"requests\":1,\"promptTokens\":9000000000000000000}]}"));
    const big = "{\"version\":1,\"models\":[{\"model\":\"x\",\"requests\":1,\"cost\":1e9}]}";
    try testing.expect(validReport(testing.allocator, big));
    const body = try combine(testing.allocator, &book.value, &.{ huge, huge, big, big }, 0);
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    const cost = p.value.object.get("totals").?.object.get("cost").?;
    try testing.expectApproxEqAbs(@as(f64, 2e9), if (cost == .float) cost.float else @as(f64, @floatFromInt(cost.integer)), 1);
}

test "usage ledger: a report past 1024 rows is refused, and repeated rows sum to a report that reads again" {
    var book = try fixtureBook();
    defer book.deinit();
    var many: std.ArrayList(u8) = .empty;
    defer many.deinit(testing.allocator);
    try many.appendSlice(testing.allocator, "{\"version\":1,\"models\":[");
    for (0..1025) |i| try many.print(testing.allocator, "{s}{{\"model\":\"m{d}\",\"requests\":1}}", .{ if (i > 0) "," else "", i });
    try many.appendSlice(testing.allocator, "]}");
    try testing.expect(try normalize(testing.allocator, &book.value, many.items, 0) == null);

    const dup = "{\"version\":1,\"models\":[{\"model\":\"x\",\"requests\":1000000000000000},{\"model\":\"x\",\"requests\":1000000000000000}]}";
    const n = (try normalize(testing.allocator, &book.value, dup, 0)).?;
    defer testing.allocator.free(n.body);
    try testing.expect(validReport(testing.allocator, n.body));
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, n.body, .{});
    defer p.deinit();
    try testing.expectEqual(@as(i64, COUNT_MAX), p.value.object.get("totals").?.object.get("requests").?.integer);
}
