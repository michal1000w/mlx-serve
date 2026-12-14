//! Lifetime token counts per served model and what the official API would have charged for them, persisted to
//! `~/.mlx-serve/usage.json`. A request counts once its prompt was prefilled, however it ended (finished,
//! cancelled, failed): those tokens were processed. Its price is fixed when it is counted, at the tier its own prompt
//! falls in. The file is the body `GET /v1/usage` answers, so the app reads it the same way while the server is down.
//!
//! Counts land in `pending` under `mutex`; `flush` merges them into the file under an advisory lock on
//! `usage.json.lock`, so two servers sharing a home add up instead of overwriting each other.

const std = @import("std");
const prices = @import("prices.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const formatIso8601 = @import("../api/ollama/translate.zig").formatIso8601;
const testing = std.testing;

pub const FILE_NAME = "usage.json";
const FILE_LIMIT: usize = 16 << 20;
const MODEL_ID_MAX: usize = 512;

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
        self.requests +|= o.requests;
        self.prompt +|= o.prompt;
        self.cached +|= o.cached;
        self.completion +|= o.completion;
        self.cost += o.cost;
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
    /// One writer at a time in this process; the lock file orders processes.
    write_mutex: std.Io.Mutex = .init,

    /// Reads the file; one that is unreadable or from a newer server is moved aside and counting starts fresh.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, book: *const prices.Book, path: []const u8) Ledger {
        var self: Ledger = .{ .gpa = gpa, .io = io, .book = book, .path = path };
        if (path.len > 0) self.base_since = readOrMoveAside(gpa, io, path, &self.base);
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
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var merged: Table = .empty;
        self.mutex.lockUncancelable(self.io);
        const since = if (self.base_since.len > 0) self.base_since else self.pending_since;
        const copied = copyInto(a, &merged, &self.base) and copyInto(a, &merged, &self.pending);
        self.mutex.unlock(self.io);
        if (!copied) return error.OutOfMemory;
        return renderTable(gpa, self.book, &merged, since.get(), io_util.nowMs(self.io));
    }

    /// Writes what was counted since the last write. A failed write keeps the counts for the next one.
    pub fn flush(self: *Ledger) void {
        self.persist(false) catch |err| log.warn("[usage] could not write {s}: {s}\n", .{ self.path, @errorName(err) });
    }

    /// Zeroes every count, on disk too.
    pub fn reset(self: *Ledger) !void {
        if (self.path.len == 0) {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            freeTable(self.gpa, &self.base);
            freeTable(self.gpa, &self.pending);
            self.base_since = .{};
            self.pending_since = .{};
            return;
        }
        try self.persist(true);
    }

    fn persist(self: *Ledger, reset_all: bool) !void {
        if (self.path.len == 0) return;
        self.write_mutex.lockUncancelable(self.io);
        defer self.write_mutex.unlock(self.io);

        self.mutex.lockUncancelable(self.io);
        var taken = self.pending;
        const taken_since = self.pending_since;
        self.pending = .empty;
        self.pending_since = .{};
        self.mutex.unlock(self.io);
        defer freeTable(self.gpa, &taken);
        if (taken.count() == 0 and !reset_all) return;
        errdefer self.giveBack(&taken, taken_since);

        var disk: Table = .empty;
        errdefer freeTable(self.gpa, &disk);
        var since: Stamp = .{};
        {
            const dir = std.fs.path.dirname(self.path) orelse ".";
            try std.Io.Dir.cwd().createDirPath(self.io, dir);
            var lock_path: std.ArrayList(u8) = .empty;
            defer lock_path.deinit(self.gpa);
            try lock_path.print(self.gpa, "{s}.lock", .{self.path});
            const lock = try std.Io.Dir.cwd().createFile(self.io, lock_path.items, .{ .lock = .exclusive, .truncate = false });
            defer lock.close(self.io);

            if (!reset_all) {
                since = readOrMoveAside(self.gpa, self.io, self.path, &disk);
                for (taken.keys(), taken.values()) |k, v| try addTo(self.gpa, &disk, k, v);
                if (since.len == 0) since = taken_since;
            }
            const body = try renderTable(self.gpa, self.book, &disk, since.get(), io_util.nowMs(self.io));
            defer self.gpa.free(body);
            try writeAtomic(self.io, self.gpa, self.path, body);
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

/// Fills `out` from the file at `path` and returns its `since`. A missing file is empty; any other failure to read
/// it renames it `<path>.bad-<unix seconds>` so the counts it held stay on disk for a person to look at.
fn readOrMoveAside(gpa: std.mem.Allocator, io: std.Io, path: []const u8, out: *Table) Stamp {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(FILE_LIMIT)) catch |err| switch (err) {
        error.FileNotFound => return .{},
        else => return moveAside(gpa, io, path, out, @errorName(err)),
    };
    defer gpa.free(bytes);
    return parseInto(gpa, bytes, out) catch |err| moveAside(gpa, io, path, out, @errorName(err));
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
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.NotJson;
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
                .integer => |v| if (v >= 0) @floatFromInt(v) else return error.BadRow,
                .float => |v| if (std.math.isFinite(v) and v >= 0) v else return error.BadRow,
                else => return error.BadRow,
            },
        });
    }
    return since;
}

fn count(o: std.json.ObjectMap, name: []const u8) !u64 {
    return switch (o.get(name) orelse return 0) {
        .integer => |v| if (v >= 0) @intCast(v) else error.BadRow,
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

/// Rows by cost, then requests, then id. Labels come from the book as it is now; costs from when each request ran.
fn renderTable(gpa: std.mem.Allocator, book: *const prices.Book, t: *const Table, since: ?[]const u8, now_ms: i64) ![]u8 {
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
        totals.cost += v.cost;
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

test "usage ledger: an unreadable or newer file is moved aside and counting starts fresh" {
    const book = try fixtureBook();
    defer book.deinit();
    for ([_][]const u8{ "{not json", "[1,2]", "{\"version\":2,\"models\":[]}", "{\"version\":1,\"models\":[{\"model\":\"m\",\"requests\":-1}]}" }) |bad| {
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
