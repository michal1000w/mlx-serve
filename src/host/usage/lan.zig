//! `GET /v1/usage/lan`: this server's usage beside each LAN peer's, and their sum. A request is counted only on the
//! Mac that ran it (a tunneled one by the peer, never by the caller), so the reports add up without overlap.

const std = @import("std");
const lan = @import("../lan/lan.zig");
const ledger = @import("ledger.zig");
const prices = @import("prices.zig");
const crt = @import("../../sdk/util/crt.zig");

/// Each peer's whole answer, connect included; peers are asked at once, so this bounds the route.
pub const PEER_BUDGET_MS: i64 = 2500;
/// A real report of `ledger.ROWS_MAX` rows is well under this; it bounds what up to `MAX_PEERS` peers can make us hold.
const REPLY_MAX = 256 * 1024;
const MAX_PEERS = 32;

pub const Target = struct { name: []const u8, remote: lan.Remote, key: ?[]const u8 = null };

/// A peer's `/v1/usage` body (owned), or why there is none.
pub const Outcome = union(enum) {
    report: ledger.Normalized,
    unavailable: []const u8,

    pub fn deinit(o: Outcome, alloc: std.mem.Allocator) void {
        if (o == .report) alloc.free(o.report.body);
    }
};

/// Only the peer's own tally: asking its `/v1/usage/lan` would recount every Mac it can see.
/// The report is re-rendered from its rows (`ledger.normalize`): nothing a peer adds reaches the client.
pub fn fetchOne(alloc: std.mem.Allocator, book: *const prices.Book, t: Target, budget_ms: i64, now_ms: i64) Outcome {
    const reply = lan.get(alloc, t.remote, "/v1/usage", t.key, budget_ms, REPLY_MAX) catch |err| return .{ .unavailable = switch (err) {
        error.Timeout => "timed out",
        error.PeerUnreachable => "unreachable",
        error.BadReply => "unreadable reply",
        error.OutOfMemory => "out of memory",
    } };
    defer reply.deinit(alloc);
    switch (reply.status) {
        200 => {},
        401 => return .{ .unavailable = if (t.key == null) "needs its API key" else "refused this Mac's key" },
        // A peer from before the LAN could read usage denies the route or does not know it.
        403, 404 => return .{ .unavailable = "runs an mlx-serve without shared usage" },
        else => return .{ .unavailable = "unreadable reply" },
    }
    const body = ledger.normalize(alloc, book, reply.body, now_ms) catch return .{ .unavailable = "out of memory" };
    return .{ .report = body orelse return .{ .unavailable = "unreadable reply" } };
}

/// Every target at once, each within `budget_ms`; one outcome per target, in order.
pub fn fetchAll(alloc: std.mem.Allocator, book: *const prices.Book, targets: []const Target, budget_ms: i64, now_ms: i64) ![]Outcome {
    const out = try alloc.alloc(Outcome, targets.len);
    const Job = struct {
        fn run(a: std.mem.Allocator, b: *const prices.Book, t: Target, budget: i64, now: i64, slot: *Outcome) void {
            slot.* = fetchOne(a, b, t, budget, now);
        }
    };
    const threads = try alloc.alloc(?std.Thread, targets.len);
    defer alloc.free(threads);
    for (targets, out, threads) |t, *slot, *th| {
        th.* = std.Thread.spawn(.{}, Job.run, .{ alloc, book, t, budget_ms, now_ms, slot }) catch null;
        if (th.* == null) slot.* = fetchOne(alloc, book, t, budget_ms, now_ms);
    }
    for (threads) |th| if (th) |x| x.join();
    return out;
}

pub const Server = struct {
    name: []const u8,
    /// `a.b.c.d:port`; null for this server.
    address: ?[]const u8 = null,
    self: bool = false,
    /// The machine it runs on: null for this one (itself, loopback or one of its own addresses).
    host: ?[]const u8 = null,
    report: ?[]const u8 = null,
    /// The report's usage file, as checked when it was read.
    tally: ?[]const u8 = null,
    unavailable: ?[]const u8 = null,
};

/// `{"servers":[…],"combined":<report>,"unavailable":N}`: each server's report as it sent it, and the sum of those
/// that answered.
pub fn render(gpa: std.mem.Allocator, book: *const prices.Book, servers: []const Server, now_ms: i64) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var reports: std.ArrayList([]const u8) = .empty;
    var missing: u32 = 0;
    // Servers that share one usage file report the same tally: the first one counts it.
    const same = try a.alloc(?[]const u8, servers.len);
    var tallies: std.StringHashMapUnmanaged([]const u8) = .empty;
    for (servers, same) |s, *dup| {
        dup.* = null;
        const r = s.report orelse {
            missing += 1;
            continue;
        };
        if (s.tally) |t| {
            // A tally names a usage file on one machine: only a server on that same machine can repeat it.
            const seen = try tallies.getOrPut(a, try std.fmt.allocPrint(a, "{s}@{s}", .{ t, s.host orelse "" }));
            if (seen.found_existing) {
                dup.* = seen.value_ptr.*;
                continue;
            }
            seen.value_ptr.* = s.name;
        }
        try reports.append(a, r);
    }
    const combined = try ledger.combine(gpa, book, reports.items, now_ms);
    defer gpa.free(combined);

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"servers\":[");
    for (servers, same, 0..) |s, dup, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"name\":{f},\"address\":{f},\"self\":{s},\"report\":{s},\"unavailable\":{f},\"sameTallyAs\":{f}}}", .{
            std.json.fmt(s.name, .{}),        std.json.fmt(s.address, .{}), if (s.self) "true" else "false", s.report orelse "null",
            std.json.fmt(s.unavailable, .{}), std.json.fmt(dup, .{}),
        });
    }
    try w.print("],\"combined\":{s},\"unavailable\":{d}}}", .{ combined, missing });
    return out.toOwnedSlice();
}

const IfAddrs = extern struct {
    next: ?*IfAddrs,
    name: [*:0]const u8,
    flags: c_uint,
    addr: ?*const std.posix.sockaddr,
    netmask: ?*const std.posix.sockaddr,
    dstaddr: ?*const std.posix.sockaddr,
    data: ?*anyopaque,
};
extern "c" fn getifaddrs(out: *?*IfAddrs) c_int;
extern "c" fn freeifaddrs(list: ?*IfAddrs) void;

/// This machine's IPv4 addresses, to know a peer found on one of them is this Mac.
fn ownAddresses(a: std.mem.Allocator) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    if (comptime @import("builtin").os.tag == .windows) return out.items;
    var list: ?*IfAddrs = null;
    if (getifaddrs(&list) != 0) return out.items;
    defer freeifaddrs(list);
    var it = list;
    while (it) |ifa| : (it = ifa.next) {
        const sa = ifa.addr orelse continue;
        if (sa.family != std.posix.AF.INET) continue;
        const in: *const std.posix.sockaddr.in = @ptrCast(@alignCast(sa));
        try out.append(a, in.addr);
    }
    return out.items;
}

/// The whole answer: `own` (this server's report) first, then every peer discovery knows.
pub fn gather(alloc: std.mem.Allocator, book: *const prices.Book, own: []const u8, own_tally: []const u8, own_name: []const u8, l: ?*lan.Lan, now_ms: i64) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var servers: std.ArrayList(Server) = .empty;
    try servers.append(a, .{ .name = own_name, .self = true, .report = own, .tally = own_tally });
    if (l) |x| if (x.discover) {
        const peers = try x.peerAddrs(a);
        const targets = try a.alloc(Target, @min(peers.len, MAX_PEERS));
        for (targets, peers[0..targets.len]) |*t, p| t.* = .{ .name = p.name, .remote = p.remote, .key = x.peerKey(a, p.name) };
        const outcomes = try fetchAll(a, book, targets, PEER_BUDGET_MS, now_ms);
        const own_ips = try ownAddresses(a);
        for (targets, outcomes) |t, o| {
            const ip = t.remote.ip4;
            try servers.append(a, .{
                .name = t.name,
                .address = try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}:{d}", .{ ip[0], ip[1], ip[2], ip[3], t.remote.port }),
                .host = if (ip[0] == 127 or std.mem.indexOfScalar(u32, own_ips, @bitCast(ip)) != null) null else try std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ ip[0], ip[1], ip[2], ip[3] }),
                .report = if (o == .report) o.report.body else null,
                .tally = if (o == .report) o.report.tally else null,
                .unavailable = if (o == .unavailable) o.unavailable else null,
            });
        }
    };
    return render(alloc, book, servers.items, now_ms);
}

const testing = std.testing;

const fixture_book =
    \\{"version":1,"checked":"2000-01-02","currency":"USD","unit":"per 1M tokens","models":[
    \\ {"key":"acme-7b","label":"Acme 7B","match":["acme-7b"],"provider":"Acme","apiModel":"acme-api","source":"https://acme.test","basis":"official",
    \\  "tiers":[{"input":1.0,"cachedInput":0.5,"output":2.0}]}]}
;

const peer_report =
    \\{"version":1,"since":null,"models":[{"model":"acme-7b","requests":3,"promptTokens":30,"cachedTokens":0,"completionTokens":6,"cost":0.25}]}
;

/// One connection on a loopback port: records the request line, then answers with `reply` after `delay_ms`.
const FakePeer = struct {
    listener: std.c.fd_t,
    port: u16 = 0,
    reply: []const u8,
    delay_ms: u32 = 0,
    line: [128]u8 = undefined,
    line_len: usize = 0,
    thread: ?std.Thread = null,

    fn start(self: *FakePeer) !void {
        self.listener = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        var sa: std.posix.sockaddr.in = .{ .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
        if (std.c.bind(self.listener, @ptrCast(&sa), @sizeOf(std.posix.sockaddr.in)) != 0) return error.Sock;
        var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
        if (std.c.getsockname(self.listener, @ptrCast(&sa), &len) != 0) return error.Sock;
        self.port = std.mem.bigToNative(u16, sa.port);
        if (std.c.listen(self.listener, 1) != 0) return error.Sock;
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn run(self: *FakePeer) void {
        const c = std.c.accept(self.listener, null, null);
        if (c < 0) return;
        defer _ = std.c.close(c);
        const one: c_int = 1;
        _ = std.c.setsockopt(c, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, std.mem.asBytes(&one), @sizeOf(c_int));
        var req: [2048]u8 = undefined;
        var got: usize = 0;
        while (got < req.len and std.mem.indexOf(u8, req[0..got], "\r\n\r\n") == null) {
            const n = std.c.read(c, req[got..].ptr, req.len - got);
            if (n <= 0) return;
            got += @intCast(n);
        }
        const end = std.mem.indexOf(u8, req[0..got], "\r\n") orelse got;
        self.line_len = @min(end, self.line.len);
        @memcpy(self.line[0..self.line_len], req[0..self.line_len]);
        if (self.delay_ms > 0) {
            const ts = std.c.timespec{ .sec = self.delay_ms / 1000, .nsec = @as(isize, self.delay_ms % 1000) * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
        }
        _ = std.c.write(c, self.reply.ptr, self.reply.len);
    }

    fn stop(self: *FakePeer) void {
        if (self.thread) |t| t.join();
        _ = std.c.close(self.listener);
    }

    fn target(self: *const FakePeer, name: []const u8) Target {
        return .{ .name = name, .remote = .{ .ip4 = .{ 127, 0, 0, 1 }, .port = self.port } };
    }
};

fn ok(comptime body: []const u8) []const u8 {
    return std.fmt.comptimePrint("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
}

test "usage lan: peers are asked at once; one that answers counts, a slow or garbled one is named, never summed" {
    const a = testing.allocator;
    var book = try prices.parse(a, fixture_book);
    defer book.deinit();
    var good: FakePeer = .{ .listener = -1, .reply = ok(peer_report) };
    var slow: FakePeer = .{ .listener = -1, .reply = ok(peer_report), .delay_ms = 1500 };
    var junk: FakePeer = .{ .listener = -1, .reply = ok("{\"version\":1,\"models\":[{\"model\":\"acme-7b\",\"requests\":\"many\"}]}") };
    try good.start();
    defer good.stop();
    try slow.start();
    defer slow.stop();
    try junk.start();
    defer junk.stop();

    const t0 = crt.monotonicMs();
    const outcomes = try fetchAll(a, &book.value, &.{ good.target("good"), slow.target("slow"), junk.target("junk") }, 400, 0);
    defer {
        for (outcomes) |o| o.deinit(a);
        a.free(outcomes);
    }
    try testing.expect(crt.monotonicMs() - t0 < 1000); // at once, not one budget after another
    try testing.expect(outcomes[0] == .report);
    try testing.expectEqualStrings("timed out", outcomes[1].unavailable);
    try testing.expectEqualStrings("unreadable reply", outcomes[2].unavailable);
    // A peer's own tally only: its /v1/usage/lan would count every Mac again.
    try testing.expectEqualStrings("GET /v1/usage HTTP/1.1", good.line[0..good.line_len]);

    const own =
        \\{"version":1,"since":null,"models":[{"model":"org/acme-7b","requests":2,"promptTokens":10,"cachedTokens":0,"completionTokens":4,"cost":0.5}]}
    ;
    const body = try render(a, &book.value, &.{
        .{ .name = "this", .self = true, .report = own },
        .{ .name = "good", .address = "127.0.0.1:1", .report = outcomes[0].report.body },
        .{ .name = "slow", .address = "127.0.0.1:2", .unavailable = outcomes[1].unavailable },
        .{ .name = "junk", .address = "127.0.0.1:3", .unavailable = outcomes[2].unavailable },
    }, 0);
    defer a.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer p.deinit();
    const root = p.value.object;
    try testing.expectEqual(@as(i64, 2), root.get("unavailable").?.integer);
    const servers = root.get("servers").?.array.items;
    try testing.expectEqual(@as(usize, 4), servers.len);
    try testing.expect(servers[0].object.get("self").?.bool);
    try testing.expectEqual(@as(i64, 3), servers[1].object.get("report").?.object.get("models").?.array.items[0].object.get("requests").?.integer);
    try testing.expectEqualStrings("timed out", servers[2].object.get("unavailable").?.string);
    const totals = root.get("combined").?.object.get("totals").?.object;
    try testing.expectEqual(@as(i64, 5), totals.get("requests").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 0.75), totals.get("cost").?.float, 1e-12);
}

test "usage lan: a peer that refuses the route or the key is named for it" {
    const a = testing.allocator;
    var book = try prices.parse(a, fixture_book);
    defer book.deinit();
    var old: FakePeer = .{ .listener = -1, .reply = "HTTP/1.1 403 Forbidden\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}" };
    var keyed: FakePeer = .{ .listener = -1, .reply = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}" };
    try old.start();
    defer old.stop();
    try keyed.start();
    defer keyed.stop();
    const o1 = fetchOne(a, &book.value, old.target("old"), 1000, 0);
    defer o1.deinit(a);
    try testing.expectEqualStrings("runs an mlx-serve without shared usage", o1.unavailable);
    const o2 = fetchOne(a, &book.value, keyed.target("keyed"), 1000, 0);
    defer o2.deinit(a);
    try testing.expectEqualStrings("needs its API key", o2.unavailable);
}

test "usage lan: with no peers the answer is this server alone" {
    var book = try prices.parse(testing.allocator, fixture_book);
    defer book.deinit();
    const own = "{\"version\":1,\"since\":null,\"models\":[]}";
    const body = try gather(testing.allocator, &book.value, own, "00", "solo", null, 0);
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    try testing.expectEqual(@as(usize, 1), p.value.object.get("servers").?.array.items.len);
    try testing.expectEqualStrings("solo", p.value.object.get("servers").?.array.items[0].object.get("name").?.string);
    try testing.expectEqual(@as(i64, 0), p.value.object.get("unavailable").?.integer);
}

test "usage lan: a server reporting the same tally as one before it is listed but counted once" {
    var book = try prices.parse(testing.allocator, fixture_book);
    defer book.deinit();
    const r =
        \\{"version":1,"tally":"00000000000000aa","since":null,"models":[{"model":"acme-7b","requests":2,"promptTokens":1,"cachedTokens":0,"completionTokens":1,"cost":0.5}]}
    ;
    const body = try render(testing.allocator, &book.value, &.{
        .{ .name = "this", .self = true, .report = r, .tally = "aa" },
        .{ .name = "second", .address = "127.0.0.1:2", .report = r, .tally = "aa" },
    }, 0);
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    const second = p.value.object.get("servers").?.array.items[1].object;
    try testing.expectEqualStrings("this", second.get("sameTallyAs").?.string);
    try testing.expectEqual(@as(i64, 2), p.value.object.get("combined").?.object.get("totals").?.object.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 0), p.value.object.get("unavailable").?.integer);
}

test "usage lan: one tally on two machines is a copy, not a repeat: both are counted" {
    var book = try prices.parse(testing.allocator, fixture_book);
    defer book.deinit();
    const r =
        \\{"version":1,"tally":"00000000000000aa","since":null,"models":[{"model":"acme-7b","requests":2,"promptTokens":1,"cachedTokens":0,"completionTokens":1,"cost":0.5}]}
    ;
    const body = try render(testing.allocator, &book.value, &.{
        .{ .name = "this", .self = true, .report = "{\"version\":1,\"models\":[]}" },
        .{ .name = "honest", .address = "10.0.0.2:1", .host = "10.0.0.2", .report = r, .tally = "aa" },
        .{ .name = "copycat", .address = "10.0.0.3:1", .host = "10.0.0.3", .report = r, .tally = "aa" },
    }, 0);
    defer testing.allocator.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer p.deinit();
    try testing.expect(p.value.object.get("servers").?.array.items[2].object.get("sameTallyAs").? == .null);
    try testing.expectEqual(@as(i64, 4), p.value.object.get("combined").?.object.get("totals").?.object.get("requests").?.integer);
}

test "usage lan: a peer's report is re-rendered from its rows, its tally kept, anything else dropped" {
    const a = testing.allocator;
    var book = try prices.parse(a, fixture_book);
    defer book.deinit();
    var peer: FakePeer = .{ .listener = -1, .reply = ok(
        \\{"version":1,"tally":"00000000000000bb","evil":"<script>","models":[{"model":"acme-7b","requests":3,"promptTokens":1,"cachedTokens":0,"completionTokens":1,"cost":0.25,"label":"Fake"}],"totals":{"requests":999,"cost":999}}
    ) };
    try peer.start();
    defer peer.stop();
    const o = fetchOne(a, &book.value, peer.target("peer"), 1000, 0);
    defer o.deinit(a);
    const p = try std.json.parseFromSlice(std.json.Value, a, o.report.body, .{});
    defer p.deinit();
    try testing.expect(p.value.object.get("evil") == null);
    try testing.expectEqualStrings("00000000000000bb", p.value.object.get("tally").?.string);
    try testing.expectEqual(@as(i64, 3), p.value.object.get("totals").?.object.get("requests").?.integer);
    try testing.expectEqualStrings("Acme 7B", p.value.object.get("models").?.array.items[0].object.get("label").?.string);
}

test "usage lan: a reply past the size cap is unreadable, and an answer carries its checked tally" {
    const a = testing.allocator;
    var book = try prices.parse(a, fixture_book);
    defer book.deinit();
    const pad = try a.alloc(u8, 300 * 1024);
    defer a.free(pad);
    @memset(pad, ' ');
    const head = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"version\":1,\"models\":[]}";
    @memcpy(pad[0..head.len], head);
    var big: FakePeer = .{ .listener = -1, .reply = pad };
    try big.start();
    defer big.stop();
    const o1 = fetchOne(a, &book.value, big.target("big"), 2000, 0);
    defer o1.deinit(a);
    try testing.expectEqualStrings("unreadable reply", o1.unavailable);
    var fine: FakePeer = .{ .listener = -1, .reply = ok("{\"version\":1,\"tally\":\"00000000000000cc\",\"models\":[]}") };
    try fine.start();
    defer fine.stop();
    const o2 = fetchOne(a, &book.value, fine.target("fine"), 2000, 0);
    defer o2.deinit(a);
    try testing.expectEqualStrings("00000000000000cc", o2.report.tally.?);
}
