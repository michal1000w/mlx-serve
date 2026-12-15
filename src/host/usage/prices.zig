//! The price book: what the official paid API charges for the model a request ran on, per 1M tokens.
//! `prices.json` ships with the server (the app and the console read the same file through `/v1/usage/prices`);
//! a model no entry matches is unpriced and never guessed.

const std = @import("std");
const testing = std.testing;

/// The shipped book, served verbatim by `GET /v1/usage/prices`.
pub const embedded = @embedFile("prices.json");

pub const Tier = struct {
    /// The largest total prompt (uncached + cached) this tier covers; null = unbounded.
    promptTokensUpTo: ?u64 = null,
    input: f64,
    /// null: the API has no cache discount, a cached token costs `input`.
    cachedInput: ?f64 = null,
    output: f64,
};

pub const Entry = struct {
    key: []const u8,
    label: []const u8,
    match: []const []const u8,
    provider: []const u8,
    apiModel: []const u8,
    source: []const u8,
    /// "official" (this model's own API price) or "nearest" (a comparable model's).
    basis: []const u8,
    note: []const u8 = "",
    tiers: []const Tier,

    /// The first tier whose bound covers the request's whole prompt; past every bound, the last.
    pub fn tierFor(self: *const Entry, prompt_total: u64) *const Tier {
        for (self.tiers) |*t| if (t.promptTokensUpTo == null or t.promptTokensUpTo.? >= prompt_total) return t;
        return &self.tiers[self.tiers.len - 1];
    }

    /// One request's API price in currency units.
    pub fn cost(self: *const Entry, uncached: u64, cached: u64, completion: u64) f64 {
        const t = self.tierFor(uncached + cached);
        const f = struct {
            fn n(x: u64) f64 {
                return @floatFromInt(x);
            }
        }.n;
        return (f(uncached) * t.input + f(cached) * (t.cachedInput orelse t.input) + f(completion) * t.output) / 1e6;
    }
};

pub const Book = struct {
    version: u32,
    checked: []const u8,
    currency: []const u8,
    unit: []const u8,
    models: []const Entry,

    /// The entry whose longest `match` string occurs in the normalized id.
    pub fn lookup(self: *const Book, model_id: []const u8) ?*const Entry {
        var buf: [256]u8 = undefined;
        const id = normalize(&buf, model_id);
        var best: ?*const Entry = null;
        var best_len: usize = 0;
        for (self.models) |*e| for (e.match) |m| {
            if (m.len > best_len and std.ascii.findIgnoreCase(id, m) != null) {
                best = e;
                best_len = m.len;
            }
        };
        return best;
    }
};

pub const Parsed = std.json.Parsed(Book);

/// A book that cannot price anything sensibly (no tiers, a negative or non-finite price, tier bounds that do not
/// ascend to an unbounded last tier) is refused whole.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Parsed {
    const p = try std.json.parseFromSlice(Book, gpa, bytes, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    errdefer p.deinit();
    if (p.value.version != 1) return error.UnsupportedPriceBook;
    for (p.value.models) |e| {
        if (e.tiers.len == 0 or e.match.len == 0) return error.InvalidPriceBook;
        for (e.match) |m| if (m.len == 0) return error.InvalidPriceBook;
        for (e.tiers, 0..) |t, i| {
            if (!price(t.input) or !price(t.output)) return error.InvalidPriceBook;
            if (t.cachedInput) |c| if (!price(c)) return error.InvalidPriceBook;
            // Bounds ascend; only the last tier is unbounded.
            const last = i + 1 == e.tiers.len;
            if ((t.promptTokensUpTo == null) != last) return error.InvalidPriceBook;
            if (i > 0 and t.promptTokensUpTo != null and t.promptTokensUpTo.? <= e.tiers[i - 1].promptTokensUpTo.?) return error.InvalidPriceBook;
        }
    }
    return p;
}

fn price(x: f64) bool {
    return std.math.isFinite(x) and x >= 0;
}

/// The id's last path segment, lowercase, `_` as `-`; truncated to `buf`.
pub fn normalize(buf: []u8, model_id: []const u8) []const u8 {
    const seg = if (std.mem.lastIndexOfScalar(u8, model_id, '/')) |i| model_id[i + 1 ..] else model_id;
    const n = @min(seg.len, buf.len);
    for (seg[0..n], buf[0..n]) |c, *o| o.* = if (c == '_') '-' else std.ascii.toLower(c);
    return buf[0..n];
}

const fixture =
    \\{"version":1,"checked":"2000-01-02","currency":"USD","unit":"per 1M tokens","models":[
    \\ {"key":"acme-7b","label":"Acme 7B","match":["acme-7b"],"provider":"Acme","apiModel":"acme-7b","source":"https://acme.test","basis":"official","note":"",
    \\  "tiers":[{"promptTokensUpTo":1000,"input":1.0,"cachedInput":0.1,"output":2.0},{"promptTokensUpTo":null,"input":2.0,"cachedInput":0.2,"output":4.0}]},
    \\ {"key":"acme-7b-pro","label":"Acme 7B Pro","match":["acme-7b-pro"],"provider":"Acme","apiModel":"pro","source":"https://acme.test","basis":"nearest",
    \\  "tiers":[{"input":3.0,"cachedInput":null,"output":6.0}],"extra":"ignored"}]}
;

test "usage prices: the longest match wins on the normalized id; no match is unpriced" {
    const p = try parse(testing.allocator, fixture);
    defer p.deinit();
    try testing.expectEqualStrings("acme-7b", p.value.lookup("org/Acme_7B-4bit").?.key);
    try testing.expectEqualStrings("acme-7b-pro", p.value.lookup("mlx/ACME-7B-Pro-8bit").?.key);
    try testing.expect(p.value.lookup("other-model") == null);
    // Only the last path segment is matched: an org name never prices a model.
    try testing.expect(p.value.lookup("acme-7b/other") == null);
}

test "usage prices: the tier covers the request's whole prompt, a bounded book's last tier past every bound" {
    const p = try parse(testing.allocator, fixture);
    defer p.deinit();
    const e = p.value.lookup("acme-7b").?;
    try testing.expectEqual(@as(f64, 1.0), e.tierFor(1000).input);
    try testing.expectEqual(@as(f64, 2.0), e.tierFor(1001).input);
    // 600 uncached + 400 cached = 1000 stays in the first tier; one more token moves every token to the second.
    try testing.expectApproxEqAbs(@as(f64, (600 * 1.0 + 400 * 0.1 + 100 * 2.0) / 1e6), e.cost(600, 400, 100), 1e-15);
    try testing.expectApproxEqAbs(@as(f64, (601 * 2.0 + 400 * 0.2 + 100 * 4.0) / 1e6), e.cost(601, 400, 100), 1e-15);
    const bounded = Entry{ .key = "", .label = "", .match = &.{"x"}, .provider = "", .apiModel = "", .source = "", .basis = "", .tiers = &.{.{ .promptTokensUpTo = 10, .input = 5, .output = 5 }} };
    try testing.expectEqual(@as(f64, 5), bounded.tierFor(11).input);
}

test "usage prices: a null cached price bills cached tokens at the input price, a zero one at nothing" {
    const p = try parse(testing.allocator, fixture);
    defer p.deinit();
    const pro = p.value.lookup("acme-7b-pro").?;
    try testing.expectApproxEqAbs(@as(f64, (300 * 3.0 + 6.0 * 10) / 1e6), pro.cost(100, 200, 10), 1e-15);
    const free_cache = Entry{ .key = "", .label = "", .match = &.{"x"}, .provider = "", .apiModel = "", .source = "", .basis = "", .tiers = &.{.{ .input = 1, .cachedInput = 0, .output = 1 }} };
    try testing.expectApproxEqAbs(@as(f64, 1e-6), free_cache.cost(1, 1000, 0), 1e-15);
}

test "usage prices: a book that cannot price is refused" {
    try testing.expectError(error.UnsupportedPriceBook, parse(testing.allocator,
        \\{"version":2,"checked":"","currency":"USD","unit":"","models":[]}
    ));
    try testing.expectError(error.InvalidPriceBook, parse(testing.allocator,
        \\{"version":1,"checked":"","currency":"USD","unit":"","models":[{"key":"a","label":"a","match":["a"],"provider":"","apiModel":"","source":"","basis":"official","tiers":[]}]}
    ));
    try testing.expectError(error.InvalidPriceBook, parse(testing.allocator,
        \\{"version":1,"checked":"","currency":"USD","unit":"","models":[{"key":"a","label":"a","match":["a"],"provider":"","apiModel":"","source":"","basis":"official","tiers":[{"input":-1,"output":1}]}]}
    ));
    // Bounds must ascend and the last tier must cover every prompt past them.
    for ([_][]const u8{
        \\[{"promptTokensUpTo":10,"input":1,"output":1}]
        ,
        \\[{"promptTokensUpTo":10,"input":1,"output":1},{"promptTokensUpTo":10,"input":1,"output":1},{"input":1,"output":1}]
        ,
        \\[{"input":1,"output":1},{"promptTokensUpTo":10,"input":1,"output":1}]
        ,
    }) |tiers| {
        const book = try std.fmt.allocPrint(testing.allocator,
            \\{{"version":1,"checked":"","currency":"USD","unit":"","models":[{{"key":"a","label":"a","match":["a"],"provider":"","apiModel":"","source":"","basis":"official","tiers":{s}}}]}}
        , .{tiers});
        defer testing.allocator.free(book);
        try testing.expectError(error.InvalidPriceBook, parse(testing.allocator, book));
    }
}

test "usage prices: the shipped book parses and every entry is reachable by its own match strings" {
    const p = try parse(testing.allocator, embedded);
    defer p.deinit();
    try testing.expect(p.value.models.len > 0);
    for (p.value.models) |*e| for (e.match) |m| try testing.expect(p.value.lookup(m) != null);
}

test "usage prices: DeepSeek Flash 1214 uses the current flash endpoint and peak rate" {
    const p = try parse(testing.allocator, embedded);
    defer p.deinit();
    const entry = p.value.lookup("mlx-community/DeepSeek-V4.1-Flash-1214-oQ3e-mtp").?;
    try testing.expectEqualStrings("deepseek-flash", entry.apiModel);
    try testing.expectApproxEqAbs(@as(f64, 1.506), entry.cost(1000000, 1000000, 1000000), 1e-12);
    try testing.expect(std.mem.indexOf(u8, entry.note, "DeepSeek-V4.1-Flash-1214") != null);
}
