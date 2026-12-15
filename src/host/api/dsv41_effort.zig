const std = @import("std");

pub const Surface = enum { chat, messages, responses };

pub fn normalize(root: std.json.ObjectMap, surface: Surface, buf: *[3]u8) !void {
    const key = if (surface == .chat) "reasoning_effort" else "effort";
    const field = if (surface == .chat and root.contains(key)) root.getPtr(key).? else blk: {
        const parent = root.get(switch (surface) {
            .chat => "chat_template_kwargs",
            .messages => "output_config",
            .responses => "reasoning",
        }) orelse return;
        if (parent != .object) return;
        break :blk parent.object.getPtr(key) orelse return;
    };
    switch (field.*) {
        .integer => |n| {
            if (n < 1 or n > 100) return error.InvalidEffort;
            field.* = .{ .string = std.fmt.bufPrint(buf, "{d}", .{n}) catch unreachable };
        },
        .float, .number_string => return error.InvalidEffort,
        else => {},
    }
}

test "V41 encoder: numeric effort on all API surfaces" {
    const a = std.testing.allocator;
    for ([_]struct { surface: Surface, input: []const u8, want: []const u8 }{
        .{ .surface = .chat, .input = "{\"reasoning_effort\":1}", .want = "{\"reasoning_effort\":\"1\"}" },
        .{ .surface = .chat, .input = "{\"chat_template_kwargs\":{\"reasoning_effort\":37}}", .want = "{\"chat_template_kwargs\":{\"reasoning_effort\":\"37\"}}" },
        .{ .surface = .messages, .input = "{\"output_config\":{\"effort\":100}}", .want = "{\"output_config\":{\"effort\":\"100\"}}" },
        .{ .surface = .responses, .input = "{\"reasoning\":{\"effort\":42}}", .want = "{\"reasoning\":{\"effort\":\"42\"}}" },
    }) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, case.input, .{});
        defer parsed.deinit();
        var buf: [3]u8 = undefined;
        try normalize(parsed.value.object, case.surface, &buf);
        const got = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
        defer a.free(got);
        try std.testing.expectEqualStrings(case.want, got);
    }
}

test "V41 encoder: reject out-of-range and fractional numeric efforts" {
    for ([_][]const u8{ "{\"reasoning_effort\":0}", "{\"reasoning_effort\":101}", "{\"reasoning_effort\":9.1}" }) |input| {
        const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, input, .{});
        defer parsed.deinit();
        var buf: [3]u8 = undefined;
        try std.testing.expectError(error.InvalidEffort, normalize(parsed.value.object, .chat, &buf));
    }
}

test "1214 replay: Responses echoes numeric and named reasoning effort" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "37", "\"none\"", "\"max\"", "\"medium\"" }) |effort| {
        const input = try std.fmt.allocPrint(a, "{{\"reasoning\":{{\"effort\":{s},\"summary\":\"auto\"}}}}", .{effort});
        defer a.free(input);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, input, .{});
        defer parsed.deinit();
        const echo = try @import("responses/envelope.zig").renderResponsesReasoningEcho(a, parsed.value.object, true);
        defer a.free(echo);
        try std.testing.expectEqualStrings(input["{\"reasoning\":".len .. input.len - 1], echo);
    }
}
