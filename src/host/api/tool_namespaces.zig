//! DeepSeek V4.1 Chat Completions tool namespaces.

const std = @import("std");

const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;
const Allocator = std.mem.Allocator;
const eql = std.mem.eql;

const Name = struct {
    namespace: ?[]const u8 = null,
    bare: []const u8,
};

fn splitName(name: []const u8) error{InvalidToolNamespace}!Name {
    const sep = std.mem.indexOf(u8, name, "::") orelse return .{ .bare = name };
    const bare = name[sep + 2 ..];
    if (sep == 0 or bare.len == 0 or std.mem.indexOf(u8, bare, "::") != null) return error.InvalidToolNamespace;
    return .{ .namespace = name[0..sep], .bare = bare };
}

const Namespace = struct {
    name: []const u8,
    description: ?[]const u8 = null,
};

fn readNamespace(value: ?Value) error{InvalidToolNamespace}!?Namespace {
    const v = value orelse return null;
    if (v == .null) return null;
    var description: ?[]const u8 = null;
    const name = switch (v) {
        .string => v.string,
        .object => blk: {
            if (v.object.get("description")) |desc| {
                switch (desc) {
                    .string => if (desc.string.len != 0) {
                        description = desc.string;
                    },
                    .null => {},
                    else => return error.InvalidToolNamespace,
                }
            }
            const n = v.object.get("name") orelse return error.InvalidToolNamespace;
            if (n != .string) return error.InvalidToolNamespace;
            break :blk n.string;
        },
        else => return error.InvalidToolNamespace,
    };
    if (name.len == 0 or std.mem.indexOf(u8, name, "::") != null) return error.InvalidToolNamespace;
    return .{ .name = name, .description = description };
}

fn normalizeFunction(a: Allocator, wrapper: *Value, declaration: bool) !bool {
    if (wrapper.* != .object) return false;
    const outer = try readNamespace(wrapper.object.get("namespace"));
    const func = wrapper.object.getPtr("function") orelse {
        if (outer != null) return error.InvalidToolNamespace;
        return false;
    };
    if (func.* != .object) {
        if (outer != null) return error.InvalidToolNamespace;
        return false;
    }
    const inner = try readNamespace(func.object.get("namespace"));
    if (outer != null and inner != null and !eql(u8, outer.?.name, inner.?.name)) return error.InvalidToolNamespace;
    const ns = outer orelse inner;
    const name = func.object.get("name") orelse .null;
    if (name != .string or name.string.len == 0) {
        if (ns != null) return error.InvalidToolNamespace;
        return false;
    }
    const parts = try splitName(name.string);
    const explicit = ns orelse return false;
    if (parts.namespace) |prefix| {
        if (!eql(u8, prefix, explicit.name)) return error.InvalidToolNamespace;
    } else {
        const qualified = try std.fmt.allocPrint(a, "{s}::{s}", .{ explicit.name, parts.bare });
        try func.object.put(a, "name", .{ .string = qualified });
    }

    if (declaration) {
        if (explicit.description) |description| {
            const old = func.object.get("description") orelse .null;
            const joined = try std.fmt.allocPrint(a, "{s}\n{s}", .{ description, if (old == .string) old.string else "" });
            try func.object.put(a, "description", .{ .string = joined });
        }
    }
    _ = func.object.orderedRemove("namespace");
    _ = wrapper.object.orderedRemove("namespace");
    return true;
}

/// Lower the request's tool names before prompt formatting and tool-choice checks.
/// The return value tells the caller whether its original tools JSON must be replaced.
pub fn normalize(a: Allocator, root: *ObjectMap) !bool {
    var changed = false;
    if (root.get("tools")) |tools| {
        if (tools == .array) for (tools.array.items) |*tool| {
            if (try normalizeFunction(a, tool, true)) changed = true;
        };
    }
    if (root.getPtr("tool_choice")) |choice| _ = try normalizeFunction(a, choice, false);
    if (root.get("messages")) |messages| {
        if (messages == .array) for (messages.array.items) |msg| {
            if (msg != .object) continue;
            const role = msg.object.get("role") orelse continue;
            if (role != .string or !eql(u8, role.string, "assistant")) continue;
            const calls = msg.object.get("tool_calls") orelse continue;
            if (calls == .array) for (calls.array.items) |*call| {
                _ = try normalizeFunction(a, call, false);
                if (call.* != .object) continue;
                const func = call.object.get("function") orelse continue;
                if (func != .object) continue;
                const id = call.object.get("id") orelse .null;
                const nested = func.object.get("id") orelse .null;
                if ((id != .string or id.string.len == 0) and nested == .string and nested.string.len > 0) {
                    try call.object.put(a, "id", nested);
                }
                const args = func.object.getPtr("arguments") orelse continue;
                if (args.* == .object) {
                    const encoded = try std.json.Stringify.valueAlloc(a, args.*, .{});
                    args.* = .{ .string = encoded };
                }
            };
        };
    }
    return changed;
}

/// Serialize a completed call, with an index and array envelope for a streaming delta.
pub fn toolCallJson(a: Allocator, enabled: bool, index: ?usize, id: []const u8, name: []const u8, args: []const u8) ![]u8 {
    const jsonEscape = @import("format.zig").jsonEscape;
    const parts = if (enabled) splitName(name) catch Name{ .bare = name } else Name{ .bare = name };
    const escaped_name = try jsonEscape(a, parts.bare);
    defer a.free(escaped_name);
    const escaped_args = try jsonEscape(a, args);
    defer a.free(escaped_args);
    const escaped_ns = if (parts.namespace) |ns| try jsonEscape(a, ns) else null;
    defer if (escaped_ns) |ns| a.free(ns);

    const field = if (escaped_ns != null) "\"namespace\":" else "";
    const comma = if (escaped_ns != null) "," else "";
    if (index) |i| return std.fmt.allocPrint(a,
        \\[{{"index":{d},"id":"{s}","type":"function",{s}{s}{s}"function":{{"name":{s},"arguments":{s}}}}}]
    , .{ i, id, field, escaped_ns orelse "", comma, escaped_name, escaped_args });
    return std.fmt.allocPrint(a,
        \\{{"id":"{s}","type":"function",{s}{s}{s}"function":{{"name":{s},"arguments":{s}}}}}
    , .{ id, field, escaped_ns orelse "", comma, escaped_name, escaped_args });
}

test "DeepSeek tool namespaces normalize declarations and history" {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"tools":[{"type":"function","namespace":{"name":"search","description":"Search tools."},
        \\"function":{"name":"lookup","description":"Look up a value"}}],
        \\"tool_choice":{"type":"function","function":{"name":"lookup","namespace":"search"}},
        \\"messages":[{"role":"assistant","tool_calls":[{"namespace":"search","function":{"name":"lookup","arguments":{"query":"value"}}}]}]}
    , .{});
    defer parsed.deinit();

    try std.testing.expect(try normalize(parsed.arena.allocator(), &parsed.value.object));
    const root = parsed.value.object;
    const tool = root.get("tools").?.array.items[0].object.get("function").?.object;
    try std.testing.expectEqualStrings("search::lookup", tool.get("name").?.string);
    try std.testing.expectEqualStrings("Search tools.\nLook up a value", tool.get("description").?.string);
    const choice = root.get("tool_choice").?.object.get("function").?.object;
    try std.testing.expectEqualStrings("search::lookup", choice.get("name").?.string);
    const call = root.get("messages").?.array.items[0].object.get("tool_calls").?.array.items[0].object.get("function").?.object;
    try std.testing.expectEqualStrings("search::lookup", call.get("name").?.string);
    const args = call.get("arguments").?;
    try std.testing.expect(args == .string);
    try std.testing.expectEqualStrings("{\"query\":\"value\"}", args.string);
}

test "DeepSeek tool namespaces reject invalid names and conflicts" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        \\{"tools":[{"namespace":17,"function":{"name":"lookup"}}]}
        ,
        \\{"tools":[{"namespace":{"name":""},"function":{"name":"lookup"}}]}
        ,
        \\{"tools":[{"function":{"name":"search::"}}]}
        ,
        \\{"tools":[{"namespace":"other","function":{"name":"search::lookup"}}]}
        ,
        \\{"messages":[{"role":"assistant","tool_calls":[{"namespace":"other","function":{"name":"lookup","namespace":"search"}}]}]}
        ,
        \\{"tool_choice":{"function":{"name":"search::nested::lookup"}}}
        ,
    };
    for (cases) |body| {
        var parsed = try std.json.parseFromSlice(Value, a, body, .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidToolNamespace, normalize(parsed.arena.allocator(), &parsed.value.object));
    }
}

test "DeepSeek tool namespaces round-trip streamed and complete calls" {
    const a = std.testing.allocator;
    const cases = [_]struct { enabled: bool, input: []const u8, ns: ?[]const u8, bare: []const u8 }{
        .{ .enabled = true, .input = "search::lookup", .ns = "search", .bare = "lookup" },
        .{ .enabled = true, .input = "lookup", .ns = null, .bare = "lookup" },
        .{ .enabled = false, .input = "search::lookup", .ns = null, .bare = "search::lookup" },
    };
    const args = "{\"query\":\"a\\nb\"}";
    for (cases) |case| {
        for ([_]?usize{ null, 2 }) |index| {
            const json = try toolCallJson(a, case.enabled, index, "call_1", case.input, args);
            defer a.free(json);
            var parsed = try std.json.parseFromSlice(Value, a, json, .{});
            defer parsed.deinit();
            const call = if (index) |i| blk: {
                const item = &parsed.value.array.items[0];
                try std.testing.expectEqual(@as(i64, @intCast(i)), item.object.get("index").?.integer);
                break :blk item;
            } else &parsed.value;
            if (case.ns) |ns| {
                try std.testing.expectEqualStrings(ns, call.object.get("namespace").?.string);
            } else try std.testing.expect(call.object.get("namespace") == null);
            const function = call.object.get("function").?.object;
            try std.testing.expectEqualStrings(case.bare, function.get("name").?.string);
            try std.testing.expectEqualStrings(args, function.get("arguments").?.string);
            if (case.enabled) {
                _ = try normalizeFunction(parsed.arena.allocator(), call, false);
                try std.testing.expectEqualStrings(case.input, call.object.get("function").?.object.get("name").?.string);
            }
        }
    }
}

test "1214 replay: history accepts nested ids and prefers the outer id" {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(Value, a,
        \\{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"run","id":"a"}},{"id":"","function":{"name":"run","id":"b"}},{"id":"c","function":{"name":"run","id":"d"}}]}]}
    , .{});
    defer parsed.deinit();
    _ = try normalize(parsed.arena.allocator(), &parsed.value.object);
    const calls = parsed.value.object.get("messages").?.array.items[0].object.get("tool_calls").?.array.items;
    for (calls, [_][]const u8{ "a", "b", "c" }) |call, expected| {
        const id = call.object.get("id") orelse return error.MissingCallId;
        try std.testing.expectEqualStrings(expected, id.string);
    }
}
