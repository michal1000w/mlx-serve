//! Chat template loading: include stubs, the model dir sniff, `loadChatConfig`, and `formatChat`.

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const log = @import("../../sdk/util/log.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/claim.zig");
const tokenizerDir = @import("../../sdk/tokenizer/load.zig").tokenizerDir;
const Tokenizer = tokenizer_mod.Tokenizer;
const testing = std.testing;

const ImageData = @import("types.zig").ImageData;
const VideoData = @import("types.zig").VideoData;
const Message = @import("types.zig").Message;
const ToolCall = @import("types.zig").ToolCall;
const ChatConfig = @import("types.zig").ChatConfig;
const renderChatTemplate = @import("render.zig").renderChatTemplate;
const templateRendersToolTurn = @import("render.zig").templateRendersToolTurn;

/// `<model_dir>/config.json`'s model_type (caller frees), or null. Any read/parse failure is null — this only
/// ARMS a family template, never blocks a load.
fn dirModelType(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?[]u8 {
    // A `--mlx-gguf` file's config is rebuilt from its metadata, never on disk.
    const content = (mlx_gguf.sidecar(io, allocator, model_dir, .config) catch return null) orelse blk: {
        const cfg_path = std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir}) catch return null;
        defer allocator.free(cfg_path);
        const file = std.Io.Dir.openFileAbsolute(io, cfg_path, .{}) catch return null;
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var rs = file.reader(io, &buf);
        break :blk rs.interface.allocRemaining(allocator, .limited(1 << 22)) catch return null;
    };
    defer allocator.free(content);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const val = json_text.parseValue(arena.allocator(), content) catch return null;
    const mt = (if (val == .object) val.object.get("model_type") else null) orelse return null;
    return if (mt == .string) allocator.dupe(u8, mt.string) catch null else null;
}

/// Our pinned template for a family whose packs can ship none (discovery reads it to mark them chat-capable):
/// pipenetwork's REAP DSV4 builds and oMLX's Qwen4 packs carry only a Python encoder, and the generic fallback
/// renders wrong-family markers the model echoes into degeneration.
pub fn familyFallbackTemplate(model_type: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, model_type, "deepseek_v4")) return @embedFile("../../fixtures/dsv4_chat_template.jinja");
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |t| {
        if (std.mem.eql(u8, model_type, t)) return @embedFile("../../fixtures/qwen4_chat_template.jinja");
    }
    return null;
}

/// Is this `chat_template` entry just an `{% include %}` POINTER at the
/// sidecar file? transformers >= 5 saves the real template to
/// `chat_template.jinja` and writes that one-liner into tokenizer_config.json
/// (mlx-community's Laguna-S-2.1-oQ4e-fast / -oQ5e, issue #169). jinja.cpp has
/// no `include` statement, so rendering the pointer fails and drops SILENTLY to
/// the generic format — the model then answers in another family's markers.
/// The file it names is always the sidecar the caller already falls back to.
fn isIncludeStub(template: []const u8) bool {
    const t = std.mem.trim(u8, template, " \t\r\n");
    if (!std.mem.startsWith(u8, t, "{%") or !std.mem.endsWith(u8, t, "%}")) return false;
    const body = std.mem.trim(u8, t[2 .. t.len - 2], " \t\r\n-");
    if (!std.mem.startsWith(u8, body, "include")) return false;
    // Exactly one statement: a second `{%` would make it a real template.
    return std.mem.indexOf(u8, t[2..], "{%") == null;
}

/// The `chat_template` entry of tokenizer_config.json, as a string.
///
/// HF allows TWO shapes and we only handled one: a bare string, or a LIST of
/// `{name, template}` objects (Mistral-7B-Instruct-v0.3 ships `default` +
/// `tool_use`). Reading the list as `v.string` is not a graceful failure — it
/// is a Zig union panic that kills the process at LOAD, so the checkpoint
/// could not be served at all (live: `access of union field
/// 'string' while field 'array' is active`).
///
/// Selection follows transformers: the entry named "default", which is what
/// `apply_chat_template` uses unless the caller names another. Falls back to
/// the first entry when nothing is named "default", and returns null for any
/// other shape so the caller drops to its chat_template.jinja / family
/// fallback instead of panicking.
fn chatTemplateFromValue(v: ?std.json.Value) ?[]const u8 {
    const val = v orelse return null;
    switch (val) {
        .string => |s| return if (isIncludeStub(s)) null else s,
        .array => |arr| {
            var first: ?[]const u8 = null;
            for (arr.items) |entry| {
                if (entry != .object) continue;
                const tpl = entry.object.get("template") orelse continue;
                if (tpl != .string) continue;
                if (first == null) first = tpl.string;
                const name = entry.object.get("name") orelse continue;
                if (name == .string and std.mem.eql(u8, name.string, "default")) return tpl.string;
            }
            return first;
        },
        else => return null,
    }
}

/// Load chat template configuration from tokenizer_config.json.
pub fn loadChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !ChatConfig {
    const tok_dir = try tokenizerDir(io, allocator, model_dir);
    defer allocator.free(tok_dir);
    const content = (try mlx_gguf.sidecar(io, allocator, model_dir, .tokenizer_config)) orelse blk: {
        const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{tok_dir});
        defer allocator.free(path);

        const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
        defer file.close(io);

        var read_buf: [4096]u8 = undefined;
        var reader_state = file.reader(io, &read_buf);
        break :blk try reader_state.interface.allocRemaining(allocator, .limited(10 * 1024 * 1024));
    };
    defer allocator.free(content);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    // DeepSeek's V4.1 template merges dicts with `**` (jinja.cpp cannot parse it)
    // and the repack's departs from encoding.py; ours is pinned to the encoder.
    const model_type = dirModelType(io, allocator, model_dir);
    defer if (model_type) |t| allocator.free(t);
    const mt = model_type orelse "";
    const dsv41 = std.mem.eql(u8, mt, "deepseek_v41");
    if (dsv41) log.info("chat: deepseek_v41 — using the embedded V4.1 transcription\n", .{});
    // Nemotron Transcribe's own template repeats a list (`["<|audio|>"] * n`), which jinja.cpp cannot run; a failed render
    // drops to the generic format, which carries no audio placeholder.
    const nemo_speech = std.mem.eql(u8, mt, "nemo_speechlm") or std.mem.eql(u8, mt, "nemotron_transcribe");
    const chat_template: []const u8 = if (dsv41)
        try allocator.dupe(u8, @embedFile("../../fixtures/dsv41_chat_template.jinja"))
    else if (nemo_speech)
        try allocator.dupe(u8, @embedFile("../../fixtures/nemo_speechlm_chat_template.jinja"))
    else if (chatTemplateFromValue(root.get("chat_template"))) |t|
        try allocator.dupe(u8, t)
    else blk: {
        // Fall back to chat_template.jinja file (e.g. Qwen3.5 models)
        const jinja_path = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{tok_dir});
        defer allocator.free(jinja_path);
        if (std.Io.Dir.openFileAbsolute(io, jinja_path, .{})) |f| {
            defer f.close(io);
            var jinja_buf: [4096]u8 = undefined;
            var jinja_reader = f.reader(io, &jinja_buf);
            break :blk try jinja_reader.interface.allocRemaining(allocator, .limited(1 * 1024 * 1024));
        } else |_| {
            if (familyFallbackTemplate(mt)) |t| {
                log.info("chat: {s} checkpoint ships no chat_template — using our pinned template\n", .{mt});
                break :blk try allocator.dupe(u8, t);
            }
            break :blk try allocator.dupe(u8, "");
        }
    };

    const bos_token: ?[]const u8 = if (root.get("bos_token")) |v|
        (if (v == .string) try allocator.dupe(u8, v.string) else null)
    else
        null;

    const eos_token: ?[]const u8 = if (root.get("eos_token")) |v|
        (if (v == .string) try allocator.dupe(u8, v.string) else null)
    else
        null;

    const add_bos_token = if (root.get("add_bos_token")) |v|
        (if (v == .bool) v.bool else false)
    else
        false;

    const renders_tool_turn: ?bool = templateRendersToolTurn(allocator, chat_template) catch null;
    return .{
        .chat_template = chat_template,
        .bos_token = bos_token,
        .eos_token = eos_token,
        .add_bos_token = add_bos_token,
        .allocator = allocator,
        .renders_tool_turn = renders_tool_turn,
        .image_placeholder = if (dsv41) "<\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>" else null,
        .dsv41_encoder = dsv41,
    };
}

/// Format chat messages into token IDs using the model's Jinja chat template.
/// `effort` is the client's raw `reasoning_effort` string (see
/// `serializeExtraContext`) — null when the request didn't send one.
pub fn formatChat(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    /// Extend the trailing assistant message instead of answering after it.
    continue_final: bool,
) ![]u32 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const marked = try markUntrustedContent(arena.allocator(), tok, messages, chat_config);
    const tools = if (chat_config.dsv41_encoder and tools_json != null)
        (try markJsonStrings(arena.allocator(), tok, tools_json.?, .{ .all_added = true })) orelse tools_json.?
    else
        tools_json;
    const instruction = if (chat_config.dsv41_encoder and tool_choice_instruction != null)
        (try tok.markControlTokens(arena.allocator(), tool_choice_instruction.?, .{ .all_added = true })) orelse tool_choice_instruction.?
    else
        tool_choice_instruction;
    const rendered = try renderChatTemplate(allocator, marked, chat_config, tools, instruction, enable_thinking, effort, continue_final);
    defer allocator.free(rendered);

    var ids = std.ArrayList(u32).empty;
    errdefer ids.deinit(allocator);

    const body = if (chat_config.dsv41_encoder) try tok.encodeMarkedSpans(allocator, rendered) else try tok.encodeMarked(allocator, rendered);
    defer allocator.free(body);
    // A template that writes `{{ bos_token }}` itself already opens with it (Gemma 3): one BOS, as mlx-lm and HF give.
    if (chat_config.add_bos_token) if (tok.bos_id) |bos| if (body.len == 0 or body[0] != bos) {
        try ids.append(allocator, bos);
    };
    try ids.appendSlice(allocator, body);
    log.debug("  prompt: {d} chars -> {d} tokens\n", .{ rendered.len, ids.items.len });

    return ids.toOwnedSlice(allocator);
}

/// Where a conversation's first request leaves its leading system turn and tools for its first user message: the
/// prefix its sibling subagents share. 0 once the conversation has a reply, which restores at its own turns.
pub fn leadingBlockEnd(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    prompt: []const u32,
) u32 {
    var first_user: ?usize = null;
    for (messages, 0..) |m, i| {
        if (std.mem.eql(u8, m.role, "user")) {
            if (first_user == null) first_user = i;
        } else if (first_user != null) return 0;
    }
    const u = first_user orelse return 0;
    // The same render with a first user message no real one starts with: they part where its text begins.
    const probe = allocator.alloc(Message, u + 1) catch return 0;
    defer allocator.free(probe);
    @memcpy(probe[0..u], messages[0..u]);
    probe[u] = .{ .role = "user", .content = "\x01" };
    const ids = formatChat(allocator, tok, probe, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, false) catch return 0;
    defer allocator.free(ids);
    var n: usize = 0;
    while (n < ids.len and n < prompt.len and ids[n] == prompt[n]) n += 1;
    return @intCast(n);
}

/// A control token inside a user, system or tool turn is TEXT, never a turn marker (transformers'
/// `sanitize_control_tokens`). Assistant turns are the model's own output, and the server writes their
/// think tags itself (the Responses history), so they keep their specials, all but a media placeholder: only an
/// attached item renders one, so in any turn's text, reasoning included, it is text.
/// DeepSeek-V4.1 is the exception (`ChatConfig.dsv41_encoder`): its encoder keeps only the grounding markers as control
/// tokens in an assistant's answer, reasoning and tool arguments.
fn markUntrustedContent(arena: std.mem.Allocator, tok: *const Tokenizer, messages: []const Message, chat_config: *const ChatConfig) ![]const Message {
    const untrusted: Tokenizer.Marks = .{ .template = chat_config.chat_template, .ids = &chat_config.media_ids, .all_added = chat_config.dsv41_encoder };
    const assistant: Tokenizer.Marks = if (chat_config.dsv41_encoder)
        .{ .all_added = true, .keep = &dsv41_grounding }
    else
        .{ .ids = &chat_config.media_ids };
    var out: ?[]Message = null;
    for (messages, 0..) |m, i| {
        const is_assistant = std.mem.eql(u8, m.role, "assistant");
        const content = try tok.markControlTokens(arena, m.content, if (is_assistant) assistant else untrusted);
        const reasoning = if (m.reasoning_content) |r| try tok.markControlTokens(arena, r, assistant) else null;
        const calls = if (is_assistant and chat_config.dsv41_encoder) try markToolArguments(arena, tok, m.tool_calls orelse &.{}, assistant) else null;
        if (content == null and reasoning == null and calls == null) continue;
        if (out == null) out = try arena.dupe(Message, messages);
        if (content) |c| out.?[i].content = c;
        if (reasoning) |r| out.?[i].reasoning_content = r;
        if (calls) |c| out.?[i].tool_calls = c;
    }
    return out orelse messages;
}

/// The eight markers DeepSeek-V4.1's encoder leaves as control tokens in assistant text (`_GROUNDING_TOKENS`).
const dsv41_grounding = [_][]const u8{
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
};

/// DeepSeek accepts a JSON object encoded twice, and wraps a non-object as a single parameter.
fn argumentObject(arena: std.mem.Allocator, raw: []const u8) ![]const u8 {
    var text = std.mem.trim(u8, raw, " \r\n\t");
    if (std.mem.startsWith(u8, text, "\"")) {
        const inner = std.json.parseFromSliceLeaky([]const u8, arena, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => "",
        };
        text = std.mem.trim(u8, inner, " \r\n\t");
    }
    if (std.mem.startsWith(u8, text, "{") and try std.json.validate(arena, text)) return text;
    return std.json.Stringify.valueAlloc(arena, .{ .arguments = raw }, .{});
}

fn markToolArguments(arena: std.mem.Allocator, tok: *const Tokenizer, calls: []const ToolCall, marks: Tokenizer.Marks) !?[]const ToolCall {
    var out: ?[]ToolCall = null;
    for (calls, 0..) |tc, i| {
        const name = try tok.markControlTokens(arena, tc.name, .{ .all_added = true });
        const object = try argumentObject(arena, tc.arguments);
        const args = (try markJsonStrings(arena, tok, object, marks)) orelse object;
        if (name == null and args.ptr == tc.arguments.ptr and args.len == tc.arguments.len) continue;
        if (out == null) out = try arena.dupe(ToolCall, calls);
        out.?[i].name = name orelse tc.name;
        out.?[i].arguments = args;
    }
    return out;
}

fn markJsonStrings(arena: std.mem.Allocator, tok: *const Tokenizer, args: []const u8, marks: Tokenizer.Marks) !?[]const u8 {
    var scanner = std.json.Scanner.initCompleteInput(arena, args);
    defer scanner.deinit();
    var out: std.ArrayList(u8) = .empty;
    var copied: usize = 0;
    while (true) {
        const start = scanner.cursor;
        const token = scanner.nextAllocMax(arena, .alloc_if_needed, args.len) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return try tok.markControlTokens(arena, args, marks),
        };
        const value = switch (token) {
            .string, .allocated_string => |v| v,
            .end_of_document => break,
            else => continue,
        };
        const marked = (try tok.markControlTokens(arena, value, marks)) orelse continue;
        const quote = std.mem.indexOfScalarPos(u8, args, start, '"') orelse unreachable;
        try out.appendSlice(arena, args[copied..quote]);
        try out.appendSlice(arena, try std.json.Stringify.valueAlloc(arena, marked, .{}));
        copied = scanner.cursor;
    }
    if (copied == 0) return null;
    try out.appendSlice(arena, args[copied..]);
    return out.items;
}

/// DeepSeek-V4.1's `sort_tool_results_by_call_order`: in a run of user and tool turns, the tool results move into the
/// order of the latest assistant's calls (an id it does not name sorts as its first call, stably); user turns keep
/// their places. In place, before the render and the media walk, so images follow their results.
pub fn orderToolResults(allocator: std.mem.Allocator, messages: []Message, chat_config: *const ChatConfig) !void {
    if (!chat_config.dsv41_encoder) return;
    var calls: []const ToolCall = &.{};
    var i: usize = 0;
    while (i < messages.len) {
        const role = messages[i].role;
        if (std.mem.eql(u8, role, "assistant")) {
            if (messages[i].tool_calls) |tc| if (tc.len > 0) {
                calls = tc;
            };
            i += 1;
            continue;
        }
        if (!std.mem.eql(u8, role, "user") and !std.mem.eql(u8, role, "tool")) {
            i += 1;
            continue;
        }
        var end = i + 1;
        while (end < messages.len) : (end += 1) {
            if (std.mem.eql(u8, messages[end].role, "tool")) continue;
            if (messages[i].task != null or !std.mem.eql(u8, messages[end].role, "user")) break;
        }
        try sortRun(allocator, messages[i..end], calls);
        i = end;
    }
}

fn sortRun(allocator: std.mem.Allocator, run: []Message, calls: []const ToolCall) !void {
    if (calls.len < 2) return;
    var count: usize = 0;
    for (run) |m| {
        if (std.mem.eql(u8, m.role, "tool")) count += 1;
    }
    if (count < 2) return;

    var ranks: std.StringHashMapUnmanaged(usize) = .empty;
    defer ranks.deinit(allocator);
    for (calls, 0..) |tc, n| {
        if (tc.id.len != 0) try ranks.put(allocator, tc.id, n);
    }
    const Result = struct {
        rank: usize,
        message: Message,

        fn before(_: void, a: @This(), b: @This()) bool {
            return a.rank < b.rank;
        }
    };
    const results = try allocator.alloc(Result, count);
    defer allocator.free(results);
    var n: usize = 0;
    for (run) |m| {
        if (!std.mem.eql(u8, m.role, "tool")) continue;
        results[n] = .{ .rank = ranks.get(m.tool_call_id orelse "") orelse 0, .message = m };
        n += 1;
    }
    std.mem.sort(Result, results, {}, Result.before);
    n = 0;
    for (run) |*m| {
        if (!std.mem.eql(u8, m.role, "tool")) continue;
        m.* = results[n].message;
        n += 1;
    }
}

fn radioTestTokenizer(allocator: std.mem.Allocator) !Tokenizer {
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    errdefer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &buf);
        const text = try allocator.dupe(u8, buf[0..n]);
        try tok.vocab.put(text, @intCast(byte));
        try tok.id_to_token.put(@intCast(byte), text);
        try tok.unicode_to_byte.put(cp, @intCast(byte));
    }
    for ([_][]const u8{ "<image>", "<img>", "</img>" }, 1000..) |name, id| {
        const text = try allocator.dupe(u8, name);
        try tok.special_tokens.put(text, @intCast(id));
        try tok.id_to_token.put(@intCast(id), text);
    }
    return tok;
}

// ── tests ──

test "chat_template accepts HF's list-of-named-templates shape" {
    // Mistral-7B-Instruct-v0.3 ships a LIST (`default` + `tool_use`). Reading
    // it as `.string` panicked the process at load, so the checkpoint could
    // not be served at all.
    const a = std.testing.allocator;

    { // the shape that panicked: pick the entry named "default"
        const json =
            \\{"chat_template":[{"name":"tool_use","template":"TOOLS"},
            \\{"name":"default","template":"PLAIN"}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("PLAIN", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    { // no "default" named: fall back to the first usable entry
        const json =
            \\{"chat_template":[{"name":"tool_use","template":"TOOLS"}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("TOOLS", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    { // the ordinary string shape is untouched
        const json =
            \\{"chat_template":"BARE"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("BARE", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    { // junk shapes return null so the caller uses its jinja/family fallback
        const json =
            \\{"chat_template":[{"name":"x"},{"nope":1}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    try std.testing.expect(chatTemplateFromValue(null) == null);

    { // transformers >= 5 saves the template to chat_template.jinja and leaves
        // an `{% include %}` POINTER in tokenizer_config.json (mlx-community
        // Laguna-S-2.1-oQ4e-fast, issue #169). jinja.cpp has no `include`, so
        // taking the pointer literally fails the render and SILENTLY drops to
        // the generic fallback — wrong-family markers the model then echoes.
        // Read it as "no inline template" so the sidecar file is used.
        const json =
            \\{"chat_template":"{% include 'chat_template.jinja' %}"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    { // whitespace/dash variants are the same pointer
        const json =
            \\{"chat_template":"\n  {%- include \"chat_template.jinja\" -%}\n"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    { // a real template that merely CONTAINS the word include is untouched
        const json =
            \\{"chat_template":"{% if x %}include{% endif %}"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) != null);
    }
}

test "leadingBlockEnd: a first request's system turn ends where its first user message's text begins" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{ .chat_template = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .renders_tool_turn = true };
    const first = [_]Message{ .{ .role = "system", .content = "You are a helper." }, .{ .role = "user", .content = "task one" } };
    const ids = try formatChat(a, &tok, &first, &config, null, null, false, null, false);
    defer a.free(ids);
    const b = leadingBlockEnd(a, &tok, &first, &config, null, null, false, null, ids);
    const head = try tok.decode(a, ids[0..b], false);
    defer a.free(head);
    try std.testing.expectEqualStrings("[system]You are a helper.[user]", head);

    const later = [_]Message{ first[0], first[1], .{ .role = "assistant", .content = "ok" }, .{ .role = "user", .content = "next" } };
    try std.testing.expectEqual(@as(u32, 0), leadingBlockEnd(a, &tok, &later, &config, null, null, false, null, ids));
}

test "formatChat: add_bos_token gives one BOS, also when the template writes its own (Gemma 3)" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const bos_text = try a.dupe(u8, "<bos>");
    try tok.special_tokens.put(bos_text, 2000);
    try tok.id_to_token.put(2000, bos_text);
    tok.bos_id = 2000;
    const messages = [_]Message{.{ .role = "user", .content = "hi" }};
    for ([_][]const u8{ "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", "{% for m in messages %}{{ m.content }}{% endfor %}" }) |template| {
        const config = ChatConfig{ .chat_template = template, .bos_token = "<bos>", .eos_token = null, .add_bos_token = true, .allocator = a, .renders_tool_turn = true };
        const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
        defer a.free(ids);
        try std.testing.expectEqual(@as(u32, 2000), ids[0]);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{2000}));
    }
}

test "RADIO video placeholders: literal HTML stays text in every role" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role + ':' }}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'video' %}{{ '<video>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .renders_tool_turn = true,
        .video_placeholder = "<img>",
    };
    for ([_][]const u8{ "system", "user", "assistant", "tool" }) |role| {
        const messages = [_]Message{.{ .role = role, .content = "How do I autoplay a <video> element?" }};
        const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
        defer a.free(ids);
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{1001}));
        const text = try tok.decode(a, ids, false);
        defer a.free(text);
        try std.testing.expect(std.mem.indexOf(u8, text, "<video>") != null);
    }
}

test "RADIO video placeholders: only attached clips create video atoms" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'video' %}{{ '<video>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .video_placeholder = "<img>",
    };
    const clips = [_]VideoData{.{ .pixels = "", .grid_t = 128, .grid_h = 32, .grid_w = 32 }};
    const images = [_]ImageData{.{ .pixels = "", .width = 32, .height = 32 }};
    const messages = [_]Message{.{ .role = "user", .content = "Explain this <video> element and the clip.", .images = &images, .videos = &clips }};
    const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1001}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1000}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "<video>") != null);
}

test "formatChat: a media placeholder spelled in an assistant's answer or reasoning stays text" {
    // Bar: only the attached image renders the placeholder id.
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role + ':' }}{% if m.reasoning_content is defined %}{{ m.reasoning_content }}{% endif %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .renders_tool_turn = true,
        .media_ids = .{ 1000, 0, 0 },
    };
    const images = [_]ImageData{.{ .pixels = "", .width = 32, .height = 32 }};
    const messages = [_]Message{
        .{ .role = "user", .content = "Look.", .images = &images },
        .{ .role = "assistant", .content = "a <image> frame", .reasoning_content = "accent <image> for the strip" },
        .{ .role = "user", .content = "Again." },
    };
    const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1000}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "accent <image> for the strip") != null);
}

test "orderToolResults: a DeepSeek-V4.1 run's tool results take the preceding assistant's call order" {
    // Bar: encoding.py's sort_tool_results_by_call_order, byte for byte, user text left in its slot.
    const a = testing.allocator;
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "w", .arguments = "{\"city\":\"Paris\"}" },
        .{ .id = "b", .name = "w", .arguments = "{\"city\":\"Rome\"}" },
    };
    var messages = [_]Message{
        .{ .role = "user", .content = "Weather?" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "Rome", .tool_call_id = "b" },
        .{ .role = "user", .content = "Also" },
        .{ .role = "tool", .content = "Paris", .tool_call_id = "a" },
    };
    const config = ChatConfig{
        .chat_template = @embedFile("../../fixtures/dsv41_chat_template.jinja"),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .dsv41_encoder = true,
    };
    var unchanged = messages;
    try orderToolResults(testing.allocator, &unchanged, &.{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a });
    try testing.expectEqualStrings("Rome", unchanged[2].content);

    try orderToolResults(testing.allocator, &messages, &config);
    const rendered = try renderChatTemplate(a, &messages, &config, null, null, false, null, false);
    defer a.free(rendered);
    try testing.expectEqualStrings("<｜begin▁of▁sentence｜><｜User｜>Weather?<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n" ++
        "<｜DSML｜ invoke name=\"w\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"w\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Rome</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" ++
        "</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>Paris</tool_result>\n\nAlso\n\n<tool_result>Rome</tool_result><｜Assistant｜></think>", rendered);
}

test "orderToolResults: an unknown or missing call id sorts as the first call, stably; a lone result never moves" {
    const a = testing.allocator;
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "w", .arguments = "{}" }, .{ .id = "b", .name = "w", .arguments = "{}" }, .{ .id = "c", .name = "w", .arguments = "{}" },
    };
    const config = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .dsv41_encoder = true };
    var messages = [_]Message{
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "c", .tool_call_id = "c" },
        .{ .role = "tool", .content = "x", .tool_call_id = "zz" },
        .{ .role = "tool", .content = "b", .tool_call_id = "b" },
        .{ .role = "tool", .content = "y" },
        .{ .role = "tool", .content = "a", .tool_call_id = "a" },
    };
    try orderToolResults(testing.allocator, &messages, &config);
    for ([_][]const u8{ "x", "y", "a", "b", "c" }, messages[1..]) |want, m| try testing.expectEqualStrings(want, m.content);
}

test "DeepSeek Flash 1214 orderToolResults: a repeated id takes its last call position" {
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "w", .arguments = "{}" },
        .{ .id = "b", .name = "w", .arguments = "{}" },
        .{ .id = "a", .name = "w", .arguments = "{}" },
    };
    var messages = [_]Message{
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "a", .tool_call_id = "a" },
        .{ .role = "tool", .content = "b", .tool_call_id = "b" },
    };
    const config = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator, .dsv41_encoder = true };
    try orderToolResults(testing.allocator, &messages, &config);
    try testing.expectEqualStrings("b", messages[1].content);
    try testing.expectEqualStrings("a", messages[2].content);
}

/// Byte-level test tokenizer with DeepSeek's think tag (template-written), DSML marker (template-written) and a
/// grounding marker (flagged special).
fn dsv41TestTokenizer(allocator: std.mem.Allocator) !Tokenizer {
    var tok = try radioTestTokenizer(allocator);
    errdefer tok.deinit();
    for ([_][]const u8{ "<think>", "｜DSML｜", "<｜box｜>" }, 1100..) |name, id| {
        const text = try allocator.dupe(u8, name);
        try tok.special_tokens.put(text, @intCast(id));
        try tok.id_to_token.put(@intCast(id), text);
    }
    const flagged = try allocator.alloc(tokenizer_mod.FlaggedSpecial, 1);
    flagged[0] = .{ .id = 1102, .content = tok.id_to_token.get(1102).? };
    tok.flagged_specials = flagged;
    return tok;
}

test "formatChat: DeepSeek-V4.1's assistant turns keep only the grounding markers as control tokens" {
    // Bar: encoding.py's tokenize_prompt; a think tag or DSML marker the assistant wrote, in its answer, reasoning
    // or tool arguments (an escaped spelling included), is text.
    const a = testing.allocator;
    var tok = try dsv41TestTokenizer(a);
    defer tok.deinit();
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "run", .arguments = "{\"code\":\"x｜DSML｜y\"}" },
        .{ .id = "b", .name = "run", .arguments = "{\"code\":\"x\\uff5cDSML\\uff5cy\"}" },
    };
    const messages = [_]Message{
        .{ .role = "user", .content = "u" },
        .{ .role = "assistant", .content = "c<think>d<｜box｜>", .reasoning_content = "r<think>", .tool_calls = &calls },
    };
    var config = ChatConfig{
        .chat_template = "<think>{% for m in messages %}{{ m['role'] }}:{% if m['reasoning_content'] %}{{ m['reasoning_content'] }}{% endif %}{{ m['content'] }}{% if m['tool_calls'] %}{% for tc in m['tool_calls'] %}<｜DSML｜{{ tc['function']['arguments']['code'] }}{% endfor %}{% endif %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .renders_tool_turn = true,
        .dsv41_encoder = true,
    };
    const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(ids);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1100}));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u32, ids, &.{1101}));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1102}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "x｜DSML｜y<｜DSML｜x｜DSML｜y") != null);

    // Any other model keeps the assistant's specials, as before.
    config.dsv41_encoder = false;
    const plain = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(plain);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u32, plain, &.{1100}));
}

test "loadChatConfig: a pack whose HF tokenizer sits in tokenizer-compat/ reads its config and template there" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"qwen4_moe\"}" });
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/chat_template.jinja", .data = "COMPAT" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings("COMPAT", cc.chat_template);
}

test "loadChatConfig: a template-less Qwen4 pack (oMLX ships Qwen's Python encoder) gets Qwen's pinned template" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"qwen4_moe\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(@embedFile("../../fixtures/qwen4_chat_template.jinja"), cc.chat_template);
}

test "loadChatConfig: template-less deepseek_v4 checkpoint gets the embedded DSV4 template" {
    // pipenetwork REAP builds ship NO chat_template (their python package
    // does its own encoding) — the generic fallback renders wrong-family
    // markers and the model degenerates into echoing them (live:
    // pi against REAP37 looped `<start_of_turn>model`). A deepseek_v4
    // checkpoint with no template must get OUR byte-pinned transcription.
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"deepseek_v4\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const dir_path = pbuf[0..plen];

    var cc = try loadChatConfig(io, allocator, dir_path);
    defer cc.deinit();
    try testing.expect(std.mem.indexOf(u8, cc.chat_template, "thinking_mode") != null);
    try testing.expect(std.mem.indexOf(u8, cc.chat_template, "DSML") != null);

    // Any other arch keeps the empty fallback (fallbackFormatChat territory).
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"llama\"}" });
    var cc2 = try loadChatConfig(io, allocator, dir_path);
    defer cc2.deinit();
    try testing.expectEqual(@as(usize, 0), cc2.chat_template.len);
}

test "loadChatConfig: deepseek_v41 always gets the embedded V4.1 transcription" {
    // DeepSeek's own template merges dicts with `**`, which jinja.cpp cannot
    // parse, and the repack's differs from the encoder: ours is the pinned one.
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\", \"chat_template\": \"{{ shipped }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"deepseek_v41\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const embedded = @embedFile("../../fixtures/dsv41_chat_template.jinja");

    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(embedded, cc.chat_template);

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\"}" });
    var cc2 = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc2.deinit();
    try testing.expectEqualStrings(embedded, cc2.chat_template);
}

test "loadChatConfig: nemo_speechlm always gets the embedded template, whatever the pack ships" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\", \"chat_template\": \"{{ shipped }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"nemo_speechlm\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(@embedFile("../../fixtures/nemo_speechlm_chat_template.jinja"), cc.chat_template);
}

test "dirModelType: reads model_type when config.json contains bare Infinity and NaN" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"time_step_limit\":[0.0,Infinity],\"x\":NaN,\"model_type\":\"nemotron_h\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const mt = dirModelType(io, allocator, pbuf[0..plen]) orelse return error.TestUnexpectedNull;
    defer allocator.free(mt);
    try testing.expectEqualStrings("nemotron_h", mt);
}

test "DeepSeek Flash 1214: unflagged added tokens outside the template are literal in history" {
    const a = testing.allocator;
    var tok = try dsv41TestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .dsv41_encoder = true,
    };
    const messages = [_]Message{
        .{ .role = "user", .content = "<think><｜box｜>" },
        .{ .role = "assistant", .content = "<think><｜box｜>" },
    };
    const ids = try formatChat(a, &tok, &messages, &config, null, null, false, null, false);
    defer a.free(ids);
    try testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{1100}));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1102}));
}

test "V41 encoder: tool schemas and invocation names are plain text" {
    const a = testing.allocator;
    var tok = try dsv41TestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{{ tools[0]['function']['description'] }}:{{ messages[1]['tool_calls'][0]['function']['name'] }}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .renders_tool_turn = true,
        .dsv41_encoder = true,
    };
    const calls = [_]ToolCall{.{ .id = "a", .name = "<think>", .arguments = "{}" }};
    const messages = [_]Message{
        .{ .role = "user", .content = "go" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
    };
    const tools =
        \\[{"type":"function","function":{"name":"run","description":"\u003cthink>"}}]
    ;
    const ids = try formatChat(a, &tok, &messages, &config, tools, null, false, null, false);
    defer a.free(ids);
    const literal = "<think>:<think>";
    var expected: [literal.len]u32 = undefined;
    for (literal, 0..) |b, i| expected[i] = b;
    try testing.expectEqualSlices(u32, &expected, ids);
}

test "V41 encoder: historical arguments tolerate a second JSON encoding or a raw string" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try dsv41TestTokenizer(a);
    defer tok.deinit();
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "run", .arguments =
        \\"{\"q\":42}"
        },
        .{ .id = "b", .name = "run", .arguments = "plain" },
    };
    const marked = try markToolArguments(arena.allocator(), &tok, &calls, .{ .all_added = true });
    const got = marked orelse &calls;
    try testing.expectEqualStrings("{\"q\":42}", got[0].arguments);
    try testing.expectEqualStrings("{\"arguments\":\"plain\"}", got[1].arguments);
}

test "V41 encoder: a user after a task starts a new result group" {
    const a = testing.allocator;
    const calls = [_]ToolCall{
        .{ .id = "a", .name = "lookup", .arguments = "{}" },
        .{ .id = "b", .name = "lookup", .arguments = "{}" },
    };
    var messages = [_]Message{
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "user", .content = "task", .task = .query },
        .{ .role = "tool", .content = "B", .tool_call_id = "b" },
        .{ .role = "user", .content = "new" },
        .{ .role = "tool", .content = "A", .tool_call_id = "a" },
    };
    try orderToolResults(a, &messages, &.{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .dsv41_encoder = true });
    try testing.expectEqualStrings("B", messages[2].content);
    try testing.expectEqualStrings("A", messages[4].content);
}

test "V41 encoder: forced tool instructions preserve literal control spellings" {
    const a = testing.allocator;
    var tok = try dsv41TestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{{ messages[0]['content'] }}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
        .dsv41_encoder = true,
    };
    const instruction = try @import("tools/tool_choice.zig").toolChoiceInstruction(a, .{ .name = "search::run<think>" });
    defer a.free(instruction);
    const ids = try formatChat(a, &tok, &.{.{ .role = "user", .content = "go" }}, &config, null, instruction, true, null, false);
    defer a.free(ids);
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "search::run<think>") != null);
    try testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{1100}));
}
