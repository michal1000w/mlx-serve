//! Stamps per-model settings onto a config at every load site.

const std = @import("std");
const model_mod = @import("../../sdk/config/model.zig");
const chat_mod = @import("../chat/chat.zig");
const model_settings = @import("model_settings.zig");
const fusion = @import("../../engines/mlx/fusion.zig");
const log = @import("../../sdk/util/log.zig");
const ModelConfig = model_mod.ModelConfig;
const ChatConfig = chat_mod.ChatConfig;
const testing = std.testing;

/// Both load construction sites (here and main.zig's startup load) stamp the
/// per-model settings onto the config the bills and defaults read.
/// The kwargs strings MOVE to the freshly loaded `chat_config` (same allocator).
/// The launch flags a model's own setting outranks: `--no-mtp` stamps the head off, `--fusion` serves every type
/// Fusion supports as Fusion.
pub const LaunchDefaults = struct { mtp: bool = true, fusion: bool = false };

pub fn applyModelSettings(config: *ModelConfig, chat_config: *ChatConfig, o: *model_settings.Override, launch: LaunchDefaults) void {
    config.settings_key = settingsKey(o.*);
    config.ctx_override = o.ctx_size orelse 0;
    config.kv_quant_override = o.kv_quant;
    config.mtp_override = o.mtp orelse if (launch.mtp) null else false;
    config.mtp_acceptance_override = o.mtp_acceptance;
    config.mtp_greedy_tail_override = o.mtp_greedy_tail;
    config.int8_prefill_override = o.int8_prefill;
    config.lm_head_mxfp8_override = o.lm_head_mxfp8;
    config.ane_override = o.aneChoice();
    // A legacy `ane: true` still picks the Neural Engine over the launch-wide Fusion.
    const want_fusion = if (o.engine) |e| e == .fusion else launch.fusion and o.ane != true;
    config.fusion = want_fusion and fusion.supportsModelType(config.model_type);
    if (o.fusionChoice() and !config.fusion) log.warn("[fusion] engine \"fusion\" does not serve model type {s}; serving it on MLX\n", .{config.model_type});
    config.stream_experts_override = o.stream_experts;
    config.drafter_override = o.drafter;
    o.drafter = null;
    chat_config.chat_template_kwargs = o.chat_template_kwargs;
    o.chat_template_kwargs = null;
}

/// The model's whole settings entry as one hash: every field, so a setting added later joins the load key.
pub fn settingsKey(o: model_settings.Override) u64 {
    var h = std.hash.Wyhash.init(0);
    @import("served_context.zig").hashAll(&h, o);
    return h.final();
}

// ── tests ──

test "applyModelSettings: engine fusion turns Fusion on for a supported type only" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    for ([_]struct { mt: []const u8, engine: ?model_settings.Engine, want: bool }{
        .{ .mt = "qwen4_exp", .engine = .fusion, .want = true },
        .{ .mt = "qwen4_exp", .engine = .mlx, .want = false },
        .{ .mt = "qwen4_exp", .engine = null, .want = false },
        .{ .mt = "gemma4", .engine = .fusion, .want = false },
    }) |c| {
        var cfg = ModelConfig{ .model_type = c.mt };
        var o = model_settings.Override{ .engine = c.engine };
        applyModelSettings(&cfg, &cc, &o, .{});
        try testing.expectEqual(c.want, cfg.fusion);
        try testing.expectEqual(false, cfg.ane_override orelse false);
    }
}

test "applyModelSettings: --fusion serves every supported type as Fusion unless the model names its engine" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    for ([_]struct { mt: []const u8, engine: ?model_settings.Engine, ane: ?bool = null, want: bool }{
        .{ .mt = "qwen4_exp", .engine = null, .want = true },
        .{ .mt = "qwen4_exp", .engine = null, .ane = true, .want = false },
        .{ .mt = "qwen4_moe", .engine = null, .want = true },
        .{ .mt = "qwen4_exp", .engine = .mlx, .want = false },
        .{ .mt = "qwen4_exp", .engine = .ane, .want = false },
        .{ .mt = "gemma4", .engine = null, .want = false },
    }) |c| {
        var cfg = ModelConfig{ .model_type = c.mt };
        var o = model_settings.Override{ .engine = c.engine, .ane = c.ane };
        applyModelSettings(&cfg, &cc, &o, .{ .fusion = true });
        errdefer std.debug.print("case {s} {any}\n", .{ c.mt, c.engine });
        try testing.expectEqual(c.want, cfg.fusion);
    }
}

test "applyModelSettings: model MTP setting outranks the launch default" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    for ([_]struct { flag: bool, setting: ?bool, want: ?bool }{
        .{ .flag = false, .setting = null, .want = false },
        .{ .flag = false, .setting = true, .want = true },
        .{ .flag = false, .setting = false, .want = false },
        .{ .flag = true, .setting = null, .want = null },
        .{ .flag = true, .setting = false, .want = false },
        .{ .flag = true, .setting = true, .want = true },
    }) |c| {
        var cfg = ModelConfig{};
        var o = model_settings.Override{ .mtp = c.setting };
        applyModelSettings(&cfg, &cc, &o, .{ .mtp = c.flag });
        try testing.expectEqual(c.want, cfg.mtp_override);
    }
}
