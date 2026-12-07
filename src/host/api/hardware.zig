//! /props `hardware`: the GPU this server runs on and whether its M5 neural accelerators (NAX) serve the tensor-unit
//! kernels. Read once at boot, before any connection thread exists, so a request never touches MLX for it.

const std = @import("std");
const device = @import("../../mlx/device.zig");
const kv_mpp = @import("../../sdk/blocks/attention/kv_mpp.zig");

pub const Hardware = struct {
    gpu: []const u8 = "",
    gpu_gen: u32 = 0,
    gpu_cores: u32 = 0,
    neural_accelerators: bool = false,
    status: []const u8 = "",
};

var snapshot: Hardware = .{};
var gpu_buf: [128]u8 = undefined;

/// Boot only: reads MLX device info and sysctl on the calling thread.
pub fn capture() void {
    const d = device.device();
    var ver_buf: [64]u8 = undefined;
    snapshot = from(d, device.gpuArchitecture(&gpu_buf) orelse "", device.macosProductVersion(&ver_buf) orelse "");
}

/// The status line follows the same `nax` flag the kernels gate on, so `--no-nax` reads as off.
fn from(d: device.Device, arch: []const u8, os_ver: []const u8) Hardware {
    const status = if (d.nax)
        "on (M5 neural accelerators)"
    else if (std.mem.startsWith(u8, device.naxStatusFrom(arch, os_ver), "on"))
        "off (turned off on this server: --no-nax or FORCE_GPU_FAMILY_FALLBACK)"
    else
        device.naxStatusFrom(arch, os_ver);
    return .{ .gpu = arch, .gpu_gen = d.gen, .gpu_cores = d.gpu_cores, .neural_accelerators = d.nax, .status = status };
}

pub fn current() Hardware {
    return snapshot;
}

/// The leading-comma `"hardware"` fragment spliced into a /props body.
pub fn propsJson(allocator: std.mem.Allocator, h: Hardware) ![]u8 {
    const obj = try std.json.Stringify.valueAlloc(allocator, h, .{});
    defer allocator.free(obj);
    return std.fmt.allocPrint(allocator, ",\"hardware\":{s}", .{obj});
}

/// Whether a loaded model's few-row attention runs on the tensor units, and why not; the same verdict
/// `kv_mpp.serves` gives per layer, plus the model-level facts it never sees.
pub const NaxAttention = struct { serves: bool, reason: []const u8 };

pub const NaxModel = struct {
    /// The MLX engine on a plugin that calls the arms (qwen4_exp, Fusion included).
    wired: bool,
    gqa: u32,
    head_dim: u32,
    packed_kv: bool,
};

pub fn naxAttentionFor(h: Hardware, m: NaxModel, killed: bool) NaxAttention {
    if (!m.wired) return .{ .serves = false, .reason = "model" };
    if (!kv_mpp.servesShape(@intCast(m.gqa), 1, @intCast(m.head_dim))) return .{ .serves = false, .reason = "shape" };
    if (m.packed_kv) return .{ .serves = false, .reason = "packed_kv" };
    if (!h.neural_accelerators) return .{ .serves = false, .reason = "no_neural_accelerators" };
    if (killed) return .{ .serves = false, .reason = "disabled" };
    return .{ .serves = true, .reason = "on" };
}

pub fn naxAttentionKilled() bool {
    return !kv_mpp.enabled();
}

/// The leading-comma `"nax_attention"` fragment.
pub fn naxAttentionJson(allocator: std.mem.Allocator, n: NaxAttention) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"nax_attention\":{{\"serves\":{},\"reason\":\"{s}\"}}", .{ n.serves, n.reason });
}

const testing = std.testing;

test "hardware props: names the GPU and whether its neural accelerators serve" {
    const frag = try propsJson(testing.allocator, .{ .gpu = "applegpu_g17s", .gpu_cores = 40, .neural_accelerators = true, .status = "on (M5 neural accelerators)" });
    defer testing.allocator.free(frag);
    try testing.expect(std.mem.startsWith(u8, frag, ",\"hardware\":"));
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, frag[",\"hardware\":".len..], .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try testing.expectEqualStrings("applegpu_g17s", o.get("gpu").?.string);
    try testing.expectEqual(@as(i64, 40), o.get("gpu_cores").?.integer);
    try testing.expect(o.get("neural_accelerators").?.bool);
    try testing.expectEqualStrings("on (M5 neural accelerators)", o.get("status").?.string);
}

test "hardware props: an older GPU reports no accelerators" {
    const frag = try propsJson(testing.allocator, from(.{ .gen = 14, .gpu_cores = 38 }, "applegpu_g14s", "26.3"));
    defer testing.allocator.free(frag);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, frag[",\"hardware\":".len..], .{});
    defer parsed.deinit();
    try testing.expect(!parsed.value.object.get("neural_accelerators").?.bool);
    try testing.expectEqualStrings("off (requires M5-class GPU)", parsed.value.object.get("status").?.string);
}

test "hardware props: --no-nax on an M5 reads as off, never contradicting the flag" {
    const h = from(.{ .gen = 17, .nax = false }, "applegpu_g17s", "26.3");
    try testing.expect(!h.neural_accelerators);
    try testing.expectEqualStrings("off (turned off on this server: --no-nax or FORCE_GPU_FAMILY_FALLBACK)", h.status);
    const on = from(.{ .gen = 17, .nax = true }, "applegpu_g17s", "26.3");
    try testing.expectEqualStrings("on (M5 neural accelerators)", on.status);
    try testing.expectEqual(@as(u32, 17), on.gpu_gen);
}

test "nax attention props: serves Flash-Next's GQA 12 on an M5 only, and names why not" {
    const m5 = Hardware{ .gpu_gen = 17, .neural_accelerators = true };
    const flash = NaxModel{ .wired = true, .gqa = 12, .head_dim = 256, .packed_kv = false };
    try testing.expectEqualDeep(NaxAttention{ .serves = true, .reason = "on" }, naxAttentionFor(m5, flash, false));
    try testing.expectEqualStrings("disabled", naxAttentionFor(m5, flash, true).reason);
    try testing.expectEqualStrings("no_neural_accelerators", naxAttentionFor(.{ .gpu_gen = 14 }, flash, false).reason);
    var gq8 = flash;
    gq8.gqa = 8;
    try testing.expectEqualStrings("shape", naxAttentionFor(m5, gq8, false).reason);
    var packed_kv = flash;
    packed_kv.packed_kv = true;
    try testing.expectEqualStrings("packed_kv", naxAttentionFor(m5, packed_kv, false).reason);
    var other = flash;
    other.wired = false;
    try testing.expectEqualStrings("model", naxAttentionFor(m5, other, false).reason);
    const frag = try naxAttentionJson(testing.allocator, naxAttentionFor(m5, flash, false));
    defer testing.allocator.free(frag);
    try testing.expectEqualStrings(",\"nax_attention\":{\"serves\":true,\"reason\":\"on\"}", frag);
}
