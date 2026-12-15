//! An MLX IO reader whose reads bypass the page cache (mlx-stream's, MIT). MLX's own safetensors reader is a plain
//! open + pread, so a load leaves the file's pages cached beside the array buffers: a pack near the RAM size then
//! has its weights compressed under the cache until the kernel kills the process. This one opens the file with
//! F_NOCACHE and read-ahead off; `mlx_load_safetensors_reader` reads the header through `read` and each tensor
//! through `read_at_offset`. Darwin only. A failed read panics naming the file, as MLX's own reader throws.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");

/// Per-worker staging buffer: page-aligned (the page allocator), a multiple of every page size.
const stage_bytes: usize = 4 << 20;
/// Stack staging ceiling for tiny tensors (norms, biases, scales) to avoid per-tensor mmap/munmap.
const small_stage_bytes: usize = 32 << 10;
/// Tensors at or above this size fan out across `parallel_workers` concurrent `pread` calls (>= 2 MiB/worker).
const parallel_threshold: usize = 8 << 20;
const parallel_workers: usize = 4;

/// The reader's state, freed by MLX (`free`) once no array it loaded needs it. C allocator: MLX may free it
/// from an IO thread.
const Desc = struct {
    fd: std.c.fd_t,
    size: u64,
    /// The sequential position (`read`, `seek`, `tell`: the header parse).
    pos: u64 = 0,
    label: [:0]u8,
    virtual_header: ?[]const u8 = null,
    physical_payload_start: u64 = 0,

    fn open(path: [:0]const u8) !*Desc {
        if (comptime !builtin.os.tag.isDarwin()) return error.NoCacheUnsupported;
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        errdefer _ = std.c.close(fd);
        if (std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)) != 0 or std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0)) != 0) return error.NoCacheFcntl;
        const size = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (size < 0) return error.NoCacheStat;
        const a = std.heap.c_allocator;
        const d = try a.create(Desc);
        errdefer a.destroy(d);
        d.* = .{ .fd = fd, .size = @intCast(size), .label = try a.dupeSentinel(u8, path, 0) };
        return d;
    }

    /// MLX's ShapeElem is signed 32-bit. CVQ kernels consume the code bytes as a
    /// flat buffer, so expose oversized one-dimensional blobs as two dimensions.
    fn normalizePackedHeader(d: *Desc) !void {
        const a = std.heap.c_allocator;
        var length: [8]u8 = undefined;
        if (d.size < length.len) return error.InvalidSafetensorsHeader;
        d.readAt(&length, 0);
        const header_len = std.mem.readInt(u64, &length, .little);
        const max_header_len = 100_000_000; // MLX's safetensors parser limit.
        if (header_len == 0 or header_len >= max_header_len or header_len > d.size - length.len)
            return error.InvalidSafetensorsHeader;
        const raw = try a.alloc(u8, header_len);
        defer a.free(raw);
        d.readAt(raw, length.len);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;

        var changed = false;
        var tensors = parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            if (!std.mem.endsWith(u8, entry.key_ptr.*, ".cvq_v2_codes")) continue;
            const tensor = entry.value_ptr;
            if (tensor.* != .object) continue;
            const dtype = tensor.object.get("dtype") orelse continue;
            if (dtype != .string or !std.mem.eql(u8, dtype.string, "U8")) continue;
            const shape = tensor.object.getPtr("shape") orelse continue;
            if (shape.* != .array or shape.array.items.len != 1) continue;
            const dim = shape.array.items[0];
            if (dim != .integer or dim.integer <= std.math.maxInt(i32)) continue;
            const block = 65536;
            if (@rem(dim.integer, block) != 0 or @divExact(dim.integer, block) > std.math.maxInt(i32))
                return error.UnsupportedPackedShape;
            try shape.array.append(.{ .integer = block });
            shape.array.items[0] = .{ .integer = @divExact(dim.integer, block) };
            changed = true;
        }
        if (!changed) return;

        var header: std.Io.Writer.Allocating = .init(a);
        defer header.deinit();
        try header.writer.writeAll(&length);
        try std.json.Stringify.value(parsed.value, .{}, &header.writer);
        const virtual_len = header.written().len - length.len;
        if (virtual_len >= max_header_len) return error.InvalidSafetensorsHeader;
        std.mem.writeInt(u64, header.written()[0..8], virtual_len, .little);
        d.virtual_header = try header.toOwnedSlice();
        d.physical_payload_start = length.len + header_len;
    }

    fn logicalSize(d: *const Desc) u64 {
        const header = d.virtual_header orelse return d.size;
        return d.size - d.physical_payload_start + header.len;
    }

    fn readVirtual(d: *const Desc, buf: []u8, off: u64) void {
        const header = d.virtual_header orelse return d.readAt(buf, off);
        if (off >= header.len)
            return d.readAt(buf, d.physical_payload_start + (off - header.len));

        const n = @min(buf.len, header.len - off);
        @memcpy(buf[0..n], header[off..][0..n]);
        if (n < buf.len) d.readAt(buf[n..], d.physical_payload_start);
    }

    fn preadAligned(d: *const Desc, dst: [*]u8, len: usize, need: usize, off: u64) void {
        var got: usize = 0;
        while (got < need) {
            const n = std.c.pread(d.fd, dst + got, len - got, @intCast(off + got));
            if (n < 0) {
                if (std.c._errno().* == @backingInt(std.posix.E.INTR)) continue;
                std.debug.panic("nocache reader: {s}: pread of {d} B at {d} failed, errno {d}", .{ d.label, len - got, off + got, std.c._errno().* });
            }
            if (n == 0) std.debug.panic("nocache reader: {s}: short read at {d} ({d} B file)", .{ d.label, off + got, d.size });
            got += @intCast(n);
        }
    }

    /// Isolated (`noinline`) so non-tiny `readRange` calls never reserve a 32 KiB frame on MLX's pthread stack.
    noinline fn readSmall(d: *const Desc, buf: []u8, off: u64, a0: u64, need: usize, page_usize: usize) void {
        var stack_stage: [small_stage_bytes]u8 align(16384) = undefined;
        const len = std.mem.alignForward(usize, need, page_usize);
        d.preadAligned(&stack_stage, len, need, a0);
        const s0: usize = @intCast(off - a0);
        @memcpy(buf, stack_stage[s0..][0..buf.len]);
    }

    /// Single-threaded uncached read of `buf.len` bytes at `off` into `buf`.
    /// macOS honours F_NOCACHE only for page-aligned reads (offset, length and destination).
    fn readRange(d: *const Desc, buf: []u8, off: u64) void {
        if (buf.len == 0) return;
        const page_usize = std.heap.pageSize();
        const page: u64 = page_usize;

        const a0_first = off - off % page;
        const span_first = (off + buf.len) - a0_first;
        if (page <= 16384 and span_first <= small_stage_bytes) {
            d.readSmall(buf, off, a0_first, @intCast(span_first), page_usize);
            return;
        }

        const alloc_len = @min(stage_bytes, std.mem.alignForward(usize, @intCast(@min(span_first, stage_bytes)), page_usize));
        var stage: ?[]u8 = null;
        defer if (stage) |s| std.heap.page_allocator.free(s);

        var pos = off;
        const end = off + buf.len;
        var out: usize = 0;
        while (pos < end) {
            const rem: usize = @intCast(end - pos);
            if (pos % page == 0 and @intFromPtr(buf.ptr + out) % page_usize == 0 and rem >= page_usize) {
                const direct_len = @min(stage_bytes, rem - (rem % page_usize));
                d.preadAligned(buf.ptr + out, direct_len, direct_len, pos);
                out += direct_len;
                pos += direct_len;
                continue;
            }
            const s = stage orelse blk: {
                const buf_stage = std.heap.page_allocator.alloc(u8, alloc_len) catch
                    std.debug.panic("nocache reader: {s}: no {d} B staging buffer", .{ d.label, alloc_len });
                stage = buf_stage;
                break :blk buf_stage;
            };
            const a0 = pos - pos % page;
            const want_end = @min(end, a0 + alloc_len);
            const need: usize = @intCast(want_end - a0);
            const len = std.mem.alignForward(usize, need, page_usize);
            d.preadAligned(s.ptr, len, need, a0);
            const s0: usize = @intCast(pos - a0);
            @memcpy(buf[out..][0 .. need - s0], s[s0..need]);
            out += need - s0;
            pos = want_end;
        }
    }

    /// `buf.len` bytes at `off` through page-aligned uncached reads; large tensors fan out across
    /// `parallel_workers` threads so NVMe queue depth saturates multi-GB/s Apple Silicon SSDs.
    fn readAt(d: *const Desc, buf: []u8, off: u64) void {
        if (buf.len == 0) return;
        if (buf.len < parallel_threshold) {
            d.readRange(buf, off);
            return;
        }

        const page: u64 = std.heap.pageSize();
        const chunk_raw = buf.len / parallel_workers;
        var slices: [parallel_workers]struct { buf: []u8, off: u64 } = undefined;
        var n_slices: usize = 0;
        var cur_out: usize = 0;
        for (0..parallel_workers) |i| {
            if (cur_out >= buf.len) break;
            const slice_off = off + cur_out;
            var next_out = if (i + 1 == parallel_workers) buf.len else @min(buf.len, cur_out + chunk_raw);
            if (next_out < buf.len) {
                const aligned_off = std.mem.alignForward(u64, off + next_out, page);
                next_out = @min(buf.len, @as(usize, @intCast(aligned_off - off)));
            }
            if (next_out <= cur_out) continue;
            slices[n_slices] = .{ .buf = buf[cur_out..next_out], .off = slice_off };
            n_slices += 1;
            cur_out = next_out;
        }

        if (n_slices <= 1) {
            d.readRange(buf, off);
            return;
        }

        var threads: [parallel_workers - 1]?std.Thread = @splat(null);
        for (1..n_slices) |i| {
            threads[i - 1] = std.Thread.spawn(.{ .stack_size = 256 << 10 }, Desc.readRange, .{ d, slices[i].buf, slices[i].off }) catch null;
        }
        d.readRange(slices[0].buf, slices[0].off);
        for (1..n_slices) |i| {
            if (threads[i - 1]) |th| {
                th.join();
            } else {
                d.readRange(slices[i].buf, slices[i].off);
            }
        }
    }
};

fn of(ctx: ?*anyopaque) *Desc {
    return @ptrCast(@alignCast(ctx.?));
}

fn isOpen(ctx: ?*anyopaque) callconv(.c) bool {
    return of(ctx).fd >= 0;
}

fn tell(ctx: ?*anyopaque) callconv(.c) usize {
    return @intCast(of(ctx).pos);
}

fn seek(ctx: ?*anyopaque, off: i64, whence: c_int) callconv(.c) c_int {
    const d = of(ctx);
    const base: i64 = switch (whence) {
        0 => 0,
        1 => @intCast(d.pos),
        2 => @intCast(d.logicalSize()),
        else => std.debug.panic("nocache reader: {s}: seek whence {d}", .{ d.label, whence }),
    };
    d.pos = @intCast(base + off);
    return 0;
}

fn read(ctx: ?*anyopaque, data: [*]u8, n: usize) callconv(.c) usize {
    const d = of(ctx);
    d.readVirtual(data[0..n], d.pos);
    d.pos += n;
    return n;
}

fn readAtOffset(ctx: ?*anyopaque, data: [*]u8, n: usize, off: usize) callconv(.c) usize {
    of(ctx).readVirtual(data[0..n], off);
    return n;
}

fn write(ctx: ?*anyopaque, _: [*]const u8, _: usize) callconv(.c) usize {
    std.debug.panic("nocache reader: {s}: write on a reader", .{of(ctx).label});
}

fn label(ctx: ?*anyopaque) callconv(.c) [*:0]const u8 {
    return of(ctx).label.ptr;
}

fn free(ctx: ?*anyopaque) callconv(.c) void {
    const d = of(ctx);
    _ = std.c.close(d.fd);
    if (d.virtual_header) |header| std.heap.c_allocator.free(header);
    std.heap.c_allocator.free(d.label);
    std.heap.c_allocator.destroy(d);
}

const vtable: mlx.mlx_io_vtable = .{ .is_open = isOpen, .good = isOpen, .tell = tell, .seek = seek, .read = read, .read_at_offset = readAtOffset, .write = write, .label = label, .free = free };

/// `path`'s tensors past the page cache, lazily as `mlx_load_safetensors` loads them.
pub fn loadSafetensors(tensors: *mlx.mlx_map_string_to_array, meta: *mlx.mlx_map_string_to_string, path: [*:0]const u8, s: mlx.mlx_stream) !void {
    try loadDesc(tensors, meta, try Desc.open(std.mem.span(path)), s);
}

/// Load CVQ-v2 safetensors whose opaque U8 code payloads can exceed MLX's shape limit.
pub fn loadPackedSafetensors(tensors: *mlx.mlx_map_string_to_array, meta: *mlx.mlx_map_string_to_string, path: [*:0]const u8, s: mlx.mlx_stream) !void {
    const d = try Desc.open(std.mem.span(path));
    d.normalizePackedHeader() catch |err| {
        free(d);
        return err;
    };
    try loadDesc(tensors, meta, d, s);
}

fn loadDesc(tensors: *mlx.mlx_map_string_to_array, meta: *mlx.mlx_map_string_to_string, d: *Desc, s: mlx.mlx_stream) !void {
    const r = mlx.mlx_io_reader_new(d, vtable);
    defer _ = mlx.mlx_io_reader_free(r);
    try mlx.check(mlx.mlx_load_safetensors_reader(tensors, meta, r, s));
}

test "nocache reader: tensors load byte-identical to MLX's own reader, across unaligned offsets and stages" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();
    // Odd sizes put every tensor off a page boundary; the big one spans two stages.
    const sizes = [_]usize{ 3, 5000, stage_bytes + 4099, 77 };
    var hdr: std.Io.Writer.Allocating = .init(t.allocator);
    defer hdr.deinit();
    try hdr.writer.writeAll("{");
    var off: usize = 0;
    for (sizes, 0..) |n, i| {
        try hdr.writer.print("{s}\"t{d}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ if (i > 0) "," else "", i, n, off, off + n });
        off += n;
    }
    try hdr.writer.writeAll("}");
    const image = try t.allocator.alloc(u8, 8 + hdr.written().len + off);
    defer t.allocator.free(image);
    std.mem.writeInt(u64, image[0..8], hdr.written().len, .little);
    @memcpy(image[8..][0..hdr.written().len], hdr.written());
    for (image[8 + hdr.written().len ..], 0..) |*b, i| b.* = @truncate(i *% 2654435761 >> 7);
    try td.dir.writeFile(io, .{ .sub_path = "x.safetensors", .data = image });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/x.safetensors", .{dir}, 0);
    defer t.allocator.free(path);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var plain = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(plain);
    var plain_meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(plain_meta);
    try mlx.check(mlx.mlx_load_safetensors(&plain, &plain_meta, path, s));
    var ours = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(ours);
    var ours_meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(ours_meta);
    try loadSafetensors(&ours, &ours_meta, path, s);
    for (sizes, 0..) |n, i| {
        const name = [_:0]u8{ 't', '0' + @as(u8, @intCast(i)) };
        var a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a);
        var b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b);
        try mlx.check(mlx.mlx_map_string_to_array_get(&a, plain, &name));
        try mlx.check(mlx.mlx_map_string_to_array_get(&b, ours, &name));
        try mlx.check(mlx.mlx_array_eval(a));
        try mlx.check(mlx.mlx_array_eval(b));
        try t.expectEqual(n, mlx.mlx_array_size(b));
        try t.expectEqualSlices(u8, mlx.mlx_array_data_uint8(a).?[0..n], mlx.mlx_array_data_uint8(b).?[0..n]);
    }
}

test "nocache reader: Desc.readAt matches across stack, medium, and parallel multi-threaded paths" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();

    const total_len: usize = (10 << 20) + 777;
    const image = try t.allocator.alloc(u8, total_len);
    defer t.allocator.free(image);
    for (image, 0..) |*b, i| b.* = @truncate((i *% 2654435761) >> 7);
    try td.dir.writeFile(io, .{ .sub_path = "blob.bin", .data = image });

    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try td.dir.realPath(io, &path_buf)];
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/blob.bin", .{dir}, 0);
    defer t.allocator.free(path);

    const d = try Desc.open(path);
    defer free(d);

    const cases = [_]struct { off: usize, len: usize }{
        .{ .off = 0, .len = 0 },
        .{ .off = 13, .len = 3 },
        .{ .off = 4093, .len = 5000 },
        .{ .off = 777, .len = 128 << 10 },
        .{ .off = 123, .len = stage_bytes + 4099 },
        .{ .off = 0, .len = total_len },
        .{ .off = 12345, .len = parallel_threshold + 54321 },
        .{ .off = total_len - (parallel_threshold + 111), .len = parallel_threshold + 111 },
    };

    for (cases) |c| {
        const got = try t.allocator.alloc(u8, c.len);
        defer t.allocator.free(got);
        d.readAt(got, c.off);
        try t.expectEqualSlices(u8, image[c.off..][0..c.len], got);
    }

    // Page-aligned destination at offset 0 exercises the direct zero-copy pread path.
    const aligned_got = try std.heap.page_allocator.alloc(u8, total_len);
    defer std.heap.page_allocator.free(aligned_got);
    d.readAt(aligned_got, 0);
    try t.expectEqualSlices(u8, image, aligned_got);
}

test "nocache reader: oversized packed codes preserve lazy companion bytes" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = t.tmpDir(.{});
    defer td.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try td.dir.realPath(io, &dir_buf)];
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/packed.safetensors", .{dir}, 0);
    defer t.allocator.free(path);

    const codes_len = 3068133376;
    const hdr = "{\"w.cvq_v2_codes\":{\"dtype\":\"U8\",\"shape\":[3068133376],\"data_offsets\":[0,3068133376]},\"tail\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[3068133376,3068133379]}}";
    const bytes = [_]u8{ 19, 51, 233 };
    var prefix: [8 + hdr.len]u8 = undefined;
    std.mem.writeInt(u64, prefix[0..8], hdr.len, .little);
    @memcpy(prefix[8..], hdr);
    try td.dir.writeFile(io, .{ .sub_path = "packed.safetensors", .data = &prefix });
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);
    try t.expectEqual(@as(i64, prefix.len + codes_len), std.c.lseek(fd, prefix.len + codes_len, std.c.SEEK.SET));
    try t.expectEqual(@as(isize, bytes.len), std.c.write(fd, &bytes, bytes.len));

    const d = try Desc.open(path);
    defer free(d);
    try d.normalizePackedHeader();
    const virtual_header = d.virtual_header.?;
    try t.expect(virtual_header.len != prefix.len);
    try t.expectEqual(@as(c_int, 0), seek(d, -@as(i64, bytes.len), 2));
    try t.expectEqual(virtual_header.len + codes_len, tell(d));
    var got: [bytes.len]u8 = undefined;
    try t.expectEqual(bytes.len, read(d, &got, got.len));
    try t.expectEqualSlices(u8, &bytes, &got);
    try t.expectEqual(bytes.len, readAtOffset(d, &got, got.len, virtual_header.len + codes_len));
    try t.expectEqualSlices(u8, &bytes, &got);
    var crossing: [2]u8 = undefined;
    try t.expectEqual(@as(usize, crossing.len), readAtOffset(d, &crossing, crossing.len, virtual_header.len - 1));
    try t.expectEqualSlices(u8, &.{ '}', 0 }, &crossing);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var tensors = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensors);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try loadPackedSafetensors(&tensors, &meta, path, s);
    var codes = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(codes);
    try mlx.check(mlx.mlx_map_string_to_array_get(&codes, tensors, "w.cvq_v2_codes"));
    try t.expectEqual(@as(usize, codes_len), mlx.mlx_array_size(codes));
    try t.expectEqual(@as(usize, 2), mlx.mlx_array_ndim(codes));
    try t.expectEqual(@as(i32, codes_len / 65536), mlx.mlx_array_shape(codes)[0]);
    try t.expectEqual(@as(i32, 65536), mlx.mlx_array_shape(codes)[1]);
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_map_string_to_array_get(&tail, tensors, "tail"));
    try mlx.check(mlx.mlx_array_eval(tail));
    try t.expectEqualSlices(u8, &bytes, mlx.mlx_array_data_uint8(tail).?[0..bytes.len]);
}
