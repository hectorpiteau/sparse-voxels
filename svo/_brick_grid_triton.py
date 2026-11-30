"""Stackless Triton traversal of a packed BrickGrid."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# Keep the packed run and hash encodings in sync with brick_grid.py.
HASH_MULTIPLIER = tl.constexpr(0x9E3779B1)
LOG_BITS = tl.constexpr(5)


@triton.jit
def _spread(x):
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


@triton.jit
def _directory_entry(Directory, Keys, key, lookup, HASH_CAPACITY: tl.constexpr):
    if HASH_CAPACITY:
        product = key.to(tl.uint32) * HASH_MULTIPLIER
        slot = ((product ^ (product >> 16)) & (HASH_CAPACITY - 1)).to(tl.int32)
        stored = tl.load(Keys + slot, lookup, -1)
        collision = lookup & (stored != -1) & (stored != key)
        while tl.sum(collision.to(tl.int32), 0) != 0:
            slot = tl.where(collision, (slot + 1) & (HASH_CAPACITY - 1), slot)
            stored = tl.load(Keys + slot, lookup, -1)
            collision = lookup & (stored != -1) & (stored != key)
        return tl.load(Directory + slot, lookup & (stored == key), -1)
    else:
        return tl.load(Directory + key, lookup, -1)


@triton.jit
def _packed_run(entry, local, active, Masks, Bases, Runs, BITS: tl.constexpr):
    word = entry * max(1, (1 << (3 * BITS)) // 64) + (local >> 6)
    fine = active & (entry >= 0)
    mask = tl.load(Masks + word, fine, 0)
    base = tl.load(Bases + word, fine, 0)
    rank = libdevice.popc((mask << (63 - (local & 63)).to(tl.uint64)).to(tl.int64))
    code = tl.load(Runs + base + rank - 1, fine, 0)
    return tl.where(entry >= 0, code, tl.where(entry == -1, BITS, -1 - entry))


@triton.jit
def _slab(origin, direction, lo: tl.constexpr, hi: tl.constexpr):
    stationary = tl.abs(direction) <= 1.0e-6
    entry = tl.div_rn(lo - origin, direction)
    exit = tl.div_rn(hi - origin, direction)
    inside = (origin >= lo) & (origin < hi)
    return (
        tl.where(stationary, float("-inf"), tl.minimum(entry, exit)),
        tl.where(stationary, float("inf"), tl.maximum(entry, exit)),
        ~stationary | inside,
    )


@triton.jit
def _face_at(index, LO: tl.constexpr, HI: tl.constexpr, SCALE: tl.constexpr, RES: tl.constexpr):
    # Reconstructing the last face from the rounded scale can leave a gap
    # between the grid exit and the root slab exit.
    return tl.where(index == RES, HI, tl.fma(SCALE, index.to(tl.float32), LO))


@triton.jit
def _stationary_cell(origin, LO: tl.constexpr, HI: tl.constexpr, SCALE: tl.constexpr, RES: tl.constexpr):
    # Use the same dyadic faces as host point queries. An FP32 face can
    # round onto a representable point on the lower side of that face.
    if RES == 1:
        return tl.full(origin.shape, 0, tl.int32)
    position = origin.to(tl.float64)
    inverse_scale = tl.full((), 1.0 / SCALE, tl.float64)
    ix = tl.floor((position - LO) * inverse_scale).to(tl.int32)
    ix = tl.maximum(0, tl.minimum(RES - 1, ix))
    left = ix.to(tl.float64) * (1.0 / RES)
    right = (ix + 1).to(tl.float64) * (1.0 / RES)
    left_face = (1 - left) * LO + left * HI
    right_face = (1 - right) * LO + right * HI
    ix += (position >= right_face).to(tl.int32) - (position < left_face).to(tl.int32)
    return tl.maximum(0, tl.minimum(RES - 1, ix))


@triton.jit
def _face_passed(index, t, origin, direction, LO: tl.constexpr, HI: tl.constexpr,
                 SCALE: tl.constexpr, RES: tl.constexpr):
    time = tl.div_rn(_face_at(index, LO, HI, SCALE, RES) - origin, direction)
    return tl.where(direction > 0, time <= t, time > t)


@triton.jit
def _cell_at(t, origin, direction, stationary_cell, LO: tl.constexpr, HI: tl.constexpr,
             SCALE: tl.constexpr, RES: tl.constexpr):
    if RES == 1:
        return stationary_cell
    position = tl.fma(t, direction, origin)
    ix = tl.floor((position - LO) / SCALE).to(tl.int32)
    ix = tl.maximum(0, tl.minimum(RES - 1, ix))
    # Correct single-face rounding differences with the step calculation.
    left = _face_passed(ix, t, origin, direction, LO, HI, SCALE, RES)
    right = _face_passed(ix + 1, t, origin, direction, LO, HI, SCALE, RES)
    ix += right.to(tl.int32) - (~left).to(tl.int32)
    ix = tl.maximum(0, tl.minimum(RES - 1, ix))
    return tl.where(tl.abs(direction) <= 1.0e-6, stationary_cell, ix)


@triton.jit
def _cell_at_collapsed_faces(t, origin, direction, stationary_cell, LO: tl.constexpr,
                             HI: tl.constexpr, SCALE: tl.constexpr, RES: tl.constexpr):
    # Binary search the adjacent face times when multiple faces round to t.
    # Their order is monotone even when several share the same FP32 time.
    ix = tl.full(origin.shape, 0, tl.int32)
    stride = RES // 2
    while stride > 0:
        face = ix + stride
        passed = _face_passed(face, t, origin, direction, LO, HI, SCALE, RES)
        ix = tl.where(passed, face, ix)
        stride //= 2
    return tl.where(tl.abs(direction) <= 1.0e-6, stationary_cell, ix)


@triton.jit
def _cell_exit(ix, width, origin, direction, LO: tl.constexpr, HI: tl.constexpr,
               SCALE: tl.constexpr, RES: tl.constexpr):
    cell_min = ix & -width
    face = cell_min + tl.where(direction > 0, width, 0)
    time = tl.div_rn(_face_at(face, LO, HI, SCALE, RES) - origin, direction)
    return tl.where(tl.abs(direction) <= 1.0e-6, float("inf"), time)


@triton.jit
def _render_kernel(
    Origins, Directions, Sigma, Color, Directory, Keys, Masks, Bases, Runs,
    RGB, Depth, Opacity, FinalTrans, UpstreamRGB, UpstreamOpacity, GradSigma, GradColor,
    count, near, far, stop, bg_r, bg_g, bg_b,
    LO: tl.constexpr, HI: tl.constexpr, SCALE: tl.constexpr, RES: tl.constexpr,
    BITS: tl.constexpr, HASH_CAPACITY: tl.constexpr, BACKWARD: tl.constexpr, SAVE_TRANS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ray = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ray < count
    ox = tl.load(Origins + 3 * ray, valid, 0)
    oy = tl.load(Origins + 3 * ray + 1, valid, 0)
    oz = tl.load(Origins + 3 * ray + 2, valid, 0)
    dx = tl.load(Directions + 3 * ray, valid, 0)
    dy = tl.load(Directions + 3 * ray + 1, valid, 0)
    dz = tl.load(Directions + 3 * ray + 2, valid, 0)
    squared = dx * dx + dy * dy + dz * dz
    valid_ray = valid & (squared > 1.0e-12) & (squared < float("inf"))
    valid_ray &= (tl.abs(ox) < float("inf")) & (tl.abs(oy) < float("inf")) & (tl.abs(oz) < float("inf"))
    inv_length = tl.rsqrt(tl.where(valid_ray, squared, 1.0))
    dx, dy, dz = dx * inv_length, dy * inv_length, dz * inv_length
    x_start, x_stop, x_valid = _slab(ox, dx, LO[0], HI[0])
    y_start, y_stop, y_valid = _slab(oy, dy, LO[1], HI[1])
    z_start, z_stop, z_valid = _slab(oz, dz, LO[2], HI[2])
    t = tl.maximum(tl.maximum(x_start, y_start), tl.maximum(z_start, tl.maximum(near, 0.0)))
    end = tl.minimum(tl.minimum(x_stop, y_stop), tl.minimum(z_stop, far))
    active = valid_ray & x_valid & y_valid & z_valid & (end > t)

    red = tl.full((BLOCK,), 0, tl.float32)
    green = tl.full((BLOCK,), 0, tl.float32)
    blue = tl.full((BLOCK,), 0, tl.float32)
    total_alpha = tl.full((BLOCK,), 0, tl.float32)
    depth = tl.full((BLOCK,), 0, tl.float32)
    trans = tl.full((BLOCK,), 1, tl.float32)
    cached_key = tl.full((BLOCK,), -1, tl.int32)
    entry = tl.full((BLOCK,), -1, tl.int32)
    if BACKWARD:
        final_r = tl.load(RGB + 3 * ray, valid, 0)
        final_g = tl.load(RGB + 3 * ray + 1, valid, 0)
        final_b = tl.load(RGB + 3 * ray + 2, valid, 0)
        final_t = tl.load(FinalTrans + ray, valid, 0)
        up_r = tl.load(UpstreamRGB + 3 * ray, valid, 0)
        up_g = tl.load(UpstreamRGB + 3 * ray + 1, valid, 0)
        up_b = tl.load(UpstreamRGB + 3 * ray + 2, valid, 0)
        up_a = tl.load(UpstreamOpacity + ray, valid, 0)

    stationary_x = _stationary_cell(ox, LO[0], HI[0], SCALE[0], RES)
    stationary_y = _stationary_cell(oy, LO[1], HI[1], SCALE[1], RES)
    stationary_z = _stationary_cell(oz, LO[2], HI[2], SCALE[2], RES)
    collapsed = tl.full((BLOCK,), False, tl.int1)

    # A monotone grid traversal crosses at most 3*RES faces. The cap makes
    # numerical stalls observable rather than hanging a device kernel.
    steps = 0
    active &= trans > stop
    while (tl.sum(active.to(tl.int32), 0) != 0) & (steps < 3 * RES + 3):
        ix = _cell_at(t, ox, dx, stationary_x, LO[0], HI[0], SCALE[0], RES)
        iy = _cell_at(t, oy, dy, stationary_y, LO[1], HI[1], SCALE[1], RES)
        iz = _cell_at(t, oz, dz, stationary_z, LO[2], HI[2], SCALE[2], RES)
        if tl.sum(collapsed.to(tl.int32), 0) != 0:
            exact_x = _cell_at_collapsed_faces(t, ox, dx, stationary_x, LO[0], HI[0], SCALE[0], RES)
            exact_y = _cell_at_collapsed_faces(t, oy, dy, stationary_y, LO[1], HI[1], SCALE[1], RES)
            exact_z = _cell_at_collapsed_faces(t, oz, dz, stationary_z, LO[2], HI[2], SCALE[2], RES)
            ix = tl.where(collapsed, exact_x, ix)
            iy = tl.where(collapsed, exact_y, iy)
            iz = tl.where(collapsed, exact_z, iz)
        code = _spread(ix) | (_spread(iy) << 1) | (_spread(iz) << 2)
        key = code >> (3 * BITS)
        lookup = active & (key != cached_key)
        new_entry = _directory_entry(Directory, Keys, key, lookup, HASH_CAPACITY)
        entry = tl.where(lookup, new_entry, entry)
        cached_key = tl.where(lookup, key, cached_key)
        cell = _packed_run(entry, code & ((1 << (3 * BITS)) - 1), active, Masks, Bases, Runs, BITS)
        width = 1 << (cell & ((1 << LOG_BITS) - 1))
        row = (cell >> LOG_BITS) - 1
        tx = _cell_exit(ix, width, ox, dx, LO[0], HI[0], SCALE[0], RES)
        ty = _cell_exit(iy, width, oy, dy, LO[1], HI[1], SCALE[1], RES)
        tz = _cell_exit(iz, width, oz, dz, LO[2], HI[2], SCALE[2], RES)
        t_next = tl.minimum(tl.minimum(tx, ty), tl.minimum(tz, end))
        dt = tl.where(active, tl.maximum(t_next - t, 0), 0)
        occupied = active & (row >= 0) & (dt > 0)
        density = tl.load(Sigma + row, occupied, 0)
        visible = occupied & (density > 0)
        optical_thickness = tl.where(visible, density * dt, 0.0)
        alpha = -libdevice.expm1(-optical_thickness)
        weight = trans * alpha
        r = tl.load(Color + 3 * row, visible, 0)
        g = tl.load(Color + 3 * row + 1, visible, 0)
        b = tl.load(Color + 3 * row + 2, visible, 0)
        red += weight * r
        green += weight * g
        blue += weight * b
        trans *= libdevice.exp(-optical_thickness)
        if BACKWARD:
            # The contribution after this interval is full RGB minus the
            # prefix through this interval. Replaying the same traversal
            # avoids storing a fixed-size per-ray interval list.
            d_r = trans * r - (final_r - red)
            d_g = trans * g - (final_g - green)
            d_b = trans * b - (final_b - blue)
            grad_density = dt * (up_r * d_r + up_g * d_g + up_b * d_b + up_a * final_t)
            tl.atomic_add(GradSigma + row, grad_density, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3, up_r * weight, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3 + 1, up_g * weight, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3 + 2, up_b * weight, visible, sem="relaxed")
        else:
            total_alpha += weight
            depth += weight * tl.where(visible, t + dt * 0.5, 0.0)
        collapsed = active & (t_next <= t)
        t = tl.where(active & ~collapsed, t_next, t)
        active &= (t < end) & (trans > stop)
        steps += 1

    if not BACKWARD:
        tl.store(RGB + 3 * ray, tl.where(active, float("nan"), red + trans * bg_r), valid)
        tl.store(RGB + 3 * ray + 1, tl.where(active, float("nan"), green + trans * bg_g), valid)
        tl.store(RGB + 3 * ray + 2, tl.where(active, float("nan"), blue + trans * bg_b), valid)
        tl.store(Depth + ray, tl.where(total_alpha > 0, depth / total_alpha, float("inf")), valid)
        tl.store(Opacity + ray, total_alpha, valid)
        if SAVE_TRANS:
            tl.store(FinalTrans + ray, trans, valid)


def _launch(grid, origins, directions, sigma, color, output, upstream, grads, params, *, backward, save_trans):
    count = origins.shape[0]
    if count == 0:
        return
    lo, hi = map(tuple, grid.root_bounds.tolist())
    res = 1 << grid.max_depth
    scale = tuple((b - a) / res for a, b in zip(lo, hi, strict=True))
    buffers = grid._buffers
    directory = buffers["directory"]
    keys = buffers.get("hash_keys", directory)
    capacity = keys.numel() if grid.directory == "hash" else 0
    block = 32
    with torch.cuda.device(origins.device):
        # Triton launches on the current PyTorch stream. Keep topology
        # allocations alive on that stream if their owner is released early.
        stream = torch.cuda.current_stream()
        for buffer in buffers.values():
            buffer.record_stream(stream)
        _render_kernel[(triton.cdiv(count, block),)](
            origins, directions, sigma, color, directory, keys,
            buffers["masks"], buffers["bases"], buffers["runs"],
            *output, *upstream, *grads, count, *params,
            lo, hi, scale, res, grid.brick_bits, capacity, backward, save_trans, block,
            num_warps=1, enable_fp_fusion=False,
        )


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, origins, directions, sigma, color, grid, params):
        rgb = torch.empty_like(origins)
        depth = origins.new_empty(origins.shape[0])
        opacity = torch.empty_like(depth)
        needs_backward = any(ctx.needs_input_grad[2:4])
        trans = torch.empty_like(depth) if needs_backward else opacity
        _launch(grid, origins, directions, sigma, color, (rgb, depth, opacity, trans),
                (rgb, opacity), (sigma, color), params, backward=False, save_trans=needs_backward)
        if needs_backward:
            ctx.save_for_backward(origins, directions, sigma, color, rgb, trans)
            ctx.grid = grid
            ctx.params = params
        ctx.mark_non_differentiable(depth)
        return rgb, depth, opacity

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_rgb, grad_depth, grad_opacity):
        if not any(ctx.needs_input_grad[2:4]):
            return (None,) * 6
        origins, directions, sigma, color, rgb, trans = ctx.saved_tensors
        grad_sigma = torch.zeros_like(sigma)
        grad_color = torch.zeros_like(color)
        _launch(ctx.grid, origins, directions, sigma, color, (rgb, trans, trans, trans),
                (grad_rgb.contiguous(), grad_opacity.contiguous()), (grad_sigma, grad_color), ctx.params,
                backward=True, save_trans=True)
        return (None, None, grad_sigma if ctx.needs_input_grad[2] else None,
                grad_color if ctx.needs_input_grad[3] else None, None, None)
