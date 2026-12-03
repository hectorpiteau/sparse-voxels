"""Stackless Triton traversal of a packed BrickGrid."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._brick_grid_layout import HASH_MULTIPLIER, MORTON_SPREAD, RUN_LOG_BITS, RUN_LOG_MASK

_HASH_MULTIPLIER = tl.constexpr(HASH_MULTIPLIER)
_LOG_BITS = tl.constexpr(RUN_LOG_BITS)
_LOG_MASK = tl.constexpr(RUN_LOG_MASK)
_MORTON_SPREAD = tl.constexpr(MORTON_SPREAD)


@triton.jit
def _spread(x):
    for stage in tl.static_range(0, 4):
        x = (x | (x << _MORTON_SPREAD[stage][0])) & _MORTON_SPREAD[stage][1]
    return x


@triton.jit
def _directory_entry(Directory, Keys, key, lookup, HASH_CAPACITY: tl.constexpr):
    if HASH_CAPACITY:
        product = key.to(tl.uint32) * _HASH_MULTIPLIER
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
def _face_time(index, origin, direction, LO: tl.constexpr, HI: tl.constexpr,
               SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr):
    if EXACT:
        face = tl.where(index == RES, HI, tl.fma(SCALE, index.to(tl.float32), LO))
        offset = face - origin
    else:
        # Subtract the origin before rounding. A rounded face can land on the
        # origin even when a shallow ray needs a significant time to reach it.
        origin64 = origin.to(tl.float64)
        offset64 = tl.full((), LO, tl.float64) - origin64
        offset64 = tl.fma(tl.full((), SCALE, tl.float64), index.to(tl.float64), offset64)
        offset = tl.where(index == RES, tl.full((), HI, tl.float64) - origin64, offset64).to(tl.float32)
    return tl.div_rn(offset, direction)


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
                 SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr, REVERSE: tl.constexpr):
    time = _face_time(index, origin, direction, LO, HI, SCALE, EXACT, RES)
    if REVERSE:
        return tl.where(direction > 0, time < t, time >= t)
    else:
        return tl.where(direction > 0, time <= t, time > t)


@triton.jit
def _cell_at(t, origin, direction, stationary_cell, LO: tl.constexpr, HI: tl.constexpr,
             SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr, REVERSE: tl.constexpr):
    if RES == 1:
        return stationary_cell
    position = tl.fma(t, direction, origin)
    ix = tl.floor((position - LO) / SCALE).to(tl.int32)
    ix = tl.maximum(0, tl.minimum(RES - 1, ix))
    # Correct single-face rounding differences with the step calculation.
    left = _face_passed(ix, t, origin, direction, LO, HI, SCALE, EXACT, RES, REVERSE)
    right = _face_passed(ix + 1, t, origin, direction, LO, HI, SCALE, EXACT, RES, REVERSE)
    ix += right.to(tl.int32) - (~left).to(tl.int32)
    ix = tl.maximum(0, tl.minimum(RES - 1, ix))
    return tl.where(tl.abs(direction) <= 1.0e-6, stationary_cell, ix)


@triton.jit
def _cell_at_collapsed_faces(t, origin, direction, stationary_cell, LO: tl.constexpr,
                             HI: tl.constexpr, SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr,
                             REVERSE: tl.constexpr):
    # Binary search the adjacent face times when multiple faces round to t.
    # Their order is monotone even when several share the same FP32 time.
    ix = tl.full(origin.shape, 0, tl.int32)
    stride = RES // 2
    while stride > 0:
        face = ix + stride
        passed = _face_passed(face, t, origin, direction, LO, HI, SCALE, EXACT, RES, REVERSE)
        ix = tl.where(passed, face, ix)
        stride //= 2
    return tl.where(tl.abs(direction) <= 1.0e-6, stationary_cell, ix)


@triton.jit
def _cell_edge(ix, width, origin, direction, LO: tl.constexpr, HI: tl.constexpr,
               SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr, REVERSE: tl.constexpr):
    cell_min = ix & -width
    if REVERSE:
        face = cell_min + tl.where(direction < 0, width, 0)
        infinity = float("-inf")
    else:
        face = cell_min + tl.where(direction > 0, width, 0)
        infinity = float("inf")
    time = _face_time(face, origin, direction, LO, HI, SCALE, EXACT, RES)
    return tl.where(tl.abs(direction) <= 1.0e-6, infinity, time)


@triton.jit
def _render_kernel(
    Origins, Directions, Sigma, Color, Directory, Keys, Masks, Bases, Runs,
    RGB, Depth, Opacity, FinalTrans, LastEdge, OpticalBeforeLast,
    UpstreamRGB, UpstreamOpacity, GradSigma, GradColor,
    count, near, far, stop, bg_r, bg_g, bg_b,
    LO: tl.constexpr, HI: tl.constexpr, SCALE: tl.constexpr, EXACT: tl.constexpr, RES: tl.constexpr,
    BITS: tl.constexpr, HASH_CAPACITY: tl.constexpr, BACKWARD: tl.constexpr, SAVE_REPLAY: tl.constexpr,
    RGB24: tl.constexpr, BLOCK: tl.constexpr,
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
    start = tl.maximum(tl.maximum(x_start, y_start), tl.maximum(z_start, tl.maximum(near, 0.0)))
    end = tl.minimum(tl.minimum(x_stop, y_stop), tl.minimum(z_stop, far))
    active = valid_ray & x_valid & y_valid & z_valid & (end > start)

    cached_key = tl.full((BLOCK,), -1, tl.int32)
    entry = tl.full((BLOCK,), -1, tl.int32)
    if BACKWARD:
        t = tl.load(LastEdge + ray, valid, 0)
        active &= t > start
        optical_prefix = tl.load(OpticalBeforeLast + ray, valid, 0)
        saw_visible = tl.full((BLOCK,), False, tl.int1)
        final_t = tl.load(FinalTrans + ray, valid, 0)
        up_r = tl.load(UpstreamRGB + 3 * ray, valid, 0)
        up_g = tl.load(UpstreamRGB + 3 * ray + 1, valid, 0)
        up_b = tl.load(UpstreamRGB + 3 * ray + 2, valid, 0)
        up_a = tl.load(UpstreamOpacity + ray, valid, 0)
        suffix_r, suffix_g, suffix_b = (tl.full((BLOCK,), bg_r, tl.float32),
                                       tl.full((BLOCK,), bg_g, tl.float32),
                                       tl.full((BLOCK,), bg_b, tl.float32))
    else:
        t = start
        red = tl.full((BLOCK,), 0, tl.float32)
        green = tl.full((BLOCK,), 0, tl.float32)
        blue = tl.full((BLOCK,), 0, tl.float32)
        total_alpha = tl.full((BLOCK,), 0, tl.float32)
        depth = tl.full((BLOCK,), 0, tl.float32)
        trans = tl.full((BLOCK,), 1, tl.float32)
        if SAVE_REPLAY:
            optical_total = tl.full((BLOCK,), 0, tl.float64)
            optical_before_last = tl.full((BLOCK,), 0, tl.float64)

    stationary_x = _stationary_cell(ox, LO[0], HI[0], SCALE[0], RES)
    stationary_y = _stationary_cell(oy, LO[1], HI[1], SCALE[1], RES)
    stationary_z = _stationary_cell(oz, LO[2], HI[2], SCALE[2], RES)
    collapsed = tl.full((BLOCK,), False, tl.int1)

    # A monotone grid traversal crosses at most 3*RES faces. The cap makes
    # numerical stalls observable rather than hanging a device kernel.
    steps = 0
    while (tl.sum(active.to(tl.int32), 0) != 0) & (steps < 3 * RES + 3):
        ix = _cell_at(t, ox, dx, stationary_x, LO[0], HI[0], SCALE[0], EXACT[0], RES, BACKWARD)
        iy = _cell_at(t, oy, dy, stationary_y, LO[1], HI[1], SCALE[1], EXACT[1], RES, BACKWARD)
        iz = _cell_at(t, oz, dz, stationary_z, LO[2], HI[2], SCALE[2], EXACT[2], RES, BACKWARD)
        if tl.sum(collapsed.to(tl.int32), 0) != 0:
            exact_x = _cell_at_collapsed_faces(t, ox, dx, stationary_x, LO[0], HI[0], SCALE[0], EXACT[0], RES, BACKWARD)
            exact_y = _cell_at_collapsed_faces(t, oy, dy, stationary_y, LO[1], HI[1], SCALE[1], EXACT[1], RES, BACKWARD)
            exact_z = _cell_at_collapsed_faces(t, oz, dz, stationary_z, LO[2], HI[2], SCALE[2], EXACT[2], RES, BACKWARD)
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
        width = 1 << (cell & _LOG_MASK)
        row = (cell >> _LOG_BITS) - 1
        tx = _cell_edge(ix, width, ox, dx, LO[0], HI[0], SCALE[0], EXACT[0], RES, BACKWARD)
        ty = _cell_edge(iy, width, oy, dy, LO[1], HI[1], SCALE[1], EXACT[1], RES, BACKWARD)
        tz = _cell_edge(iz, width, oz, dz, LO[2], HI[2], SCALE[2], EXACT[2], RES, BACKWARD)
        if BACKWARD:
            t_next = tl.maximum(tl.maximum(tx, ty), tl.maximum(tz, start))
            distance = t - t_next
        else:
            t_next = tl.minimum(tl.minimum(tx, ty), tl.minimum(tz, end))
            distance = t_next - t
        dt = tl.where(active, tl.maximum(distance, 0), 0)
        occupied = active & (row >= 0) & (dt > 0)
        density = tl.load(Sigma + row, occupied, 0)
        visible = occupied & (density > 0)
        optical_thickness = tl.where(visible, density * dt, 0.0)
        alpha = -libdevice.expm1(-optical_thickness)
        attenuation = libdevice.exp(-optical_thickness)
        r = tl.load(Color + 3 * row, visible, 0)
        g = tl.load(Color + 3 * row + 1, visible, 0)
        b = tl.load(Color + 3 * row + 2, visible, 0)
        if RGB24:
            r = r.to(tl.float32) * (1.0 / 255.0)
            g = g.to(tl.float32) * (1.0 / 255.0)
            b = b.to(tl.float32) * (1.0 / 255.0)
        if BACKWARD:
            # The forward pass saves the prefix just before its last visible
            # interval, which can itself be opaque. Replay from that endpoint
            # and recover earlier prefixes in optical depth, not by dividing
            # a potentially underflowed transmittance.
            previous = optical_prefix - tl.where(saw_visible, optical_thickness, 0.0).to(tl.float64)
            optical_prefix = tl.maximum(previous, 0.0)
            saw_visible |= visible
            trans_before = libdevice.exp(-optical_prefix.to(tl.float32))
            trans_after = trans_before * attenuation
            weight = trans_before * alpha
            contrast = up_r * (r - suffix_r) + up_g * (g - suffix_g) + up_b * (b - suffix_b)
            grad_density = dt * (trans_after * contrast + up_a * final_t)
            tl.atomic_add(GradSigma + row, grad_density, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3, up_r * weight, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3 + 1, up_g * weight, visible, sem="relaxed")
            tl.atomic_add(GradColor + row * 3 + 2, up_b * weight, visible, sem="relaxed")
            suffix_r = tl.where(visible, alpha * r + attenuation * suffix_r, suffix_r)
            suffix_g = tl.where(visible, alpha * g + attenuation * suffix_g, suffix_g)
            suffix_b = tl.where(visible, alpha * b + attenuation * suffix_b, suffix_b)
        else:
            weight = trans * alpha
            red += weight * r
            green += weight * g
            blue += weight * b
            trans *= attenuation
            total_alpha += weight
            depth += weight * tl.where(visible, t + dt * 0.5, 0.0)
            if SAVE_REPLAY:
                optical_before_last = tl.where(visible, optical_total, optical_before_last)
                optical_total += optical_thickness.to(tl.float64)
        collapsed = active & (distance <= 0)
        t = tl.where(active & ~collapsed, t_next, t)
        if BACKWARD:
            active &= t > start
        else:
            active &= (t < end) & (trans > stop)
        steps += 1

    if not BACKWARD:
        tl.store(RGB + 3 * ray, tl.where(active, float("nan"), red + trans * bg_r), valid)
        tl.store(RGB + 3 * ray + 1, tl.where(active, float("nan"), green + trans * bg_g), valid)
        tl.store(RGB + 3 * ray + 2, tl.where(active, float("nan"), blue + trans * bg_b), valid)
        tl.store(Depth + ray, tl.where(total_alpha > 0, depth / total_alpha, float("inf")), valid)
        tl.store(Opacity + ray, total_alpha, valid)
        if SAVE_REPLAY:
            tl.store(FinalTrans + ray, trans, valid)
            tl.store(LastEdge + ray, t, valid)
            tl.store(OpticalBeforeLast + ray, optical_before_last, valid)


def _launch(
    grid, origins, directions, sigma, color, params, *,
    outputs, replay, upstream, gradients, backward, save_replay, rgb24=False,
):
    count = origins.shape[0]
    if count == 0:
        return
    res = 1 << grid.max_depth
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
        if rgb24:
            # Compact payloads belong to the scene and may outlive this call
            # only through the allocator's record of work on this stream.
            for tensor in (sigma, color, origins, directions):
                tensor.record_stream(stream)
        _render_kernel[(triton.cdiv(count, block),)](
            origins, directions, sigma, color, directory, keys,
            buffers["masks"], buffers["bases"], buffers["runs"],
            *outputs, *replay, *upstream, *gradients, count, *params,
            *grid._axis_parameters, res, grid.brick_bits, capacity, backward, save_replay, rgb24, block,
            num_warps=1, enable_fp_fusion=False,
        )


def _rgb24_forward(origins, directions, sigma, color, grid, params):
    # Triton reads storage directly, so PyTorch's lazy sign must be materialized.
    origins, directions = origins.resolve_neg(), directions.resolve_neg()
    rgb = torch.empty_like(origins)
    depth = origins.new_empty(origins.shape[0])
    opacity = torch.empty_like(depth)
    _launch(
        grid, origins, directions, sigma, color, params,
        outputs=(rgb, depth, opacity), replay=(opacity, opacity, opacity),
        upstream=(rgb, opacity), gradients=(sigma, color), backward=False, save_replay=False, rgb24=True,
    )
    return rgb, depth, opacity


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, origins, directions, sigma, color, grid, params):
        rgb = torch.empty_like(origins)
        depth = origins.new_empty(origins.shape[0])
        opacity = torch.empty_like(depth)
        needs_backward = any(ctx.needs_input_grad[2:4])
        if needs_backward:
            replay = (torch.empty_like(depth), torch.empty_like(depth), depth.new_empty(depth.shape, dtype=torch.float64))
        else:
            replay = (opacity, opacity, opacity)
        _launch(
            grid, origins, directions, sigma, color, params, outputs=(rgb, depth, opacity), replay=replay,
            upstream=(rgb, opacity), gradients=(sigma, color), backward=False, save_replay=needs_backward,
        )
        if needs_backward:
            ctx.save_for_backward(origins, directions, sigma, color, *replay)
            ctx.grid = grid
            ctx.params = params
        ctx.mark_non_differentiable(depth)
        return rgb, depth, opacity

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_rgb, grad_depth, grad_opacity):
        if not any(ctx.needs_input_grad[2:4]):
            return (None,) * 6
        origins, directions, sigma, color, *replay = ctx.saved_tensors
        grad_sigma = torch.zeros_like(sigma)
        grad_color = torch.zeros_like(color)
        _launch(
            ctx.grid, origins, directions, sigma, color, ctx.params,
            outputs=(grad_rgb, grad_opacity, grad_opacity), replay=replay,
            upstream=(grad_rgb.contiguous(), grad_opacity.contiguous()), gradients=(grad_sigma, grad_color),
            backward=True, save_replay=False,
        )
        return (None, None, grad_sigma if ctx.needs_input_grad[2] else None,
                grad_color if ctx.needs_input_grad[3] else None, None, None)
