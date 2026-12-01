"""Verify the installed Octree8 and BrickGrid APIs on Lego and a seeded sparse scene.

Run --phase prepare with the Lego checkpoint and NeRF data path, then run
--phase cuda against the same output directory. The repository's shared
GPU lock can wrap just the CUDA phase.

Use --fixture sparse to run without Lego data. The preparation report also
includes construction of a coarse-filled grid. Set TRITON_CACHE_DIR to an
empty directory if the initial render should include JIT compilation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

VIEWS = (0, 13, 25, 38, 50, 63, 75, 88)
BRICK_LAYOUTS = ("direct", "hash")
LAYOUTS = ("octree8", *BRICK_LAYOUTS)
PAYLOADS = ("sigma", "color")
OUTPUTS = ("rgb", "depth", "opacity")
EARLY_STOP = {"normal": 1e-4, "parity": 0.0}
FORWARD_ATOL = {"rgb": 1e-4, "depth": 1e-3, "opacity": 1e-4}
GRAD_RTOL = 1e-4
MAX_DEPTH_DISAGREEMENTS_PER_COMPARISON = 2
MAX_DEPTH_RAYS_PER_FIXTURE = 4


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path):
    result = sha256()
    with path.open("rb") as handle:
        while data := handle.read(1024 * 1024):
            result.update(data)
    return result.hexdigest()


def observe_ms(callback):
    start = perf_counter()
    result = callback()
    return result, (perf_counter() - start) * 1000


def sparse_scene(svo, seed, path):
    rng = np.random.default_rng(seed)
    depth = 9
    count = 1 << depth
    fine = np.unique(rng.integers(0, count, (4096, 3), dtype=np.int32), axis=0)
    fine = fine[fine[:, 0] >= 64]
    coarse = np.array([[0, 0, 0], [0, 64, 128], [0, 128, 192], [0, 256, 384]], dtype=np.int32)
    coords = np.concatenate((coarse, fine))
    depths = np.full(len(coords), depth, dtype=np.int32)
    depths[:len(coarse)] = 3
    # Repeated rows and unused rows both survive a round trip.
    rows = 2 * rng.permutation(len(coords)).astype(np.int32)
    rows[1] = rows[0]
    row_count = int(rows.max()) + 1
    bounds = np.array([[-1.5, -0.75, 0.125], [1.5, 1.25, 1.125]], dtype=np.float32)
    tree = svo.Octree.from_leaf_specs(coords, depths, rows, max_depth=depth, root_bounds=bounds)
    sigma = rng.uniform(5, 450, row_count).astype(np.float32)
    sigma[rows[:len(coarse)]] = 40
    color = rng.random((row_count, 3), dtype=np.float32)
    features = rng.random((row_count, 2, 2), dtype=np.float32)
    svo.save(path, tree, {"sigma": sigma, "color": color, "features": features})


def probe_points(tree, seed, count):
    rng = np.random.default_rng(seed)
    coords, depths, _ = tree.leaf_specs
    chosen = rng.choice(len(coords), size=count)
    width = (1 << (tree.max_depth - depths[chosen]))[:, None]
    lo, hi = tree.root_bounds
    centers = lo + (coords[chosen] + 0.5 * width) * ((hi - lo) / (1 << tree.max_depth))
    uniform = rng.uniform(lo - 0.01, hi + 0.01, (count, 3))
    return np.concatenate((centers, uniform)).astype(np.float32)


def inspect_buffers(grid):
    sizes = {name: values.nbytes for name, values in grid._buffers.items()}
    if sum(sizes.values()) != grid.topology_bytes:
        raise AssertionError("Reported topology bytes differ from packed arrays")
    return sizes


def cold_open(svo, path, layout):
    """Time the first scene open after imports."""
    if layout == "octree8":
        opened, elapsed = observe_ms(lambda: svo.load(path))
        return {"load_ms": elapsed, "payload_count": len(opened.payloads)}

    opened, elapsed = observe_ms(lambda: svo.load_brick_grid(path))
    if opened.grid.device != "cpu" or opened.grid.directory != layout:
        raise AssertionError("Unexpected owner on CPU reopen")
    return {
        "load_ms": elapsed,
        "payload_count": len(opened.payloads),
        "buffer_bytes": inspect_buffers(opened.grid),
    }


def cold_process(path, layout):
    hint = "unavailable"
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            with path.open("rb") as handle:
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            hint = "POSIX_FADV_DONTNEED"
        except OSError:
            hint = "failed"
    flags = ["-S"] if sys.flags.no_site else []
    command = [sys.executable, *flags, str(Path(__file__).resolve()),
               "--phase", "cold-open", "--checkpoint", str(path), "--layout", layout]
    process, process_ms = observe_ms(lambda: subprocess.run(command, capture_output=True, text=True))
    if process.returncode:
        raise RuntimeError(f"Cold reopen of {path} failed:\n{process.stderr}")
    return {**json.loads(process.stdout), "process_ms": process_ms, "page_cache_hint": hint}


def prepare_scene(svo, path, output, seed):
    scene, load_ms = observe_ms(lambda: svo.load(path))
    tree = scene.tree
    if tree.branching != "octree8":
        raise AssertionError(f"Expected an Octree8 checkpoint, got {tree.branching}")
    points = probe_points(tree, seed, 8192)
    expected = tree.query(points, return_payload_indices=True)
    result = {
        "checkpoint": str(path),
        "sha256": file_sha256(path),
        "depth": tree.max_depth,
        "leaves": tree.num_leaves,
        "query_points": len(points),
        "payload_bytes": sum(value.nbytes for value in scene.payloads.values()),
        "octree8": {
            "file_bytes": path.stat().st_size,
            "topology_buffer_bytes": 8 * tree.num_nodes + 4 * tree.num_leaves,
            "load_after_import_ms": load_ms,
            "cold_open": cold_process(path, "octree8"),
        },
    }
    for layout in BRICK_LAYOUTS:
        grid, build_ms = observe_ms(lambda: svo.BrickGrid.from_octree(tree, directory=layout))
        np.testing.assert_array_equal(grid.query(points), expected)
        target = output / f"{layout}.svb"
        _, save_ms = observe_ms(lambda: svo.save_brick_grid(target, grid, scene.payloads))
        reopened, load_ms = observe_ms(lambda: svo.load_brick_grid(target))
        np.testing.assert_array_equal(reopened.grid.query(points), expected)
        np.testing.assert_array_equal(reopened.grid.root_bounds, grid.root_bounds)
        if reopened.grid.directory != layout or reopened.grid.num_payload_rows != grid.num_payload_rows:
            raise AssertionError("Round trip changed directory or payload row count")
        if reopened.payloads.keys() != scene.payloads.keys():
            raise AssertionError("Round trip changed payload names")
        for key, values in scene.payloads.items():
            np.testing.assert_array_equal(reopened.payloads[key], values)
        for key, values in grid._buffers.items():
            np.testing.assert_array_equal(reopened.grid._buffers[key], values)
        result[layout] = {
            "file_bytes": target.stat().st_size,
            "topology_buffer_bytes": grid.topology_bytes,
            "buffer_bytes": inspect_buffers(reopened.grid),
            "build_ms": build_ms,
            "save_ms": save_ms,
            "load_after_save_ms": load_ms,
            "cold_open": cold_process(target, layout),
        }
    return result


def prepare(svo, args):
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "python_package": str(Path(svo.__file__).resolve()),
        "native_module": str(Path(svo._svo.__file__).resolve()),
        "seed": args.seed,
    }
    if args.fixture in ("both", "lego"):
        scene_dir = args.output / "lego"
        scene_dir.mkdir()
        camera_path = args.data / "transforms_test.json"
        result["camera_path"] = str(camera_path)
        result["camera_sha256"] = file_sha256(camera_path)
        result["lego"] = prepare_scene(svo, args.checkpoint, scene_dir, args.seed)
    if args.fixture in ("both", "sparse"):
        scene_dir = args.output / "sparse"
        scene_dir.mkdir()
        sparse_path = scene_dir / "seeded.svo"
        sparse_scene(svo, args.seed, sparse_path)
        result["sparse"] = prepare_scene(svo, sparse_path, scene_dir, args.seed)
        coarse = {"depth": 10, "leaf_count": 1}
        for layout in BRICK_LAYOUTS:
            grid, build_ms = observe_ms(
                lambda: svo.BrickGrid.from_leaf_specs([[0, 0, 0]], [0], max_depth=10, directory=layout),
            )
            coarse[layout] = {"build_ms": build_ms, "topology_buffer_bytes": grid.topology_bytes}
        result["coarse_filled"] = coarse
    write_json(args.output / "prepare.json", result)


def lego_rays(svo, frame, angle, size):
    matrix = np.asarray(frame["transform_matrix"], dtype=np.float32)
    origin = matrix[:3, 3]
    focal = 0.5 * size / math.tan(0.5 * angle)
    intrinsics = svo.CameraIntrinsics(size, size, focal, focal, 0.5 * size, 0.5 * size)
    camera = svo.Camera.from_intrinsics(
        origin=origin, target=origin - matrix[:3, 2], up=matrix[:3, 1], intrinsics=intrinsics,
        convention=svo.CameraConvention.OpenGL,
    )
    return tuple(array.reshape(-1, 3) for array in camera.generate_rays())


def sparse_rays(tree, seed, count):
    rng = np.random.default_rng(seed)
    points = probe_points(tree, seed + 1, (count + 1) // 2)[:count]
    lo, hi = tree.root_bounds
    origin = points.copy()
    origin[:, 0] = np.where(np.arange(len(points)) % 2, lo[0] - 1, hi[0] + 1)
    origin[:, 1:] += rng.uniform(-0.12, 0.12, origin[:, 1:].shape).astype(np.float32)
    direction = points - origin
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    return origin, direction


def cuda_snapshot(torch):
    return torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0]


def upload_owners(svo, torch, tree, scene_dir, prepared):
    owners, storage = {}, {}
    for layout in LAYOUTS:
        grid = tree if layout == "octree8" else svo.load_brick_grid(scene_dir / f"{layout}.svb").grid
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        allocated, free = cuda_snapshot(torch)
        start = perf_counter()
        owner = grid.to("cuda")
        torch.cuda.synchronize()
        upload_ms = (perf_counter() - start) * 1000
        after_allocated, after_free = cuda_snapshot(torch)
        packed_bytes = prepared[layout]["topology_buffer_bytes"]
        if not str(owner.device).startswith("cuda"):
            raise AssertionError(f"{layout} did not upload to CUDA")
        storage[layout] = {
            "topology_buffer_bytes": packed_bytes,
            "upload_ms": upload_ms,
            "torch_live_delta_bytes": after_allocated - allocated,
            "driver_free_delta_bytes": free - after_free,
        }
        if layout != "octree8":
            expected = prepared[layout]["buffer_bytes"]
            resident = {key: tensor.nbytes for key, tensor in owner._buffers.items()}
            if (owner.directory != layout or owner.topology_bytes != packed_bytes or resident != expected
                    or any(str(tensor.device) != str(owner.device) for tensor in owner._buffers.values())):
                raise AssertionError("CUDA owner changed the selected directory or packed buffers")
            restored = owner.to("cpu")
            if inspect_buffers(restored) != expected:
                raise AssertionError("Moving the CUDA owner to CPU changed the packed buffer sizes")
            for key, values in grid._buffers.items():
                np.testing.assert_array_equal(restored._buffers[key], values)
            storage[layout]["resident_buffer_bytes"] = resident
        owners[layout] = owner
    return owners, storage


def check_cuda_reopen(svo, torch, path, layout, reference):
    torch.cuda.synchronize()
    start = perf_counter()
    scene = svo.load_brick_grid(path, device="cuda")
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000
    if scene.grid.directory != layout or not str(scene.grid.device).startswith("cuda"):
        raise AssertionError("File reopen did not restore the selected CUDA owner")
    if scene.payloads.keys() != reference.keys():
        raise AssertionError("CUDA file reopen changed payload names")
    for name, value in scene.payloads.items():
        if not value.is_cuda or value.dtype != torch.float32:
            raise AssertionError(f"Expected FP32 CUDA payload {name}")
        np.testing.assert_array_equal(value.cpu().numpy(), reference[name])
    return {"load_ms": elapsed, "payload_count": len(scene.payloads)}


def error_stats(torch, tested, control, *, allow_misses=False):
    if tested.shape != control.shape:
        raise AssertionError("Render or gradient shapes differ")
    shared_miss = tested.isposinf() & control.isposinf() & allow_misses
    finite = torch.isfinite(tested) & torch.isfinite(control)
    invalid = ~finite & ~shared_miss
    diff = torch.where(finite, tested - control, 0.0)
    ref = torch.where(torch.isfinite(control), control, 0.0)
    return {
        "nonfinite_mismatch": invalid.sum().item(),
        "max_abs": diff.abs().max().item(),
        "mean_abs": diff.abs().mean().item(),
        "relative_l2": (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref).clamp_min(1e-20)).item(),
    }


class SlabDepthReference:
    """Independently integrate source leaves for a bounded set of FP32 rays."""

    def __init__(self, tree, sigma):
        self.tree = tree
        self.sigma = sigma
        self.traces = {}

    @cached_property
    def leaf_boxes(self):
        coords, depths, rows = self.tree.leaf_specs
        lower, upper = np.asarray(self.tree.root_bounds, dtype=np.float64)
        scale = (upper - lower) / (1 << self.tree.max_depth)
        widths = (1 << (self.tree.max_depth - depths))[:, None]
        low = lower + coords * scale
        high = lower + (coords + widths) * scale
        return coords, depths, rows, low, high

    def trace(self, origin, direction, settings):
        ray = (origin, direction)
        if ray not in self.traces:
            if len(self.traces) >= MAX_DEPTH_RAYS_PER_FIXTURE:
                return None
            self.traces[ray] = {}
        near = settings.get("near", 0.0)
        far = settings.get("far")
        stop = settings["early_stop_transmittance"]
        limits = (near, math.inf if far is None else far, stop)
        traces = self.traces[ray]
        if limits not in traces:
            traces[limits] = self.integrate(origin, direction, *limits)
        return traces[limits]

    def integrate(self, origin, direction, near, far, stop):
        coords, depths, rows, low, high = self.leaf_boxes
        enter = np.full(len(rows), near, dtype=np.float64)
        leave = np.full(len(rows), far, dtype=np.float64)
        valid = np.ones(len(rows), dtype=bool)
        for axis, (position, velocity) in enumerate(zip(origin, direction, strict=True)):
            if velocity == 0:
                valid &= (low[:, axis] <= position) & (position < high[:, axis])
                continue
            a = (low[:, axis] - position) / velocity
            b = (high[:, axis] - position) / velocity
            np.maximum(enter, np.minimum(a, b), out=enter)
            np.minimum(leave, np.maximum(a, b), out=leave)
        hits = np.flatnonzero(valid & (leave > enter))
        transmittance = 1.0
        intervals, weighted_depths = [], []
        for index in hits[np.argsort(enter[hits])]:
            start, end = float(enter[index]), float(leave[index])
            row = int(rows[index])
            density = max(0.0, float(self.sigma[row]))
            thickness = density * (end - start)
            weight = transmittance * -math.expm1(-thickness)
            if weight > 0:
                weighted_depths.append(weight * (start + 0.5 * (end - start)))
                intervals.append({
                    "coords": coords[index].tolist(),
                    "leaf_depth": int(depths[index]),
                    "payload_row": row,
                    "density": density,
                    "t_enter": start,
                    "t_exit": end,
                    "opacity_weight": weight,
                })
            transmittance *= math.exp(-thickness)
            if transmittance <= stop:
                break
        opacity = math.fsum(interval["opacity_weight"] for interval in intervals)
        return {
            "depth": math.fsum(weighted_depths) / opacity if opacity else None,
            "opacity": opacity,
            "contributing_intervals": intervals,
        }


def forward_passes(errors):
    return all(
        stats.get("unresolved_nonfinite_mismatch", stats["nonfinite_mismatch"]) == 0
        and stats["max_abs"] <= FORWARD_ATOL[name]
        and stats.get("fp64_slab_adjudication", {}).get("status", "resolved") == "resolved"
        for name, stats in errors.items()
    )


def ray_observation(outputs, index):
    return tuple(outputs[component][index].item() for component in (1, 2))


def observation_json(observation):
    return {name: value if math.isfinite(value) else str(value)
            for name, value in zip(("depth", "opacity"), observation, strict=True)}


def assess_depth(brick, native, expected):
    brick_d, brick_a = brick
    native_d, native_a = native
    if expected is None:
        return "fixture_limit_exceeded", {}
    if expected["depth"] is None:
        if brick_d == math.inf and brick_a == 0:
            return "verified_miss", {}
        return "brick_hit_without_fp64_hit", {}
    if brick_d == math.inf:
        return "brick_missed_fp64_hit", {}
    if not math.isfinite(brick_d) or not 0 < brick_a <= 1:
        return "brick_depth_and_opacity_inconsistent", {}
    errors = {
        "brick_depth_abs_error": abs(brick_d - expected["depth"]),
        "brick_opacity_abs_error": abs(brick_a - expected["opacity"]),
    }
    if errors["brick_depth_abs_error"] > FORWARD_ATOL["depth"]:
        return "brick_depth_outside_tolerance", errors
    if errors["brick_opacity_abs_error"] > FORWARD_ATOL["opacity"]:
        return "brick_opacity_outside_tolerance", errors
    if native_d == math.inf:
        if native_a != 0:
            return "octree_depth_and_opacity_inconsistent", errors
        if expected["opacity"] > FORWARD_ATOL["opacity"]:
            return "fp64_hit_exceeds_faint_opacity_tolerance", errors
        return "verified_faint_hit", errors
    return "verified_hit", errors


def adjudicate_depth(torch, rendered, errors, rays, settings, reference, image_width):
    control = rendered["octree8"]
    native_depth = control[1]
    layouts = [name for name in BRICK_LAYOUTS if name in rendered]
    if not any(errors[name]["depth"]["nonfinite_mismatch"] for name in layouts):
        return
    native_finite, native_miss = native_depth.isfinite(), native_depth.isposinf()
    candidate = torch.zeros_like(native_depth, dtype=torch.bool)
    for name in layouts:
        brick_depth = rendered[name][1]
        candidate |= (brick_depth.isfinite() & native_miss) | (native_finite & brick_depth.isposinf())

    candidate_count = candidate.count_nonzero().item()
    if candidate_count > MAX_DEPTH_DISAGREEMENTS_PER_COMPARISON:
        for name in layouts:
            errors[name]["depth"]["fp64_slab_adjudication"] = {
                "status": "comparison_limit_exceeded", "candidate_count": candidate_count, "cases": [],
            }
        return

    # Check each BrickGrid layout for every candidate. A layout agreeing with the
    # Octree8 miss can still have missed an independently verified hit.
    traces = []
    for index in candidate.nonzero().flatten().tolist():
        origin, direction = (tuple(ray[index].tolist()) for ray in rays)
        ray = {
            "ray_index": index,
            "ray_origin": origin,
            "ray_direction": direction,
            "octree8": observation_json(ray_observation(control, index)),
            "fp64": reference.trace(origin, direction, settings),
        }
        if image_width is not None:
            ray["pixel_yx"] = divmod(index, image_width)
        traces.append(ray)

    for name in layouts:
        depth_error = errors[name]["depth"]
        unresolved = depth_error["nonfinite_mismatch"]
        cases = []
        for ray in traces:
            index = ray["ray_index"]
            brick = ray_observation(rendered[name], index)
            status, deviations = assess_depth(brick, ray_observation(control, index), ray["fp64"])
            if status == "verified_faint_hit":
                unresolved -= 1
            cases.append({**ray, "brick": observation_json(brick), "status": status, **deviations})
        verified = {"verified_faint_hit", "verified_hit", "verified_miss"}
        passed = unresolved == 0 and all(case["status"] in verified for case in cases)
        depth_error["unresolved_nonfinite_mismatch"] = unresolved
        depth_error["fp64_slab_adjudication"] = {
            "status": "resolved" if passed else "unresolved",
            "candidate_count": candidate_count,
            "cases": cases,
        }


def forward_errors(torch, rendered, rays, settings, reference, *, image_width=None):
    control = rendered["octree8"]
    errors = {
        name: {key: error_stats(torch, actual, expected, allow_misses=key == "depth")
               for key, actual, expected in zip(OUTPUTS, values, control, strict=True)}
        for name, values in rendered.items()
    }
    adjudicate_depth(torch, rendered, errors, rays, settings, reference, image_width)
    return errors


def measure(torch, callback, repeats):
    callback()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events, walls = [], []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        tick = perf_counter()
        start.record()
        callback()
        end.record()
        end.synchronize()
        walls.append((perf_counter() - tick) * 1000)
        events.append(start.elapsed_time(end))
    return {
        "gpu_event_ms": events,
        "wall_ms": walls,
        "median_gpu_event_ms": median(events),
        "median_wall_ms": median(walls),
        "peak_extra_torch_bytes": torch.cuda.max_memory_allocated() - before,
    }


def batch_metrics(svo, torch, owners, rays, payloads, settings, seed, repeats, slab_reference):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    upstream_rgb = torch.rand((len(rays[0]), 3), generator=generator, device="cuda") - 0.5
    upstream_opacity = torch.rand(len(rays[0]), generator=generator, device="cuda") - 0.5
    trainable = tuple(value.detach().requires_grad_() for value in payloads)

    def forward_backward(owner):
        outputs = svo.render_volume(owner, *rays, *trainable, **settings)
        rgb, _, opacity = outputs
        grads = torch.autograd.grad((rgb, opacity), trainable, (upstream_rgb, upstream_opacity))
        return outputs, grads

    reference, reference_grads = forward_backward(owners["octree8"])
    if not all(torch.count_nonzero(grad).item() for grad in reference_grads):
        raise AssertionError("The control batch missed all sigma or color gradient contributions")
    outputs, train_outputs, gradients = {}, {}, {}
    for name, owner in owners.items():
        with torch.no_grad():
            outputs[name] = svo.render_volume(owner, *rays, *payloads, **settings)
        if name == "octree8":
            train_outputs[name], gradients[name] = reference, reference_grads
        else:
            train_outputs[name], gradients[name] = forward_backward(owner)
    forward = forward_errors(torch, outputs, rays, settings, slab_reference)
    train_forward = forward_errors(torch, train_outputs, rays, settings, slab_reference)

    result = {}
    for name in owners:
        gradient = {key: error_stats(torch, actual, expected)
                    for key, actual, expected in zip(PAYLOADS, gradients[name], reference_grads, strict=True)}
        backward_ok = all(stats["nonfinite_mismatch"] == 0 and stats["relative_l2"] <= GRAD_RTOL
                          for stats in gradient.values())
        result[name] = {
            "pass": forward_passes(forward[name]) and forward_passes(train_forward[name]) and backward_ok,
            "forward_error": forward[name],
            "training_forward_error": train_forward[name],
            "gradient_error": gradient,
        }
    del outputs, train_outputs, gradients, reference, reference_grads
    for name, owner in owners.items():
        result[name]["forward"] = measure(
            torch, lambda: svo.render_volume(owner, *rays, *payloads, **settings), repeats)
        result[name]["forward_backward"] = measure(torch, lambda: forward_backward(owner), repeats)
    return result


def render_frame(svo, torch, owner, rays, payloads, settings, chunk):
    with torch.no_grad():
        torch.cuda.synchronize()
        start = perf_counter()
        batches = [svo.render_volume(owner, origin, direction, *payloads, **settings)
                   for origin, direction in zip(*(ray.split(chunk) for ray in rays), strict=True)]
        result = tuple(torch.cat(parts) for parts in zip(*batches, strict=True))
        torch.cuda.synchronize()
        return result, (perf_counter() - start) * 1000


def frame_metrics(svo, torch, owners, rays, payloads, settings, chunk, position, slab_reference, image_width):
    order = LAYOUTS[position % len(LAYOUTS):] + LAYOUTS[:position % len(LAYOUTS)]
    if position == 0:
        for owner in owners.values():
            render_frame(svo, torch, owner, rays, payloads, settings, chunk)
    rendered = {name: render_frame(svo, torch, owners[name], rays, payloads, settings, chunk) for name in order}
    errors = forward_errors(
        torch, {name: values for name, (values, _) in rendered.items()},
        rays, settings, slab_reference, image_width=image_width,
    )
    return {
        name: {"pass": forward_passes(errors[name]), "wall_ms": elapsed, "forward_error": errors[name]}
        for name, (_, elapsed) in rendered.items()
    }


def cuda_scene(svo, torch, args, manifest, name):
    prepared = manifest[name]
    scene_dir = args.output / name
    scene = svo.load(prepared["checkpoint"])
    slab_reference = SlabDepthReference(scene.tree, scene.payloads["sigma"])
    owners, storage = upload_owners(svo, torch, scene.tree, scene_dir, prepared)
    for layout in BRICK_LAYOUTS:
        storage[layout]["cuda_file_reopen"] = check_cuda_reopen(
            svo, torch, scene_dir / f"{layout}.svb", layout, scene.payloads)
    payloads = tuple(torch.as_tensor(scene.payloads[key], device="cuda") for key in PAYLOADS)
    seed = manifest["seed"]
    if name == "lego":
        metadata = json.loads(Path(manifest["camera_path"]).read_text(encoding="utf-8"))
        angle = metadata["camera_angle_x"]
        frames = metadata["frames"]
        batches = lego_rays(svo, frames[VIEWS[2]], angle, args.resolution)
    else:
        batches = sparse_rays(scene.tree, seed, max(args.batch_rays))
    rng = np.random.default_rng(seed)
    # Each mode sees the same rays and upstream gradients for paired comparisons.
    sampled = {size: rng.choice(len(batches[0]), size=size, replace=False) for size in args.batch_rays}
    batches = {size: tuple(torch.as_tensor(ray[index], device="cuda") for ray in batches)
               for size, index in sampled.items()}
    first_ray_count = next(iter(batches))
    first_rays = batches[first_ray_count]
    first_render = {"ray_count": first_ray_count, "wall_ms": {}}
    with torch.no_grad():
        for layout, owner in owners.items():
            torch.cuda.synchronize()
            start = perf_counter()
            svo.render_volume(owner, *first_rays, *payloads, background_color=(1, 1, 1))
            torch.cuda.synchronize()
            first_render["wall_ms"][layout] = (perf_counter() - start) * 1000
    modes = {}
    for mode, threshold in EARLY_STOP.items():
        settings = {"background_color": (1.0, 1.0, 1.0), "early_stop_transmittance": threshold}
        record = {"settings": settings, "batches": {}, "views": {}}
        modes[mode] = record
        for size, rays in batches.items():
            record["batches"][str(size)] = batch_metrics(
                svo, torch, owners, rays, payloads, settings, seed, args.repeats, slab_reference)
        if name == "lego":
            for position, view in enumerate(VIEWS):
                rays = tuple(torch.as_tensor(array, device="cuda")
                             for array in lego_rays(svo, frames[view], angle, args.resolution))
                record["views"][str(view)] = frame_metrics(
                    svo, torch, owners, rays, payloads, settings, args.chunk, position, slab_reference, args.resolution)
                print(f"Finished Lego view {view:03d} ({mode})", flush=True)
        else:
            print(f"Finished seeded sparse fixture ({mode})", flush=True)
    return {
        "residency": storage, "first_render": first_render,
        "modes": modes, "fp64_distinct_rays_checked": len(slab_reference.traces),
    }


def run_cuda(svo, args):
    import torch
    import triton

    manifest = json.loads((args.output / "prepare.json").read_text(encoding="utf-8"))
    package_dir = Path(svo.__file__).parent
    result = {
        "svo_version": svo.__version__,
        "python": platform.python_version(),
        "system": platform.platform(),
        "python_package": str(Path(svo.__file__).resolve()),
        "package_source_sha256": {path.name: file_sha256(path) for path in sorted(package_dir.glob("*.py"))},
        "native_module": str(Path(svo._svo.__file__).resolve()),
        "native_sha256": file_sha256(Path(svo._svo.__file__)),
        "gpu": torch.cuda.get_device_name(),
        "gpu_compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "seed": manifest["seed"],
        "forward_atol": FORWARD_ATOL,
        "gradient_relative_l2_tolerance": GRAD_RTOL,
        "max_depth_disagreements_per_comparison": MAX_DEPTH_DISAGREEMENTS_PER_COMPARISON,
        "max_fp64_rays_per_fixture": MAX_DEPTH_RAYS_PER_FIXTURE,
        "batch_rays": args.batch_rays,
        "repeats": args.repeats,
        "views": VIEWS,
        "resolution": [args.resolution, args.resolution],
        "chunk_rays": args.chunk,
        "fixtures": {},
    }
    failures = []
    fixtures = [name for name in ("sparse", "lego") if name in manifest and args.fixture in ("both", name)]
    if not fixtures:
        raise SystemExit("The requested fixture is missing from prepare.json")
    for name in fixtures:
        fixture = cuda_scene(svo, torch, args, manifest, name)
        result["fixtures"][name] = fixture
        for mode, record in fixture["modes"].items():
            for group in ("batches", "views"):
                for sample, layouts in record[group].items():
                    for layout, metrics in layouts.items():
                        if not metrics["pass"]:
                            failures.append(f"{name}/{mode}/{group}/{sample}/{layout}")
        result["failed_comparisons"] = failures
        write_json(args.output / "cuda.json", result)
    if failures:
        raise SystemExit(f"Parity failed in {len(failures)} comparisons; inspect {args.output / 'cuda.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "cuda", "cold-open"), required=True)
    parser.add_argument("--fixture", choices=("both", "lego", "sparse"), default="both")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, help="NeRF directory containing transforms_test.json")
    parser.add_argument("--layout", choices=LAYOUTS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=85129)
    parser.add_argument("--batch-rays", type=int, nargs="+", default=(8192, 65536))
    parser.add_argument("--chunk", type=int, default=16384)
    parser.add_argument("--resolution", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.phase != "cold-open":
        if args.output is None:
            parser.error("--output is required")
        args.output = args.output.resolve()
    if args.phase == "prepare":
        if args.fixture != "sparse" and (args.checkpoint is None or args.data is None):
            parser.error("prepare requires --checkpoint and --data")
        if args.fixture != "sparse":
            args.checkpoint = args.checkpoint.resolve()
            args.data = args.data.resolve()
    if args.phase == "cuda":
        if min(*args.batch_rays, args.repeats, args.resolution, args.chunk) <= 0:
            parser.error("CUDA sizes and repeats must be positive")
        if max(args.batch_rays) > args.resolution ** 2:
            parser.error("batch ray count exceeds available image rays")
    if args.phase == "cold-open" and (args.checkpoint is None or args.layout is None):
        parser.error("cold-open requires --checkpoint and --layout")

    import svo

    if args.phase == "cold-open":
        print(json.dumps(cold_open(svo, args.checkpoint, args.layout), allow_nan=False))
    elif args.phase == "prepare":
        prepare(svo, args)
    else:
        run_cuda(svo, args)


if __name__ == "__main__":
    main()
