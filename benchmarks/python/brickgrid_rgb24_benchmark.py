"""Compare native RGB24 with FP32 BrickGrid inference using CUDA events."""

import argparse
import hashlib
import json
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np

LEGO_VIEWS = (0, 13, 25, 38, 50, 63, 75, 88)
SETTINGS = dict(background_color=(1.0, 1.0, 1.0), early_stop_transmittance=0.0)


def synthetic(svo, resolution):
    side = 1 << resolution
    coords = np.indices((side,) * 3, dtype=np.int32).reshape(3, -1).T
    grid = svo.BrickGrid.from_voxels(coords, max_depth=resolution)
    rng = np.random.default_rng(20260712)
    sigma = 0.25 + 4 * rng.random(len(coords), dtype=np.float32)
    color = rng.random((len(coords), 3), dtype=np.float32)
    return grid, sigma, color


def synthetic_views(size):
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size
    u, v = np.meshgrid(axis, axis)
    origins = np.column_stack((np.full(u.size, -1.0, np.float32), u.ravel(), v.ravel()))
    return [(name, origins, np.tile(direction, (u.size, 1)).astype(np.float32), None)
            for name, direction in (("axis", (1, 0, 0)), ("oblique", (1, .18, -.07)))]


def lego_views(svo, root, size):
    from brick_grid_benchmark import lego_rays
    from PIL import Image

    metadata_path = root / "transforms_test.json"
    metadata = json.loads(metadata_path.read_bytes())
    views = []
    for index in LEGO_VIEWS:
        frame = metadata["frames"][index]
        origins, directions = lego_rays(svo, frame, metadata["camera_angle_x"], size)
        path = root / frame["file_path"]
        with Image.open(path if path.suffix else path.with_suffix(".png")) as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
        alpha = rgba[..., 3:]
        target = rgba[..., :3] * alpha + (1 - alpha)
        if target.shape[:2] != (size, size):
            target = np.stack([
                np.asarray(Image.fromarray(channel).resize((size, size), Image.Resampling.BOX))
                for channel in np.moveaxis(target, -1, 0)
            ], axis=-1)
        views.append((f"test_{index:03}", origins, directions, target.reshape(-1, 3)))
    return views


def renderers_for(torch, host, color, device):
    baseline = torch.cuda.memory_allocated(device)
    model = host.to(device)
    resident = torch.cuda.memory_allocated(device) - baseline
    # Compare allocator accounting including the per-allocation rounding
    # measured from the compact model's buffers. An expanded model exceeds it.
    buffers = (*model.grid._buffers.values(), model._sigma, model._rgb24)
    assert sum(tensor.nbytes for tensor in buffers) == model.model_bytes
    assert model._rgb24.dtype == torch.uint8 and model.color_bytes == 3 * host.grid.num_payload_rows
    assert resident <= model.model_bytes + len(buffers) * 512, (resident, model.model_bytes)
    sigma = torch.tensor(host.sigma, device=device)
    rgb32 = torch.tensor(color, device=device)
    fp32 = partial(model.grid.render, sigma=sigma, color=rgb32, **SETTINGS)
    rgb24 = partial(model.render, **SETTINGS)
    return model, {"fp32": fp32, "rgb24": rgb24}, resident


def compare_frame(outputs, target):
    base_rgb, base_depth, base_opacity = outputs["fp32"]
    assert np.isfinite(base_rgb).all()

    def mse(first, second):
        return float(np.mean((first - second) ** 2, dtype=np.float64))

    quality = {}
    for name, (rgb, depth, opacity) in outputs.items():
        assert depth.tobytes() == base_depth.tobytes()
        assert opacity.tobytes() == base_opacity.tobytes()
        max_error = float(np.max(np.abs(rgb - base_rgb)))
        # Every RGB channel differs by at most half of one RGB8 step before
        # integration. Allow a small allowance for FP32 accumulation.
        assert max_error <= .5 / 255 + 3e-6, (name, max_error)
        quality[name] = dict(
            rgb_mse=mse(rgb, base_rgb), max_abs_rgb=max_error,
            target_mse=None if target is None else mse(rgb, target),
            depth_and_opacity_bitwise=True,
        )
    return quality


def benchmark_views(torch, views, renders, *, device, chunk, warmups, repeats):
    observations = []
    for view_index, (name, origins, directions, target) in enumerate(views):
        tensors = [torch.tensor(array, device=device) for array in (origins, directions)]
        batches = tuple(zip(*(tensor.split(chunk) for tensor in tensors), strict=True))

        def frame(render):
            return [render(*batch) for batch in batches]

        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = {variant: [] for variant in renders}
        variants = tuple(renders)
        outputs = {}
        order = []
        for iteration in range(warmups + repeats):
            offset = (view_index + iteration) % len(variants)
            cycle = variants[offset:] + variants[:offset]
            if iteration >= warmups:
                order.append(cycle)
            for variant in cycle:
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                wall = time.perf_counter()
                start.record()
                images = frame(renders[variant])
                stop.record()
                stop.synchronize()
                wall_ms = (time.perf_counter() - wall) * 1_000
                peak = torch.cuda.max_memory_allocated(device) - before
                output_size = sum(tensor.nbytes for batch in images for tensor in batch)
                if variant == "rgb24":
                    # Outputs are the only sizable render allocations. Allow
                    # the caching allocator to round each output up by 512 B.
                    assert peak <= output_size + len(images) * 3 * 512, (peak, output_size)
                if iteration >= warmups:
                    samples[variant].append(dict(event_ms=start.elapsed_time(stop), wall_ms=wall_ms, peak_bytes=peak))
                if iteration == warmups:
                    outputs[variant] = tuple(torch.cat(parts).cpu().numpy() for parts in zip(*images, strict=True))
                del images
        quality = compare_frame(outputs, target)
        if "rgb24" in outputs:
            for variant, parts in outputs.items():
                if variant.startswith("rgb24"):
                    assert parts[0].tobytes() == outputs["rgb24"][0].tobytes()
        observations.append(dict(
            view=name, rays=len(origins), order=order, samples=samples, quality=quality,
            rays_sha256=hashlib.sha256(origins.tobytes() + directions.tobytes()).hexdigest(),
        ))
    return observations


def summarize(views):
    summary = {}
    for variant in views[0]["samples"]:
        events = [sample["event_ms"] for view in views for sample in view["samples"][variant]]
        paired = [
            100 * (sample["event_ms"] / baseline["event_ms"] - 1)
            for view in views
            for sample, baseline in zip(view["samples"][variant], view["samples"]["fp32"], strict=True)
        ]
        summary[variant] = dict(
            event_median_ms=statistics.median(events), event_sd_ms=statistics.stdev(events),
            paired_percentiles_vs_fp32=np.percentile(paired, [10, 50, 90]).tolist(),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="FP32 .svb with sigma and color payloads")
    parser.add_argument("--lego-data", type=Path, help="Lego dataset directory for the held-out test views")
    parser.add_argument("--synthetic-depth", type=int, choices=range(3, 8), default=5)
    parser.add_argument("--size", type=int, default=400)
    parser.add_argument("--chunk", type=int, default=16_384)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.lego_data):
        parser.error("--checkpoint and --lego-data must be used together")
    if min(args.size, args.chunk, args.warmups) < 1 or args.repeats < 2:
        parser.error("size, chunk, and warmups must be positive, and repeats must be at least two")

    import torch

    import svo

    if args.checkpoint:
        source = svo.load_brick_grid(args.checkpoint)
        grid, sigma, color = source.grid, source.payloads["sigma"], source.payloads["color"]
        views = lego_views(svo, args.lego_data, args.size)
    else:
        grid, sigma, color = synthetic(svo, args.synthetic_depth)
        views = synthetic_views(args.size)
    host = svo.RGB24BrickGrid.from_rgb(grid, sigma, color)

    with torch.cuda.device(args.device), torch.inference_mode():
        model, renders, resident = renderers_for(torch, host, color, args.device)
        observations = benchmark_views(
            torch, views, renders, device=args.device, chunk=args.chunk, warmups=args.warmups, repeats=args.repeats,
        )
        gpu = torch.cuda.get_device_name(args.device)
    print(json.dumps(dict(
        gpu=gpu, torch=torch.__version__, checkpoint=str(args.checkpoint) if args.checkpoint else None,
        checkpoint_sha256=None if args.checkpoint is None else hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        settings=SETTINGS, chunk=args.chunk, warmups=args.warmups, repeats=args.repeats, rows=grid.num_payload_rows,
        fp32_model_bytes=grid.topology_bytes + sigma.nbytes + color.nbytes, rgb24_model_bytes=model.model_bytes,
        rgb24_allocated_bytes=resident, summary=summarize(observations), views=observations,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
