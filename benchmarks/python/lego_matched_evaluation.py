"""Compare two Octree or BrickGrid scenes on the same Blender/NeRF test cameras."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

VIEWS = "0,13,25,38,50,63,75,88"
ROLES = ("tested", "baseline")
MASK_THRESHOLD = 0.5
RENDER_SETTINGS = {
    "near": 0.0,
    "far": None,
    "background_color": (1.0, 1.0, 1.0),
    "early_stop_transmittance": 0.0,
    "enable_empty_space_skipping": True,
    "render_strategy": "direct",
}
PALETTE = np.array([
    [0, 0, 0], [35, 14, 70], [88, 24, 108], [146, 40, 99],
    [207, 64, 64], [248, 139, 37], [252, 253, 164],
], dtype=np.uint8)
LEVELS = np.array([0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1])
SRGB_TO_XYZ = np.array([
    [0.4123907993, 0.3575843394, 0.1804807884],
    [0.2126390059, 0.7151686788, 0.0721923154],
    [0.0193308187, 0.1191947798, 0.9505321522],
], dtype=np.float32)
D65 = SRGB_TO_XYZ.sum(axis=1)


@dataclass(frozen=True)
class View:
    index: int
    path: Path
    camera_to_world: np.ndarray
    rgb: np.ndarray
    alpha: np.ndarray
    rays: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Scene:
    owner: Any
    sigma: np.ndarray
    color: np.ndarray


@dataclass(frozen=True)
class Rendered:
    rgb: np.ndarray
    opacity: np.ndarray
    render_ms_samples: list[float]


def to_lab(rgb):
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 1)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ SRGB_TO_XYZ.T) / D65
    knee = 6 / 29
    x, y, z = np.moveaxis(np.where(xyz > knee**3, np.cbrt(xyz), xyz / (3 * knee**2) + 4 / 29), -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def delta_e(tested, baseline):
    if tested.shape != baseline.shape or tested.shape[-1:] != (3,):
        raise ValueError("Both RGB images must have the same shape ending in 3")
    return np.linalg.norm(to_lab(tested) - to_lab(baseline), axis=-1)


def colorize(error, scale_max):
    return np.rint(np.stack([
        np.interp(error, LEVELS * scale_max, channel) for channel in PALETTE.T
    ], axis=-1)).astype(np.uint8)


def parse_views(text, count):
    indices = [int(part.strip()) for part in text.split(",")]
    if len(set(indices)) != len(indices) or any(not 0 <= index < count for index in indices):
        raise ValueError(f"View IDs must be unique and lie in [0, {count})")
    return indices


def read_reference(path, size):
    from PIL import Image

    from examples.python.nerf_helpers import composite_rgba_white

    with Image.open(path) as image:
        image_aspect = image.width / image.height
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    # Resample composited RGB and alpha separately so hidden RGB stays invisible.
    reference = np.concatenate((composite_rgba_white(rgba), rgba[..., 3:]), axis=-1)
    if reference.shape[:2] != (size, size):
        reference = np.stack([
            np.asarray(Image.fromarray(channel).resize((size, size), Image.Resampling.BOX))
            for channel in np.moveaxis(reference, -1, 0)
        ], axis=-1)
    return reference[..., :3], reference[..., 3], image_aspect


def prepare_views(data, split, view_ids, size, *, scene_scale=1.0):
    from examples.python.nerf_helpers import camera_rays_from_blender, load_transforms

    angle, frames = load_transforms(data, split, transforms_json=None, image_root=None, scene_scale=scene_scale)
    views = []
    for index in parse_views(view_ids, len(frames)):
        frame = frames[index]
        rgb, alpha, image_aspect = read_reference(frame.image_path, size)
        origins, directions = camera_rays_from_blender(
            frame.transform_matrix, width=size, height=size, camera_angle_x=angle, image_aspect=image_aspect,
        )
        views.append(View(index, frame.image_path, frame.transform_matrix, rgb, alpha,
                          (origins.reshape(-1, 3), directions.reshape(-1, 3))))
    return angle, views


def load_scene(path, device):
    import svo

    format_name = path.suffix.lower()
    if format_name == ".svo":
        loaded = svo.load(path)
        owner = loaded.tree
        topology = {"leaves": owner.num_leaves, "branching": owner.branching}
    elif format_name == ".svb":
        if device == "cpu":
            raise ValueError("BrickGrid checkpoints require --device cuda")
        loaded = svo.load_brick_grid(path)
        owner = loaded.grid
        topology = {"directory": owner.directory, "topology_bytes": owner.topology_bytes}
    else:
        raise ValueError(f"Expected a .svo or .svb checkpoint: {path}")

    sigma = loaded.payloads.get("sigma")
    color = loaded.payloads.get("color")
    if sigma is None or sigma.ndim != 1 or color is None or color.shape != (len(sigma), 3):
        raise ValueError(f"{path} requires sigma (P,) and color (P, 3) payloads")
    for name, payload in (("sigma", sigma), ("color", color)):
        if not np.isfinite(payload).all():
            raise ValueError(f"{path} requires {name} payload values to be finite")
    metadata = {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "format": format_name[1:],
        "max_depth": owner.max_depth,
        "root_bounds": np.asarray(owner.root_bounds).tolist(),
        "payload_rows": len(sigma),
        **topology,
    }
    return Scene(owner, sigma, color), metadata


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_frame(scene, batches, synchronize, concatenate):
    import svo

    synchronize()
    start = time.perf_counter()
    rgb_parts, opacity_parts = [], []
    for origins, directions in batches:
        rgb, _, opacity = svo.render_volume(
            scene.owner, origins, directions, scene.sigma, scene.color, **RENDER_SETTINGS,
        )
        rgb_parts.append(rgb)
        opacity_parts.append(opacity)
    rgb = concatenate(rgb_parts)
    opacity = concatenate(opacity_parts)
    synchronize()
    return rgb, opacity, (time.perf_counter() - start) * 1000


def render_matched(scenes, views, *, chunk, warmups, repeats, transfer, synchronize, concatenate, to_host):
    results = []
    for position, view in enumerate(views):
        origins, directions = map(transfer, view.rays)
        batches = [(origins[i:i + chunk], directions[i:i + chunk]) for i in range(0, len(origins), chunk)]
        if position == 0:
            for _ in range(warmups):
                for role in ROLES:
                    render_frame(scenes[role], batches, synchronize, concatenate)
        samples = {role: [] for role in ROLES}
        last_outputs = {}
        for repeat in range(repeats):
            order = ROLES if (position + repeat) % 2 == 0 else ROLES[::-1]
            for role in order:
                rgb, opacity, elapsed = render_frame(scenes[role], batches, synchronize, concatenate)
                samples[role].append(elapsed)
                if repeat == repeats - 1:
                    last_outputs[role] = rgb, opacity
                del rgb, opacity
        results.append({
            role: Rendered(
                to_host(rgb).reshape(view.rgb.shape), to_host(opacity).reshape(view.alpha.shape), samples[role],
            )
            for role, (rgb, opacity) in last_outputs.items()
        })
    return results


def render_views(scenes, views, *, device, chunk, warmups, repeats):
    controls = {"chunk": chunk, "warmups": warmups, "repeats": repeats}
    if device == "cpu":
        return render_matched(
            scenes, views, **controls, transfer=np.asarray, synchronize=lambda: None,
            concatenate=np.concatenate, to_host=np.asarray,
        ), {}

    import torch

    import svo

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requires a CUDA device accessible to PyTorch")
    if any(isinstance(scene.owner, svo.Octree) for scene in scenes.values()) and not svo.cuda_enabled():
        raise RuntimeError("Octree CUDA evaluation requires a CUDA-enabled SVO build")

    def upload(array):
        return torch.as_tensor(np.ascontiguousarray(array), device="cuda")

    gpu = torch.cuda.current_device()
    with torch.inference_mode():
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)
        owners = {
            role: Scene(scene.owner.to("cuda"), upload(scene.sigma), upload(scene.color))
            for role, scene in scenes.items()
        }
        results = render_matched(
            owners, views, **controls, transfer=upload, synchronize=lambda: torch.cuda.synchronize(gpu),
            concatenate=torch.cat, to_host=lambda tensor: tensor.cpu().numpy(),
        )
        return results, {
            "gpu": torch.cuda.get_device_name(gpu),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "paired_peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(gpu),
            "paired_peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(gpu),
        }


def score(rgb, opacity, reference, alpha, mask):
    from examples.python.nerf_helpers import psnr_from_mse

    squared = (rgb - reference) ** 2
    prediction = opacity > MASK_THRESHOLD
    union = np.count_nonzero(prediction | mask)
    return {
        "psnr_db": psnr_from_mse(squared.mean(dtype=np.float64)),
        "foreground_psnr_db": psnr_from_mse(squared[mask].mean(dtype=np.float64)) if mask.any() else None,
        "silhouette_iou": float(np.count_nonzero(prediction & mask) / union) if union else None,
        "opacity_mae": float(np.abs(opacity - alpha).mean(dtype=np.float64)),
    }


def write_view(output, split, view, pair, scale_max):
    from PIL import Image

    from examples.python.nerf_helpers import image_to_uint8

    folder = f"{split}_{view.index:03d}"
    destination = output / folder
    destination.mkdir()
    row = {
        "view": view.index, "path": folder, "reference": str(view.path.resolve()),
        "camera_to_world": view.camera_to_world.tolist(),
    }
    mask = view.alpha > MASK_THRESHOLD
    images = {}
    for role in ROLES:
        rgb, opacity, samples = pair[role].rgb, pair[role].opacity, pair[role].render_ms_samples
        if not (np.isfinite(rgb).all() and np.isfinite(opacity).all()):
            raise RuntimeError(f"{role} renderer produced non-finite RGB or opacity in {folder}")
        images[role] = np.clip(rgb, 0, 1)
        Image.fromarray(image_to_uint8(images[role])).save(destination / f"{role}.png")
        row[role] = {
            **score(images[role], opacity, view.rgb, view.alpha, mask),
            "render_ms": statistics.median(samples),
            "render_ms_samples": samples,
        }

    error = delta_e(images["tested"], images["baseline"])
    opacity_error = np.abs(pair["tested"].opacity - pair["baseline"].opacity)
    row["error"] = {
        "mean_delta_e": float(error.mean(dtype=np.float64)),
        "foreground_mean_delta_e": float(error[mask].mean(dtype=np.float64)) if mask.any() else None,
        "p95_delta_e": float(np.percentile(error, 95)),
        "max_delta_e": float(error.max()),
        "pixels_at_or_above_scale_max_fraction": float(np.mean(error >= scale_max)),
        "rgb_max_abs": float(np.abs(images["tested"] - images["baseline"]).max()),
        "opacity_mae": float(opacity_error.mean(dtype=np.float64)),
        "opacity_max_abs": float(opacity_error.max()),
    }
    Image.fromarray(colorize(error, scale_max)).save(destination / "delta_e.png")
    np.save(destination / "delta_e.npy", error)
    return row


def summarize(rows):
    result = {}
    for category in (*ROLES, "error"):
        result[category] = summary = {}
        for metric in rows[0][category]:
            if metric == "render_ms_samples":
                continue
            values = [row[category][metric] for row in rows if row[category][metric] is not None]
            if metric == "render_ms":
                summary["median_render_ms"] = statistics.median(values)
            elif metric == "max_delta_e" or metric.endswith("_max_abs"):
                summary[metric] = max(values)
            else:
                summary[metric] = statistics.mean(values) if values else None
    return result


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    angle, views = prepare_views(args.data, args.split, args.views, args.size, scene_scale=args.scene_scale)
    scenes, models = {}, {}
    for role in ROLES:
        scenes[role], models[role] = load_scene(getattr(args, role), args.device)
        models[role]["label"] = getattr(args, f"{role}_label")

    pairs, device_metrics = render_views(
        scenes, views, device=args.device, chunk=args.render_chunk, warmups=args.warmups, repeats=args.repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".lego-evaluation-") as directory:
        staging = Path(directory) / "output"
        staging.mkdir()
        rows = [write_view(staging, args.split, view, pair, args.max_delta_e)
                for view, pair in zip(views, pairs, strict=True)]
        metrics = {
            "split": args.split,
            "view_ids": [view.index for view in views],
            "camera_angle_x": angle,
            "scene_scale": args.scene_scale,
            "transforms_sha256": sha256(args.data / f"transforms_{args.split}.json"),
            "resolution": [args.size, args.size],
            "device": args.device,
            **device_metrics,
            "render_chunk": args.render_chunk,
            "warmups_first_view_per_model": args.warmups,
            "repeats_per_view_per_model": args.repeats,
            "render_settings": RENDER_SETTINGS,
            "reference_alpha_threshold": MASK_THRESHOLD,
            "opacity_threshold": MASK_THRESHOLD,
            "color_difference": "CIELAB D65 Delta E76 between clipped sRGB renders",
            "display_scale": (LEVELS * args.max_delta_e).tolist(),
            "models": models,
            "views": rows,
            "summary": summarize(rows),
        }
        metrics_path = staging / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_report(metrics_path, staging)
        if args.output.exists():
            raise FileExistsError(f"Output directory already exists: {args.output}")
        staging.rename(args.output)
    print(args.output / "metrics.json")


def report(metrics_path):
    folder = metrics_path.parent
    with TemporaryDirectory(dir=folder, prefix=".lego-report-") as directory:
        staging = Path(directory)
        write_report(metrics_path, staging)
        for page in sorted(staging.iterdir()):
            page.replace(folder / page.name)


def write_report(metrics_path, destination):
    from PIL import Image, ImageDraw, ImageFont

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    folder = metrics_path.parent
    summary = payload["summary"]
    scale_max = payload["display_scale"][-1]
    width, height = payload["resolution"]
    title = f"Lego matched views | {payload['split']} | {width} x {height}"
    captions = []
    for role in ROLES:
        stats = summary[role]
        foreground = stats["foreground_psnr_db"]
        captions.append(
            f"{role.capitalize()} - {payload['models'][role]['label']} | {stats['psnr_db']:.3f} dB PSNR"
            + (f" | {foreground:.3f} dB foreground" if foreground is not None else "")
        )
    captions.append(
        f"Pixel color error - Tested vs baseline | CIELAB Delta E76 | {summary['error']['mean_delta_e']:.4g} mean"
    )
    panels = (
        ("tested.png", Image.Resampling.LANCZOS),
        ("baseline.png", Image.Resampling.LANCZOS),
        ("delta_e.png", Image.Resampling.NEAREST),
    )
    heading = ImageFont.load_default(size=24)
    label = ImageFont.load_default(size=17)
    tick_font = ImageFont.load_default(size=13)
    foreground = "#222322"
    margin, tile, gap, row_stride = 20, 200, 8, 232
    views = payload["views"]
    for start in range(0, len(views), 8):
        page = views[start:start + 8]
        content_width = math.ceil(max(label.getlength(text) for text in captions))
        canvas = Image.new("RGB", (
            2 * margin + max(len(page) * (tile + gap) - gap, content_width, 540), 820,
        ), "#f2f1eb")
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 14), title, font=heading, fill=foreground)
        for column, view in enumerate(page):
            x = margin + column * (tile + gap)
            draw.text((x, 51), f"View {view['view']:03d}", font=label, fill=foreground)
        for row, (caption, (filename, resample)) in enumerate(zip(captions, panels, strict=True)):
            y = 76 + row * row_stride
            draw.text((margin, y), caption, font=label, fill=foreground)
            for column, view in enumerate(page):
                x = margin + column * (tile + gap)
                with Image.open(folder / view["path"] / filename) as source:
                    canvas.paste(source.resize((tile, tile), resample), (x, y + 23))

        legend_width, legend_y = 512, 777
        legend = colorize(np.linspace(0, scale_max, legend_width)[None, :], scale_max)
        canvas.paste(Image.fromarray(np.repeat(legend, 14, axis=0)), (margin, legend_y))
        for fraction in (0, 0.125, 0.25, 0.5, 1):
            x = margin + fraction * (legend_width - 1)
            tick = f"{fraction * scale_max:g}" + ("+" if fraction == 1 else "")
            draw.line((x, legend_y + 14, x, legend_y + 18), fill=foreground)
            draw.text((x, legend_y + 20), tick, font=tick_font, fill=foreground, anchor="mt")
        suffix = "" if len(views) <= 8 else f"_{start // 8 + 1:02d}"
        canvas.save(destination / f"comparison{suffix}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calculate = commands.add_parser("evaluate")
    calculate.add_argument("--data", type=Path, required=True)
    for role in ROLES:
        calculate.add_argument(f"--{role}", type=Path, required=True)
        calculate.add_argument(f"--{role}-label", required=True)
    calculate.add_argument("--output", type=Path, required=True)
    calculate.add_argument("--split", choices=("val", "test"), default="test")
    calculate.add_argument("--views", default=VIEWS, help="Comma-separated camera indices in report order")
    calculate.add_argument("--size", type=int, default=800, help="Width and height in pixels")
    calculate.add_argument("--scene-scale", type=float, default=1.0, help="Camera translation scale used during training")
    calculate.add_argument("--render-chunk", type=int, default=16384)
    calculate.add_argument("--max-delta-e", type=float, default=16, help="Fixed display ceiling for all views")
    calculate.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    calculate.add_argument("--warmups", type=int, default=1, help="Untimed renders per model on the first view")
    calculate.add_argument("--repeats", type=int, default=3, help="Timed renders per model and view")
    commands.add_parser("report").add_argument("metrics", type=Path)
    args = parser.parse_args(argv)
    if args.command == "report":
        report(args.metrics)
        return
    if min(args.size, args.render_chunk, args.repeats) <= 0 or args.warmups < 0:
        parser.error("--size, --render-chunk and --repeats must be positive, and --warmups must be nonnegative")
    if not math.isfinite(args.max_delta_e) or args.max_delta_e <= 0:
        parser.error("--max-delta-e must be positive and finite")
    if not math.isfinite(args.scene_scale) or args.scene_scale <= 0:
        parser.error("--scene-scale must be positive and finite")
    if any(not getattr(args, f"{role}_label").strip() for role in ROLES):
        parser.error("checkpoint labels must be nonempty")
    evaluate(args)


if __name__ == "__main__":
    main()
