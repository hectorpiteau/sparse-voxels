"""Run paired short Lego training from a common grid with held-out test views."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(WORKTREE / "examples/python"))

import reconstruct_nerf_octree as example
import svo
import svo._svo

SEEDS = (71, 271, 811)
SIZE = 160
RAYS_PER_STEP = 8192
LEARNING_RATE = 0.05
FOREGROUND_FRACTION = 0.5
EARLY_STOP = 1.0e-4
BACKGROUND = (1.0, 1.0, 1.0)
BUDGETS = {
    "standard": ((160, 1506), (160, 4502), (320, None)),
    "tight": ((160, 960), (160, 2283), (320, None)),
}


def load_views(data: Path, split: str, count: int) -> tuple[example.CudaNerfDataset, list[int]]:
    angle, frames = example.load_transforms(data, split, transforms_json=None, image_root=None, scene_scale=1.0)
    indices = np.linspace(0, len(frames) - 1, count, dtype=int).tolist()
    images = []
    origins = []
    directions = []
    foreground = []
    for index in indices:
        frame = frames[index]
        rgba = example.read_png_rgba(frame.image_path)
        height, width = rgba.shape[:2]
        if height != width or height % SIZE != 0:
            raise ValueError("benchmark requires square images with an integer block-downsampling ratio")
        block = height // SIZE
        image = example.composite_rgba_white(rgba)
        images.append(image.reshape(SIZE, block, SIZE, block, 3).mean(axis=(1, 3)))
        foreground.append((rgba[..., 3].reshape(SIZE, block, SIZE, block).mean(axis=(1, 3)) > 0).reshape(-1))
        ray_origins, ray_directions = example.camera_rays_from_blender(
            frame.transform_matrix, width=SIZE, height=SIZE, camera_angle_x=angle,
        )
        origins.append(ray_origins.reshape(-1, 3))
        directions.append(ray_directions.reshape(-1, 3))
    foreground_mask = np.stack(foreground).reshape(-1)
    dataset = example.NerfDataset(
        images=np.stack(images),
        origins=np.stack(origins),
        directions=np.stack(directions),
        foreground_indices=np.flatnonzero(foreground_mask),
        background_indices=np.flatnonzero(~foreground_mask),
        width=SIZE,
        height=SIZE,
    )
    return example.dataset_to_cuda(torch, dataset, "cuda"), indices


def train_block(tree, parameters, optimizer, data, steps, *, collect_priority):
    raw_sigma, raw_color = parameters
    priority = None
    for step in range(1, steps + 1):
        origins, directions, target = example.sample_training_rays(
            torch, data, RAYS_PER_STEP, "cuda", FOREGROUND_FRACTION,
        )
        sigma, color = example.render_payloads(torch, raw_sigma, raw_color)
        if step == steps and collect_priority:
            prediction, priority = example.render_with_residual_priority(
                tree, origins, directions, sigma, color, target,
                background_color=BACKGROUND, early_stop_transmittance=EARLY_STOP,
            )
        else:
            prediction, _, _ = svo.render_volume(
                tree, origins, directions, sigma, color, background_color=BACKGROUND,
                early_stop_transmittance=EARLY_STOP, render_strategy="intervals",
            )
        optimizer.zero_grad(set_to_none=True)
        (prediction - target).square().mean().backward()
        optimizer.step()
    return priority


def ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # RGB SSIM with an 11x11 Gaussian window, valid support, and unit data range.
    axis = torch.arange(-5, 6, device=prediction.device, dtype=prediction.dtype)
    gaussian = torch.exp(-axis.square() / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11).contiguous()

    def blur(image):
        return torch.nn.functional.conv2d(image, window, groups=3)

    mean_pred = blur(prediction)
    mean_target = blur(target)
    var_pred = blur(prediction.square()) - mean_pred.square()
    var_target = blur(target.square()) - mean_target.square()
    covariance = blur(prediction * target) - mean_pred * mean_target
    c1, c2 = 0.01**2, 0.03**2
    similarity = ((2 * mean_pred * mean_target + c1) * (2 * covariance + c2)) / (
        (mean_pred.square() + mean_target.square() + c1) * (var_pred + var_target + c2)
    )
    return similarity.mean(dim=(1, 2, 3))


@torch.no_grad()
def evaluate(tree, parameters, data):
    sigma, color = example.render_payloads(torch, *parameters)
    predictions = []
    for origins, directions in zip(data.origins, data.directions, strict=True):
        rgb, _, _ = svo.render_volume(
            tree, origins, directions, sigma, color, background_color=BACKGROUND,
            early_stop_transmittance=EARLY_STOP, render_strategy="intervals",
        )
        predictions.append(rgb)
    pred = torch.stack(predictions)
    target = data.images
    psnr = -10 * torch.log10((pred - target).square().mean(dim=(1, 2)))
    scores = ssim(
        pred.reshape(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2),
        target.reshape(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2),
    )
    return {
        "psnr_db": psnr.mean().item(),
        "ssim": scores.mean().item(),
        "view_psnr_db": psnr.tolist(),
        "view_ssim": scores.tolist(),
    }


def run(seed, policy, initial_tree, training, held_out, blocks):
    torch.manual_seed(seed)
    tree = initial_tree
    parameters = example.make_parameters(torch, tree.num_leaves, "cuda")
    optimizer = example.make_optimizer(torch, *parameters, LEARNING_RATE)
    training_seconds = []
    refinement_seconds = []
    refinement_stats = []
    for block, (steps, cap) in enumerate(blocks):
        torch.cuda.synchronize()
        started = perf_counter()
        priority = train_block(
            tree, parameters, optimizer, training, steps,
            collect_priority=cap is not None and policy == "residual",
        )
        torch.cuda.synchronize()
        training_seconds.append(perf_counter() - started)
        if block == 0:
            before = evaluate(tree, parameters, held_out)
        if cap is not None:
            torch.cuda.synchronize()
            started = perf_counter()
            tree, raw_sigma, raw_color, optimizer, stats = example.refine_training_state(
                torch, tree, *parameters,
                learning_rate=LEARNING_RATE, split_threshold=1e-6, prune_threshold=-1.0,
                merge_threshold=None, min_depth=1, max_leaf_growth=3.0, growth_policy="ranked",
                split_priority=priority, max_leaves=cap,
            )
            parameters = (raw_sigma, raw_color)
            torch.cuda.synchronize()
            refinement_seconds.append(perf_counter() - started)
            refinement_stats.append(stats)
            if tree.num_leaves != cap:
                raise RuntimeError(f"unequal leaf budget: {policy=} reached {tree.num_leaves}, expected {cap}")
    return {
        "seed": seed,
        "policy": policy,
        "before": before,
        "after": evaluate(tree, parameters, held_out),
        "training_seconds": training_seconds,
        "refinement_seconds": refinement_seconds,
        "wall_seconds": sum(training_seconds) + sum(refinement_seconds),
        "refinements": refinement_stats,
        "peak_leaves": tree.num_leaves,
        "train_forward_rays": sum(steps for steps, _ in blocks) * RAYS_PER_STEP,
        "eval_forward_rays": 2 * held_out.image_count * SIZE**2,
        "score_rays_reused": 2 * RAYS_PER_STEP if policy == "residual" else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True, help="Existing Lego SVO used for root bounds only.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", choices=tuple(BUDGETS), default="standard")
    args = parser.parse_args()
    blocks = BUDGETS[args.budget]
    extension = Path(svo._svo.__file__).resolve()
    if not extension.is_relative_to(WORKTREE) or not svo.cuda_enabled():
        raise RuntimeError(f"expected the worktree's CUDA extension, got {extension}")

    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    training, train_indices = load_views(args.data, "train", 24)
    held_out, test_indices = load_views(args.data, "test", 8)
    bounds = svo.load(args.scene).tree.root_bounds
    initial = svo.Octree.full_grid(max_depth=7, leaf_depth=3, root_bounds=bounds).to("cuda")
    print(f"Using {extension} on {torch.cuda.get_device_name()}; loaded train/test views.", flush=True)

    torch.manual_seed(0)
    parameters = example.make_parameters(torch, initial.num_leaves, "cuda")
    optimizer = example.make_optimizer(torch, *parameters, LEARNING_RATE)
    train_block(initial, parameters, optimizer, training, 5, collect_priority=True)
    evaluate(initial, parameters, held_out)
    torch.cuda.synchronize()

    result = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "extension": str(extension.relative_to(WORKTREE)),
        "train_frame_indices": train_indices,
        "test_frame_indices": test_indices,
        "resolution": [SIZE, SIZE],
        "root_bounds": bounds.tolist(),
        "initial_leaves": initial.num_leaves,
        "max_depth": 7,
        "blocks_steps_and_leaf_caps": blocks,
        "rays_per_step": RAYS_PER_STEP,
        "foreground_fraction": FOREGROUND_FRACTION,
        "learning_rate": LEARNING_RATE,
        "early_stop_transmittance": EARLY_STOP,
        "runs": [],
    }
    for index, seed in enumerate(SEEDS):
        order = ("density", "residual") if index % 2 == 0 else ("residual", "density")
        for policy in order:
            sample = run(seed, policy, initial, training, held_out, blocks)
            result["runs"].append(sample)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(
                f"{seed} {policy:8} "
                f"PSNR {sample['before']['psnr_db']:.4f} -> {sample['after']['psnr_db']:.4f} "
                f"SSIM {sample['after']['ssim']:.5f} wall {sample['wall_seconds']:.3f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
