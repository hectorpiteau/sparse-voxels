"""Paired timings of Torch photometric training over identical multiview draws."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import svo._svo as extension
import torch

import svo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/python"))
import reconstruct_nerf_octree as training  # noqa: E402

CAMERAS = (0, 12, 25, 37, 50, 62, 75, 87)
SEEDS = (20261128, 20261129, 20261130)
VARIANTS = ("random", "camera", "tile", "tile_restore", "tile_spread")
PHASES = ("key_sort", "gather", "payload", "forward", "scatter_restore", "backward", "adam")


def load_inputs(scene, transforms):
    angle, frames = training.load_transforms(
        transforms.parent, "train", transforms_json=transforms, image_root=None, scene_scale=1.0
    )
    selected = [frames[index] for index in CAMERAS]
    loaded = training.load_frames_parallel(
        selected, angle, foreground_alpha_threshold=0.0, workers=2, backend="processes"
    )
    width, height = loaded[0].width, loaded[0].height
    images = np.stack([frame.image for frame in loaded])
    assert images.shape == (len(CAMERAS), height, width, 3)
    # Uniform-index replay uses neither of the optional alpha-balanced pools.
    empty = np.empty(0, dtype=np.int64)
    dataset = training.dataset_to_cuda(
        torch,
        training.NerfDataset(
            images,
            np.stack([frame.origins for frame in loaded]),
            np.stack([frame.directions for frame in loaded]),
            empty,
            empty,
            width,
            height,
        ),
        "cuda",
    )
    saved = svo.load(scene, device="cuda")
    return dataset, selected, saved


def draw(dataset, size, seed):
    torch.manual_seed(seed)
    return training.sample_training_indices(torch, dataset, size, "cuda", 0.0)


def ordered_indices(indices, order):
    if order is None:
        return indices
    return tuple(index.index_select(0, order) for index in indices)


def permutation(grouping, variant, indices):
    if variant == "random":
        return None
    if variant == "camera":
        return indices[0].argsort(stable=True)
    order = grouping.permutation(*indices)
    if variant == "tile_spread":
        # Keep full warps intact and interleave four partitions across blocks.
        block_rays = 128
        full = order.numel() // block_rays * block_rays
        spread = order[:full].reshape(4, full // block_rays, 32).transpose(0, 1).reshape(-1)
        return torch.cat((spread, order[full:])) if full != order.numel() else spread
    return order


class TrainingStep:
    def __init__(self, saved, dataset, grouping, strategy):
        self.dataset = dataset
        self.grouping = grouping
        self.tree = saved.cuda_tree
        self.strategy = strategy
        # Invert the reconstruction example's softplus/sigmoid using the
        # trained scene as the common starting point through the same autograd path.
        sigma = saved.payloads["sigma"]
        color = saved.payloads["color"].clamp(1e-6, 1.0 - 1e-6)
        self.params = (
            (sigma + (-torch.expm1(-sigma)).log()).detach().requires_grad_(),
            torch.logit(color).detach().requires_grad_(),
        )
        self.optimizer = training.make_optimizer(torch, *self.params, learning_rate=0.05)

    def forward(self, origins, directions, sigma, color):
        return svo.render_volume(
            self.tree,
            origins,
            directions,
            sigma,
            color,
            background_color=(1.0, 1.0, 1.0),
            early_stop_transmittance=1e-2,
            render_strategy=self.strategy,
        )

    def __call__(self, indices, variant, events=None):
        order = permutation(self.grouping, variant, indices)
        if events:
            events[1].record()
        origins, directions, target = training.gather_training_rays(self.dataset, *ordered_indices(indices, order))
        if events:
            events[2].record()
        sigma, color = training.render_payloads(torch, *self.params)
        if events:
            events[3].record()
        rgb, depth, opacity = self.forward(origins, directions, sigma, color)
        if events:
            events[4].record()
        if variant == "tile_restore":
            inverse = training.invert_ray_permutation(torch, order)
            rgb, depth, opacity, target = (value.index_select(0, inverse) for value in (rgb, depth, opacity, target))
        if events:
            events[5].record()
        loss = torch.nn.functional.mse_loss(rgb, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if events:
            events[6].record()
        self.optimizer.step()
        if events:
            events[7].record()

    def warm_and_checkpoint(self):
        for seed in (100, 101, 102):
            self(draw(self.dataset, 8192, seed), "random")
        self.state_tensors = [value for param in self.params for value in self.optimizer.state[param].values()]
        self.snapshot = [tensor.detach().clone() for tensor in (*self.params, *self.state_tensors)]

    @torch.no_grad()
    def restore(self):
        for tensor, source in zip((*self.params, *self.state_tensors), self.snapshot):
            tensor.copy_(source)

    def check(self, indices):
        def render(order, restore):
            rays = training.gather_training_rays(self.dataset, *ordered_indices(indices, order))
            origins, directions, target = rays
            sigma, color = training.render_payloads(torch, *self.params)
            values = self.forward(origins, directions, sigma, color)
            rgb, _, _ = values
            loss = torch.nn.functional.mse_loss(rgb, target)
            grads = torch.autograd.grad(loss, self.params)
            if restore is not None:
                values = tuple(value.index_select(0, restore) for value in values)
                target = target.index_select(0, restore)
            return (*values, target), grads

        self.restore()
        expected, expected_grads = render(None, None)
        order = self.grouping.permutation(*indices)
        actual, actual_grads = render(order, training.invert_ray_permutation(torch, order))
        for result, reference in zip(actual, expected):
            assert torch.equal(result, reference)
        errors = []
        for grad, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(grad, reference, atol=2e-8, rtol=3e-4)
            errors.append(float((grad - reference).abs().max()))
        return {
            "misses": int((expected[2] == 0).sum()),
            "sigma_grad_max_abs": errors[0],
            "color_grad_max_abs": errors[1],
        }


def measure(step, indices, variant, timing, events):
    step.restore()
    torch.cuda.synchronize()
    if timing == "wall":
        start = time.perf_counter_ns()
        step(indices, variant)
        torch.cuda.synchronize()
        return {"wall_ms": (time.perf_counter_ns() - start) / 1e6}
    events[0].record()
    step(indices, variant, events)
    events[-1].synchronize()
    measurements = {phase + "_ms": start.elapsed_time(end) for phase, start, end in zip(PHASES, events, events[1:])}
    measurements["stage_cuda_ms"] = events[0].elapsed_time(events[-1])
    return measurements


def input_digest(indices):
    return hashlib.sha256(torch.stack(indices).cpu().numpy().tobytes()).hexdigest()


def wall_and_stage_samples(args, dataset, saved, grouping, directory, metadata):
    variant_rng = random.Random(11)
    checks = []
    columns = [
        "strategy",
        "size",
        "input_order",
        "trial",
        "seed",
        "variant",
        "slot",
        "timing",
        "wall_ms",
        "stage_cuda_ms",
        *(phase + "_ms" for phase in PHASES),
    ]
    with (directory / "samples.csv").open("w", newline="") as samples:
        writer = csv.DictWriter(samples, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for strategy in args.strategies:
            step = TrainingStep(saved, dataset, grouping, strategy)
            step.warm_and_checkpoint()
            for size in args.sizes:
                inputs = {seed: draw(dataset, size, seed) for seed in SEEDS}
                coherent = {
                    seed: ordered_indices(indices, grouping.permutation(*indices)) for seed, indices in inputs.items()
                }
                for seed, indices in inputs.items():
                    check = step.check(indices)
                    checks.append(
                        {
                            "strategy": strategy,
                            "size": size,
                            "seed": seed,
                            "inputs_sha256": input_digest(indices),
                            "cameras": torch.bincount(indices[0], minlength=len(CAMERAS)).tolist(),
                            **check,
                        }
                    )

                for label, batches, variants in (
                    ("shuffled", inputs, VARIANTS),
                    ("pre_grouped", coherent, ("random", "tile")),
                ):
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(PHASES) + 1)]
                    for event in events:
                        event.record()
                    for variant in variants:
                        step.restore()
                        step(batches[SEEDS[0]], variant)
                    for timing in ("wall", "stages"):
                        for trial in range(args.trials):
                            seed = SEEDS[trial % len(SEEDS)]
                            order = list(variants)
                            variant_rng.shuffle(order)
                            for slot, variant in enumerate(order):
                                durations = measure(step, batches[seed], variant, timing, events)
                                writer.writerow(
                                    {
                                        "strategy": strategy,
                                        "size": size,
                                        "input_order": label,
                                        "trial": trial,
                                        "seed": seed,
                                        "variant": variant,
                                        "slot": slot,
                                        "timing": timing,
                                        **durations,
                                    }
                                )
                    samples.flush()
                    print(strategy, size, label, "done", flush=True)
    metadata["correctness"] = checks
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def profile(args, dataset, saved, grouping, directory):
    if args.profile == "ncu":
        # A matching kernel can be selected and counted by ncu outside Python.
        step = TrainingStep(saved, dataset, grouping, args.strategies[0])
        step(draw(dataset, args.sizes[0], SEEDS[0]), args.variant)
        torch.cuda.synchronize()
        return
    with (directory / "kernels.jsonl").open("w") as output:
        for strategy in args.strategies:
            step = TrainingStep(saved, dataset, grouping, strategy)
            step.warm_and_checkpoint()
            for size in args.sizes:
                indices = draw(dataset, size, SEEDS[0])
                for variant in ("random", "tile"):
                    profile_step(step, indices, variant, size, output)


def profile_step(step, indices, variant, size, output):
    step.restore()
    step(indices, variant)
    step.restore()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        step(indices, variant)
        torch.cuda.synchronize()

    launches = Counter()
    durations = Counter()
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            durations[event.name] += event.time_range.elapsed_us()
            launches[event.name] += 1
    for name, microseconds in durations.items():
        print(
            json.dumps(
                {
                    "strategy": step.strategy,
                    "size": size,
                    "variant": variant,
                    "kernel": name,
                    "launches": launches[name],
                    "duration_us": microseconds,
                }
            ),
            file=output,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8192, 32768])
    parser.add_argument("--strategies", choices=["direct", "intervals"], nargs="+", default=["intervals", "direct"])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--profile", choices=["torch", "ncu"])
    parser.add_argument("--variant", choices=VARIANTS, default="random")
    args = parser.parse_args()

    path = Path(extension.__file__).resolve()
    if not path.is_relative_to(ROOT) or not svo.cuda_enabled() or not torch.cuda.is_available():
        raise RuntimeError(f"expected CUDA extension built inside {ROOT}; loaded {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset, frames, saved = load_inputs(args.scene, args.transforms)
    grouping = training.RayTileGrouping(torch, dataset.width, dataset.height, args.tile_size, "cuda")
    if args.profile:
        profile(args, dataset, saved, grouping, args.output)
        return
    metadata = {
        "extension": str(path.relative_to(ROOT)),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "tile_size": args.tile_size,
        "width": dataset.width,
        "height": dataset.height,
        "camera_indices": CAMERAS,
        "scene_sha256": hashlib.sha256(args.scene.read_bytes()).hexdigest(),
        "transforms_sha256": hashlib.sha256(args.transforms.read_bytes()).hexdigest(),
        "images_sha256": {
            frame.image_path.name: hashlib.sha256(frame.image_path.read_bytes()).hexdigest() for frame in frames
        },
        "num_leaves": saved.tree.num_leaves,
        "num_nodes": saved.tree.num_nodes,
        "max_depth": saved.tree.max_depth,
        "root_bounds": np.asarray(saved.tree.root_bounds).tolist(),
        "seeds": SEEDS,
        "trials": args.trials,
        "variants": VARIANTS,
    }
    wall_and_stage_samples(args, dataset, saved, grouping, args.output, metadata)


if __name__ == "__main__":
    main()
