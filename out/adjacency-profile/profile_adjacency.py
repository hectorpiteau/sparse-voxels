"""Profile voxel TV in the NeRF example, starting from a saved training scene."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, TextIO

import svo._svo

import svo
from examples.python import reconstruct_nerf_octree as example

VARIANTS = ("off", "sampled", "exact")
TV_WEIGHT = 1e-4


def write_sample(output: TextIO, kind: str, **fields: Any) -> None:
    print(json.dumps({"kind": kind, **fields}, allow_nan=False), file=output, flush=True)


class Profile:
    def __init__(
        self, torch: Any, output: TextIO, variant: str, experiment: argparse.Namespace, train: argparse.Namespace
    ) -> None:
        self.torch = torch
        self.output = output
        self.variant = variant
        self.experiment = experiment
        self.train = train
        self.optimizer_start = torch.cuda.Event(enable_timing=True)
        self.optimizer_end = torch.cuda.Event(enable_timing=True)
        self.build_times: dict[str, float] = {}

    def record_dataset(self, dataset: Any) -> None:
        write_sample(
            self.output, "dataset", variant=self.variant, frames=dataset.image_count,
            width=dataset.width, height=dataset.height,
        )

    def build_adjacency(self, tree: Any) -> svo.VoxelAdjacency:
        self.torch.cuda.synchronize()
        start = time.perf_counter()
        native, host_ms, upload_ms = tree._profile_voxel_adjacency()
        adjacency = svo.VoxelAdjacency(native)
        self.build_times = {
            "host_graph_ms": host_ms,
            "native_upload_ms": upload_ms,
            "adjacency_wall_ms": (time.perf_counter() - start) * 1000.0,
        }
        return adjacency

    def record_step(self, step: int, **fields: Any) -> None:
        refine_at = self.experiment.refine_at
        refined = step > refine_at
        phase_step = step - refine_at if refined else step
        write_sample(
            self.output, "step", variant=self.variant, step=step,
            phase="refined" if refined else "initial", phase_step=phase_step,
            warmup=phase_step <= self.experiment.warmup,
            optimizer_ms=self.optimizer_start.elapsed_time(self.optimizer_end),
            **fields,
        )

    def record_checkpoint(
        self,
        step: int,
        tree: Any,
        adjacency: svo.VoxelAdjacency | None,
        raw_sigma: Any,
        raw_color: Any,
        *,
        replacement_ms: float | None = None,
        pause_ms: float | None = None,
        refinement: dict[str, int] | None = None,
    ) -> None:
        phase = "initial" if step == 0 else "refined"
        write_sample(
            self.output, "checkpoint", variant=self.variant, phase=phase, step=step,
            branching=tree.branching, leaves=tree.num_leaves, nodes=tree.num_nodes,
            graph_edges=adjacency.num_edges if adjacency is not None else 0,
            graph_bytes=adjacency.memory_bytes if adjacency is not None else 0,
            topology_signature=adjacency.topology_signature if adjacency is not None else None,
            sigma_shape=list(raw_sigma.shape), color_shape=list(raw_color.shape), dtype=str(raw_sigma.dtype),
            replacement_ms=replacement_ms, pause_ms=pause_ms, refinement=refinement,
            **self.build_times,
        )
        if self.variant == "exact" and adjacency is not None:
            self.profile_tv(phase, step, adjacency, raw_sigma, raw_color)

    def profile_tv(
        self, phase: str, step: int, adjacency: svo.VoxelAdjacency, raw_sigma: Any, raw_color: Any
    ) -> None:
        torch = self.torch
        with torch.no_grad():
            sigma, color = example.render_payloads(torch, raw_sigma, raw_color)
        sigma.requires_grad_(True)
        color.requires_grad_(True)
        for variant, edge_samples in (("sampled", self.experiment.sample_edges), ("exact", 0)):
            for iteration in range(self.experiment.warmup + self.experiment.tv_repeats):
                sigma.grad = color.grad = None
                seed = self.train.seed + step + iteration + 1
                torch.cuda.synchronize()
                begin = time.perf_counter()
                tv = example.octree_tv_loss(
                    torch, sigma, color, adjacency,
                    sigma_weight=self.train.tv_sigma_weight, color_weight=self.train.tv_color_weight,
                    edge_samples=edge_samples, penalty=self.train.tv_penalty, huber_delta=self.train.tv_huber_delta,
                    seed=seed,
                )
                torch.cuda.synchronize()
                forward_end = time.perf_counter()
                tv.backward()
                torch.cuda.synchronize()
                backward_end = time.perf_counter()
                write_sample(
                    self.output, "isolated_tv", variant=variant, phase=phase, step=step, iteration=iteration,
                    warmup=iteration < self.experiment.warmup, seed=seed,
                    graph_edges=adjacency.num_edges, active_edges=example.active_tv_edge_count(adjacency, edge_samples),
                    forward_ms=(forward_end - begin) * 1000.0,
                    backward_ms=(backward_end - forward_end) * 1000.0,
                    tv_loss=tv.detach().item(),
                )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--transforms-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine-at", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--tv-repeats", type=int, default=30)
    parser.add_argument("--sample-edges", type=int, default=50_000)
    parser.add_argument("--rays", type=int, default=8192)
    parser.add_argument("--max-images", type=int, default=4)
    options = parser.parse_args(argv)
    if not 0 <= options.warmup < options.refine_at - 1:
        parser.error("require 0 <= warmup < refine-at - 1")
    if min(options.tv_repeats, options.sample_edges, options.rays, options.max_images) < 1:
        parser.error("tv-repeats, sample-edges, rays and max-images must be positive")

    with options.scene.open("rb") as stream:
        scene_hash = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            scene_hash.update(chunk)
    loaded = svo.load(options.scene)
    torch = example.require_cuda_torch()

    def initial_state(torch: Any, device: str) -> tuple[Any, Any, Any]:
        tree = loaded.tree.to(device)
        sigma = torch.as_tensor(loaded.payloads["sigma"], device=device)
        color = torch.as_tensor(loaded.payloads["color"], device=device)
        # Invert the example's payload parameterization without overflow at high density.
        raw_sigma = (sigma + torch.log(-torch.expm1(-sigma))).requires_grad_(True)
        raw_color = torch.logit(color, eps=1e-6).requires_grad_(True)
        return tree, raw_sigma, raw_color

    with options.output.open("x", encoding="utf-8") as output:
        write_sample(
            output, "configuration", scene=options.scene.name, scene_sha256=scene_hash.hexdigest(),
            transforms=options.transforms_json.name, device=torch.cuda.get_device_name(),
            torch_version=torch.__version__, torch_cuda=torch.version.cuda, os=platform.platform(),
            python=sys.version.split()[0], extension=str(svo._svo.__file__),
            variant_order=VARIANTS, refine_at=options.refine_at, steps=2 * options.refine_at - 1,
            warmup=options.warmup, tv_repeats=options.tv_repeats, sample_edges=options.sample_edges,
            rays_per_step=options.rays, max_images=options.max_images, tv_weight=TV_WEIGHT,
        )
        for variant in VARIANTS:
            args = example.parse_args([
                "--transforms-json", str(options.transforms_json),
                "--output", str(options.output.parent),
                "--save-every", "0",
                "--steps", str(2 * options.refine_at - 1),
                "--refine-warmup", str(options.refine_at),
                "--refine-every", str(options.refine_at),
                "--rays-per-step", str(options.rays),
                "--max-images", str(options.max_images),
                "--load-workers", str(min(4, options.max_images)),
                "--load-backend", "processes",
                "--tv-sigma-weight", str(0.0 if variant == "off" else TV_WEIGHT),
                "--tv-color-weight", str(0.0 if variant == "off" else TV_WEIGHT),
                "--tv-edge-samples", str(options.sample_edges if variant == "sampled" else 0),
            ])
            example.train(args, initial_state=initial_state, profile=Profile(torch, output, variant, options, args))


if __name__ == "__main__":
    main()
