"""Profile paired live Lego checkpoints and bounded synthetic CUDA refinements."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

import svo
from examples.python import reconstruct_nerf_octree as example

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adjacency-profile"))
from profile_adjacency import Profile, write_sample  # noqa: E402

BACKENDS = ("reference", "gpu")
REPLACE = example.refine_training_state


def digest_specs(tree: Any) -> str:
    digest = hashlib.sha256()
    for array in tree.leaf_specs:
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def measure_replacement(backend, state, options):
    stages: dict[str, float] = {}

    @contextmanager
    def stage(name):
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        stages[name] = (time.perf_counter() - start) * 1000.0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = REPLACE(*state, **options, backend=backend, profile_stage=stage)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - start) * 1000.0
    tree, raw_sigma, raw_color, adam, stats = result
    assert not adam.state
    assert adam.param_groups[0]["params"][0] is raw_sigma
    assert adam.param_groups[0]["params"][1] is raw_color
    assert raw_sigma.is_leaf and raw_sigma.requires_grad and raw_sigma is not state[2]
    assert raw_color.is_leaf and raw_color.requires_grad and raw_color is not state[3]
    return result, dict(
        stages_ms=stages, replacement_ms=wall, stats=stats, nodes=tree.num_nodes,
        torch_peak_increment_bytes=torch.cuda.max_memory_allocated() - allocated,
    )


def measure_pair(output, scene, pair, order, state, options, *, warmup=False):
    results, timings = {}, {}
    for backend in order:
        results[backend], timings[backend] = measure_replacement(backend, state, options)

    reference, gpu = (results[backend] for backend in BACKENDS)
    signatures = {backend: digest_specs(results[backend][0]) for backend in order}
    assert reference[-1] == gpu[-1]
    assert reference[0].num_nodes == gpu[0].num_nodes
    assert signatures["reference"] == signatures["gpu"]
    raw_errors = []
    for expected, actual in zip(reference[1:3], gpu[1:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        raw_errors.append(float((actual - expected).abs().max().item()))
    for order_index, backend in enumerate(order):
        write_sample(
            output, "replacement", scene=scene, pair=pair, backend=backend, order=order_index,
            warmup=warmup, topology_sha256=signatures[backend], raw_sigma_max_abs=raw_errors[0],
            raw_color_max_abs=raw_errors[1], **timings[backend],
        )
    return results


class LiveProfile(Profile):
    def __init__(self, output, order, pair, options, args):
        super().__init__(torch, output, order[-1], options, args)
        self.order = order
        self.pair = pair

    def replace(self, *state, backend, profile_stage, **options):
        assert backend == self.order[-1] and profile_stage is None
        results = measure_pair(self.output, "lego", self.pair, self.order, state, options)
        return results[backend]

    def record_step(self, step, **fields):
        super().record_step(step, pair=self.pair, **fields)

    def record_checkpoint(self, step, tree, adjacency, raw_sigma, raw_color, **_):
        # Training's enclosing stopwatch includes both paired replacements and the parity checks.
        # The replacement samples carry each backend's own wall time.
        write_sample(
            self.output, "live_checkpoint", pair=self.pair, step=step,
            continued_backend=self.variant, leaves=tree.num_leaves, nodes=tree.num_nodes,
            graph_edges=adjacency.num_edges, topology_signature=adjacency.topology_signature,
            **self.build_times,
        )


def train_live(options, output, loaded, order, pair):
    def initial_state(torch: Any, device: str):
        tree = loaded.tree.to(device)
        sigma = torch.as_tensor(loaded.payloads["sigma"], device=device)
        color = torch.as_tensor(loaded.payloads["color"], device=device)
        raw_sigma = (sigma + torch.log(-torch.expm1(-sigma))).requires_grad_(True)
        raw_color = torch.logit(color, eps=1e-6).requires_grad_(True)
        return tree, raw_sigma, raw_color

    args = example.parse_args([
        "--transforms-json", str(options.transforms_json),
        "--output", str(options.output.parent), "--save-every", "0",
        "--steps", str(options.refine_at + options.post_steps),
        "--refine-warmup", str(options.refine_at), "--refine-every", str(options.refine_at),
        "--refinement-backend", order[-1],
        "--rays-per-step", str(options.rays), "--max-images", str(options.max_images),
        "--load-workers", str(min(4, options.max_images)), "--load-backend", "processes",
        "--tv-sigma-weight", "0.0001", "--tv-color-weight", "0.0001", "--tv-edge-samples", "50000",
        "--log-every", "20",
    ])
    write_sample(output, "live_run", pair=pair, order=order)
    profile = LiveProfile(output, order, pair, options, args)
    with patch.object(example, "refine_training_state", profile.replace):
        example.train(args, initial_state=initial_state, profile=profile)


def benchmark_synthetic(options, output):
    tree = svo.Octree.full_grid(max_depth=7, leaf_depth=5).to("cuda")
    ids = torch.arange(tree.num_leaves, device="cuda")
    initial_densities = torch.tensor([0.08, 0.8, 0.005, 0.3], device="cuda")
    density = initial_densities[ids // 8 % 4] + (ids % 8) * 0.00025
    raw_sigma = torch.log(torch.expm1(density)).requires_grad_()
    raw_color = ((ids % 127).float()[:, None] / 63.0 - torch.arange(3, device="cuda")).requires_grad_()
    state = (torch, tree, raw_sigma, raw_color)
    thresholds = dict(
        learning_rate=0.05, split_threshold=0.5, prune_threshold=0.01, merge_threshold=0.1,
        min_depth=1, max_leaf_growth=1.35, growth_policy="ranked",
    )
    write_sample(output, "synthetic_configuration", leaves=tree.num_leaves, **thresholds)
    for pair in range(options.synthetic_pairs + 1):
        order = BACKENDS if pair % 2 == 0 else BACKENDS[::-1]
        measure_pair(output, "synthetic", pair, order, state, thresholds, warmup=(pair == 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--transforms-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine-at", type=int, default=25)
    parser.add_argument("--post-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rays", type=int, default=8192)
    parser.add_argument("--max-images", type=int, default=4)
    parser.add_argument("--live-pairs", type=int, default=4)
    parser.add_argument("--synthetic-pairs", type=int, default=8)
    options = parser.parse_args()
    if not 0 <= options.warmup < min(options.refine_at, options.post_steps):
        parser.error("require at least one measured step before and after refinement")
    extension = Path(svo._svo.__file__).resolve()
    checkout = Path(__file__).resolve().parents[2]
    if not extension.is_relative_to(checkout):
        raise RuntimeError(f"expected the local extension, loaded {extension}")
    loaded = svo.load(options.scene)
    example.require_cuda_torch()
    with options.output.open("x", encoding="utf-8") as output:
        write_sample(
            output, "configuration", scene=options.scene.name,
            scene_sha256=hashlib.sha256(options.scene.read_bytes()).hexdigest(),
            transforms_sha256=hashlib.sha256(options.transforms_json.read_bytes()).hexdigest(),
            extension=str(extension.relative_to(checkout)), gpu=torch.cuda.get_device_name(),
            torch_version=torch.__version__, torch_cuda=torch.version.cuda, numpy_version=np.__version__,
            refine_at=options.refine_at, post_steps=options.post_steps, warmup_steps=options.warmup,
            rays_per_step=options.rays, max_images=options.max_images, live_pairs=options.live_pairs,
            synthetic_pairs=options.synthetic_pairs, seed=20260714, cadence_steps=500,
        )
        benchmark_synthetic(options, output)
        for pair in range(options.live_pairs):
            order = BACKENDS if pair % 2 == 0 else BACKENDS[::-1]
            train_live(options, output, loaded, order, pair)


if __name__ == "__main__":
    main()
