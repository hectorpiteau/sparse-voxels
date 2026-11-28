"""Benchmark one resident Torch training batch per process or run the experiment matrix."""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import svo
from svo.rendering import _RenderVolumeFunction

STRATEGIES = ("direct", "intervals", "bounded")
WORKLOADS = [(scene, rays) for scene in ("lego", "sparse256") for rays in (8192, 65536)]
STEP_RANGE = "interval-emitter-step"


def load_batch(args):
    scene = svo.load(args.lego if args.scene == "lego" else args.fixtures / "sparse256.svo")
    tree = scene.tree.to("cuda")
    if args.scene == "lego":
        sigma, color = (scene.payloads[key] for key in ("sigma", "color"))
    else:
        payloads = np.fromfile(args.fixtures / "sparse256.payloads.f32", dtype=np.float32)
        sigma = payloads[: scene.tree.num_leaves]
        color = payloads[scene.tree.num_leaves :].reshape(-1, 3)
    rays = np.fromfile(args.fixtures / f"{args.scene}.rays.f32", dtype=np.float32).reshape(2, 65536, 3)
    origins, directions = torch.from_numpy(rays[:, : args.rays].copy()).cuda().unbind(0)
    return tree, origins, directions, torch.from_numpy(sigma).cuda(), torch.from_numpy(color).cuda()


def pool_capacity(args):
    # A priori budgets based on the seeded workloads from the base revision.
    return args.rays * (100 if args.scene == "lego" else 1)


def audit(args):
    tree, origins, directions, sigma, color = load_batch(args)
    grad_rgb = torch.tensor([[0.17, 0.29, 0.43]], device="cuda").expand_as(origins).contiguous()
    grad_opacity = torch.full_like(origins[:, 0], 0.13, memory_format=torch.contiguous_format)
    reference_output = tree._render_volume_torch(origins, directions, sigma, color)
    reference_grad = tree._render_volume_backward_torch(origins, directions, sigma, color, grad_rgb, grad_opacity)
    print(
        json.dumps(
            {
                "scene": args.scene,
                "rays": args.rays,
                "strategy": "direct",
                "native_interval_buffer_bytes": 0,
                "nodes": tree.num_nodes,
                "leaves": tree.num_leaves,
            }
        )
    )
    reference_counts = None
    for strategy in ("intervals", "bounded"):
        capacity = pool_capacity(args) if strategy == "bounded" else None
        rgb, depth, opacity, workspace = tree._render_volume_intervals_torch(
            origins, directions, sigma, color, bounded_capacity=capacity
        )
        assert workspace.used_bounded_emitter is (strategy == "bounded")
        gradients = tree._render_volume_backward_intervals_torch(
            origins, directions, sigma, color, grad_rgb, grad_opacity, workspace
        )
        counts = workspace.counts_cpu()
        if reference_counts is None:
            reference_counts = counts
        np.testing.assert_array_equal(counts, reference_counts)
        row = {
            "scene": args.scene,
            "rays": args.rays,
            "strategy": strategy,
            "capacity": capacity,
            "intervals": workspace.interval_count,
            "max_intervals_per_ray": int(counts.max()),
            "native_interval_buffer_bytes": workspace.allocated_bytes,
            "nodes": tree.num_nodes,
            "leaves": tree.num_leaves,
        }
        for name, actual, expected in zip(
            ("rgb", "depth", "opacity", "grad_sigma", "grad_color"),
            (rgb, depth, opacity, *gradients),
            (*reference_output, *reference_grad),
        ):
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=5e-4)
            delta = torch.where(actual == expected, 0.0, (actual - expected).abs())
            row[f"{name}_max_abs_error"] = delta.max().item()
        print(json.dumps(row))
        del workspace


def run_steps(args):
    tree, origins, directions, sigma, color = load_batch(args)
    sigma.requires_grad_()
    color.requires_grad_()
    optimizer = torch.optim.Adam([sigma, color], lr=1e-3, foreach=False, fused=False)
    target_rgb = torch.sigmoid(directions * 1.75)
    target_opacity = torch.full((args.rays,), 0.65, device="cuda")
    capacity = pool_capacity(args) if args.strategy == "bounded" else None
    mode = "direct" if args.strategy == "direct" else "intervals"

    def step():
        optimizer.zero_grad(set_to_none=True)
        rgb, _depth, opacity = _RenderVolumeFunction.apply(
            tree,
            origins,
            directions,
            sigma,
            color,
            0.0,
            float("inf"),
            (0.0, 0.0, 0.0),
            1e-4,
            True,
            mode,
            None,
            capacity,
        )
        loss = (rgb - target_rgb).square().mean() + 0.1 * (opacity - target_opacity).square().mean()
        loss.backward()
        optimizer.step()
        return loss

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for sample in range(args.steps):
        region = torch.cuda.nvtx.range(STEP_RANGE) if args.profile else contextlib.nullcontext()
        with region:
            start_time = time.time_ns()
            start = time.perf_counter_ns()
            loss = step()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            end_time = time.time_ns()
        row = {
            "kind": "profiled_wall" if args.profile else "wall",
            "scene": args.scene,
            "rays": args.rays,
            "strategy": args.strategy,
            "repetition": args.repetition,
            "sample": sample,
            "wall_ms": wall_ms,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "loss": loss.item(),
        }
        if args.profile:
            row.update(pid=os.getpid(), start_time_ns=start_time, end_time_ns=end_time)
        print(json.dumps(row), flush=True)


def run_matrix(args):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--lego",
        str(args.lego),
        "--fixtures",
        str(args.fixtures),
    ]
    args.scratch.mkdir(parents=True, exist_ok=True)

    def capture(cmd, destination):
        with destination.open("a") as output:
            subprocess.run(cmd, check=True, stdout=output)

    grid = [(scene, rays, strategy) for scene, rays in WORKLOADS for strategy in STRATEGIES]
    if args.phase == "audit":
        for scene, rays in WORKLOADS:
            capture([*command, "audit", scene, str(rays)], args.output / "parity.jsonl")
    elif args.phase == "wall":
        for repetition in range(args.repetitions):
            order = grid.copy()
            random.Random(20260712 + repetition).shuffle(order)
            for scene, rays, strategy in order:
                print(f"wall {repetition} {scene} {rays} {strategy}", flush=True)
                capture(
                    [
                        *command,
                        "step",
                        scene,
                        str(rays),
                        strategy,
                        "--repetition",
                        str(repetition),
                        "--steps",
                        str(args.steps),
                    ],
                    args.output / "wall.jsonl",
                )
    else:
        for scene, rays, strategy in grid:
            print(f"profile {scene} {rays} {strategy}", flush=True)
            profile = args.scratch / f"{scene}-{rays}-{strategy}"
            log_path = profile.with_suffix(".log")
            monitor_path = profile.with_suffix(".nvml.csv")
            with log_path.open("w") as log, monitor_path.open("w") as monitor_log:
                monitor = subprocess.Popen(
                    [
                        "stdbuf",
                        "-oL",
                        "nvidia-smi",
                        "--query-compute-apps=timestamp,pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                        "--loop-ms=2",
                    ],
                    stdout=monitor_log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    subprocess.run(
                        [
                            "nsys",
                            "profile",
                            "--trace=cuda,nvtx",
                            "--sample=none",
                            "--cpuctxsw=none",
                            "--cuda-memory-usage=true",
                            "--force-overwrite=true",
                            "--export=sqlite",
                            "--output",
                            str(profile),
                            *command,
                            "step",
                            scene,
                            str(rays),
                            strategy,
                            "--profile",
                            "--steps",
                            str(args.steps),
                        ],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                finally:
                    monitor.terminate()
                    monitor.wait()
            sample_profile(profile.with_suffix(".sqlite"), log_path, monitor_path, args.output, args.steps)


def sample_profile(path, log_path, monitor_path, output, steps):
    profile_steps = [json.loads(line) for line in log_path.read_text().splitlines() if line.startswith('{"kind":')]
    assert len(profile_steps) == steps
    with monitor_path.open() as source:
        monitor = [
            (round(datetime.datetime.strptime(timestamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1e9), int(mib))
            for timestamp, pid, mib in (row for row in csv.reader(source) if len(row) == 3)
            if pid.strip() == str(profile_steps[0]["pid"])
        ]
    with sqlite3.connect(path) as db:
        ranges = db.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text = ? AND end IS NOT NULL ORDER BY start", (STEP_RANGE,)
        ).fetchall()
        assert len(ranges) == steps
        kernels = db.execute(
            "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName ORDER BY k.start"
        ).fetchall()
        memory = db.execute(
            "SELECT start, memoryOperationType, bytes FROM CUDA_GPU_MEMORY_USAGE_EVENTS "
            "WHERE memKind = (SELECT id FROM ENUM_CUDA_MEM_KIND WHERE label = 'Device') ORDER BY start, rowid"
        ).fetchall()
        memory_types = dict(db.execute("SELECT id, label FROM ENUM_CUDA_DEV_MEM_EVENT_OPER"))
        print(f"CUDA memory operations: {memory_types}", flush=True)
    with (output / "profile.jsonl").open("a") as dest:
        for row, (start, end) in zip(profile_steps, ranges):
            timings = {
                "prepass_device_span_ms": 0.0,
                "prepass_kernel_ms": 0.0,
                "forward_kernel_ms": 0.0,
                "backward_kernel_ms": 0.0,
            }
            prepass = []
            kernels_in_step = [
                (k_start, k_end, name) for k_start, k_end, name in kernels if start <= k_start < k_end <= end
            ]
            for k_start, k_end, name in kernels_in_step:
                duration = (k_end - k_start) / 1e6
                if name.startswith("render_volume_backward"):
                    timings["backward_kernel_ms"] += duration
                elif name.startswith("render_volume"):
                    timings["forward_kernel_ms"] += duration
                elif (
                    "render_intervals" in name
                    or "check_interval_offsets" in name
                    or "DeviceScan" in name
                    or "ScanKernel" in name
                ):
                    prepass.append((k_start, k_end))
                    timings["prepass_kernel_ms"] += duration
            assert timings["forward_kernel_ms"] > 0 and timings["backward_kernel_ms"] > 0, kernels_in_step
            assert bool(prepass) == (row["strategy"] != "direct"), kernels_in_step
            if prepass:
                timings["prepass_device_span_ms"] = (max(x[1] for x in prepass) - prepass[0][0]) / 1e6

            # Count all device allocations outstanding inside the synchronized step, including
            # PyTorch allocator blocks retained from warmup and native allocations.
            live = peak = 0
            for timestamp, kind, size in memory:
                if timestamp > end:
                    break
                if memory_types[kind] == "Allocation":
                    live += size
                elif memory_types[kind] == "Deallocation":
                    live -= size
                else:
                    raise ValueError(f"unknown CUDA memory event: {memory_types[kind]}")
                if timestamp < start:
                    peak = live
                else:
                    peak = max(peak, live)
            assert peak > 0 and live >= 0
            samples = [mib for timestamp, mib in monitor if row["start_time_ns"] <= timestamp <= row["end_time_ns"]]
            row.update(
                traced_peak_cuda_bytes=peak,
                nvml_peak_sample_mib=max(samples, default=None),
                nvml_sample_count=len(samples),
                nvml_samples_mib=samples,
                **timings,
            )
            print(json.dumps(row), file=dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lego", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "step"):
        subparser = subcommands.add_parser(name)
        subparser.add_argument("scene", choices=("lego", "sparse256"))
        subparser.add_argument("rays", choices=(8192, 65536), type=int)
        if name == "step":
            subparser.add_argument("strategy", choices=STRATEGIES)
            subparser.add_argument("--steps", type=int, default=5)
            subparser.add_argument("--warmup", type=int, default=3)
            subparser.add_argument("--repetition", type=int, default=0)
            subparser.add_argument("--profile", action="store_true")
    matrix = subcommands.add_parser("matrix")
    matrix.add_argument("phase", choices=("audit", "wall", "profile"))
    matrix.add_argument("--output", required=True, type=Path)
    matrix.add_argument("--scratch", required=True, type=Path)
    matrix.add_argument("--repetitions", type=int, default=3)
    matrix.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.command == "step":
        run_steps(args)
    elif args.command == "audit":
        audit(args)
    else:
        run_matrix(args)


if __name__ == "__main__":
    main()
