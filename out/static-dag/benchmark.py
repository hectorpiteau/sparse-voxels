"""Paired static occupancy archive benchmark with a headless viewer timing."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import svo
from examples.python import realtime_viewer as viewer
from svo import _svo, static_dag

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("v1", "dag", "zstd", "dag+zstd")
SEED = 20261128
DEPTH = 7
POINTS = 65_536
WIDTH, HEIGHT = 160, 120


def timed(operation, *args):
    start = perf_counter()
    result = operation(*args)
    return result, (perf_counter() - start) * 1000


def sha256(data) -> str:
    return hashlib.sha256(data).hexdigest()


def zstd(data: bytes, *, decode: bool = False) -> bytes:
    operation = "-d" if decode else "-3"
    return subprocess.run(["zstd", "-q", "-T1", "-c", operation], input=data, capture_output=True, check=True).stdout


def make_fixtures(directory: Path) -> dict[str, Path]:
    # Indexed in x-major array order before the native builder assigns leaf IDs.
    grid = 1 << DEPTH
    tiles = np.indices((grid // 8,) * 3).reshape(3, -1).T * 8
    motif_ids = np.random.default_rng(SEED).choice(8**3, size=16, replace=False)
    motif = np.column_stack(np.unravel_index(motif_ids, (8,) * 3))
    repeated = (tiles[:, None, :] + motif).reshape(-1, 3)
    random_ids = np.random.default_rng(SEED + 1).choice(grid**3, size=POINTS, replace=False)
    sparse = np.column_stack(np.unravel_index(random_ids, (grid,) * 3))
    rng = np.random.default_rng(SEED + 2)
    payloads = {"sigma": rng.random(POINTS, dtype=np.float32), "color": rng.random((POINTS, 3), dtype=np.float32)}
    paths = {}
    for name, coords in (("repeated", repeated), ("sparse_random", sparse)):
        tree = svo.Octree.from_voxels(coords.astype(np.int32), max_depth=DEPTH)
        assert tree.num_leaves == POINTS
        paths[name] = directory / f"{name}.svo"
        svo.save(paths[name], tree, payloads)
    return paths


def compress(method: str, original: bytes) -> tuple[bytes, dict]:
    archive = original
    times = {}
    start = perf_counter()
    if "dag" in method:
        archive, times["dag_encode_ms"] = timed(static_dag.encode, archive)
    if "zstd" in method:
        archive, times["zstd_encode_ms"] = timed(zstd, archive)
    if times:
        times["encode_ms"] = (perf_counter() - start) * 1000
    return archive, times


def restore_from_disk(method: str, path: Path) -> tuple[bytes, dict]:
    start = perf_counter()
    v1, read_ms = timed(path.read_bytes)
    stages = {"archive_read_ms": read_ms}
    if "zstd" in method:
        v1, stages["zstd_decode_ms"] = timed(lambda: zstd(v1, decode=True))
    if "dag" in method:
        v1, stages["dag_expand_ms"] = timed(static_dag.restore, v1)
    stages["restore_from_disk_ms"] = (perf_counter() - start) * 1000
    return v1, stages


def viewer_startup(path: Path) -> tuple[np.ndarray, dict]:
    def upload():
        resources = viewer.prepare_cuda_scene(scene, "none", 32)
        torch.cuda.synchronize()
        return resources

    def frame():
        origins, directions = viewer.generate_rays(WIDTH, HEIGHT, viewer.CameraOrbit(), 50.0)
        rgb, opacity, _ = viewer.render_cuda(*resources[:3], origins, directions, 1e-4, "direct", None, False)
        return viewer.tonemap(rgb, opacity)

    scene, load_ms = timed(viewer.load_svo_scene, path)
    resources, upload_ms = timed(upload)
    image, frame_ms = timed(frame)
    return image, {"viewer_load_ms": load_ms, "cuda_upload_ms": upload_ms, "first_frame_ms": frame_ms}


def benchmark_scene(name: str, path: Path, directory: Path, pairs: int, emit) -> None:
    original = path.read_bytes()
    paths = {"v1": path}
    hashes = {"v1": sha256(original)}
    stats = {}
    for method in METHODS[1:]:
        archive, _ = compress(method, original)
        paths[method] = directory / f"{name}.{method}"
        paths[method].write_bytes(archive)
        hashes[method] = sha256(archive)
        if method == "dag":
            stats = static_dag.archive_stats(archive)
    emit({
        "kind": "scene", "scene": name, "sha256": hashes["v1"], **stats,
        "archive_sha256": hashes, "method_bytes": {method: paths[method].stat().st_size for method in METHODS},
    })

    output_path = directory / "restored.svo"
    expected_frame = None
    for pair in range(-1, pairs):
        shift = max(pair, 0) // 2 % len(METHODS)
        order = METHODS[shift:] + METHODS[:shift]
        if pair >= 0 and pair % 2:
            order = order[::-1]
        for position, method in enumerate(order):
            archive, encode_times = compress(method, original)
            if sha256(archive) != hashes[method]:
                raise RuntimeError(f"{name} {method} is not deterministic")
            del archive

            start = perf_counter()
            v1, restore_times = original, {}
            if method != "v1" or name != "lego":
                v1, restore_times = restore_from_disk(method, paths[method])
            startup_times = {}
            if name == "lego":
                viewer_path = paths[method]
                if method != "v1":
                    _, startup_times["write_v1_ms"] = timed(output_path.write_bytes, v1)
                    viewer_path = output_path
                image, phases = viewer_startup(viewer_path)
                startup_times["startup_ms"] = (perf_counter() - start) * 1000
                frame_sha = sha256(image)
                startup_times.update(phases, frame_sha256=frame_sha)
                expected_frame = expected_frame or frame_sha
                if frame_sha != expected_frame:
                    raise RuntimeError(f"{name} {method} produced a different first frame")
            if original != v1:
                raise RuntimeError(f"{name} {method} changed V1 bytes")
            if pair >= 0:
                emit({
                    "kind": "sample", "scene": name, "pair": pair, "position": position, "method": method,
                    **encode_times, **restore_times, **startup_times,
                })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lego", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=ROOT / "build-static-dag")
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if not Path(_svo.__file__).resolve().is_relative_to(ROOT) or not viewer.torch_cuda_available():
        parser.error("a CUDA-enabled extension built in this worktree is required")

    torch.cuda.init()
    with args.output.open("x") as out, tempfile.TemporaryDirectory(prefix="static-dag-", dir=args.scratch) as tmp:
        def emit(record):
            print(json.dumps(record, sort_keys=True), file=out, flush=True)

        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True)
        cpu = next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
        emit({
            "kind": "environment", "pairs": args.pairs, "seed": SEED, "grid_depth": DEPTH, "fixture_leaves": POINTS,
            "cpu": cpu, "gpu_driver": gpu.strip(), "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda, "gpu_arch": list(torch.cuda.get_device_capability()),
            "platform": platform.platform(), "checkout_head": subprocess.check_output(
                ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
            ).strip(),
            "archive_source_sha256": sha256(Path(static_dag.__file__).read_bytes()),
            "benchmark_source_sha256": sha256(Path(__file__).read_bytes()),
            "zstd": subprocess.check_output(["zstd", "--version"], text=True).strip(),
            "zstd_encode_args": ["-q", "-T1", "-c", "-3"], "frame": [WIDTH, HEIGHT],
        })
        directory = Path(tmp)
        for name, path in {**make_fixtures(directory), "lego": args.lego}.items():
            benchmark_scene(name, path, directory, args.pairs, emit)


if __name__ == "__main__":
    main()
