#!/usr/bin/env python3
"""Run paired timings and separate fresh-process RSS measurements on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile


def run_case(executable, arguments, measure_rss):
    command = [str(executable), *arguments, "-"]
    if not measure_rss:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    with tempfile.TemporaryDirectory() as directory:
        rss_file = Path(directory) / "rss"
        result = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", str(rss_file), *command],
            capture_output=True, text=True, check=True,
        )
        metrics = json.loads(result.stdout)
        metrics["peak_rss_kib"] = int(rss_file.read_text())
        return metrics


def identity(metrics):
    return tuple(metrics[key] for key in ("vertices", "triangles", "max_surface_error_world"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--lego", type=Path, help="optional local copy of the read-only depth-8 Lego scene")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("samples.jsonl"))
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")

    scenarios = [
        (f"{field}-{resolution}", [field, str(resolution), iso])
        for field, iso in [("sphere", "0.017"), ("shell", "-0.009")]
        for resolution in [64, 128, 256]
    ]
    lego_sha256 = None
    if args.lego:
        digest = hashlib.sha256()
        with args.lego.open("rb") as scene:
            for block in iter(lambda: scene.read(1024 * 1024), b""):
                digest.update(block)
        lego_sha256 = digest.hexdigest()
        scenarios.append(("lego-density-12", ["density", str(args.lego), "sigma", "12", "0"]))

    executable = args.executable.resolve()
    with args.output.open("w") as output:
        def record(row):
            output.write(json.dumps(row, sort_keys=True) + "\n")
            output.flush()

        record({
            "type": "metadata",
            "platform": platform.platform(),
            "affinity": sorted(os.sched_getaffinity(0)),
            "pairs": args.pairs,
            "lego_sha256": lego_sha256,
            "arguments": {name: options for name, options in scenarios},
        })
        for scenario, options in scenarios:
            observations = {"sparse": [], "dense": []}
            expected = None
            for measure in ("time", "rss"):
                for pair in range(args.pairs):
                    order = ("sparse", "dense") if pair % 2 == 0 else ("dense", "sparse")
                    for search in order:
                        metrics = run_case(executable, [*options, search], measure == "rss")
                        if expected is None:
                            expected = identity(metrics)
                        elif identity(metrics) != expected:
                            raise RuntimeError(f"mesh counts or analytic error differ for {scenario}")
                        if measure == "rss":
                            metrics.pop("mesh_ms")
                            metrics.pop("load_ms")
                        observations[search].append(metrics)
                        record({"type": measure, "scenario": scenario, "pair": pair + 1,
                                "search": search, **metrics})
            for search, rows in observations.items():
                mesh_ms = statistics.median(row["mesh_ms"] for row in rows if "mesh_ms" in row)
                rss = statistics.median(row["peak_rss_kib"] for row in rows if "peak_rss_kib" in row)
                print(f"{scenario:16s} {search:6s} {mesh_ms:9.3f} ms {rss:9.0f} KiB", flush=True)


if __name__ == "__main__":
    main()
