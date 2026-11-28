"""Summarize paired timings and extract renderer resource usage from ptxas."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

RENDERER_KERNELS = (
    "count_render_intervals_kernel",
    "emit_render_intervals_kernel",
    "render_volume_from_intervals_kernel",
    "render_volume_backward_from_intervals_kernel",
    "render_volume_kernel",
    "render_volume_backward_kernel",
)


def summarize_timings(path):
    groups = defaultdict(dict)
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            key = (row["strategy"], int(row["size"]), row["input_order"], row["timing"])
            samples = groups[key].setdefault(row["variant"], {})
            samples[(int(row["trial"]), row["seed"])] = row

    for key, variants in sorted(groups.items()):
        print(*key)
        baseline = variants["random"]
        for variant, samples in sorted(variants.items()):
            assert samples.keys() == baseline.keys()
            if key[-1] == "wall":
                durations = [float(row["wall_ms"]) for row in samples.values()]
                ratios = [
                    100 * (float(row["wall_ms"]) / float(baseline[pair]["wall_ms"]) - 1)
                    for pair, row in samples.items()
                ]
                lower, _, upper = quantiles(ratios, n=4, method="inclusive")
                print(
                    f"  {variant:13s} {median(durations):8.3f} ms, "
                    f"paired change {median(ratios):+6.1f}% [{lower:+.1f}, {upper:+.1f}]"
                )
            else:
                fields = [name for name in next(iter(samples.values())) if name.endswith("_ms") and name != "wall_ms"]
                medians = {
                    name.removesuffix("_ms"): median(float(row[name]) for row in samples.values()) for name in fields
                }
                print(f"  {variant:13s} " + " ".join(f"{name}={value:.3f}" for name, value in medians.items()))


def save_compiler_resources(log, output):
    rows = []
    lines = log.read_text().splitlines()
    for index, line in enumerate(lines):
        if "Compiling entry function" not in line or "'sm_86'" not in line:
            continue
        for kernel in RENDERER_KERNELS:
            if re.search(rf"{len(kernel)}{kernel}E", line) is None:
                continue
            stack, spill_stores, spill_loads = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", lines[index + 2]
            ).groups()
            registers = re.search(r"Used (\d+) registers", lines[index + 3])[1]
            rows.append((kernel, "sm_86", registers, stack, spill_stores, spill_loads))

    if {row[0] for row in rows} != set(RENDERER_KERNELS):
        raise ValueError("expected ptxas output for all six Octree8 renderer kernels")
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("kernel", "architecture", "registers", "stack_bytes", "spill_store_bytes", "spill_load_bytes"))
        writer.writerows(sorted(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ptxas-log", type=Path)
    args = parser.parse_args()
    summarize_timings(args.directory / "samples.csv")
    if args.ptxas_log:
        save_compiler_resources(args.ptxas_log, args.directory / "compiler-resources.csv")


if __name__ == "__main__":
    main()
