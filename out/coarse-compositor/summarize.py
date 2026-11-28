#!/usr/bin/env python3
"""Summarize paired render event samples and separate grid setup samples."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    samples = defaultdict(lambda: defaultdict(dict))
    with (args.directory / "timings.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["scene"], int(row["resolution"])
            sample = samples[key][int(row["sample"])]
            sample[row["method"]] = float(row["elapsed_gpu_ms"]) / int(row["launches"])

    setup = defaultdict(list)
    profiles = defaultdict(dict)
    with (args.directory / "metadata.jsonl").open() as file:
        for row in map(json.loads, file):
            if "scene" not in row:
                print(row["gpu"])
                continue
            key = row["scene"], row["resolution"]
            if "setup_sample" in row:
                setup[key].append(row)
            else:
                profiles[key][row["method"]] = row

    print("| Scene | Res. | Hit % | Direct ms | Gate ms | Spans ms | Spans vs direct | Spans vs gate | Nodes vs direct |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, pairs in samples.items():
        if any(set(row) != {"direct", "gate", "spans"} for row in pairs.values()):
            raise ValueError(f"Incomplete pairs for {key}")
        profile = profiles[key]
        direct = profile["direct"]
        spans = profile["spans"]
        hit_pct = 100 * direct["hits"] / direct["rays"]
        timings = [median(row[method] for row in pairs.values()) for method in ("direct", "gate", "spans")]
        versus = [median(100 * (row["spans"] / row[method] - 1) for row in pairs.values())
                  for method in ("direct", "gate")]
        nodes_pct = 100 * (spans["nodes_visited"] / direct["nodes_visited"] - 1)
        print(f"| {key[0]} | {key[1]}³ | {hit_pct:.2f} | "
              f"{timings[0]:.3f} | {timings[1]:.3f} | {timings[2]:.3f} | "
              f"{versus[0]:+.2f}% | {versus[1]:+.2f}% | {nodes_pct:+.2f}% |")

    print("\n| Scene | Res. | Occupied % | Grid bytes | CPU build ms | Upload wall ms | GPU copy µs |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for key, rows in setup.items():
        occupied_pct = 100 * rows[0]["filled_cells"] / key[1] ** 3
        timings = [median(row[metric] for row in rows)
                   for metric in ("grid_cpu_ms", "upload_wall_ms", "copy_gpu_ms")]
        print(f"| {key[0]} | {key[1]}³ | {occupied_pct:.2f} | {rows[0]['grid_bytes']} | "
              f"{timings[0]:.3f} | {timings[1]:.3f} | {1000 * timings[2]:.2f} |")


if __name__ == "__main__":
    main()
