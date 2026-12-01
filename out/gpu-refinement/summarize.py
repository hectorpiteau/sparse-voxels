"""Flatten replacement samples to CSV and print medians and paired reductions."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.samples.open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    cadence = next(row["cadence_steps"] for row in samples if row["kind"] == "configuration")
    regular = defaultdict(list)
    boundary = {}
    adjacency = {}
    for row in samples:
        if row["kind"] == "step" and row["phase"] == "initial":
            if row["warmup"] is False and row["logged"] is False:
                regular[row["pair"]].append(row["wall_ms"])
            boundary[row["pair"]] = row["wall_ms"]
        if row["kind"] == "live_checkpoint" and row["step"]:
            adjacency[row["pair"]] = row["adjacency_wall_ms"]

    records = []
    for row in samples:
        if row["kind"] != "replacement":
            continue
        record = {key: value for key, value in row.items() if key not in {"kind", "stats", "stages_ms"}}
        record.update(row["stats"])
        record.update({f"{name}_ms": time for name, time in row["stages_ms"].items()})
        record["topology_rebuild_ms"] = sum(
            row["stages_ms"].get(stage, 0.0)
            for stage in (
                "plan_and_emit_cpu", "leaf_specs_h2d", "compact_and_emit_gpu",
                "specs_and_maps_d2h", "host_build", "host_canonicalize",
            )
        )
        if record["scene"] == "lego":
            pair = record["pair"]
            record["regular_step_ms"] = statistics.median(regular[pair])
            record["boundary_step_ms"] = boundary[pair]
            record["adjacency_ms"] = adjacency[pair]
            pause = record["replacement_ms"] + adjacency[pair]
            record["modeled_boundary_total_ms"] = boundary[pair] + pause
            record["projected_500_step_ms"] = record["regular_step_ms"] + pause / cadence
        records.append(record)

    columns = list(dict.fromkeys(key for row in records for key in row))
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    comparisons = defaultdict(dict)
    for row in records:
        if not row["warmup"]:
            comparisons[row["scene"], row["backend"]][row["pair"]] = row
    for scene in ("lego", "synthetic"):
        reference, gpu = (comparisons[scene, backend] for backend in ("reference", "gpu"))
        for key in columns:
            if not key.endswith(("_ms", "_bytes")):
                continue
            measurements = [[row[key] for row in variant.values() if key in row] for variant in (reference, gpu)]
            if not any(measurements):
                continue
            formatted = []
            for values in measurements:
                formatted.append(
                    f"{statistics.median(values):.3f} [{min(values):.3f}, {max(values):.3f}]" if values else "—"
                )
            paired = [
                100 * (1 - gpu[pair][key] / row[key])
                for pair, row in reference.items() if key in row and key in gpu[pair] and row[key] > 0
            ]
            reduction = f"{statistics.median(paired):.2f}%" if paired else "—"
            print(f"{scene:9} {key:30} {formatted[0]:>33} {formatted[1]:>33} {reduction:>9}")


if __name__ == "__main__":
    main()
