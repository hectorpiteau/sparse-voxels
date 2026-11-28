"""Summarize raw paired NanoVDB samples using only the Python standard library."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_rows(directory, filename):
    with (directory / filename).open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(directory):
    groups = defaultdict(list)
    for row in read_rows(directory, "lookup.csv"):
        key = tuple(row[column] for column in ("scene", "device", "order", "cache"))
        groups[key].append(row)

    print("scene,device,order,cache,samples,native_ms,nanovdb_ms,median_paired_speedup")
    for key, rows in groups.items():
        native = [float(row["native_ms"]) for row in rows]
        nano = [float(row["nanovdb_ms"]) for row in rows]
        speedup = median(before / after for before, after in zip(native, nano))
        print(f"{','.join(key)},{len(rows)},{median(native):.6f},{median(nano):.6f},{speedup:.3f}")

    print("\nscene,samples,conversion_ms,native_upload_ms,nanovdb_upload_ms")
    groups.clear()
    for row in read_rows(directory, "setup.csv"):
        groups[row["scene"]].append(row)
    for scene, rows in groups.items():
        values = []
        for column in ("conversion_ms", "native_upload_ms", "nanovdb_upload_ms"):
            samples = [float(row[column]) for row in rows if row[column]]
            values.append(f"{median(samples):.6f}" if samples else "")
        print(f"{scene},{len(rows)},{','.join(values)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    summarize(parser.parse_args().directory)
