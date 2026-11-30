"""Convert a CPU-loadable .svo scene to a packed .svb scene."""

from __future__ import annotations

import argparse
from pathlib import Path

from .brick_grid import BrickGrid
from .brick_serialization import save_brick_grid
from .serialization import load


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source .svo file")
    parser.add_argument("output", type=Path, help="destination .svb file")
    parser.add_argument("--directory", default="direct", choices=("direct", "hash"))
    args = parser.parse_args(argv)
    if args.source.resolve() == args.output.resolve():
        parser.error("source and destination must be different files")

    scene = load(args.source)
    grid = BrickGrid.from_octree(scene.tree, directory=args.directory)
    save_brick_grid(args.output, grid, scene.payloads)


if __name__ == "__main__":
    main()
