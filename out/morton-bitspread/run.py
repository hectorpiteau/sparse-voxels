"""Rebuild and compare the three uniform Octree8 CPU builders on Linux."""

import argparse
import csv
import hashlib
import io
import itertools
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
REVISIONS = {"legacy": "d33e66a", "loop": "cde2ca6", "bitspread": "cde2ca6"}
SAMPLE_FIELDS = "depth,input_count,status,nodes,leaves,build_ns,save_ns".split(",")
PHASE_FIELDS = "normalize_ns,emit_ns,validate_ns".split(",")


def run(*args, cwd=ROOT, capture=False):
    return subprocess.run(
        args, cwd=cwd, check=True, text=True, capture_output=capture
    )


def build_variant(name, scratch, args):
    source = scratch / name
    build = source / "build"
    source.mkdir()
    archive = subprocess.check_output(
        ["git", "archive", REVISIONS[name], "CMakeLists.txt", "include", "src", "third_party/glm"],
        cwd=ROOT,
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(source, filter="data")
    if name == "bitspread":
        run(
            "patch", "--batch", "--fuzz=0", "-p1", "--input", EXPERIMENT / "prototype.patch",
            cwd=source,
        )
    shutil.copyfile(EXPERIMENT / "benchmark.cpp", source / "experiment_benchmark.cpp")
    targets = ["morton_benchmark"]
    with (source / "CMakeLists.txt").open("a") as cmake:
        cmake.write(
            "\nadd_executable(morton_benchmark experiment_benchmark.cpp)\n"
            "target_link_libraries(morton_benchmark PRIVATE svo_core)\n"
        )
        if name != "legacy":
            run(
                "patch", "--batch", "--fuzz=0", "--input", EXPERIMENT / "phases.patch",
                "--output", source / "experiment_builder_phases.cpp", "src/Builder.cpp",
                cwd=source,
            )
            cmake.write(
                "add_executable(morton_phases experiment_benchmark.cpp experiment_builder_phases.cpp)\n"
                "target_link_libraries(morton_phases PRIVATE svo_core)\n"
            )
            targets.append("morton_phases")
    run(
        "cmake", "-S", source, "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={args.cxx}", "-DCMAKE_CXX_FLAGS=",
        "-DSVO_ENABLE_CUDA=OFF", "-DSVO_ENABLE_PYTHON=OFF", "-DBUILD_TESTING=OFF",
    )
    run("cmake", "--build", build, "--parallel", str(args.jobs), "--target", *targets)
    return build


def sample(executable, case, output):
    try:
        result = run(executable, case, output, capture=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{executable} failed on {case}: {error.stderr.strip()}") from error
    return result.stdout.strip().split(","), result.stderr.splitlines()


def take_samples(builds, scratch, cases, rounds):
    variants = list(itertools.permutations(builds))
    digests = {}
    with (scratch / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["round", "position", "case", "variant", *SAMPLE_FIELDS])
        for index in range(rounds):
            print(f"Full builder round {index + 1}/{rounds}", flush=True)
            for offset, case in enumerate(cases):
                sequence = variants[(index + offset) % len(variants)]
                outputs = []
                for position, variant in enumerate(sequence, start=1):
                    path = scratch / f"{variant}.svo"
                    path.unlink(missing_ok=True)
                    values, diagnostics = sample(builds[variant] / "morton_benchmark", case, path)
                    if diagnostics or len(values) != len(SAMPLE_FIELDS):
                        raise RuntimeError(f"unexpected output from {variant}/{case}: {values} {diagnostics}")
                    writer.writerow([index + 1, position, case, variant, *values])
                    if values[2] == "ok":
                        outputs.append(path)
                    elif not (values[2] == "conflict" and case.endswith("_conflict") and not path.exists()):
                        raise RuntimeError(f"unexpected status from {variant}/{case}: {values}")
                if case.endswith("_conflict"):
                    if outputs:
                        raise RuntimeError(f"expected all variants to reject {case}")
                    continue
                if len(outputs) != len(builds):
                    raise RuntimeError(f"missing .svo output for {case} in round {index + 1}")
                reference = outputs[0].read_bytes()
                if any(path.read_bytes() != reference for path in outputs[1:]):
                    raise RuntimeError(f".svo bytes differ for {case} in round {index + 1}")
                digest = (len(reference), hashlib.sha256(reference).hexdigest())
                if digests.setdefault(case, digest) != digest:
                    raise RuntimeError(f"non-deterministic .svo bytes for {case} in round {index + 1}")
            stream.flush()
    with (scratch / "byte-equality.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "bytes", "sha256", "rounds_verified"])
        writer.writerows([case, *digest, rounds] for case, digest in digests.items())
    return digests


def take_phase_samples(builds, scratch, cases, rounds, digests):
    with (scratch / "phases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["round", "position", "case", "variant", *PHASE_FIELDS])
        path = scratch / "phases.svo"
        for index in range(rounds):
            print(f"Instrumented builder round {index + 1}/{rounds}", flush=True)
            for offset, case in enumerate(cases):
                order = ("loop", "bitspread") if (index + offset) % 2 == 0 else ("bitspread", "loop")
                for position, variant in enumerate(order, start=1):
                    path.unlink(missing_ok=True)
                    values, timings = sample(builds[variant] / "morton_phases", case, path)
                    if values[2] != "ok" or len(timings) != 2:
                        raise RuntimeError(f"missing warmup or measured phase times for {variant}/{case}")
                    phase_values = timings[-1].split(",")
                    if len(phase_values) != len(PHASE_FIELDS):
                        raise RuntimeError(f"unexpected phase values for {variant}/{case}: {phase_values}")
                    writer.writerow([index + 1, position, case, variant, *map(int, phase_values)])
                    with path.open("rb") as output:
                        if hashlib.file_digest(output, "sha256").hexdigest() != digests[case][1]:
                            raise RuntimeError(f"instrumented .svo bytes differ for {variant}/{case}")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=int, help="logical CPU for all samples")
    parser.add_argument("--rounds", type=int, default=12, help="multiple of six to balance variant order")
    parser.add_argument("--phase-rounds", type=int, default=6, help="positive even number")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("--cpu must be in this process's allowed affinity")
    if args.rounds < 6 or args.rounds % 6:
        parser.error("--rounds must be a positive multiple of six")
    if args.phase_rounds < 2 or args.phase_rounds % 2:
        parser.error("--phase-rounds must be a positive even number")

    build_root = ROOT / "build-morton-bitspread"
    build_root.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="run-", dir=build_root))
    print(f"Builds and results: {scratch}", flush=True)
    builds = {name: build_variant(name, scratch, args) for name in REVISIONS}
    cases = run(builds["legacy"] / "morton_benchmark", "--list", capture=True).stdout.splitlines()

    os.sched_setaffinity(0, {args.cpu})
    digests = take_samples(builds, scratch, cases, args.rounds)
    take_phase_samples(builds, scratch, list(digests), args.phase_rounds, digests)


if __name__ == "__main__":
    main()
