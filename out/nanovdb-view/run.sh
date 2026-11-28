#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
lego="${1:?usage: run.sh LEGO.svo [RESULT_DIRECTORY]}"
build="$repo/build-nanovdb-repro"
results="${2:-$build/results}"
cuda="${SVO_ENABLE_CUDA:-ON}"
jobs="${SVO_NANOVDB_JOBS:-2}"
version=v12.1.1
pin=e3a9b1c1d9c9247c2d0fd85f688cc66bda16e890
upstream="$(mktemp -d "${TMPDIR:-/tmp}/svo-nanovdb.XXXXXXXX")"
trap 'rm -rf -- "$upstream"' EXIT

git clone --quiet --depth 1 --branch "$version" https://github.com/AcademySoftwareFoundation/openvdb.git "$upstream"
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$pin" ]]; then
  printf 'OpenVDB tag %s did not resolve to %s\n' "$version" "$pin" >&2
  exit 1
fi

cmake_args=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DSVO_ENABLE_PYTHON=OFF
  "-DSVO_NANOVDB_INCLUDE_DIR=$upstream/nanovdb" "-DSVO_ENABLE_CUDA=$cuda"
)
if [[ "$cuda" == ON ]]; then
  cmake_args+=("-DCMAKE_CUDA_COMPILER=${CUDACXX:-nvcc}" "-DCMAKE_CUDA_ARCHITECTURES=${SVO_CUDA_ARCH:-86}")
fi
cmake -S "$repo" -B "$build" "${cmake_args[@]}"
cmake --build "$build" --parallel "$jobs"

benchmark="$build/experiments/nanovdb-view/svo_nanovdb_view_benchmark"
if [[ "$cuda" == ON ]]; then
  flock -w 1800 /tmp/svo-research-gpu.lock bash -ec '
    ctest --test-dir "$1" --output-on-failure -j 1
    "$2" "$3" "$4"
  ' bash "$build" "$benchmark" "$lego" "$results"
else
  ctest --test-dir "$build" --output-on-failure -j 1
  "$benchmark" "$lego" "$results"
fi
python3 "$repo/out/nanovdb-view/summarize.py" "$results"
