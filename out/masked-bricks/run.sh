#!/usr/bin/env bash
set -euo pipefail

worktree=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$worktree"
root=$(cd ../../.. && pwd)
lego=${1:-"$root/outputs/nerf_octree/lego.svo"}
transforms=${2:-"$root/data/nerf/transforms_train.json"}
output="${3:-out/masked-bricks}"
build=build-masked-bricks
mkdir -p "$output"

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DSVO_ENABLE_CUDA=OFF -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$build" -j 3
ctest --test-dir "$build" --output-on-failure
"${CXX:-c++}" -O3 -DNDEBUG -std=c++20 -DSVO_ENABLE_CUDA=0 \
  -Iinclude -Isrc -isystem third_party/glm out/masked-bricks/benchmark.cpp \
  "$build/libsvo_core.a" -o "$build/svo_masked_bricks_benchmark"
python3 out/masked-bricks/prepare_cameras.py "$transforms" > "$build/lego_cameras.txt"
{
  lscpu | awk -F: '/^Model name:/ {print $2}'
  "${CXX:-c++}" --version | head -1
  sha256sum "$lego" "$transforms" | awk '{n=split($2,path,"/"); print $1, path[n]}'
} > "$output/environment.txt"
if [[ -n "${SVO_BENCH_CPU:-}" ]]; then
  launch=(taskset -c "$SVO_BENCH_CPU")
else
  launch=()
fi
printf 'Benchmark CPU affinity request: %s\n' "${SVO_BENCH_CPU:-inherited}" >> "$output/environment.txt"
"${launch[@]}" "$build/svo_masked_bricks_benchmark" "$lego" "$build/lego_cameras.txt" "$output"
