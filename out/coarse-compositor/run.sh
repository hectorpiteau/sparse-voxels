#!/usr/bin/env bash
set -euo pipefail

out_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$out_dir/../.." && pwd)
build_dir=${BUILD_DIR:-"$repo/build-coarse-compositor"}
cuda_dir=${CUDA_HOME:-/usr/local/cuda}
scene=${1:?Pass the path to lego.svo}
transforms=${2:?Pass the path to transforms_train.json}
result_dir=${3:-"$out_dir"}
mkdir -p "$result_dir"

python3 - "$transforms" "$build_dir/lego-camera.txt" <<'PY'
import json
import sys
from pathlib import Path

camera = json.loads(Path(sys.argv[1]).read_text())
matrix = camera["frames"][0]["transform_matrix"]
Path(sys.argv[2]).write_text(
    f'{camera["camera_angle_x"]}\n' + "\n".join(" ".join(map(str, row)) for row in matrix) + "\n"
)
PY

"${CXX:-c++}" -O3 -DNDEBUG -std=c++20 -DSVO_ENABLE_CUDA=1 \
  -I"$repo/include" -I"$repo/third_party/glm" -I"$repo/benchmarks/cpp" -I"$cuda_dir/include" \
  "$out_dir/benchmark.cpp" "$build_dir/libsvo_core.a" \
  -L"$cuda_dir/lib64" -Wl,-rpath,"$cuda_dir/lib64" -lcudart -o "$build_dir/coarse-compositor-benchmark"

flock -w 1800 /tmp/svo-research-gpu.lock "$build_dir/coarse-compositor-benchmark" \
  "$scene" "$build_dir/lego-camera.txt" "$result_dir/timings.csv" "$result_dir/metadata.jsonl"
