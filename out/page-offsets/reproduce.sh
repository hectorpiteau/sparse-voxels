#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s /absolute/path/to/lego.svo\n' "$0" >&2
    exit 2
fi

scene=$(realpath "$1")
out_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root_dir=$(cd -- "$out_dir/../.." && pwd -P)
build_dir="$root_dir/build-page-offsets"
python_bin=${SVO_PYTHON:-python3}
pybind_dir=${SVO_PYBIND11_DIR:-$("$python_bin" -m pybind11 --cmakedir)}
compiler=${SVO_CXX:-g++-13}

cmake -S "$root_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v "$compiler")" \
    -DCMAKE_CUDA_HOST_COMPILER="$(command -v "$compiler")" \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DSVO_ENABLE_CUDA=ON \
    -DSVO_ENABLE_PYTHON=ON \
    -DPython_EXECUTABLE="$(command -v "$python_bin")" \
    -Dpybind11_DIR="$pybind_dir" \
    -DSVO_BUILD_PAGE_OFFSETS_EXPERIMENT=ON \
    -DSVO_PAGE_OFFSETS_SCENE="$scene"
cmake --build "$build_dir" --parallel 2

benchmark=("$build_dir/out/page-offsets/svo_page_offsets_benchmark"
           "$scene" "$out_dir/samples.csv" "$out_dir/storage.csv")
if [[ -n ${SVO_BENCH_CPU:-} ]]; then
    taskset -c "$SVO_BENCH_CPU" "${benchmark[@]}"
else
    "${benchmark[@]}"
fi

flock -w 1800 /tmp/svo-research-gpu.lock bash -s -- "$build_dir" "$root_dir" "$python_bin" <<'BASH'
set -euo pipefail
ctest --test-dir "$1" --output-on-failure
cd -- "$2"
PYTHONDONTWRITEBYTECODE=1 "$3" - "$1" <<'PY'
import importlib.util
import sys
from pathlib import Path

build_dir = Path(sys.argv[1])
package_dir = Path.cwd() / "svo"
extension, = build_dir.glob("_svo*.so")
sys.meta_path[:] = [
    finder for finder in sys.meta_path
    if type(finder).__module__ != "_editable_skbc_sparse_voxel_octree"
]
package_spec = importlib.util.spec_from_file_location(
    "svo", package_dir / "__init__.py",
    submodule_search_locations=[str(build_dir), str(package_dir)],
)
package = importlib.util.module_from_spec(package_spec)
sys.modules["svo"] = package
package_spec.loader.exec_module(package)

import pytest
import svo._svo

assert Path(svo.__file__).resolve() == package_dir / "__init__.py"
assert Path(svo._svo.__file__).resolve() == extension.resolve(), svo._svo.__file__
assert svo.cuda_enabled()
print(f"Local CUDA extension {svo._svo.__file__}", flush=True)
raise SystemExit(pytest.main(["-q", "-o", f"cache_dir={build_dir / 'pytest-cache'}", "tests/python"]))
PY
BASH
