#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
build="$repo/build-interval-emitter"
runtime="$build/runtime"
cuda=${INTERVAL_CUDA:-/usr/local/cuda-12.8}
cxx=${INTERVAL_CXX:-/usr/bin/g++-11}
python=${INTERVAL_PYTHON:-"$repo/../../../.venv/bin/python"}
lego=${INTERVAL_LEGO:-"$repo/../../../outputs/nerf_octree/lego.svo"}
deps=$(realpath "${INTERVAL_DEPS_SITE:-"$repo/../../../.venv/lib/python3.10/site-packages"}")
export PYTHONPATH="$runtime:$deps"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

cd -- "$repo"
case ${1:?choose build, test, audit, wall or profile} in
  build)
    : "${INTERVAL_PYBIND11_DIR:?set to the directory containing pybind11Config.cmake}"
    "$python" -m venv --without-pip "$build/venv"
    cmake -S "$repo" -B "$build" -G Ninja -DSVO_ENABLE_CUDA=ON -DSVO_ENABLE_PYTHON=ON \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" "-DCMAKE_CUDA_HOST_COMPILER=$cxx" "-DCMAKE_CXX_COMPILER=$cxx" \
      "-DPython_EXECUTABLE=$build/venv/bin/python" "-Dpybind11_DIR=$INTERVAL_PYBIND11_DIR"
    cmake --build "$build" -j 4
    mkdir -p "$runtime"
    cp -a "$repo/svo" "$runtime/"
    cmake --install "$build" --prefix "$runtime" --component python
    "$cxx" -std=c++20 -O3 -DSVO_ENABLE_CUDA=1 -Iinclude -Ithird_party/glm -Ibenchmarks/cpp -I"$cuda/include" \
      "$repo/out/interval-emitter/fixtures.cpp" "$build/libsvo_core.a" -L"$cuda/lib64" "-Wl,-rpath,$cuda/lib64" \
      -lcudart -o "$build/fixtures"
    "$build/fixtures" "$lego" "$build/fixtures-data"
    ;;
  test)
    ctest --test-dir "$build" --output-on-failure
    cd -- "$runtime"
    "$build/venv/bin/python" -c 'import pathlib, svo._svo, sys, torch
assert pathlib.Path(svo._svo.__file__).is_relative_to(pathlib.Path.cwd())
assert pathlib.Path(sys.prefix).name == "venv"
print(svo._svo.__file__, torch.__file__, torch.__version__, sep="\n")'
    "$build/venv/bin/python" -m pytest --import-mode=importlib "$repo/tests/python"
    "$cuda/bin/compute-sanitizer" --tool memcheck --leak-check full --error-exitcode 1 "$build/svo_renderer_cuda_test"
    "$cuda/bin/compute-sanitizer" --tool initcheck --error-exitcode 1 "$build/svo_renderer_cuda_test"
    ;;
  audit|wall|profile)
    mkdir -p "$build/samples"
    cd -- "$runtime"
    "$build/venv/bin/python" "$repo/out/interval-emitter/benchmark.py" \
      --lego "$lego" --fixtures "$build/fixtures-data" matrix "$1" \
      --output "$build/samples" --scratch "$build/profiles"
    ;;
  *)
    printf 'Unknown phase %s\n' "$1" >&2
    exit 2
    ;;
esac
