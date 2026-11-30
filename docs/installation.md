# Installation

The published package contains the CPU native extension. It supports host
BrickGrid workflows with NumPy and can render BrickGrid scenes through the
optional CUDA Torch and Triton runtime.

## Compatibility Matrix

| Platform | Python | CUDA | Torch | Wheel variant | Status |
| --- | --- | --- | --- | --- | --- |
| Linux x86_64, glibc 2.28+ | 3.10–3.12 | none | none | manylinux CPU wheel | Octree CPU, BrickGrid host |
| Linux x86_64, glibc 2.28+ | 3.10 | NVIDIA compute capability 8.0+, driver for CUDA 12.8 | Torch 2.11.0+cu128, Triton 3.6.0 | same CPU wheel | BrickGrid CUDA release check |
| Linux x86_64 | 3.10–3.12 | CUDA 12.x toolkit and compatible driver | optional CUDA Torch | source build | native Octree CUDA |

## Install an existing wheel

Host build, query, and scene I/O use the base package:

```bash
python -m pip install sparse-voxel-octree
```

For BrickGrid CUDA rendering, install the tested CUDA build of PyTorch first
and then install the BrickGrid extra:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'sparse-voxel-octree[bricks]'
python -m svo.info
```

The extra declares the supported Torch 2.11 and Triton 3.6 series on Linux
x86_64. The release check uses the exact pair above on Python 3.10. The Torch
wheel supplies the CUDA runtime for this path. Install a compatible NVIDIA
driver and confirm `BrickGrid CUDA available: yes` in the diagnostics.

## Requirements

- CMake `>= 3.24`.
- C++20-capable compiler.
- Python `>= 3.10`.
- `uv` for local development.
- CUDA 12.x toolkit for CUDA source builds.
- Optional: PyTorch for CUDA tensor interop and autograd rendering.

Recommended compiler baseline for C++20 builds: GCC 11+, Clang 14+, MSVC 2022,
or an equivalent compiler supported by the selected CUDA toolkit.

## Local Development Setup

```bash
uv sync --extra test
uv run python -c "import svo; print(svo.__version__)"
```

Optional extras:

```bash
uv sync --extra viewer
uv sync --extra lint
uv sync --extra bricks
```

The `bricks` extra is for [CUDA BrickGrid rendering](pytorch-rendering.md#brickgrid-rendering).
The default package includes CPU BrickGrid build, query, and scene I/O.

## CPU Wheel Build

The default Python package build is CPU-first and produces a runtime-only wheel:

```bash
uv build
uv run python scripts/check_package.py
```

The wheel contains the Python package and native extension. It intentionally does
not include C++ headers, GLM headers, CMake package files, or the static C++
library.

## CMake Build

```bash
cmake -S . -B build -DSVO_ENABLE_CUDA=OFF -DSVO_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

## CUDA Source Build

```bash
cmake -S . -B build-cuda -DSVO_ENABLE_CUDA=ON -DSVO_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release
ctest --test-dir build-cuda --output-on-failure
```

Python editable install with CUDA enabled:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv pip install --python .venv/bin/python --reinstall --no-cache -e . -C cmake.define.SVO_ENABLE_CUDA=ON
```

Example CUDA architecture configuration:

```bash
cmake -S . -B build-cuda \
  -DSVO_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90"
```

## Diagnostics

```bash
python -m svo.info
```

The report shows whether the native extension was built with CUDA, whether
Octree CUDA Torch interop is available, and whether BrickGrid CUDA is available.
It includes the Torch and Triton versions and reports why BrickGrid CUDA is unavailable.
