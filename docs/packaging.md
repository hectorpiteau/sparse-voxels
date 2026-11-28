# Packaging

## Build Artifacts

The Python package uses:

- `uv`
- `scikit-build-core`
- CMake
- pybind11
- `setuptools_scm` for git-derived versions

Build:

```bash
uv build
```

Validate artifacts:

```bash
uv run --no-project python scripts/check_package.py
```

The checker inspects both archives and installs each into its own clean virtual
environment. Both installs run the same query, camera, rendering, and CLI
smoke checks from a temporary directory. Installing the sdist requires CMake
and a C++20 compiler.

### Local publishing dry run

On Linux x86_64, build and check the files that the Publish workflow would
upload:

```bash
dist_dir=$(mktemp -d)
SETUPTOOLS_SCM_OVERRIDES_FOR_SPARSE_VOXEL_OCTREE='{local_scheme = "no-local-version"}' \
  uv build --python 3.10 --no-sources --out-dir "$dist_dir/raw"
uv tool run --python 3.12 --with patchelf auditwheel repair \
  --wheel-dir "$dist_dir" "$dist_dir"/raw/*.whl
mv "$dist_dir"/raw/*.tar.gz "$dist_dir/"
uv run --no-project --python 3.10 python scripts/check_package.py \
  --dist-dir "$dist_dir" --for-upload
uv tool run --python 3.12 twine check --strict "$dist_dir"/*.whl "$dist_dir"/*.tar.gz
```

## Runtime Wheel Policy

The PyPI wheel is Python-runtime-only. It contains:

- `svo/*.py`
- `svo/_svo*.so` or platform equivalent
- package metadata
- license metadata

It does not contain C++ headers, GLM headers, CMake package files, or the static
C++ library. C++ users should build/install from source with CMake.

The publishing workflow builds a CPU wheel for CPython 3.10 on Linux x86_64.
`auditwheel` determines the manylinux compatibility tag from the built
extension. For other supported Python versions, use the sdist with a local
compiler.

## Versioning

Versions are derived from git tags through `setuptools_scm`.

Release tags should be annotated and use `vX.Y.Z`:

```bash
git tag -a v0.1.0 -m "Release v0.1.0"
git push origin v0.1.0
```

Before creating a release tag, decide whether the change is:

- Patch: fixes, docs, tests, packaging, or compatible performance work.
- Minor: backward-compatible features, or breaking changes before `1.0.0`.
- Major: breaking changes after `1.0.0`.

## CI and Publishing

Pull requests run:

- Ruff lint.
- Python tests on 3.10, 3.11, 3.12.
- CPU CMake tests.
- Wheel/sdist build and package smoke.

CUDA CI is optional and uses a self-hosted runner labeled `self-hosted`, `linux`,
`x64`, and `cuda`. Dispatch it manually or label a pull request `gpu-ci`.
The runner needs a CUDA toolkit with `nvcc` and an NVIDIA driver and GPU that
support both the toolkit and the CUDA 12.8 PyTorch wheel. The job checks that
both the extension and PyTorch can use CUDA before running Python tests.

Publishing uses PyPI Trusted Publishing through GitHub Actions environments:

- `testpypi` for manual TestPyPI publishing from a selected ref. The build uses
  the public part of the Git-derived version. Select a ref with a version that
  is still available on TestPyPI.
- `pypi` for PyPI publishing when a `v*` tag is pushed.

Each index needs its own trusted publisher for
`hectorpiteau/sparse-voxels`, workflow `publish.yml`, and the corresponding
GitHub environment. The index must accept the project name and distribution
version, and any GitHub environment approvals must be satisfied.

## Release Checklist

1. Review API compatibility impact.
2. Choose patch/minor/major.
3. Run lint, Python tests, CMake tests, and the local publishing dry run.
4. Validate a development build on TestPyPI if needed.
5. Create an annotated `vX.Y.Z` tag.
6. Push the tag to trigger PyPI publishing through the trusted workflow.
