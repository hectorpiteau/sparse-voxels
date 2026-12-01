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
  uv build --python 3.10 --sdist --no-sources --out-dir "$dist_dir"
uvx --from cibuildwheel==4.3.5 cibuildwheel \
  "$dist_dir"/*.tar.gz --output-dir "$dist_dir"
uv run --no-project --python 3.10 python scripts/check_package.py \
  --dist-dir "$dist_dir" --for-upload --skip-wheel-install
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

The publishing workflow builds CPU wheels for CPython 3.10–3.12 on Linux
x86_64 from the source distribution. cibuildwheel uses auditwheel to repair
each wheel and runs an installed CPU smoke test. The package checker also
builds and tests a separate install from the source distribution.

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

Dispatch CUDA CI manually or label a pull request `gpu-ci`. The native Octree
job requires `nvcc` and verifies that the extension and PyTorch can use CUDA.
The separate BrickGrid job tests both directory layouts from an installed
CPU wheel using the [tested CUDA runtime](installation.md#install-an-existing-wheel).
Both jobs use a self-hosted runner labeled `linux`, `x64`, and `cuda`. The
publishing workflow runs the BrickGrid GPU check on the CPython 3.10 release
wheel before either upload job.

Publishing uses PyPI Trusted Publishing through GitHub Actions environments:

- `testpypi` for manual TestPyPI publishing from a selected ref. Supply an unused
  `X.Y.Z.devN` version.
- `pypi` for PyPI publishing when a `v*` tag is pushed. The tag supplies the version.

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
