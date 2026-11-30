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
uv run python scripts/check_package.py
```

## Runtime Wheel Policy

The PyPI wheel is Python-runtime-only. It contains:

- `svo/*.py`
- `svo/_svo*.so` or platform equivalent
- package metadata
- license metadata

It does not contain C++ headers, GLM headers, CMake package files, or the static
C++ library. C++ users should build/install from source with CMake.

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

Pull requests labeled `gpu-ci` run the native Octree CUDA tests and a
BrickGrid forward/backward test from an installed CPU wheel. Both jobs use
the self-hosted labels `linux`, `x64`, and `cuda`.

The publish workflow builds an sdist first, then uses cibuildwheel and
auditwheel to produce `manylinux` x86_64 wheels for CPython 3.10–3.12.
Each repaired wheel runs the installed CPU smoke in a clean environment.
The CPython 3.10 release wheel also runs both BrickGrid layouts on the GPU
runner with the [tested CUDA runtime](installation.md#install-an-existing-wheel).

Publishing uses PyPI Trusted Publishing through GitHub Actions environments:

- `testpypi` for manual TestPyPI publishing. Supply an unused `X.Y.Z.devN` version.
- `pypi` for tag-based PyPI publishing.

## Release Checklist

1. Review API compatibility impact.
2. Choose patch/minor/major.
3. Run lint, tests, CMake tests, and package smoke.
4. Create an annotated `vX.Y.Z` tag.
5. Push the tag.
6. Validate TestPyPI if needed.
7. Publish to PyPI through the trusted workflow.
