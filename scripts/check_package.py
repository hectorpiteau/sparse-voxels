"""Validate built sparse-voxel-octree package artifacts."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _check_wheel_contents(wheel: Path, version: str, *, for_pypi: bool) -> None:
    forbidden_prefixes = ("include/", "lib/", "share/")
    required_files = (
        "svo/__init__.py", "svo/info.py", "svo/rendering.py",
        "svo/brick_grid.py", "svo/brick_serialization.py", "svo/convert_brick_grid.py",
        "svo/_brick_grid_layout.py", "svo/_brick_grid_cuda.py", "svo/_brick_grid_triton.py",
        "svo/_volume_renderer.py", "svo/rgb24_brick_grid.py",
    )
    parser = BytesParser(policy=default)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        (metadata,) = [name for name in names if name.endswith(".dist-info/METADATA")]
        wheel_metadata = parser.parsebytes(archive.read(metadata))
        tags = parser.parsebytes(archive.read(metadata.replace("/METADATA", "/WHEEL"))).get_all("Tag", [])

    if (wheel_metadata["Name"] != "sparse-voxel-octree"
            or wheel_metadata["Version"] != version or wheel.name.split("-")[1] != version):
        raise AssertionError(f"{wheel.name} metadata does not match the source distribution")
    python, abi, platform = wheel.stem.rsplit("-", 3)[-3:]
    expected_tags = {f"{python}-{abi}-{tag}" for tag in platform.split(".")}
    if set(tags) != expected_tags:
        raise AssertionError(f"{wheel.name} tags do not match its metadata: {tags}")
    if for_pypi and not all(re.fullmatch(r"manylinux(?:_\d+_\d+|2014)_x86_64", tag) for tag in platform.split(".")):
        raise AssertionError(f"{wheel.name} is not a manylinux x86_64 release wheel")

    forbidden = [name for name in names if name.startswith(forbidden_prefixes)]
    if forbidden:
        preview = "\n".join(forbidden[:20])
        raise AssertionError(f"wheel contains developer install files:\n{preview}")

    for name in required_files:
        if name not in names:
            raise AssertionError(f"wheel is missing {name}")
    if not any(name.startswith("svo/_svo") and name.endswith((".so", ".pyd")) for name in names):
        raise AssertionError("wheel is missing the native svo extension")


def _check_sdist_contents(sdist: Path) -> str:
    required_suffixes = [
        "CMakeLists.txt",
        "pyproject.toml",
        "include/svo/Octree.hpp",
        "python/bindings.cpp",
        "src/Octree.cpp",
        "cuda/query_points.cu",
        "tests/python/test_import.py",
        "tests/cpp/test_smoke.cpp",
        "examples/python/point_query.py",
        "examples/python/optimize_brick_payloads.py",
        "docs/assets/forward_render.png",
        "third_party/glm/glm/glm.hpp",
    ]
    with tarfile.open(sdist, "r:gz") as archive:
        names = archive.getnames()
        (metadata,) = [name for name in names if name.count("/") == 1 and name.endswith("/PKG-INFO")]
        with archive.extractfile(metadata) as stream:
            version = BytesParser(policy=default).parse(stream)["Version"]

    for suffix in required_suffixes:
        if not any(name.endswith(suffix) for name in names):
            raise AssertionError(f"sdist is missing {suffix}")
    if not version:
        raise AssertionError("sdist is missing the Version metadata field")
    if sdist.name != f"sparse_voxel_octree-{version}.tar.gz":
        raise AssertionError(f"{sdist.name} does not match the source distribution version {version}")
    return version


def _venv_python(directory: Path) -> Path:
    if os.name == "nt":
        return directory / "Scripts" / "python.exe"
    return directory / "bin" / "python"


def _uv_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", "/tmp/uv-cache")
    return env


def _create_venv(env_dir: Path) -> None:
    uv = shutil.which("uv")
    if uv is not None:
        subprocess.run(
            [uv, "venv", str(env_dir), "--python", sys.executable],
            check=True,
            cwd=ROOT,
            env=_uv_env(),
        )
        return

    venv.EnvBuilder(with_pip=True).create(env_dir)


def _install_artifact(venv_python: Path, artifact: Path, cwd: Path) -> None:
    uv = shutil.which("uv")
    if uv is not None:
        subprocess.run(
            [uv, "pip", "install", "--python", str(venv_python), str(artifact)],
            check=True,
            cwd=cwd,
            env=_uv_env(),
        )
        return

    subprocess.run([str(venv_python), "-m", "pip", "install", str(artifact)], check=True, cwd=cwd)


def _installed_smoke(expected_version: str | None) -> None:
    import numpy as np

    import svo

    assert "torch" not in sys.modules and "triton" not in sys.modules
    assert Path(svo.__file__).is_relative_to(sys.prefix), svo.__file__
    assert svo.__version__
    if expected_version is not None:
        assert svo.__version__ == expected_version, (svo.__version__, expected_version)
    with tempfile.TemporaryDirectory(prefix="svo-smoke-") as tmp:
        _check_installed_package(svo, np, Path(tmp))


def _check_installed_package(svo, np, cwd: Path) -> None:
    info = svo.build_info()
    assert isinstance(info["cuda_enabled"], bool)
    assert isinstance(info["core_version"], str)
    assert info["extension_path"]

    coords = np.array([[0, 0, 0], [3, 3, 3]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=2)
    points = np.array(
        [[0.125, 0.125, 0.125], [0.875, 0.875, 0.875], [0.5, 0.5, 0.5]],
        dtype=np.float32,
    )
    assert tree.query(points).tolist() == [0, 1, -1]

    camera = svo.Camera.look_at(
        origin=[0.0, 0.0, 0.0],
        target=[0.0, 0.0, -1.0],
        up=[0.0, 1.0, 0.0],
        width=3,
        height=3,
        vertical_fov_y_degrees=60.0,
    )
    origins, directions = camera.generate_rays()
    assert origins.shape == (3, 3, 3)
    assert directions.shape == (3, 3, 3)

    render_tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    rgb, depth, opacity = svo.render_volume(
        render_tree,
        np.array([[-1.0, 0.5, 0.5]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        np.array([[0.5, 0.25, 0.125]], dtype=np.float32),
    )
    assert rgb.shape == (1, 3)
    assert depth.shape == (1,)
    assert opacity.shape == (1,)

    source = cwd / "fixture.svo"
    payloads = {"sigma": np.array([1.0, 2.0], dtype=np.float32)}
    svo.save(source, tree, payloads)
    for directory in ("direct", "hash"):
        target = cwd / f"fixture-{directory}.svb"
        subprocess.run(
            [sys.executable, "-I", "-m", "svo.convert_brick_grid", str(source), str(target), "--directory", directory],
            check=True, cwd=cwd,
        )
        loaded = svo.load_brick_grid(target)
        assert loaded.grid.directory == directory
        assert loaded.grid.query(points).tolist() == [0, 1, -1]
        np.testing.assert_array_equal(loaded.payloads["sigma"], payloads["sigma"])

    archive = cwd / "fixture.svbr"
    rgb24 = svo.RGB24BrickGrid.from_rgb(loaded.grid, loaded.payloads["sigma"], np.zeros((2, 3), np.float32))
    svo.save_rgb24_brick_grid(archive, rgb24)
    restored = svo.load_rgb24_brick_grid(archive)
    assert restored.color_bytes == 6
    np.testing.assert_array_equal(restored.sigma, payloads["sigma"])
    np.testing.assert_array_equal(restored.grid.query(points), [0, 1, -1])
    assert "torch" not in sys.modules and "triton" not in sys.modules

    result = subprocess.run(
        [sys.executable, "-I", "-m", "svo.info"], check=True, text=True, capture_output=True, cwd=cwd,
    )
    assert "svo version:" in result.stdout
    assert "C++ core version:" in result.stdout
    assert "extension path:" in result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--skip-install", action="store_true", help="Only inspect contents and metadata.")
    parser.add_argument(
        "--skip-wheel-install", action="store_true",
        help="Install only the sdist when each wheel has already passed its own install test.",
    )
    parser.add_argument(
        "--for-upload", "--for-pypi", action="store_true",
        help="Require a public version and manylinux x86_64 wheels.",
    )
    parser.add_argument("--installed", action="store_true", help="Smoke-test the package in the current environment.")
    parser.add_argument("--expected-version", help="Check the installed package against this artifact version.")
    args = parser.parse_args()

    if args.installed:
        _installed_smoke(args.expected_version)
        return

    dist_dir = args.dist_dir.resolve()
    wheels = sorted(dist_dir.glob("sparse_voxel_octree-*.whl"))
    sdists = sorted(dist_dir.glob("sparse_voxel_octree-*.tar.gz"))
    if not wheels or len(sdists) != 1:
        parser.error("expected at least one wheel and exactly one sdist in --dist-dir")
    (sdist,) = sdists
    version = _check_sdist_contents(sdist)
    if args.for_upload and "+" in version:
        parser.error("PyPI release artifacts require a version without a local suffix")

    for wheel in wheels:
        _check_wheel_contents(wheel, version, for_pypi=args.for_upload)

    if not args.skip_install:
        artifacts = [sdist] if args.skip_wheel_install else [*wheels, sdist]
        for artifact in artifacts:
            with tempfile.TemporaryDirectory(prefix="svo-package-") as tmp:
                tmpdir = Path(tmp)
                env_dir = tmpdir / "venv"
                _create_venv(env_dir)
                python = _venv_python(env_dir)
                _install_artifact(python, artifact, tmpdir)
                subprocess.run(
                    [str(python), "-I", __file__, "--installed", "--expected-version", version],
                    check=True, cwd=tmpdir,
                )

    print(f"package artifacts ok: {', '.join(artifact.name for artifact in [sdist, *wheels])}")


if __name__ == "__main__":
    main()
