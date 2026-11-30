"""Tests for public BrickGrid dispatch and the optional viewer backend."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import svo


def mock_cuda_owner():
    owner = Mock(spec=svo.CudaBrickGrid)
    owner.render.return_value = (object(), object(), object())
    return owner


@pytest.mark.parametrize("strategy", ["direct", "auto"])
def test_brick_render_forwards_to_cuda_owner(strategy):
    owner = mock_cuda_owner()
    inputs = tuple(object() for _ in range(4))
    options = dict(near=0.25, far=2.0, background_color=(0.1, 0.2, 0.3), early_stop_transmittance=0.0)

    assert svo.render_volume(owner, *inputs, render_strategy=strategy, **options) is owner.render.return_value
    owner.render.assert_called_once_with(*inputs, **options)


def test_volume_renderer_wraps_brick_owner():
    torch = pytest.importorskip("torch")
    from svo.rendering import VolumeRenderer

    owner = mock_cuda_owner()
    inputs = tuple(object() for _ in range(4))

    module = svo.VolumeRenderer(owner, render_strategy="auto")
    assert type(module) is VolumeRenderer
    assert isinstance(module, torch.nn.Module)
    assert module(*inputs) is owner.render.return_value
    owner.render.assert_called_once_with(
        *inputs, near=0.0, far=None, background_color=(0.0, 0.0, 0.0), early_stop_transmittance=1e-4,
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"render_strategy": "intervals"}, "intervals require an octree"),
        ({"coarse_occupancy": object()}, "coarse_occupancy requires an octree"),
        ({"enable_empty_space_skipping": False}, "requires empty-space skipping"),
    ],
)
def test_brick_render_rejects_unsupported_options(options, message):
    owner = mock_cuda_owner()
    with pytest.raises(NotImplementedError, match=message):
        svo.render_volume(owner, None, None, None, None, **options)
    owner.render.assert_not_called()


def test_host_grid_render_requests_cuda_owner():
    owner = svo.BrickGrid.from_voxels([[0, 0, 0]], max_depth=0)
    with pytest.raises(TypeError, match=r"grid.to\('cuda'\)"):
        svo.render_volume(owner, None, None, None, None)


@pytest.fixture
def viewer(monkeypatch):
    examples = Path(__file__).resolve().parents[2] / "examples" / "python"
    monkeypatch.syspath_prepend(str(examples))
    return importlib.import_module("realtime_viewer")


def test_viewer_defaults_to_octree_and_renders_cpu(viewer):
    args = viewer.parse_args([])
    assert args.backend == "octree"
    assert viewer.resolve_device("cpu", args.backend) == "cpu"
    scene = viewer.build_sphere_scene(4, args.radius, args.branching)
    assert isinstance(scene.topology, svo.Octree)
    origins, directions = viewer.generate_rays(3, 2, viewer.CameraOrbit(), args.fov_y)
    rgb, opacity, _ = viewer.render_cpu(scene, origins, directions, args.early_stop_transmittance)
    assert rgb.shape == (2, 3, 3)
    assert opacity.shape == (2, 3)


def test_viewer_standalone_brick_scenes_require_opt_in(viewer, monkeypatch, tmp_path):
    path = tmp_path / "scene.svb"
    grid = svo.BrickGrid.from_voxels([[0, 0, 0]], max_depth=0)
    payloads = {"sigma": np.ones(1, np.float32), "color": np.ones((1, 3), np.float32)}
    load = Mock(return_value=SimpleNamespace(grid=grid, payloads=payloads))
    monkeypatch.setattr(svo, "load_brick_grid", load)

    with pytest.raises(ValueError, match=r"\.svb scenes require --backend bricks"):
        viewer.load_scene(path, viewer.parse_args([]).backend)
    load.assert_not_called()

    args = viewer.parse_args(["--backend", "bricks", "--scene", str(path)])
    scene = viewer.load_scene(args.scene, args.backend)
    load.assert_called_once_with(path)
    assert scene.topology is grid
    np.testing.assert_array_equal(scene.sigma_np, payloads["sigma"])
    np.testing.assert_array_equal(scene.color_np, payloads["color"])
    with pytest.raises(ValueError, match="requires CUDA Torch"):
        viewer.resolve_device("cpu", args.backend)
