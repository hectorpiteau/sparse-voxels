"""Small end-to-end contracts for the opt-in brick backend."""

from pathlib import Path

import numpy as np
import pytest


ROOT = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
COORDS = np.array([[0, 0, 0], [4, 0, 0], [5, 0, 0]], dtype=np.int32)
DEPTHS = np.array([1, 3, 3], dtype=np.int32)
ROWS = np.array([4, 1, 4], dtype=np.int32)


def mixed_grid(directory="direct"):
    from svo.brick_grid import BrickGrid

    return BrickGrid.from_leaf_specs(
        COORDS, DEPTHS, ROWS, max_depth=3, root_bounds=ROOT, directory=directory,
    )


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_mixed_grid_queries_payload_rows(directory):
    grid = mixed_grid(directory)
    points = np.array([
        [0.0, 0.0, 0.0], [0.4999, 0.0625, 0.0625], [0.5, 0.0625, 0.0625],
        [0.625, 0.0625, 0.0625], [0.75, 0.0625, 0.0625], [1.0, 0.0, 0.0],
        [-0.01, 0.0, 0.0], [np.nan, 0.0, 0.0],
    ], dtype=np.float32)
    np.testing.assert_array_equal(grid.query(points), [4, 4, 1, 4, -1, -1, -1, -1])
    assert grid.directory == directory
    assert grid.max_depth == 3 and grid.num_payload_rows == 5
    assert grid.topology_bytes > 0


def test_rejects_overlapping_cells():
    from svo.brick_grid import BrickGrid

    with pytest.raises(ValueError, match="overlap"):
        BrickGrid.from_leaf_specs(
            np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
            np.array([1, 3], dtype=np.int32),
            max_depth=3, root_bounds=ROOT,
        )


def test_conversion_preserves_shared_payload_rows():
    import svo
    from svo.brick_grid import BrickGrid

    tree = svo.Octree.from_leaf_specs(COORDS, DEPTHS, ROWS, max_depth=3, root_bounds=ROOT)
    grid = BrickGrid.from_octree(tree, directory="hash")
    points = np.array([[0.1, 0.1, 0.1], [0.55, 0.05, 0.05], [0.9, 0.9, 0.9]], dtype=np.float32)
    expected = tree.query(points, return_payload_indices=True)
    del tree
    np.testing.assert_array_equal(grid.query(points), expected)


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_brick_file_preserves_selected_directory_and_named_payloads(tmp_path: Path, directory: str):
    from svo.brick_serialization import load_brick_grid, save_brick_grid

    source = mixed_grid(directory)
    payloads = {
        "sigma": np.arange(5, dtype=np.float32),
        "color": np.arange(15, dtype=np.float32).reshape(5, 3) / 16,
        "features": np.arange(20, dtype=np.float32).reshape(5, 2, 2),
    }
    path = tmp_path / "scene.svb"
    save_brick_grid(path, source, payloads)
    loaded = load_brick_grid(path)
    assert loaded.grid.directory == directory
    assert loaded.grid.topology_bytes == source.topology_bytes
    assert loaded.grid.num_payload_rows == 5
    np.testing.assert_array_equal(loaded.grid.root_bounds, ROOT)
    np.testing.assert_array_equal(loaded.grid.query(np.array([[0.55, 0, 0]], dtype=np.float32)), [1])
    assert loaded.payloads.keys() == payloads.keys()
    for key, values in payloads.items():
        np.testing.assert_array_equal(loaded.payloads[key], values)


def test_invalid_brick_file_fails_before_cuda(tmp_path: Path):
    from svo.brick_serialization import load_brick_grid

    path = tmp_path / "broken.svb"
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="[Bb]rick"):
        load_brick_grid(path, device="cuda")


def test_public_brick_api_is_exported():
    import svo
    from svo.brick_grid import BrickGrid
    from svo.brick_serialization import load_brick_grid, save_brick_grid

    assert svo.BrickGrid is BrickGrid
    assert svo.load_brick_grid is load_brick_grid
    assert svo.save_brick_grid is save_brick_grid


def cuda_torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    return torch


def test_cuda_brick_integral_and_gradient():
    from svo.brick_grid import BrickGrid

    torch = cuda_torch()
    grid = BrickGrid.from_voxels(
        np.array([[0, 0, 0]], dtype=np.int32), max_depth=0, root_bounds=ROOT,
    ).to("cuda")
    origins = torch.tensor([[[-1.0, 0.5, 0.5], [-1.0, 2.0, 0.5]]], device="cuda")
    directions = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], device="cuda")
    sigma = torch.tensor([0.7], device="cuda", requires_grad=True)
    color = torch.tensor([[0.2, 0.5, 0.8]], device="cuda", requires_grad=True)
    rgb, depth, opacity = grid.render(origins, directions, sigma, color, early_stop_transmittance=0.0)
    alpha = -np.expm1(-0.7)
    assert rgb.shape == (1, 2, 3) and depth.shape == opacity.shape == (1, 2)
    torch.testing.assert_close(rgb[0, 0], color[0] * alpha)
    assert depth[0, 0].item() == pytest.approx(1.5) and depth[0, 1].isinf()
    torch.testing.assert_close(opacity[0], sigma.new_tensor([alpha, 0]))
    rgb.sum().backward()
    assert sigma.grad.item() == pytest.approx(1.5 * np.exp(-0.7), rel=2e-5)
    torch.testing.assert_close(color.grad, torch.full_like(color, alpha))


def test_public_render_and_device_load_use_brick_grid(tmp_path: Path):
    import svo

    torch = cuda_torch()
    path = tmp_path / "scene.svb"
    grid = mixed_grid()
    svo.save_brick_grid(path, grid, {"sigma": np.ones(5, np.float32), "color": np.ones((5, 3), np.float32)})
    scene = svo.load_brick_grid(path, device="cuda")
    origins = torch.tensor([[-1.0, 0.1, 0.1]], device="cuda")
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda")
    expected = scene.grid.render(origins, directions, **scene.payloads, early_stop_transmittance=0.0)
    actual = svo.render_volume(scene.grid, origins, directions, **scene.payloads, early_stop_transmittance=0.0)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    module = svo.VolumeRenderer(scene.grid, early_stop_transmittance=0.0)
    for a, b in zip(module(origins, directions, **scene.payloads), expected, strict=True):
        torch.testing.assert_close(a, b)
