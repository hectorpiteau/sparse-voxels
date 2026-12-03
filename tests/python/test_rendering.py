from __future__ import annotations

import gc

import numpy as np
import pytest

import svo


@pytest.fixture(autouse=True)
def _cleanup_torch_cuda_after_rendering_test():
    yield
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()


def _torch_cuda():
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled():
        pytest.skip("SVO extension was not built with CUDA")
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA is not available")
    return torch


def test_render_volume_cpu_numpy_flat_outputs() -> None:
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    origins = np.array([[-1.0, 0.5, 0.5]], dtype=np.float32)
    directions = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sigma = np.array([2.0], dtype=np.float32)
    color = np.array([[0.8, 0.2, 0.1]], dtype=np.float32)

    rgb, depth, opacity = svo.render_volume(tree, origins, directions, sigma, color)

    alpha = np.float32(1.0 - np.exp(-2.0))
    assert rgb.shape == (1, 3)
    assert depth.shape == (1,)
    assert opacity.shape == (1,)
    np.testing.assert_allclose(rgb, alpha * color, atol=1e-6)
    np.testing.assert_allclose(opacity, np.array([alpha], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(depth, np.array([1.5], dtype=np.float32), atol=1e-6)


def test_render_volume_cpu_numpy_image_outputs_and_background() -> None:
    tree = svo.Octree.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=1)
    origins = np.zeros((2, 3, 3), dtype=np.float32)
    directions = np.zeros((2, 3, 3), dtype=np.float32)
    directions[..., 0] = 1.0
    sigma = np.empty((0,), dtype=np.float32)
    color = np.empty((0, 3), dtype=np.float32)

    rgb, depth, opacity = svo.render_volume(tree, origins, directions, sigma, color, background_color=(0.1, 0.2, 0.3))

    assert rgb.shape == (2, 3, 3)
    assert depth.shape == (2, 3)
    assert opacity.shape == (2, 3)
    np.testing.assert_allclose(rgb, np.full((2, 3, 3), [0.1, 0.2, 0.3], dtype=np.float32), atol=1e-6)
    np.testing.assert_array_equal(opacity, np.zeros((2, 3), dtype=np.float32))
    assert np.isposinf(depth).all()


def test_render_volume_cpu_wide4_matches_octree8() -> None:
    coords = np.array([[0, 0, 0], [8, 8, 8], [15, 15, 15]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=4)
    wide = svo.Octree.from_voxels(coords, max_depth=4, branching="wide4")
    origins = np.array(
        [
            [-1.0, 0.03125, 0.03125],
            [-1.0, 8.5 / 16.0, 8.5 / 16.0],
            [2.0, 15.5 / 16.0, 15.5 / 16.0],
            [-1.0, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    sigma = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    color = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    expected = svo.render_volume(tree, origins, directions, sigma, color)
    actual = svo.render_volume(wide, origins, directions, sigma, color)
    for actual_array, expected_array in zip(actual, expected):
        np.testing.assert_allclose(actual_array, expected_array, atol=2e-5, equal_nan=True)


def test_render_volume_rejects_bad_numpy_inputs() -> None:
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    origins = np.array([[-1.0, 0.5, 0.5]], dtype=np.float32)
    directions = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sigma = np.array([1.0], dtype=np.float32)
    color = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)

    with pytest.raises(TypeError, match="float32"):
        svo.render_volume(tree, origins.astype(np.float64), directions, sigma, color)
    with pytest.raises(ValueError, match="same shape"):
        svo.render_volume(tree, origins, np.zeros((2, 3), dtype=np.float32), sigma, color)
    with pytest.raises(ValueError, match="color"):
        svo.render_volume(tree, origins, directions, sigma, np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(NotImplementedError, match="backward"):
        svo.render_volume(tree, origins, directions, sigma, color, store_aux=True)
    with pytest.raises(NotImplementedError, match="Torch CUDA"):
        svo.render_volume(tree, origins, directions, sigma, color, render_strategy="intervals")
    with pytest.raises(ValueError, match="render_strategy"):
        svo.render_volume(tree, origins, directions, sigma, color, render_strategy="unknown")


def test_volume_renderer_is_exported() -> None:
    assert hasattr(svo, "VolumeRenderer")


def test_volume_renderer_numpy_matches_function_when_torch_available() -> None:
    pytest.importorskip("torch")
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    origins = np.array([[-1.0, 0.5, 0.5]], dtype=np.float32)
    directions = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sigma = np.array([1.0], dtype=np.float32)
    color = np.array([[0.2, 0.4, 0.8]], dtype=np.float32)
    renderer = svo.VolumeRenderer(tree, background_color=(0.01, 0.02, 0.03))

    actual = renderer(origins, directions, sigma, color)
    expected = svo.render_volume(tree, origins, directions, sigma, color, background_color=(0.01, 0.02, 0.03))

    for actual_array, expected_array in zip(actual, expected):
        np.testing.assert_allclose(actual_array, expected_array, atol=1e-6)


def test_render_volume_torch_cuda_matches_cpu_when_available() -> None:
    torch = _torch_cuda()
    coords = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=1)
    origins_np = np.array([[-1.0, 0.25, 0.25], [-1.0, 0.75, 0.75]], dtype=np.float32)
    directions_np = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.0, 2.0], dtype=np.float32)
    color_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    expected = svo.render_volume(tree, origins_np, directions_np, sigma_np, color_np, background_color=(0.01, 0.02, 0.03))

    cuda_tree = tree.to("cuda")
    origins = torch.tensor(origins_np, device="cuda")
    directions = torch.tensor(directions_np, device="cuda")
    sigma = torch.tensor(sigma_np, device="cuda")
    color = torch.tensor(color_np, device="cuda")
    rgb, depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color, background_color=(0.01, 0.02, 0.03))

    assert rgb.device.type == "cuda"
    assert depth.device.type == "cuda"
    assert opacity.device.type == "cuda"
    assert rgb.dtype == torch.float32
    assert tuple(rgb.shape) == (2, 3)
    np.testing.assert_allclose(rgb.cpu().numpy(), expected[0], atol=2e-5)
    np.testing.assert_allclose(depth.cpu().numpy(), expected[1], atol=2e-5)
    np.testing.assert_allclose(opacity.cpu().numpy(), expected[2], atol=2e-5)


def test_render_volume_torch_cuda_intervals_match_direct_when_available() -> None:
    torch = _torch_cuda()
    coords = np.array([[0, 0, 0], [1, 0, 0], [3, 3, 3]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=2)
    cuda_tree = tree.to("cuda")
    origins_np = np.array([[-1.0, 0.125, 0.125], [-1.0, 0.375, 0.375], [2.0, 0.875, 0.875]], dtype=np.float32)
    directions_np = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    color_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    origins = torch.tensor(origins_np, device="cuda")
    directions = torch.tensor(directions_np, device="cuda")
    sigma = torch.tensor(sigma_np, device="cuda")
    color = torch.tensor(color_np, device="cuda")
    direct = svo.render_volume(cuda_tree, origins, directions, sigma, color, render_strategy="direct")
    auto = svo.render_volume(cuda_tree, origins, directions, sigma, color, render_strategy="auto")
    intervals = svo.render_volume(cuda_tree, origins, directions, sigma, color, render_strategy="intervals")

    for actual, expected in zip(auto, direct):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(intervals, direct):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


def test_ray_color_consistency_loss_huber_backward_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.5, 0.5]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    color = torch.tensor([[0.2, 0.8, 0.4]], device="cuda", dtype=torch.float32, requires_grad=True)
    target = torch.tensor([[0.1, 0.6, 0.7]], device="cuda", dtype=torch.float32)

    _rgb, _depth, _opacity, intervals = cuda_tree._render_volume_intervals_torch(
        origins,
        directions,
        sigma,
        color.detach(),
        0.0,
        float("inf"),
        (0.0, 0.0, 0.0),
        1.0e-4,
        False,
        True,
    )
    loss = svo.ray_color_consistency_loss(intervals, color, target, huber_delta=0.2)
    loss.backward()

    residual = color.detach() - target
    abs_residual = residual.abs()
    delta = torch.tensor(0.2, device="cuda")
    expected_loss = torch.where(
        abs_residual <= delta,
        0.5 * residual.square(),
        delta * (abs_residual - 0.5 * delta),
    ).sum()
    expected_grad = torch.where(abs_residual <= delta, residual, delta * residual.sign())
    torch.testing.assert_close(loss, expected_loss.squeeze(), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(color.grad, expected_grad, atol=2e-5, rtol=1e-5)


def test_ray_color_consistency_loss_uses_opacity_weights_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
        max_depth=1,
        root_bounds=np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], dtype=np.float32),
    )
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([0.25, 2.0], device="cuda", dtype=torch.float32)
    color = torch.tensor(
        [[0.2, 0.0, 0.0], [0.8, 0.0, 0.0]],
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.zeros((1, 3), device="cuda", dtype=torch.float32)

    _rgb, _depth, _opacity, intervals = cuda_tree._render_volume_intervals_torch(
        origins,
        directions,
        sigma,
        color.detach(),
        0.0,
        float("inf"),
        (0.0, 0.0, 0.0),
        1.0e-4,
        False,
        True,
    )
    loss = svo.ray_color_consistency_loss(intervals, color, target, loss="l2")
    loss.backward()

    alpha = 1.0 - torch.exp(-sigma)
    transmittance = torch.stack((torch.ones_like(alpha[0]), 1.0 - alpha[0]))
    weights = transmittance * alpha
    expected_loss = (weights * color.detach().square().sum(dim=-1)).sum() / weights.sum()
    expected_grad = 2.0 * weights[:, None] * color.detach() / weights.sum()
    torch.testing.assert_close(loss, expected_loss, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(color.grad, expected_grad, atol=2e-5, rtol=1e-5)


def test_ray_color_consistency_loss_rejects_invalid_loss_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.5, 0.5]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    color = torch.tensor([[0.2, 0.8, 0.4]], device="cuda", dtype=torch.float32)
    target = torch.tensor([[0.1, 0.6, 0.7]], device="cuda", dtype=torch.float32)
    _rgb, _depth, _opacity, intervals = cuda_tree._render_volume_intervals_torch(
        origins, directions, sigma, color, 0.0, float("inf"), (0.0, 0.0, 0.0), 1.0e-4, False, True
    )

    with pytest.raises(ValueError, match="ray color loss"):
        svo.ray_color_consistency_loss(intervals, color, target, loss="bad")


def test_render_volume_torch_cuda_wide4_matches_cpu_when_available() -> None:
    torch = _torch_cuda()
    coords = np.array([[0, 0, 0], [4, 4, 4], [15, 15, 15]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=4, branching="wide4")
    origins_np = np.array(
        [[-1.0, 0.03125, 0.03125], [-1.0, 0.28125, 0.28125], [2.0, 0.96875, 0.96875]],
        dtype=np.float32,
    )
    directions_np = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    color_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    expected = svo.render_volume(tree, origins_np, directions_np, sigma_np, color_np)

    cuda_tree = tree.to("cuda")
    sigma = torch.tensor(sigma_np, device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor(color_np, device="cuda", dtype=torch.float32, requires_grad=True)
    rgb, depth, opacity = svo.render_volume(
        cuda_tree,
        torch.tensor(origins_np, device="cuda"),
        torch.tensor(directions_np, device="cuda"),
        sigma,
        color,
    )
    (rgb.sum() + opacity.sum()).backward()

    assert cuda_tree.branching == "wide4"
    np.testing.assert_allclose(rgb.detach().cpu().numpy(), expected[0], atol=2e-5)
    np.testing.assert_allclose(depth.cpu().numpy(), expected[1], atol=2e-5)
    np.testing.assert_allclose(opacity.detach().cpu().numpy(), expected[2], atol=2e-5)
    assert sigma.grad is not None
    assert color.grad is not None
    assert torch.isfinite(sigma.grad).all()
    assert torch.isfinite(color.grad).all()


def test_render_volume_torch_cuda_wide4_intervals_match_direct_when_available() -> None:
    torch = _torch_cuda()
    coords = np.array([[0, 0, 0], [4, 4, 4], [15, 15, 15]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=4, branching="wide4")
    cuda_tree = tree.to("cuda")
    origins_np = np.array(
        [[-1.0, 0.03125, 0.03125], [-1.0, 0.28125, 0.28125], [2.0, 0.96875, 0.96875]],
        dtype=np.float32,
    )
    directions_np = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    color_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    origins = torch.tensor(origins_np, device="cuda")
    directions = torch.tensor(directions_np, device="cuda")
    sigma = torch.tensor(sigma_np, device="cuda")
    color = torch.tensor(color_np, device="cuda")
    direct = svo.render_volume(cuda_tree, origins, directions, sigma, color)
    intervals = svo.render_volume(cuda_tree, origins, directions, sigma, color, render_strategy="intervals")

    for actual, expected in zip(intervals, direct):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


def test_render_volume_torch_cuda_preserves_image_shape_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=1)
    camera = svo.Camera.look_at(
        origin=[-1.0, 0.25, 0.25],
        target=[0.0, 0.25, 0.25],
        up=[0.0, 1.0, 0.0],
        width=3,
        height=3,
        vertical_fov_y_degrees=45.0,
    )
    origins_np, directions_np = camera.generate_rays()
    sigma_np = np.array([1.0], dtype=np.float32)
    color_np = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    expected = svo.render_volume(tree, origins_np, directions_np, sigma_np, color_np)

    cuda_tree = tree.to("cuda")
    rgb, depth, opacity = svo.render_volume(
        cuda_tree,
        torch.tensor(origins_np, device="cuda"),
        torch.tensor(directions_np, device="cuda"),
        torch.tensor(sigma_np, device="cuda"),
        torch.tensor(color_np, device="cuda"),
    )

    assert tuple(rgb.shape) == (3, 3, 3)
    assert tuple(depth.shape) == (3, 3)
    assert tuple(opacity.shape) == (3, 3)
    np.testing.assert_allclose(rgb.cpu().numpy(), expected[0], atol=2e-5)
    np.testing.assert_allclose(depth.cpu().numpy(), expected[1], atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(opacity.cpu().numpy(), expected[2], atol=2e-5)


def test_render_volume_torch_cuda_backward_matches_single_leaf_analytic_gradient() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.5, 0.5]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor([[0.8, 0.2, 0.1]], device="cuda", dtype=torch.float32, requires_grad=True)

    rgb, depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color)
    loss = rgb.sum() + opacity.sum()
    loss.backward()

    alpha = np.float32(1.0 - np.exp(-2.0))
    expected_sigma = np.float32((1.0 + 0.8 + 0.2 + 0.1) * (1.0 - alpha))
    assert depth.requires_grad is False
    np.testing.assert_allclose(sigma.grad.detach().cpu().numpy(), [expected_sigma], atol=2e-5)
    np.testing.assert_allclose(color.grad.detach().cpu().numpy(), np.full((1, 3), alpha, dtype=np.float32), atol=2e-5)


def test_render_volume_torch_cuda_intervals_backward_matches_direct_when_available() -> None:
    torch = _torch_cuda()
    coords = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
    tree = svo.Octree.from_voxels(coords, max_depth=1)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25], [-1.0, 0.75, 0.75]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma_direct = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color_direct = torch.tensor([[1.0, 0.2, 0.0], [0.0, 1.0, 0.4]], device="cuda", dtype=torch.float32, requires_grad=True)
    sigma_intervals = sigma_direct.detach().clone().requires_grad_(True)
    color_intervals = color_direct.detach().clone().requires_grad_(True)

    rgb, _depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma_direct, color_direct)
    (0.7 * rgb[..., 0].sum() + 0.2 * rgb[..., 1].sum() + 0.4 * opacity.sum()).backward()
    rgb_i, _depth_i, opacity_i = svo.render_volume(
        cuda_tree,
        origins,
        directions,
        sigma_intervals,
        color_intervals,
        render_strategy="intervals",
    )
    (0.7 * rgb_i[..., 0].sum() + 0.2 * rgb_i[..., 1].sum() + 0.4 * opacity_i.sum()).backward()

    torch.testing.assert_close(sigma_intervals.grad, sigma_direct.grad, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(color_intervals.grad, color_direct.grad, atol=2e-5, rtol=1e-5)


def test_render_volume_torch_cuda_backward_finite_difference_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins_np = np.array([[-1.0, 0.5, 0.5]], dtype=np.float32)
    directions_np = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.4], dtype=np.float32)
    color_np = np.array([[0.3, 0.6, 0.9]], dtype=np.float32)

    origins = torch.tensor(origins_np, device="cuda", dtype=torch.float32)
    directions = torch.tensor(directions_np, device="cuda", dtype=torch.float32)
    sigma = torch.tensor(sigma_np, device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor(color_np, device="cuda", dtype=torch.float32, requires_grad=True)
    rgb, _depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color)
    (0.7 * rgb[..., 0].sum() + 0.2 * rgb[..., 1].sum() + 0.4 * opacity.sum()).backward()

    def cpu_loss(candidate_sigma: np.ndarray, candidate_color: np.ndarray) -> float:
        rgb_np, _depth_np, opacity_np = svo.render_volume(tree, origins_np, directions_np, candidate_sigma, candidate_color)
        return float(0.7 * rgb_np[..., 0].sum() + 0.2 * rgb_np[..., 1].sum() + 0.4 * opacity_np.sum())

    eps = np.float32(1.0e-3)
    sigma_plus = sigma_np.copy()
    sigma_minus = sigma_np.copy()
    sigma_plus[0] += eps
    sigma_minus[0] -= eps
    expected_sigma = (cpu_loss(sigma_plus, color_np) - cpu_loss(sigma_minus, color_np)) / float(2.0 * eps)

    color_plus = color_np.copy()
    color_minus = color_np.copy()
    color_plus[0, 1] += eps
    color_minus[0, 1] -= eps
    expected_color_g = (cpu_loss(sigma_np, color_plus) - cpu_loss(sigma_np, color_minus)) / float(2.0 * eps)

    np.testing.assert_allclose(sigma.grad.detach().cpu().numpy()[0], expected_sigma, atol=3e-3, rtol=2e-2)
    np.testing.assert_allclose(color.grad.detach().cpu().numpy()[0, 1], expected_color_g, atol=3e-3, rtol=2e-2)


def test_render_volume_torch_cuda_wide4_backward_finite_difference_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0, branching="wide4")
    cuda_tree = tree.to("cuda")
    origins_np = np.array([[-1.0, 0.5, 0.5]], dtype=np.float32)
    directions_np = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sigma_np = np.array([1.4], dtype=np.float32)
    color_np = np.array([[0.3, 0.6, 0.9]], dtype=np.float32)

    origins = torch.tensor(origins_np, device="cuda", dtype=torch.float32)
    directions = torch.tensor(directions_np, device="cuda", dtype=torch.float32)
    sigma = torch.tensor(sigma_np, device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor(color_np, device="cuda", dtype=torch.float32, requires_grad=True)
    rgb, _depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color)
    (0.7 * rgb[..., 0].sum() + 0.2 * rgb[..., 1].sum() + 0.4 * opacity.sum()).backward()

    def cpu_loss(candidate_sigma: np.ndarray, candidate_color: np.ndarray) -> float:
        rgb_np, _depth_np, opacity_np = svo.render_volume(tree, origins_np, directions_np, candidate_sigma, candidate_color)
        return float(0.7 * rgb_np[..., 0].sum() + 0.2 * rgb_np[..., 1].sum() + 0.4 * opacity_np.sum())

    eps = np.float32(1.0e-3)
    sigma_plus = sigma_np.copy()
    sigma_minus = sigma_np.copy()
    sigma_plus[0] += eps
    sigma_minus[0] -= eps
    expected_sigma = (cpu_loss(sigma_plus, color_np) - cpu_loss(sigma_minus, color_np)) / float(2.0 * eps)

    color_plus = color_np.copy()
    color_minus = color_np.copy()
    color_plus[0, 1] += eps
    color_minus[0, 1] -= eps
    expected_color_g = (cpu_loss(sigma_np, color_plus) - cpu_loss(sigma_np, color_minus)) / float(2.0 * eps)

    np.testing.assert_allclose(sigma.grad.detach().cpu().numpy()[0], expected_sigma, atol=3e-3, rtol=2e-2)
    np.testing.assert_allclose(color.grad.detach().cpu().numpy()[0, 1], expected_color_g, atol=3e-3, rtol=2e-2)


def test_render_volume_depth_is_forward_only_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.5, 0.5]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)

    _rgb, depth, _opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color)

    assert depth.requires_grad is False
    with pytest.raises(RuntimeError, match="does not require grad"):
        depth.sum().backward()


def test_render_volume_torch_cuda_backward_current_stream_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), max_depth=1)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        rgb, _depth, opacity = svo.render_volume(cuda_tree, origins, directions, sigma, color)
        loss = rgb.sum() + opacity.sum()
        loss.backward()

    stream.synchronize()
    assert sigma.grad is not None
    assert color.grad is not None
    assert torch.isfinite(sigma.grad).all()
    assert torch.isfinite(color.grad).all()


def test_render_volume_torch_cuda_intervals_backward_current_stream_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), max_depth=1)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        rgb, _depth, opacity = svo.render_volume(
            cuda_tree,
            origins,
            directions,
            sigma,
            color,
            render_strategy="intervals",
        )
        loss = rgb.sum() + opacity.sum()
        loss.backward()

    stream.synchronize()
    assert sigma.grad is not None
    assert color.grad is not None
    assert torch.isfinite(sigma.grad).all()
    assert torch.isfinite(color.grad).all()


def test_render_volume_torch_cuda_intervals_repeated_backward_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), max_depth=1)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25], [-1.0, 0.75, 0.75]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    color = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)

    for _ in range(2):
        sigma.grad = None
        color.grad = None
        rgb, _depth, opacity = svo.render_volume(
            cuda_tree,
            origins,
            directions,
            sigma,
            color,
            render_strategy="intervals",
        )
        (rgb.sum() + opacity.sum()).backward()
        assert sigma.grad is not None
        assert color.grad is not None
        assert torch.isfinite(sigma.grad).all()
        assert torch.isfinite(color.grad).all()


def test_volume_renderer_torch_cuda_matches_function_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=1)
    camera = svo.Camera.look_at(
        origin=[-1.0, 0.25, 0.25],
        target=[0.0, 0.25, 0.25],
        up=[0.0, 1.0, 0.0],
        width=2,
        height=2,
        vertical_fov_y_degrees=35.0,
    )
    origins_np, directions_np = camera.generate_rays()
    cuda_tree = tree.to("cuda")
    origins = torch.tensor(origins_np, device="cuda", dtype=torch.float32)
    directions = torch.tensor(directions_np, device="cuda", dtype=torch.float32)
    sigma = torch.tensor([1.2], device="cuda", dtype=torch.float32)
    color = torch.tensor([[0.7, 0.2, 0.1]], device="cuda", dtype=torch.float32)
    renderer = svo.VolumeRenderer(
        cuda_tree,
        background_color=(0.01, 0.02, 0.03),
        early_stop_transmittance=2.0e-3,
        render_strategy="intervals",
    )

    assert isinstance(renderer, torch.nn.Module)
    actual = renderer(origins, directions, sigma, color)
    expected = svo.render_volume(
        cuda_tree,
        origins,
        directions,
        sigma,
        color,
        background_color=(0.01, 0.02, 0.03),
        early_stop_transmittance=2.0e-3,
        render_strategy="intervals",
    )

    assert tuple(actual[0].shape) == (2, 2, 3)
    assert tuple(actual[1].shape) == (2, 2)
    assert tuple(actual[2].shape) == (2, 2)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)


def test_volume_renderer_torch_cuda_backward_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), max_depth=1)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.25, 0.25], [-1.0, 0.75, 0.75]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    sigma = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32))
    color = torch.nn.Parameter(torch.tensor([[0.2, 0.4, 0.8], [0.8, 0.4, 0.2]], device="cuda", dtype=torch.float32))
    renderer = svo.VolumeRenderer(cuda_tree, render_strategy="intervals")

    rgb, depth, opacity = renderer(origins, directions, sigma, color)
    loss = rgb.sum() + opacity.sum()
    loss.backward()

    assert depth.requires_grad is False
    assert sigma.grad is not None
    assert color.grad is not None
    assert torch.isfinite(sigma.grad).all()
    assert torch.isfinite(color.grad).all()


def test_volume_renderer_torch_cuda_tiny_optimization_reduces_loss_when_available() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    cuda_tree = tree.to("cuda")
    origins = torch.tensor([[-1.0, 0.5, 0.5]], device="cuda", dtype=torch.float32)
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    renderer = svo.VolumeRenderer(cuda_tree)

    with torch.no_grad():
        target_rgb, _target_depth, target_opacity = renderer(
            origins,
            directions,
            torch.tensor([1.5], device="cuda", dtype=torch.float32),
            torch.tensor([[0.8, 0.25, 0.1]], device="cuda", dtype=torch.float32),
        )

    sigma = torch.nn.Parameter(torch.tensor([0.4], device="cuda", dtype=torch.float32))
    color = torch.nn.Parameter(torch.tensor([[0.1, 0.7, 0.4]], device="cuda", dtype=torch.float32))
    optimizer = torch.optim.Adam([sigma, color], lr=0.05)

    def loss_value() -> torch.Tensor:
        rgb, _depth, opacity = renderer(origins, directions, sigma, color)
        return torch.nn.functional.mse_loss(rgb, target_rgb) + torch.nn.functional.mse_loss(opacity, target_opacity)

    initial_loss = loss_value().detach()
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_value()
        loss.backward()
        optimizer.step()
    final_loss = loss_value().detach()

    assert final_loss < initial_loss * 0.7


@pytest.mark.parametrize("branching", ["octree8", "wide4"])
@pytest.mark.parametrize(("capacity", "used_bounded"), [(3, False), (4, True), (7, True)])
def test_bounded_intervals_capacity(branching, capacity, used_bounded):
    torch = _torch_cuda()
    if branching == "octree8":
        # The forward ray clips a coarse leaf, then visits a fine leaf.
        host = svo.Octree.from_leaf_specs(
            np.array([[0, 0, 0], [8, 0, 0]], dtype=np.int32),
            np.array([2, 4], dtype=np.int32),
            np.array([1, 0], dtype=np.int32),
            max_depth=4,
        )
    else:
        host = svo.Octree.from_voxels(
            np.array([[2, 0, 0], [8, 0, 0]], dtype=np.int32),
            max_depth=4,
            branching="wide4",
        )
    tree = host.to("cuda")
    origins = torch.tensor(
        [[-1.0, 0.03, 0.04], [2.0, 0.03, 0.04], [-1.0, 0.8, 0.8], [-1.0, 0.03, 0.04]], device="cuda",
    )
    directions = torch.tensor(
        [[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device="cuda",
    )
    sigma = torch.tensor([4., 1.], device="cuda")
    color = torch.tensor([[.2, .4, .8], [.8, .5, .2]], device="cuda", requires_grad=True)
    reference = tree._render_volume_intervals_torch(origins, directions, sigma, color, near_plane=1.1)
    actual = tree._render_volume_intervals_torch(
        origins, directions, sigma, color, near_plane=1.1, bounded_interval_capacity=capacity,
    )
    scratch = actual[3]
    assert scratch.used_bounded_emitter is used_bounded
    assert scratch.interval_count == 4
    np.testing.assert_array_equal(scratch.counts_cpu(), [2, 2, 0, 0])
    np.testing.assert_array_equal(scratch.alpha_cpu(), reference[3].alpha_cpu())
    for result, expected in zip(actual[:3], reference[:3]):
        torch.testing.assert_close(result, expected)
    target = torch.full((4, 3), 0.3, device="cuda")
    expected = svo.ray_color_consistency_loss(reference[3], color, target)
    loss = svo.ray_color_consistency_loss(scratch, color, target)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, color)[0], torch.autograd.grad(expected, color)[0])


@pytest.mark.parametrize(("interval_count", "used_bounded"), [(256, True), (257, False)])
def test_bounded_intervals_per_ray_limit(interval_count, used_bounded):
    torch = _torch_cuda()
    coords = np.zeros((interval_count, 3), dtype=np.int32)
    coords[:, 0] = np.arange(interval_count)
    tree = svo.Octree.from_voxels(coords, max_depth=9).to("cuda")
    origins = torch.tensor([[-1., 0.001, 0.001]], device="cuda")
    directions = torch.tensor([[1., 0., 0.]], device="cuda")
    sigma = torch.ones(interval_count, device="cuda")
    color = torch.ones((interval_count, 3), device="cuda")
    *actual, workspace = tree._render_volume_intervals_torch(
        origins, directions, sigma, color, bounded_interval_capacity=512,
    )
    assert workspace.used_bounded_emitter is used_bounded
    assert workspace.interval_count == interval_count
    expected = svo.render_volume(tree, origins, directions, sigma, color, render_strategy="intervals")
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_bounded_intervals_reuses_staging_for_larger_batches():
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0).to("cuda")
    origins = torch.tensor([[-1.0, 0.3, 0.3]], device="cuda").repeat(8194, 1)
    origins[8192, 1] = -1.0
    origins[1:8192:2, 0] = 0.25
    origins[8193, 0] = 0.5
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda").repeat(len(origins), 1)
    directions[8193, 0] = -1.0
    sigma = torch.ones(1, device="cuda")
    color = torch.ones((1, 3), device="cuda")
    *actual, workspace = tree._render_volume_intervals_torch(
        origins, directions, sigma, color, bounded_interval_capacity=8193,
    )
    assert workspace.used_bounded_emitter
    np.testing.assert_array_equal(workspace.counts_cpu(), [1] * 8192 + [0, 1])
    *expected, exact_workspace = tree._render_volume_intervals_torch(origins, directions, sigma, color)
    np.testing.assert_array_equal(workspace.alpha_cpu(), exact_workspace.alpha_cpu())
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_bounded_intervals_zero_capacity_with_only_misses():
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0).to("cuda")
    origins = torch.tensor([[-1., -.3, .3]], device="cuda")
    directions = torch.tensor([[1., 0., 0.]], device="cuda")
    sigma = torch.ones(1, device="cuda")
    color = torch.ones((1, 3), device="cuda")
    *actual, workspace = tree._render_volume_intervals_torch(
        origins, directions, sigma, color, bounded_interval_capacity=0,
    )
    assert workspace.used_bounded_emitter
    assert workspace.interval_count == 0
    expected = svo.render_volume(tree, origins, directions, sigma, color, render_strategy="intervals")
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_bounded_intervals_keeps_overlapping_graphs_on_side_streams():
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), max_depth=1).to("cuda")
    main = torch.cuda.current_stream()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    def render(index, capacity):
        side = streams[index]
        side.wait_stream(main)
        with torch.cuda.stream(side):
            origins = torch.tensor([[-1.0, 0.3, 0.4] if index == 0 else [2.0, 0.3, 0.4]], device="cuda")
            directions = torch.tensor([[1.0 - 2.0 * index, 0.0, 0.0]], device="cuda")
            sigma = torch.tensor([0.8, 2.0], device="cuda", requires_grad=True)
            color = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda", requires_grad=True)
            renderer = svo.VolumeRenderer(tree, render_strategy="intervals", bounded_interval_capacity=capacity)
            rgb, depth, opacity = renderer(origins, directions, sigma, color)
            assert not depth.requires_grad
            return rgb.square().sum() + opacity.square().sum(), (sigma, color)

    for _ in range(2):
        bounded = [render(index, 2) for index in range(2)]
        exact = [render(index, None) for index in range(2)]
        for index in (1, 0):
            with torch.cuda.stream(streams[index]):
                grads = torch.autograd.grad(*bounded[index])
                expected = torch.autograd.grad(*exact[index])
            main.wait_stream(streams[index])
            for result, reference in zip(grads, expected):
                torch.testing.assert_close(result, reference)



@pytest.mark.parametrize("strategy", ["exact", "bounded", "fallback"])
def test_interval_alpha_readback_waits_for_side_stream(strategy):
    torch = _torch_cuda()
    ray_count = 65_536
    leaf_count = 256
    hit_stride = 128
    coords = np.zeros((leaf_count, 3), dtype=np.int32)
    coords[:, 0] = np.arange(leaf_count)
    tree = svo.Octree.from_voxels(coords, max_depth=8).to("cuda")
    origins = torch.tensor([[-1.0, -0.5, 0.003]], device="cuda").repeat(ray_count, 1)
    origins[hit_stride - 1::hit_stride, 1] = 0.002
    directions = torch.tensor([[1.0, 0.0, 0.0]], device="cuda").repeat(ray_count, 1)
    densities = np.linspace(0.1, 2.0, leaf_count, dtype=np.float32)
    sigma = torch.tensor(densities, device="cuda")
    color = torch.ones((leaf_count, 3), device="cuda")
    hit_count = ray_count // hit_stride
    capacity = {"exact": None, "bounded": hit_count * leaf_count, "fallback": 1}[strategy]

    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        *_, workspace = tree._render_volume_intervals_torch(
            origins, directions, sigma, color, bounded_interval_capacity=capacity,
        )
    assert workspace.used_bounded_emitter is (strategy == "bounded")
    actual = workspace.alpha_cpu().reshape(hit_count, leaf_count)
    expected = np.broadcast_to(1.0 - np.exp(-densities / leaf_count), actual.shape)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)


def test_bounded_interval_capacity_validates_strategy_and_range():
    with pytest.raises(ValueError, match="requires render_strategy"):
        svo.render_volume(None, None, None, None, None, bounded_interval_capacity=0)
    for capacity in (-1, 2**32):
        with pytest.raises(ValueError, match="must be in the range"):
            svo.render_volume(
                None, None, None, None, None, render_strategy="intervals", bounded_interval_capacity=capacity,
            )
    with pytest.raises(TypeError):
        svo.render_volume(None, None, None, None, None, render_strategy="intervals", bounded_interval_capacity=1.5)
