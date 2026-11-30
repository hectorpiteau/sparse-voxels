"""Regression coverage for CUDA BrickGrid ownership and stackless traversal."""

import numpy as np
import pytest


@pytest.fixture
def torch_cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    return torch


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_packed_round_trip(torch_cuda, directory):
    from svo.brick_grid import BrickGrid

    host = BrickGrid.from_leaf_specs(
        [[0, 0, 0], [16, 0, 0], [18, 0, 0]], [1, 5, 4], [3, 0, 3],
        max_depth=5, directory=directory,
    )
    grid = host.to("cuda")
    from svo import CudaBrickGrid

    assert isinstance(grid, CudaBrickGrid) and grid.device.startswith("cuda:")
    assert grid.directory == directory and grid.num_payload_rows == 4
    assert grid.max_depth == host.max_depth and grid.brick_bits == host.brick_bits
    assert grid.topology_bytes == host.topology_bytes
    assert grid.to(grid.device) is grid
    restored = grid.to("cpu")
    assert restored.device == "cpu" and restored.directory == directory
    np.testing.assert_array_equal(grid.root_bounds, host.root_bounds)
    np.testing.assert_array_equal(restored.root_bounds, host.root_bounds)
    assert restored._buffers.keys() == host._buffers.keys()
    for name, array in restored._buffers.items():
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, host._buffers[name])
    del host, grid
    np.testing.assert_array_equal(restored.query([[0.25, 0, 0], [0.5, 0, 0], [0.75, 0, 0]]), [3, 0, -1])


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_early_stop_and_gradients_on_current_stream(torch_cuda, directory):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    grid = BrickGrid.from_leaf_specs(
        [[0, 0, 0], [16, 1, 1], [18, 0, 0], [20, 0, 0]], [1, 5, 4, 3], [3, 1, 3, 4],
        max_depth=5, directory=directory,
    ).to("cuda")
    stream = torch.cuda.Stream(device=grid.device)
    with torch.cuda.stream(stream):
        origins = torch.tensor([[[-1., 1.5 / 32, 1.5 / 32], [-1., 2., 0.]]], device=grid.device)
        directions = torch.tensor([[[2., 0., 0.], [1., 0., 0.]]], device=grid.device)
        sigma = torch.tensor([0., 8., 0., 2., 8.], device=grid.device, requires_grad=True)
        color = torch.arange(15, dtype=torch.float32, device=grid.device).view(5, 3).div(16).requires_grad_()
        background = (0.2, 0.4, 0.9)
        rgb, depth, opacity = grid.render(
            origins, directions, sigma, color, near=1.25, far=1.9,
            background_color=background, early_stop_transmittance=0.45,
        )
        bg = color.new_tensor(background)
        expected_rgb = color.new_zeros(3)
        expected_depth = 0.0
        trans = 1.0
        for row, start, stop in [(3, 1.25, 1.5), (1, 1.5, 1.53125), (3, 1.5625, 1.625)]:
            thickness = sigma[row] * (stop - start)
            weight = trans * -torch.expm1(-thickness)
            expected_rgb = expected_rgb + weight * color[row]
            expected_depth = expected_depth + weight * ((start + stop) / 2)
            trans = trans * torch.exp(-thickness)
        expected_opacity = 1 - trans
        expected_rgb = expected_rgb + trans * bg

        assert rgb.shape == (1, 2, 3) and depth.shape == opacity.shape == (1, 2)
        assert not depth.requires_grad
        torch.testing.assert_close(rgb[0], torch.stack((expected_rgb, bg)))
        torch.testing.assert_close(depth[0, 0], expected_depth / expected_opacity)
        assert depth[0, 1].isinf()
        torch.testing.assert_close(opacity[0], torch.stack((expected_opacity, trans.new_zeros(()))))
        weights = color.new_tensor([0.3, -0.8, 0.9])
        grads = torch.autograd.grad((rgb * weights).sum() + 0.7 * opacity.sum(), (sigma, color))
        expected_grads = torch.autograd.grad((expected_rgb * weights).sum() + 0.7 * expected_opacity, (sigma, color))
        for actual, expected in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        assert grads[0][4] == 0 and grads[1][4].count_nonzero() == 0


def test_cuda_half_open_planes_and_exact_root_exit(torch_cuda):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    bounds = np.array([[-1., 0.125, -0.25], [0.3, 1.125, 0.75]], np.float32)
    grid = BrickGrid.from_voxels(
        [[0, 0, 0], [0, 1, 0], [1, 1, 0]], max_depth=1,
        root_bounds=bounds, payload_indices=[0, 1, 1],
    ).to("cuda")
    origins = torch.tensor([
        [-2., 0.625, 0.], [-2., 1.125, 0.], [-2., 0.125, 0.], [0.3, 0.625, 0.],
    ], device=grid.device)
    directions = torch.tensor([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.], [-1., 0., 0.]], device=grid.device)
    # The slightly transparent red interval also covers density small enough
    # that subtracting an FP32 exponential from one would round to zero.
    sigma = torch.tensor([1e-8, 1.], device=grid.device)
    color = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=grid.device)
    rgb, depth, opacity = grid.render(origins, directions, sigma, color)
    torch.testing.assert_close(opacity, sigma.new_tensor([-np.expm1(-1.3), 0, -np.expm1(-0.65e-8), -np.expm1(-1.3)]),
                               rtol=1e-6, atol=1e-12)
    torch.testing.assert_close(rgb, opacity[:, None] * color[[1, 0, 0, 1]])
    assert depth[1].isinf()
    torch.testing.assert_close(depth[2], sigma.new_tensor(1.325))


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_empty_grid_and_empty_ray_batches(torch_cuda, directory):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    grid = BrickGrid.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=3, directory=directory).to("cuda")
    sigma = torch.empty(0, device=grid.device, requires_grad=True)
    color = torch.empty((0, 3), device=grid.device, requires_grad=True)
    origins = torch.tensor([[-1., 0.25, 0.25]], device=grid.device)
    directions = torch.tensor([[1., 0., 0.]], device=grid.device)
    background = (0.1, 0.2, 0.3)
    rgb, depth, opacity = grid.render(origins, directions, sigma, color, background_color=background)
    torch.testing.assert_close(rgb, rgb.new_tensor([background]))
    assert depth.isinf().all() and opacity.eq(0).all()
    for shape in [(0, 3), (2, 0, 3)]:
        rays = origins.new_empty(shape)
        rgb, depth, opacity = grid.render(rays, rays, sigma, color)
        assert rgb.shape == shape and depth.shape == opacity.shape == shape[:-1]
        grad_sigma, grad_color = torch.autograd.grad(rgb.sum() + opacity.sum(), (sigma, color))
        assert grad_sigma.shape == (0,) and grad_color.shape == (0, 3)


def test_cuda_stationary_point_just_below_rounded_face(torch_cuda):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    bounds = np.array([[0., 0.1, 0.], [1., 0.6, 1.]], dtype=np.float32)
    host = BrickGrid.from_voxels([[0, 0, 0], [0, 1, 0]], max_depth=1, root_bounds=bounds)
    point = np.array([0.25, 0.35, 0.25], dtype=np.float32)
    assert host.query(point).item() == 0
    grid = host.to("cuda")
    origins = torch.tensor(point[None, :], device=grid.device)
    directions = torch.tensor([[1., 0., 0.]], device=grid.device)
    sigma = torch.ones(2, device=grid.device)
    color = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=grid.device)
    rgb, _, opacity = grid.render(origins, directions, sigma, color)
    torch.testing.assert_close(opacity, -torch.expm1(-sigma[:1] / 4))
    torch.testing.assert_close(rgb, opacity[:, None] * color[:1])


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_shallow_ray_stays_below_nonrepresentable_face(torch_cuda, directory):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    host = BrickGrid.from_voxels(
        [[0, 0, 0], [0, 1, 0]], max_depth=1, directory=directory,
        root_bounds=((0, 0.1, 0), (2, 0.6, 1)),
    )
    start_y = np.float32(0.35)
    slope = np.float32(2e-6)
    # Clip the ray before it reaches the exact dyadic Y face.
    end = 0.004
    assert host.query([[0.25, float(start_y) + end * float(slope), 0.25]]).item() == 0
    grid = host.to("cuda")
    origins = torch.tensor([[0.25, start_y, 0.25]], device=grid.device)
    directions = origins.new_tensor([[1, slope, 0]])
    sigma = origins.new_tensor([250, 250])
    color = origins.new_tensor([[1, 0, 0], [0, 1, 0]])
    rgb, _, opacity = grid.render(origins, directions, sigma, color, far=end)
    torch.testing.assert_close(opacity, sigma.new_tensor([-np.expm1(-1)]))
    torch.testing.assert_close(rgb, opacity[:, None] * color[:1])


@pytest.mark.parametrize("directory", ["direct", "hash"])
@pytest.mark.parametrize("densities", [(0.008, 0.01), (0.04, 0.02)])
def test_cuda_density_gradient_preserves_faint_background(torch_cuda, directory, densities):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    grid = BrickGrid.from_voxels(
        [[0, 0, 0], [1, 0, 0]], max_depth=1, directory=directory,
        root_bounds=((0, 0, 0), (2000, 1, 1)),
    ).to("cuda")
    origins = torch.tensor([[0., 0.25, 0.25]], device=grid.device)
    directions = origins.new_tensor([[1, 0, 0]])
    sigma = origins.new_tensor(densities).requires_grad_()
    color = origins.new_tensor([[1, 0, 0], [0, 0, 0]])
    rgb, _, _ = grid.render(
        origins, directions, sigma, color,
        background_color=(1, 0, 0), early_stop_transmittance=0,
    )
    (grad_sigma,) = torch.autograd.grad(rgb[0, 0], (sigma,))
    expected = -1000 * torch.exp(-1000 * sigma.detach().double().sum())
    torch.testing.assert_close(grad_sigma[1].double(), expected, rtol=1e-5, atol=0)


def test_cuda_crosses_faces_with_collapsed_fp32_times(torch_cuda):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    grid = BrickGrid.from_leaf_specs(
        [[512, 0, 0], [0, 512, 0]], [1, 1], [0, 1], max_depth=10, directory="hash",
    ).to("cuda")
    origins = torch.tensor([[-1048576., 0.25, 0.25], [1048576., 0.75, 0.25]], device=grid.device)
    directions = torch.tensor([[1., 0., 0.], [-1., 0., 0.]], device=grid.device)
    sigma = torch.ones(2, device=grid.device, requires_grad=True)
    color = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=grid.device)
    rgb, _, opacity = grid.render(origins, directions, sigma, color)
    torch.testing.assert_close(opacity, -torch.expm1(-sigma / 2))
    torch.testing.assert_close(rgb, opacity[:, None] * color)
    grad_sigma, = torch.autograd.grad(opacity.sum(), (sigma,))
    torch.testing.assert_close(grad_sigma, 0.5 * torch.exp(-sigma / 2))


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_preserves_positive_grazing_intervals(torch_cuda, directory):
    from svo.brick_grid import BrickGrid

    torch = torch_cuda
    grid = BrickGrid.from_leaf_specs(
        [[256, 256, 256]], [7], max_depth=9,
        root_bounds=((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5)), directory=directory,
    ).to("cuda")
    # The cell starts at x=y=0. The first two rays skim its corner in
    # opposite directions along x+y=offset. The last two touch the corner.
    offset = 2 ** -17
    z = 3 / 256
    origins = torch.tensor([
        [-1, 1 + offset, z], [1, -1 + offset, z], [-1, 1, z], [1, -1, z],
    ], dtype=torch.float32, device=grid.device)
    directions = origins.new_tensor([[1, -1, 0], [-1, 1, 0], [1, -1, 0], [-1, 1, 0]])
    density = 0.002
    sigma = origins.new_tensor([density])
    color = origins.new_tensor([[0.25, 0.5, 1]])
    _, depth, opacity = grid.render(origins, directions, sigma, color)

    direction_length = np.sqrt(2.0)
    enter = depth.new_tensor([1, 1 - offset]) * direction_length
    exit = depth.new_tensor([1 + offset, 1]) * direction_length
    assert ((enter < depth[:2]) & (depth[:2] < exit)).all()
    torch.testing.assert_close(depth[:2], (enter + exit) * 0.5, rtol=0, atol=4e-7)
    alpha = -np.expm1(-density * offset * direction_length)
    assert (opacity[:2] > 0).all()
    # A few FP32 ulps of entry/exit error are material over this ~1e-5 chord.
    torch.testing.assert_close(opacity[:2], torch.full_like(opacity[:2], alpha), rtol=0.03, atol=0)
    assert torch.isposinf(depth[2:]).all()
    assert opacity[2:].eq(0).all()
