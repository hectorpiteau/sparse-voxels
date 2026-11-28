from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import svo


def _load_example_module():
    path = Path(__file__).resolve().parents[2] / "examples/python/reconstruct_nerf_octree.py"
    spec = importlib.util.spec_from_file_location("reconstruct_nerf_octree", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_png_roundtrip_and_dataset_loader(tmp_path: Path) -> None:
    module = _load_example_module()
    data_dir = tmp_path / "nerf"
    train_dir = data_dir / "train"
    train_dir.mkdir(parents=True)

    rgb = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )
    module.write_png_rgb(train_dir / "r_0.png", rgb)
    rgba = module.read_png_rgba(train_dir / "r_0.png")
    assert rgba.shape == (2, 2, 4)
    np.testing.assert_allclose(rgba[..., :3], rgb.astype(np.float32) / 255.0)
    np.testing.assert_allclose(rgba[..., 3], np.ones((2, 2), dtype=np.float32))

    transforms = {
        "camera_angle_x": 0.7,
        "frames": [
            {
                "file_path": "./train/r_0",
                "transform_matrix": np.eye(4, dtype=np.float32).tolist(),
            }
        ],
    }
    (data_dir / "transforms_train.json").write_text(json.dumps(transforms), encoding="utf-8")

    dataset = module.load_nerf_dataset(data_dir, "train")
    assert dataset.images.shape == (1, 2, 2, 3)
    assert dataset.origins.shape == (1, 4, 3)
    assert dataset.directions.shape == (1, 4, 3)
    np.testing.assert_allclose(dataset.images[0], rgb.astype(np.float32) / 255.0)


def test_psnr_helper() -> None:
    module = _load_example_module()
    assert module.psnr_from_mse(1.0) == 0.0
    assert module.psnr_from_mse(0.01) == 20.0


def test_make_root_bounds_centers_scene() -> None:
    module = _load_example_module()
    bounds = module.make_root_bounds((0.0, 0.0, 0.0), 3.0)
    np.testing.assert_allclose(
        bounds,
        np.array([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]], dtype=np.float32),
    )


def test_build_native_tv_adjacency_full_grid() -> None:
    module = _load_example_module()
    tree = svo.Octree.full_grid(max_depth=2, leaf_depth=1)

    adjacency = module.make_tv_adjacency(tree)

    assert adjacency.device == "cpu"
    assert adjacency.num_leaves == 8
    assert adjacency.num_edges == 12
    assert adjacency.memory_bytes == 12 * 13


def test_multiview_ray_tile_permutation_handles_partial_tiles_and_duplicates() -> None:
    torch = pytest.importorskip("torch")
    module = _load_example_module()
    grouping = module.RayTileGrouping(torch, width=9, height=5, tile_size=2, device="cpu")
    camera = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0])
    pixel = torch.tensor([44, 8, 36, 31, 12, 0, 3, 18, 12])

    order = grouping.permutation(camera, pixel)
    # Morton tiles (x, y) per camera: (1,0), (0,1), (2,1), (0,2), (4,0).
    assert order.tolist() == [4, 6, 8, 7, 3, 2, 1, 5, 0]
    inverse = module.invert_ray_permutation(torch, order)
    assert torch.equal(camera[order][inverse], camera)
    assert torch.equal(pixel[order][inverse], pixel)
    for size in (0, 1):
        short_order = grouping.permutation(camera[:size], pixel[:size])
        assert module.invert_ray_permutation(torch, short_order).tolist() == list(range(size))
    with pytest.raises(ValueError, match="tile_size"):
        module.RayTileGrouping(torch, width=9, height=5, tile_size=0, device="cpu")


def test_grouped_training_sampler_preserves_random_draws_and_targets() -> None:
    torch = pytest.importorskip("torch")
    module = _load_example_module()
    colors = torch.arange(3 * 7 * 5 * 3).reshape(3, 35, 3).float()
    dataset = module.CudaNerfDataset(
        images=colors,
        origins=colors + 1000,
        directions=colors + 2000,
        foreground_indices=torch.arange(0, 105, 2),
        background_indices=torch.arange(1, 105, 2),
        width=7,
        height=5,
        image_count=3,
        pixels_per_image=35,
    )
    grouping = module.RayTileGrouping(torch, dataset.width, dataset.height, 2, "cpu")

    for seed in (13, 27, 91):
        for foreground_fraction in (0.0, 0.5, 1.0):
            torch.manual_seed(seed)
            camera, pixel = module.sample_training_indices(torch, dataset, 129, "cpu", foreground_fraction)
            inverse = module.invert_ray_permutation(torch, grouping.permutation(camera, pixel))

            if foreground_fraction == 0.0:
                torch.manual_seed(seed)
                assert torch.equal(camera, torch.randint(3, (129,)))
                assert torch.equal(pixel, torch.randint(35, (129,)))

            torch.manual_seed(seed)
            random_rays = module.sample_training_rays(torch, dataset, 129, "cpu", foreground_fraction)
            next_random = torch.rand(4)

            torch.manual_seed(seed)
            grouped_rays = module.sample_training_rays(
                torch, dataset, 129, "cpu", foreground_fraction, grouping=grouping
            )
            assert torch.equal(torch.rand(4), next_random)
            for grouped, random in zip(grouped_rays, random_rays):
                assert torch.equal(grouped.index_select(0, inverse), random)


def test_grouped_torch_render_restores_hits_misses_and_shared_payload_gradients() -> None:
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("CUDA SVO and Torch required")
    module = _load_example_module()
    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int32),
        max_depth=1,
        payload_indices=np.array([0, 0, 1], dtype=np.int32),
    ).to("cuda")
    origins = torch.tensor(
        [
            [-1, 0.25, 0.25],
            [2, 0.25, 0.25],
            [-1, 0.75, 0.25],
            [2, 1.25, 0.25],
            [-1, 0.75, 0.75],
            [2, 0.25, 0.25],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    directions = torch.tensor(
        [[1, 0, 0], [-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0], [-1, 0, 0]],
        device="cuda",
        dtype=torch.float32,
    )
    camera = torch.tensor([0, 1, 0, 1, 0, 1], device="cuda")
    pixel = torch.tensor([0, 0, 6, 10, 14, 0], device="cuda")
    grouping = module.RayTileGrouping(torch, 5, 3, 2, "cuda")
    repeats = torch.arange(6, device="cuda").repeat(43)

    def render_and_differentiate(ray_ids, target, strategy, restore=None):
        sigma = torch.tensor([1.0, 0.7], device="cuda", requires_grad=True)
        color = torch.tensor([[0.2, 0.3, 0.4], [0.8, 0.3, 0.1]], device="cuda", requires_grad=True)
        values = svo.render_volume(
            tree, origins[ray_ids], directions[ray_ids], sigma, color,
            render_strategy=strategy, background_color=(1.0, 1.0, 1.0),
        )
        if restore is not None:
            values = tuple(value.index_select(0, restore) for value in values)
        rgb, depth, opacity = values
        loss = torch.nn.functional.mse_loss(rgb, target) + 0.2 * opacity.mean()
        return values, torch.autograd.grad(loss, (sigma, color))

    for seed in (3, 19, 81):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        samples = repeats[torch.randperm(repeats.numel(), generator=rng, device="cuda")]
        target_by_ray = torch.rand((5, 3), generator=rng, device="cuda")
        # Ray 5 duplicates ray 1, including its metadata and target.
        target = target_by_ray[torch.where(samples == 5, 1, samples)]
        order = grouping.permutation(camera[samples], pixel[samples])
        inverse = module.invert_ray_permutation(torch, order)

        for strategy in ("direct", "intervals"):
            baseline, baseline_grads = render_and_differentiate(samples, target, strategy)
            restored, restored_grads = render_and_differentiate(samples[order], target, strategy, inverse)
            grouped, grouped_grads = render_and_differentiate(samples[order], target[order], strategy)
            for original, remapped, sorted_result in zip(baseline, restored, grouped):
                assert torch.equal(original, remapped)
                assert torch.equal(original, sorted_result.index_select(0, inverse))
            missed = (samples == 3) | (samples == 4)
            assert torch.all(baseline[0][missed] == 1.0)
            assert torch.all(baseline[2][missed] == 0.0)
            assert torch.all(baseline[2][~missed] > 0.0)
            for expected, actual, sorted_grad in zip(baseline_grads, restored_grads, grouped_grads):
                assert torch.all(expected.abs() > 1e-5)
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(sorted_grad, expected, atol=3e-6, rtol=3e-5)
