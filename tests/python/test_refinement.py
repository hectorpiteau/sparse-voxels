from __future__ import annotations

import numpy as np
import pytest

import svo


def test_from_leaf_specs_builds_variable_depth_tree() -> None:
    coord_min = np.array([[0, 0, 0], [4, 4, 4]], dtype=np.int32)
    depths = np.array([1, 3], dtype=np.int32)
    payload_indices = np.array([0, 1], dtype=np.int32)

    tree = svo.Octree.from_leaf_specs(coord_min, depths, payload_indices, max_depth=3)

    assert tree.num_leaves == 2
    specs = tree.leaf_specs
    np.testing.assert_array_equal(specs[1], depths)
    assert tree.query(np.array([[0.1, 0.1, 0.1], [0.56, 0.56, 0.56]], dtype=np.float32)).tolist() == [0, 1]


def test_full_grid_initializes_coarse_leaves() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)

    assert tree.max_depth == 3
    assert tree.num_leaves == 8
    _coord_min, depths, payload_indices = tree.leaf_specs
    np.testing.assert_array_equal(depths, np.full(8, 1, dtype=np.int32))
    np.testing.assert_array_equal(payload_indices, np.arange(8, dtype=np.int32))


def test_full_grid_rejects_root_leaf_with_deeper_split_budget() -> None:
    with pytest.raises(ValueError, match="leaf_depth=0"):
        svo.Octree.full_grid(max_depth=3, leaf_depth=0)


def test_refine_octree_splits_and_copies_payloads() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.zeros(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)
    sigma[0] = 2.0
    color[0] = [1.0, 0.5, 0.25]

    result = svo.refine_octree(
        tree,
        sigma,
        color,
        split_threshold=1.0,
        prune_threshold=-1.0,
        max_leaf_growth=2.0,
    )

    assert result.tree.num_leaves == 15
    assert result.stats["split_leaves"] == 1
    split_rows = result.new_from_old_leaf == 0
    assert split_rows.sum() == 8
    np.testing.assert_allclose(result.sigma[split_rows], np.full(8, 2.0, dtype=np.float32))
    np.testing.assert_allclose(result.color[split_rows], np.tile(color[0], (8, 1)))


def test_refine_octree_prunes_low_density_leaves() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.zeros(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)

    result = svo.refine_octree(
        tree,
        sigma,
        color,
        split_threshold=1.0,
        prune_threshold=0.1,
        min_depth=1,
    )

    assert result.tree.num_leaves == 0
    assert result.sigma.shape == (0,)
    assert result.color.shape == (0, 3)
    assert np.all(result.old_to_new_leaf == -1)


def test_refine_octree_merges_sibling_groups() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=2)
    sigma = np.full(tree.num_leaves, 0.25, dtype=np.float32)
    color = np.ones((tree.num_leaves, 3), dtype=np.float32)

    result = svo.refine_octree(
        tree,
        sigma,
        color,
        split_threshold=1.0,
        prune_threshold=-1.0,
        merge_threshold=0.5,
        min_depth=1,
    )

    assert result.tree.num_leaves == 8
    assert result.stats["merged_groups"] == 8
    np.testing.assert_allclose(result.sigma, np.full(8, 0.25, dtype=np.float32))


def test_refine_octree_rejects_excessive_growth() -> None:
    tree = svo.Octree.full_grid(max_depth=4, leaf_depth=2)
    sigma = np.ones(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="max_leaf_growth"):
        svo.refine_octree(
            tree,
            sigma,
            color,
            split_threshold=0.5,
            prune_threshold=-1.0,
            max_leaf_growth=2.0,
        )


def test_refine_octree_ranked_growth_selects_highest_scores() -> None:
    tree = svo.Octree.full_grid(max_depth=4, leaf_depth=2)
    sigma = np.arange(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)

    result = svo.refine_octree(
        tree,
        sigma,
        color,
        split_threshold=0.5,
        prune_threshold=-1.0,
        leaf_scores=sigma,
        max_leaf_growth=2.0,
        growth_policy="ranked",
    )

    assert result.tree.num_leaves == 127
    assert result.stats["split_candidates"] == 63
    assert result.stats["split_leaves"] == 9
    assert result.stats["deferred_split_leaves"] == 54
    split_sources, child_counts = np.unique(result.new_from_old_leaf, return_counts=True)
    np.testing.assert_array_equal(split_sources[child_counts == 8], np.arange(55, 64, dtype=np.int32))


def test_refine_octree_rejects_invalid_growth_policy() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.zeros(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="growth_policy"):
        svo.refine_octree(
            tree,
            sigma,
            color,
            split_threshold=1.0,
            prune_threshold=0.0,
            growth_policy="invalid",
        )


def test_refine_octree_can_refine_repeatedly_after_canonical_reorder() -> None:
    tree = svo.Octree.full_grid(max_depth=4, leaf_depth=2)
    sigma = np.ones(tree.num_leaves, dtype=np.float32)
    color = np.zeros((tree.num_leaves, 3), dtype=np.float32)

    first = svo.refine_octree(
        tree,
        sigma,
        color,
        split_threshold=0.5,
        prune_threshold=-1.0,
        max_leaf_growth=8.0,
    )

    np.testing.assert_array_equal(first.tree.leaf_payload_indices, np.arange(first.tree.num_leaves, dtype=np.int32))

    second = svo.refine_octree(
        first.tree,
        first.sigma,
        first.color,
        split_threshold=10.0,
        prune_threshold=-1.0,
        max_leaf_growth=8.0,
    )

    np.testing.assert_array_equal(second.tree.leaf_payload_indices, np.arange(second.tree.num_leaves, dtype=np.int32))


def test_refine_octree_rejects_wide4() -> None:
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=2, branching="wide4")
    sigma = np.ones(tree.num_leaves, dtype=np.float32)
    color = np.ones((tree.num_leaves, 3), dtype=np.float32)

    with pytest.raises(NotImplementedError, match="octree8"):
        svo.refine_octree(tree, sigma, color, split_threshold=1.0, prune_threshold=0.0)


def test_refine_octree_torch_cuda_remaps_payloads_on_cuda() -> None:
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("CUDA extension and CUDA Torch are required")

    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    cuda_tree = tree.to("cuda")
    sigma = torch.zeros(tree.num_leaves, device="cuda")
    color = torch.zeros(tree.num_leaves, 3, device="cuda")
    sigma[0] = 2.0
    color[0] = torch.tensor([1.0, 0.5, 0.25], device="cuda")

    result = svo.refine_octree(
        cuda_tree,
        sigma,
        color,
        split_threshold=1.0,
        prune_threshold=-1.0,
        max_leaf_growth=2.0,
    )

    assert result.cuda_tree is not None
    assert result.cuda_tree.device == "cuda"
    assert result.sigma.is_cuda
    assert result.color.is_cuda
    split_rows = torch.as_tensor(result.new_from_old_leaf == 0, device="cuda")
    assert int(split_rows.sum().item()) == 8
    torch.testing.assert_close(result.sigma[split_rows], torch.full((8,), 2.0, device="cuda"))
    torch.testing.assert_close(
        result.color[split_rows],
        torch.tensor([[1.0, 0.5, 0.25]], device="cuda").expand(8, 3),
    )


def test_split_priority_preserves_density_eligibility_and_pruning() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.array([4, 3, 2, 1, 0, 0, 0, 0], dtype=np.float32)
    color = np.zeros((8, 3), dtype=np.float32)
    options = dict(split_threshold=1.0, prune_threshold=0.0, growth_policy="ranked", max_leaf_growth=4.0)

    default = svo.refine_octree(tree, sigma, color, max_leaves=11, **options)
    explicit_density = svo.refine_octree(tree, sigma, color, leaf_scores=sigma, max_leaves=11, **options)
    residual = svo.refine_octree(
        tree, sigma, color,
        split_priority=np.array([0, 1, 2, 2, 100, 100, 100, 100], dtype=np.float32),
        max_leaves=11, **options,
    )

    np.testing.assert_array_equal(default.new_from_old_leaf, explicit_density.new_from_old_leaf)
    for result, expected_parent in [(default, 0), (residual, 2)]:
        assert result.stats["new_leaves"] == 11
        assert result.stats["split_candidates"] == 4
        assert result.stats["deferred_split_leaves"] == 3
        assert result.stats["pruned_leaves"] == 4
        leaves, counts = np.unique(result.new_from_old_leaf, return_counts=True)
        assert leaves[counts == 8].tolist() == [expected_parent]


def test_absolute_leaf_budget_obeys_remaining_headroom_and_relative_limit() -> None:
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.ones(8, dtype=np.float32)
    color = np.zeros((8, 3), dtype=np.float32)
    options = dict(split_threshold=0.5, prune_threshold=-1.0, growth_policy="ranked")

    assert svo.refine_octree(tree, sigma, color, max_leaves=14, **options).tree.num_leaves == 8
    assert svo.refine_octree(tree, sigma, color, max_leaves=100, **options).tree.num_leaves == 15
    with pytest.raises(ValueError, match="max_leaves"):
        svo.refine_octree(tree, sigma, color, max_leaves=7, **options)
    with pytest.raises(ValueError, match="max_leaves"):
        svo.refine_octree(tree, sigma, color, max_leaves=0, **options)


def test_residual_priority_attributes_local_error_through_visible_segments() -> None:
    from svo.refinement import render_with_residual_priority

    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("CUDA extension and CUDA Torch are required")

    # Rays encounter leaves 0 and 4 through their full width. The other axis-aligned
    # hit crosses leaf 1 with zero density and leaf 5 with twice the density of leaf 0.
    tree = svo.Octree.full_grid(max_depth=2, leaf_depth=1).to("cuda")
    origins = torch.tensor(
        [[0.25, 0.25, -1], [0.25, 0.25, -1], [0.75, 0.25, -1], [1.25, 0.25, -1]],
        device="cuda",
    )
    directions = torch.tensor([[0.0, 0.0, 1.0]] * 4, device="cuda")
    sigma = (2 * np.log(2) * torch.tensor([1, 0, 0, 0, 1, 2, 0, 0], device="cuda")).requires_grad_()
    color = torch.zeros((8, 3), device="cuda", requires_grad=True)
    target = torch.tensor([[0.25, 0.25, 0.75], [0.75] * 3, [0.0] * 3, [0.0] * 3], device="cuda")
    options = dict(background_color=(1.0, 1.0, 1.0), early_stop_transmittance=0.0)
    expected = svo.render_volume(tree, origins, directions, sigma, color, render_strategy="intervals", **options)
    pred, scores = render_with_residual_priority(tree, origins, directions, sigma, color, target, **options)

    torch.testing.assert_close(pred, expected[0])
    torch.testing.assert_close(
        scores,
        torch.tensor([1 / 6, 0, 0, 0, 1 / 12, 0.046875, 0, 0], device="cuda"),
    )
    assert not scores.requires_grad
    # Leaf 0's accumulated residual outweighs leaf 5's higher density, and
    # the equally dense leaf behind leaf 0 gets half the visibility weight.
    split_options = dict(split_threshold=0.1, prune_threshold=-1.0, max_leaves=15, growth_policy="ranked")
    result = svo.refine_octree(
        tree, sigma, color, split_priority=scores, **split_options,
    )
    density = svo.refine_octree(tree, sigma, color, **split_options)
    assert int(np.count_nonzero(result.new_from_old_leaf == 0)) == 8
    assert int(np.count_nonzero(result.new_from_old_leaf == 4)) == 1
    assert int(np.count_nonzero(density.new_from_old_leaf == 5)) == 8

    # Scoring leaves the normal differentiable training result intact.
    gradient = torch.autograd.grad(pred.square().mean(), (sigma, color))
    reference_gradient = torch.autograd.grad(expected[0].square().mean(), (sigma, color))
    for actual, reference in zip(gradient, reference_gradient, strict=True):
        torch.testing.assert_close(actual, reference)

    early_options = {**options, "early_stop_transmittance": 0.6}
    _, early_scores = render_with_residual_priority(
        tree, origins, directions, sigma, color, target, **early_options
    )
    expected_early = torch.tensor([0.0625, 0, 0, 0, 0, 0.046875, 0, 0], device="cuda")
    torch.testing.assert_close(early_scores, expected_early)

    empty_pred, empty_scores = render_with_residual_priority(
        tree, origins[:0], directions[:0], sigma, color, target[:0], **options
    )
    assert empty_pred.shape == (0, 3)
    torch.testing.assert_close(empty_scores, torch.zeros_like(scores))
    with pytest.raises(ValueError, match="target"):
        render_with_residual_priority(tree, origins, directions, sigma, color, target[:1], **options)

    shared_tree = svo.Octree.from_leaf_specs(
        np.array([[0, 0, 0], [0, 0, 2]], dtype=np.int32),
        np.ones(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
        max_depth=2,
    ).to("cuda")
    with pytest.raises(ValueError, match="identity"):
        render_with_residual_priority(
            shared_tree, origins, directions, sigma[:1], color[:1], target, **options
        )
