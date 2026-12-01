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


def mixed_refinement_inputs():
    """Two merge groups, one prune, and stable split ties at mixed depths."""
    coarse, _, _ = svo.Octree.full_grid(max_depth=4, leaf_depth=1).leaf_specs
    offsets, _, _ = svo.Octree.full_grid(max_depth=1, leaf_depth=1).leaf_specs
    coords = np.concatenate([coarse[3:], (coarse[:3, None] + offsets * 4).reshape(-1, 3)])
    depths = np.array([1] * 5 + [2] * 24, dtype=np.int32)
    provisional = svo.Octree.from_leaf_specs(coords, depths, np.arange(len(coords)), max_depth=4)
    coords, depths, _ = provisional.leaf_specs
    tree = svo.Octree.from_leaf_specs(coords, depths, np.arange(len(coords)), max_depth=4)
    octants = (coords // 8) @ np.array([1, 2, 4])
    scores = np.full(len(coords), 0.45, dtype=np.float32)
    scores[octants == 0] = np.linspace(0.1, 0.3, 8, dtype=np.float32)
    scores[octants == 1] = 0.9
    scores[octants == 2] = -0.25
    scores[octants == 3] = -0.75
    sigma = np.linspace(0.1, 1.0, len(coords), dtype=np.float32)
    color = np.stack((sigma, 1.0 - sigma, sigma**2), axis=1)
    options = dict(split_threshold=0.8, prune_threshold=-0.5, merge_threshold=0.35,
                   max_leaf_growth=1.2, growth_policy="ranked", min_depth=1)
    return tree, sigma, color, scores, options


@pytest.mark.parametrize("variant", ["competing", "overlap", "incomplete_group", "noop", "pruned", "empty", "root"])
def test_tensor_compaction_matches_cpu_plan(variant) -> None:
    torch = pytest.importorskip("torch")
    from svo.refinement import _build_refined_specs, _compact_active_cells

    tree, sigma, _, scores, options = mixed_refinement_inputs()
    if variant == "overlap":
        options.update(merge_threshold=1.0)
    elif variant == "incomplete_group":
        scores[np.flatnonzero(scores == -0.25)[0]] = -0.75
    elif variant == "noop":
        options.update(split_threshold=2.0, prune_threshold=-1.0, merge_threshold=None)
    elif variant in ("pruned", "empty"):
        options.update(split_threshold=2.0, prune_threshold=1.0, merge_threshold=1.1)
        if variant == "empty":
            tree = svo.Octree.from_leaf_specs(
                np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32), max_depth=4,
            )
            scores = scores[:0]
    elif variant == "root":
        tree = svo.Octree.full_grid(max_depth=0, leaf_depth=0)
        scores = sigma[:1]
        options.update(min_depth=0)
    options.update(max_depth=tree.max_depth)
    coords, depths, _ = tree.leaf_specs
    expected_coords, expected_depths, _, expected_old, expected_source, expected_merges, expected_stats = (
        _build_refined_specs(tree, scores, **options)
    )
    specs, old, source, groups, stats = _compact_active_cells(
        torch.from_numpy(coords), torch.from_numpy(depths), torch.from_numpy(scores),
        tree_depth=tree.max_depth, **options,
    )
    np.testing.assert_array_equal(specs[:, :3], expected_coords)
    np.testing.assert_array_equal(specs[:, 3], expected_depths)
    np.testing.assert_array_equal(old, expected_old)
    np.testing.assert_array_equal(source, expected_source)
    assert {int(old[group[0]]): group.tolist() for group in groups} == expected_merges
    assert stats == expected_stats
    if variant == "competing":
        assert stats == {
            "old_leaves": 29, "new_leaves": 21, "split_candidates": 8, "split_leaves": 1,
            "deferred_split_leaves": 7, "pruned_leaves": 1, "merged_groups": 2,
        }
        assert np.flatnonzero(np.bincount(expected_source, minlength=29) == 8).tolist() == [
            int(np.flatnonzero(scores == 0.9)[0])
        ]


def test_gpu_refinement_matches_cpu_and_cuda_reference() -> None:
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("CUDA extension and CUDA Torch are required")

    tree, sigma, color, scores, options = mixed_refinement_inputs()
    expected = svo.refine_octree(tree, sigma, color, leaf_scores=scores, **options)
    cuda_tree = tree.to("cuda")
    cuda_sigma = torch.as_tensor(sigma, device="cuda").requires_grad_()
    cuda_color = torch.as_tensor(color, device="cuda").requires_grad_()
    cuda_scores = torch.as_tensor(scores, device="cuda")
    reference = svo.refine_octree(cuda_tree, cuda_sigma, cuda_color, leaf_scores=cuda_scores, **options)
    result = svo.refine_octree(cuda_tree, cuda_sigma, cuda_color, leaf_scores=cuda_scores,
                               backend="gpu", **options)
    assert result.stats == reference.stats == expected.stats
    for actual_spec, expected_spec in zip(result.cuda_tree.leaf_specs, expected.tree.leaf_specs, strict=True):
        np.testing.assert_array_equal(actual_spec, expected_spec)
    np.testing.assert_array_equal(result.old_to_new_leaf, expected.old_to_new_leaf)
    np.testing.assert_array_equal(result.new_from_old_leaf, expected.new_from_old_leaf)
    np.testing.assert_allclose(result.sigma.cpu(), expected.sigma, rtol=1e-6)
    np.testing.assert_allclose(result.color.cpu(), expected.color, rtol=1e-6)
    torch.testing.assert_close(result.sigma, reference.sigma, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(result.color, reference.color, rtol=1e-6, atol=1e-7)
    assert not result.sigma.requires_grad and not result.color.requires_grad

    # Split and untouched rows are copies. Both positive weights and the equal-volume fallback are present.
    merged = np.bincount(result.old_to_new_leaf[result.old_to_new_leaf >= 0], minlength=result.tree.num_leaves) == 8
    copied = torch.as_tensor(~merged, device="cuda")
    assert merged.sum() == 2
    torch.testing.assert_close(result.sigma[copied], reference.sigma[copied], rtol=0, atol=0)
    torch.testing.assert_close(result.color[copied], reference.color[copied], rtol=0, atol=0)

    with pytest.raises(ValueError, match="max_leaf_growth"):
        svo.refine_octree(cuda_tree, cuda_sigma, cuda_color, leaf_scores=cuda_scores,
                           backend="gpu", **(options | {"growth_policy": "error"}))


@pytest.mark.parametrize("backend", ["reference", "gpu"])
def test_refinement_rejects_remapped_payload_rows(backend) -> None:
    tree = svo.Octree.from_leaf_specs(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32), np.ones(2, dtype=np.int32),
        np.array([1, 0], dtype=np.int32), max_depth=1,
    )
    with pytest.raises(ValueError, match="identity leaf_payload_indices"):
        svo.refine_octree(tree, np.zeros(2), np.zeros((2, 3)), split_threshold=1.0,
                          prune_threshold=0.0, backend=backend)


@pytest.mark.parametrize("prune_threshold", [-1.0, 0.1])
def test_gpu_refinement_cuda_noop_and_all_pruned(prune_threshold) -> None:
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("CUDA extension and CUDA Torch are required")
    tree = svo.Octree.full_grid(max_depth=3, leaf_depth=1)
    sigma = np.zeros(tree.num_leaves, dtype=np.float32)
    color = np.arange(tree.num_leaves * 3, dtype=np.float32).reshape(-1, 3)
    options = dict(split_threshold=1.0, prune_threshold=prune_threshold)
    expected = svo.refine_octree(tree, sigma, color, **options)
    result = svo.refine_octree(
        tree.to("cuda"), torch.as_tensor(sigma, device="cuda"), torch.as_tensor(color, device="cuda"),
        backend="gpu", **options,
    )
    assert result.stats == expected.stats
    assert result.cuda_tree.num_leaves == expected.tree.num_leaves
    np.testing.assert_array_equal(result.old_to_new_leaf, expected.old_to_new_leaf)
    np.testing.assert_array_equal(result.new_from_old_leaf, expected.new_from_old_leaf)
    np.testing.assert_array_equal(result.sigma.cpu(), expected.sigma)
    np.testing.assert_array_equal(result.color.cpu(), expected.color)
