"""Adaptive octree rebuild/refinement helpers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RefinementResult:
    tree: Any
    cuda_tree: Any | None
    sigma: Any
    color: Any
    old_to_new_leaf: np.ndarray
    new_from_old_leaf: np.ndarray
    stats: dict[str, int]


def _is_torch_tensor(value: Any) -> bool:
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return torch.is_tensor(value)


def _validate_identity_payloads(tree: Any) -> np.ndarray:
    payload_indices = np.asarray(tree.leaf_payload_indices, dtype=np.int64)
    expected = np.arange(payload_indices.shape[0], dtype=np.int64)
    if not np.array_equal(payload_indices, expected):
        raise ValueError("adaptive refinement requires one payload row per leaf and identity leaf_payload_indices")
    return payload_indices


def _leaf_scores_cpu(tree: Any, sigma: Any, leaf_scores: Any | None) -> np.ndarray:
    num_leaves = int(tree.num_leaves)
    if leaf_scores is not None:
        if _is_torch_tensor(leaf_scores):
            values = leaf_scores.detach().to("cpu").numpy()
        else:
            values = np.asarray(leaf_scores)
    elif _is_torch_tensor(sigma):
        values = sigma.detach().clamp_min(0).to("cpu").numpy()
    else:
        values = np.maximum(np.asarray(sigma), 0.0)

    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.shape[0] != num_leaves:
        raise ValueError("leaf_scores must have shape (num_leaves,)")
    if not np.all(np.isfinite(values)):
        raise ValueError("leaf_scores must contain only finite values")
    return values


def _child_coord(coord: np.ndarray, child_size: int, child_index: int) -> np.ndarray:
    return coord + np.array(
        [
            child_size if (child_index & 1) else 0,
            child_size if (child_index & 2) else 0,
            child_size if (child_index & 4) else 0,
        ],
        dtype=np.int32,
    )


def _validate_refinement_options(
    *,
    tree_depth: int,
    split_threshold: float,
    prune_threshold: float,
    merge_threshold: float | None,
    min_depth: int,
    max_depth: int,
    max_leaf_growth: float,
    growth_policy: str,
) -> None:
    if not (0 <= min_depth <= max_depth <= tree_depth):
        raise ValueError("depth limits must satisfy 0 <= min_depth <= max_depth <= tree.max_depth")
    if not np.isfinite(split_threshold) or not np.isfinite(prune_threshold):
        raise ValueError("split_threshold and prune_threshold must be finite")
    if split_threshold <= prune_threshold:
        raise ValueError("split_threshold must be greater than prune_threshold")
    if merge_threshold is not None and not np.isfinite(merge_threshold):
        raise ValueError("merge_threshold must be finite when provided")
    if max_leaf_growth <= 0.0 or not np.isfinite(max_leaf_growth):
        raise ValueError("max_leaf_growth must be finite and positive")
    if growth_policy not in {"error", "ranked"}:
        raise ValueError("growth_policy must be 'error' or 'ranked'")


def _build_refined_specs(
    tree: Any,
    scores: np.ndarray,
    *,
    split_threshold: float,
    prune_threshold: float,
    merge_threshold: float | None,
    min_depth: int,
    max_depth: int,
    max_leaf_growth: float,
    growth_policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, list[int]], dict[str, int]]:
    coord_min, depths, _payload_indices = tree.leaf_specs
    coord_min = np.asarray(coord_min, dtype=np.int32)
    depths = np.asarray(depths, dtype=np.int32)
    old_count = int(depths.shape[0])

    if old_count != int(tree.num_leaves):
        raise ValueError("tree.leaf_specs must contain one row per leaf")
    _validate_refinement_options(
        tree_depth=int(tree.max_depth), split_threshold=split_threshold, prune_threshold=prune_threshold,
        merge_threshold=merge_threshold, min_depth=min_depth, max_depth=max_depth,
        max_leaf_growth=max_leaf_growth, growth_policy=growth_policy,
    )
    split_candidates = (scores >= float(split_threshold)) & (depths < max_depth)
    prune = (scores <= float(prune_threshold)) & (depths >= min_depth) & ~split_candidates
    split = split_candidates.copy()
    split_candidate_count = int(np.count_nonzero(split_candidates))
    deferred_split_count = 0

    if growth_policy == "ranked" and split_candidate_count > 0:
        max_new_count = int(np.ceil(old_count * float(max_leaf_growth)))
        retained_without_splits = old_count - int(np.count_nonzero(prune))
        split_budget = max(0, (max_new_count - retained_without_splits) // 7)
        if split_candidate_count > split_budget:
            candidate_indices = np.flatnonzero(split_candidates)
            ranked_indices = candidate_indices[np.argsort(-scores[candidate_indices], kind="stable")]
            split.fill(False)
            split[ranked_indices[:split_budget]] = True
            deferred_split_count = split_candidate_count - split_budget

    merge_groups: dict[tuple[int, int, int, int], list[int]] = {}
    if merge_threshold is not None:
        for old_leaf, (coord, depth) in enumerate(zip(coord_min, depths, strict=True)):
            if split[old_leaf] or prune[old_leaf] or depth <= min_depth or depth <= 0:
                continue
            cell_size = 1 << (int(tree.max_depth) - int(depth))
            parent_size = cell_size * 2
            parent_coord = (coord // parent_size) * parent_size
            key = (int(depth) - 1, int(parent_coord[0]), int(parent_coord[1]), int(parent_coord[2]))
            merge_groups.setdefault(key, []).append(old_leaf)

    merge_for_old: dict[int, list[int]] = {}
    for group in merge_groups.values():
        if len(group) != 8:
            continue
        if not np.all(scores[np.asarray(group, dtype=np.int64)] <= float(merge_threshold)):
            continue
        offsets = set()
        depth = int(depths[group[0]])
        cell_size = 1 << (int(tree.max_depth) - depth)
        parent_size = cell_size * 2
        parent_coord = (coord_min[group[0]] // parent_size) * parent_size
        for old_leaf in group:
            offset = (coord_min[old_leaf] - parent_coord) // cell_size
            offsets.add(int(offset[0]) | (int(offset[1]) << 1) | (int(offset[2]) << 2))
        if offsets == set(range(8)):
            ordered_group = sorted(group)
            for old_leaf in ordered_group:
                merge_for_old[old_leaf] = ordered_group

    new_coords: list[np.ndarray] = []
    new_depths: list[int] = []
    new_from_old: list[int] = []
    old_to_new = np.full(old_count, -1, dtype=np.int32)
    merge_rows: dict[int, list[int]] = {}
    split_count = 0
    prune_count = 0
    merge_count = 0

    for old_leaf in range(old_count):
        if split[old_leaf]:
            parent_depth = int(depths[old_leaf])
            child_depth = parent_depth + 1
            child_size = 1 << (int(tree.max_depth) - child_depth)
            first_new = len(new_coords)
            for child_index in range(8):
                new_coords.append(_child_coord(coord_min[old_leaf], child_size, child_index))
                new_depths.append(child_depth)
                new_from_old.append(old_leaf)
            old_to_new[old_leaf] = first_new
            split_count += 1
            continue

        group = merge_for_old.get(old_leaf)
        if group is not None:
            representative = group[0]
            if old_leaf != representative:
                continue
            depth = int(depths[old_leaf])
            cell_size = 1 << (int(tree.max_depth) - depth)
            parent_size = cell_size * 2
            parent_coord = (coord_min[old_leaf] // parent_size) * parent_size
            new_index = len(new_coords)
            new_coords.append(parent_coord.astype(np.int32))
            new_depths.append(depth - 1)
            new_from_old.append(representative)
            merge_rows[new_index] = group
            for merged_leaf in group:
                old_to_new[merged_leaf] = new_index
            merge_count += 1
            continue

        if prune[old_leaf]:
            prune_count += 1
            continue

        new_index = len(new_coords)
        new_coords.append(coord_min[old_leaf].copy())
        new_depths.append(int(depths[old_leaf]))
        new_from_old.append(old_leaf)
        old_to_new[old_leaf] = new_index

    new_count = len(new_coords)
    if new_count > int(np.ceil(old_count * float(max_leaf_growth))):
        raise ValueError("refinement would exceed max_leaf_growth")

    if new_count == 0:
        new_coord_array = np.empty((0, 3), dtype=np.int32)
        new_depth_array = np.empty((0,), dtype=np.int32)
    else:
        new_coord_array = np.stack(new_coords).astype(np.int32, copy=False)
        new_depth_array = np.asarray(new_depths, dtype=np.int32)
    new_payload_indices = np.arange(new_count, dtype=np.int32)
    new_from_old_array = np.asarray(new_from_old, dtype=np.int32)
    stats = {
        "old_leaves": old_count,
        "new_leaves": new_count,
        "split_candidates": split_candidate_count,
        "split_leaves": split_count,
        "deferred_split_leaves": deferred_split_count,
        "pruned_leaves": prune_count,
        "merged_groups": merge_count,
    }
    return new_coord_array, new_depth_array, new_payload_indices, old_to_new, new_from_old_array, merge_rows, stats


def _remap_numpy_payloads(
    sigma: Any,
    color: Any,
    scores: np.ndarray,
    new_from_old: np.ndarray,
    merge_rows: dict[int, list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    sigma_array = np.asarray(sigma)
    color_array = np.asarray(color)
    if sigma_array.ndim != 1:
        raise ValueError("sigma must have shape (num_leaves,)")
    if color_array.ndim != 2 or color_array.shape[1] != 3:
        raise ValueError("color must have shape (num_leaves, 3)")
    new_sigma = sigma_array[new_from_old].copy()
    new_color = color_array[new_from_old].copy()
    for new_index, old_indices in merge_rows.items():
        old_array = np.asarray(old_indices, dtype=np.int64)
        weights = np.maximum(scores[old_array], 0.0)
        if float(weights.sum()) > 0.0:
            normalized = weights / weights.sum()
            new_sigma[new_index] = np.sum(sigma_array[old_array] * normalized)
            new_color[new_index] = np.sum(color_array[old_array] * normalized[:, None], axis=0)
        else:
            new_sigma[new_index] = np.mean(sigma_array[old_array])
            new_color[new_index] = np.mean(color_array[old_array], axis=0)
    return new_sigma, new_color


def _remap_torch_payloads(
    sigma: Any,
    color: Any,
    scores: np.ndarray,
    new_from_old: np.ndarray,
    merge_rows: dict[int, list[int]],
    stage: Any,
) -> tuple[Any, Any]:
    import torch

    if sigma.ndim != 1:
        raise ValueError("sigma must have shape (num_leaves,)")
    if color.ndim != 2 or color.shape[1] != 3:
        raise ValueError("color must have shape (num_leaves, 3)")
    if sigma.device != color.device:
        raise ValueError("sigma and color must be on the same device")
    with torch.no_grad():
        with stage("payload_h2d"):
            source = torch.as_tensor(new_from_old.astype(np.int64), device=sigma.device, dtype=torch.long)
        with stage("payload_gather"):
            new_sigma = sigma.detach().index_select(0, source).clone()
            new_color = color.detach().index_select(0, source).clone()
        with stage("merge_scores_h2d"):
            score_tensor = torch.as_tensor(scores, device=sigma.device, dtype=sigma.dtype)
        with stage("payload_merges"):
            for new_index, old_indices in merge_rows.items():
                old_tensor = torch.as_tensor(old_indices, device=sigma.device, dtype=torch.long)
                weights = torch.clamp_min(score_tensor.index_select(0, old_tensor), 0)
                weight_sum = weights.sum()
                if bool((weight_sum > 0).item()):
                    normalized = weights / weight_sum
                    new_sigma[new_index] = (sigma.detach().index_select(0, old_tensor) * normalized).sum()
                    new_color[new_index] = (color.detach().index_select(0, old_tensor) * normalized[:, None]).sum(dim=0)
                else:
                    new_sigma[new_index] = sigma.detach().index_select(0, old_tensor).mean()
                    new_color[new_index] = color.detach().index_select(0, old_tensor).mean(dim=0)
    return new_sigma, new_color


def _complete_merge_groups(
    coords: Any, depths: Any, eligible: Any, tree_depth: int,
) -> tuple[Any, Any]:
    import torch

    ids = eligible.nonzero(as_tuple=True)[0]
    parent_depths = depths[ids] - 1
    parent_shifts = tree_depth - parent_depths
    parent_cells = coords[ids] >> parent_shifts[:, None]
    keys = torch.cat((parent_depths[:, None], parent_cells), dim=1)
    parents, group_ids, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    # Keep ascending old leaf IDs within each parent for its representative and reduction.
    starts = counts.cumsum(0) - counts
    complete = (counts == 8).nonzero(as_tuple=True)[0]
    octants = torch.arange(8, device=coords.device)
    ordered_ids = ids[group_ids.argsort(stable=True)]
    groups = ordered_ids[starts[complete, None] + octants]
    offsets = (coords[groups] >> (tree_depth - depths[groups])[:, :, None]) & 1
    slots = offsets[..., 0] | (offsets[..., 1] << 1) | (offsets[..., 2] << 2)
    distinct = (slots.sort(dim=1).values == octants).all(dim=1)
    parents = parents[complete[distinct]]
    parent_coords = parents[:, 1:] << (tree_depth - parents[:, :1])
    return groups[distinct], parent_coords


def _compact_active_cells(
    coords: Any,
    depths: Any,
    scores: Any,
    *,
    tree_depth: int,
    split_threshold: float,
    prune_threshold: float,
    merge_threshold: float | None,
    min_depth: int,
    max_depth: int,
    max_leaf_growth: float,
    growth_policy: str,
) -> tuple[Any, Any, Any, Any, dict[str, int]]:
    """Emit provisional leaf specs and lineage in input-leaf order."""
    import torch

    old_count = depths.numel()
    split = (scores >= split_threshold) & (depths < max_depth)
    prune = (scores <= prune_threshold) & (depths >= min_depth) & ~split
    split_ids = split.nonzero(as_tuple=True)[0]
    split_candidate_count = split_ids.numel()
    pruned_count = int(prune.sum().item())
    max_new_count = int(np.ceil(old_count * max_leaf_growth))
    # Like the reference, rank against the post-prune budget before any merges reclaim rows.
    if growth_policy == "ranked":
        split_budget = max(0, (max_new_count - (old_count - pruned_count)) // 7)
        if split_candidate_count > split_budget:
            rank = scores[split_ids].argsort(descending=True, stable=True)
            split_ids = split_ids[rank[:split_budget]]
            split.zero_()
            split[split_ids] = True

    groups = torch.empty((0, 8), dtype=torch.long, device=coords.device)
    parent_coords = coords[:0]
    if merge_threshold is not None:
        merge_eligible = ~split & ~prune & (depths > min_depth) & (scores <= merge_threshold)
        groups, parent_coords = _complete_merge_groups(coords, depths, merge_eligible, tree_depth)

    split_count = split_ids.numel()
    merge_count = groups.shape[0]
    new_count = old_count - pruned_count + 7 * (split_count - merge_count)
    if new_count > max_new_count:
        raise ValueError("refinement would exceed max_leaf_growth")

    # Each old row emits zero, one, or eight rows. The prefix sum preserves input-leaf order.
    emission_counts = torch.ones_like(depths)
    emission_counts.masked_fill_(prune, 0)
    emission_counts[split_ids] = 8
    emission_counts[groups[:, 1:]] = 0
    starts = emission_counts.cumsum(0, dtype=torch.int32) - emission_counts
    old_to_new = torch.where(emission_counts > 0, starts, -1)
    parents = starts[groups[:, 0]]
    old_to_new[groups] = parents[:, None]
    new_from_old = torch.repeat_interleave(emission_counts, output_size=new_count)
    new_specs = torch.cat((coords[new_from_old], depths[new_from_old, None]), dim=1)
    new_specs[parents, :3] = parent_coords
    new_specs[parents, 3] -= 1

    octants = torch.arange(8, device=coords.device, dtype=torch.int32)
    offsets = (octants[:, None] >> torch.arange(3, device=coords.device, dtype=torch.int32)) & 1
    child_rows = starts[split_ids, None] + octants
    child_depths = depths[split_ids] + 1
    child_sizes = 1 << (tree_depth - child_depths)
    new_specs[child_rows, :3] += child_sizes[:, None, None] * offsets
    new_specs[child_rows, 3] = child_depths[:, None]

    stats = {
        "old_leaves": old_count,
        "new_leaves": new_count,
        "split_candidates": split_candidate_count,
        "split_leaves": split_count,
        "deferred_split_leaves": split_candidate_count - split_count,
        "pruned_leaves": pruned_count,
        "merged_groups": merge_count,
    }
    return new_specs, old_to_new, new_from_old, groups, stats


def _leaf_scores_device(sigma: Any, leaf_scores: Any | None, num_leaves: int) -> Any:
    import torch

    if leaf_scores is None:
        scores = sigma.detach().clamp_min(0)
    elif torch.is_tensor(leaf_scores):
        scores = leaf_scores.detach()
    else:
        scores = np.asarray(leaf_scores, dtype=np.float32)
    scores = torch.as_tensor(scores, device=sigma.device, dtype=torch.float32).reshape(-1)
    if scores.numel() != num_leaves:
        raise ValueError("leaf_scores must have shape (num_leaves,)")
    if not torch.isfinite(scores).all().item():
        raise ValueError("leaf_scores must contain only finite values")
    return scores


def _remap_compact_payloads(
    sigma: Any,
    color: Any,
    scores: Any,
    sources: np.ndarray,
    merge_targets: np.ndarray,
    groups: Any,
    stage: Any,
) -> tuple[Any, Any]:
    import torch

    with stage("payload_h2d"):
        source = torch.as_tensor(sources, device=sigma.device)
        targets = torch.as_tensor(merge_targets, device=sigma.device, dtype=torch.long)
    with stage("payload_gather"):
        new_sigma = sigma.detach().index_select(0, source)
        new_color = color.detach().index_select(0, source)
    if groups.numel():
        with stage("payload_merges"):
            sibling_sigma = sigma.detach()[groups]
            sibling_color = color.detach()[groups]
            weights = scores[groups].to(dtype=sigma.dtype).clamp_min(0)
            totals = weights.sum(dim=1, keepdim=True)
            positive = totals > 0
            normalized = weights / torch.where(positive, totals, 1)
            weighted_sigma = (sibling_sigma * normalized).sum(dim=1)
            weighted_color = (sibling_color * normalized[..., None]).sum(dim=1)
            new_sigma[targets] = torch.where(positive[:, 0], weighted_sigma, sibling_sigma.mean(dim=1))
            new_color[targets] = torch.where(positive, weighted_color, sibling_color.mean(dim=1)).to(color.dtype)
    return new_sigma, new_color


def _canonicalize_refined_tree(
    tree_type: Any,
    provisional_tree: Any,
    old_to_new: np.ndarray,
    new_from_old: np.ndarray,
    root_bounds: Any,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    ordered_coords, ordered_depths, ordered_payload_indices = provisional_tree.leaf_specs
    ordered_payload_indices = np.asarray(ordered_payload_indices, dtype=np.int64)
    new_count = ordered_payload_indices.shape[0]
    if not np.array_equal(np.sort(ordered_payload_indices), np.arange(new_count, dtype=np.int64)):
        raise ValueError("refined leaf payload indices are not a permutation")

    provisional_to_final = np.empty(new_count, dtype=np.int32)
    provisional_to_final[ordered_payload_indices] = np.arange(new_count, dtype=np.int32)

    canonical_payload_indices = np.arange(new_count, dtype=np.int32)
    canonical_tree = tree_type.from_leaf_specs(
        ordered_coords,
        ordered_depths,
        canonical_payload_indices,
        max_depth=int(provisional_tree.max_depth),
        root_bounds=root_bounds,
        branching="octree8",
    )

    canonical_old_to_new = np.full_like(old_to_new, -1)
    valid = old_to_new >= 0
    canonical_old_to_new[valid] = provisional_to_final[old_to_new[valid]]
    canonical_new_from_old = new_from_old[ordered_payload_indices]
    return canonical_tree, ordered_payload_indices.astype(np.int64, copy=False), canonical_old_to_new, canonical_new_from_old


def refine_octree(
    tree_or_cuda_tree: Any,
    sigma: Any,
    color: Any,
    *,
    split_threshold: float,
    prune_threshold: float,
    merge_threshold: float | None = None,
    min_depth: int = 0,
    max_depth: int | None = None,
    leaf_scores: Any | None = None,
    max_leaf_growth: float = 2.0,
    growth_policy: str = "error",
    backend: str = "reference",
    _profile_stage: Any = None,
) -> RefinementResult:
    """Rebuild an adaptive octree from split/prune/merge leaf decisions.

    ``growth_policy="error"`` rejects a rebuild that exceeds
    ``max_leaf_growth``. ``growth_policy="ranked"`` defers the lowest-scoring
    split candidates until the selected splits fit the same limit.
    The experimental ``backend="gpu"`` uses active-cell compaction and batched
    payload emission for CUDA floating-point tensors. The octree is built
    on the host in both backends.
    """

    if getattr(tree_or_cuda_tree, "branching", None) != "octree8":
        raise NotImplementedError("adaptive refinement currently supports only octree8 trees")
    stage = _profile_stage or nullcontext
    with stage("identity_cpu"):
        _validate_identity_payloads(tree_or_cuda_tree)

    num_leaves = int(tree_or_cuda_tree.num_leaves)
    if _is_torch_tensor(sigma) or _is_torch_tensor(color):
        import torch

        if not (torch.is_tensor(sigma) and torch.is_tensor(color)):
            raise TypeError("sigma and color must both be Torch tensors or both be NumPy arrays")
        if not hasattr(tree_or_cuda_tree, "_render_volume_torch"):
            raise TypeError("Torch refinement requires a CUDA-owned octree")
        if not sigma.is_cuda or not color.is_cuda:
            raise TypeError("Torch refinement requires CUDA tensors")
        if sigma.shape[0] != num_leaves or color.shape[0] != num_leaves:
            raise ValueError("sigma and color must have one row per leaf")
        tensor_mode = True
    else:
        if hasattr(tree_or_cuda_tree, "_render_volume_torch"):
            raise TypeError("NumPy refinement requires a CPU octree")
        sigma_array = np.asarray(sigma)
        color_array = np.asarray(color)
        if sigma_array.shape[0] != num_leaves or color_array.shape[0] != num_leaves:
            raise ValueError("sigma and color must have one row per leaf")
        tensor_mode = False

    if backend not in {"reference", "gpu"}:
        raise ValueError("backend must be 'reference' or 'gpu'")

    tree_depth = int(tree_or_cuda_tree.max_depth)
    options = dict(
        split_threshold=float(split_threshold), prune_threshold=float(prune_threshold),
        merge_threshold=None if merge_threshold is None else float(merge_threshold),
        min_depth=int(min_depth), max_depth=tree_depth if max_depth is None else int(max_depth),
        max_leaf_growth=float(max_leaf_growth), growth_policy=growth_policy,
    )
    if backend == "gpu":
        if not tensor_mode:
            raise TypeError("backend='gpu' requires a CUDA-owned octree and CUDA tensors")
        if not sigma.is_floating_point() or not color.is_floating_point():
            raise TypeError("backend='gpu' requires floating-point sigma and color")
        if sigma.ndim != 1 or color.ndim != 2 or color.shape[1] != 3:
            raise ValueError("sigma and color must have shape (num_leaves,) and (num_leaves, 3)")
        if sigma.device != color.device or sigma.device.index != tree_or_cuda_tree.device_index:
            raise ValueError("sigma, color, and the octree must be on the same CUDA device")
        import torch

        from ._svo import Octree

        _validate_refinement_options(tree_depth=tree_depth, **options)
        with stage("score_device"):
            scores = _leaf_scores_device(sigma, leaf_scores, num_leaves)
        with stage("leaf_specs_h2d"):
            coords, depths, _ = tree_or_cuda_tree.leaf_specs
            if len(depths) != num_leaves:
                raise ValueError("tree.leaf_specs must contain one row per leaf")
            coords_gpu = torch.as_tensor(coords, device=sigma.device)
            depths_gpu = torch.as_tensor(depths, device=sigma.device)
        with stage("compact_and_emit_gpu"):
            specs_gpu, old_to_new_gpu, sources_gpu, merge_groups, stats = _compact_active_cells(
                coords_gpu, depths_gpu, scores, tree_depth=tree_depth, **options,
            )
        with stage("specs_and_maps_d2h"):
            specs = specs_gpu.cpu().numpy()
            new_coords = np.ascontiguousarray(specs[:, :3])
            new_depths = np.ascontiguousarray(specs[:, 3])
            old_to_new = old_to_new_gpu.cpu().numpy()
            new_from_old = sources_gpu.cpu().numpy()
            merge_representatives = merge_groups[:, 0].cpu().numpy()
            new_payload_indices = np.arange(len(specs), dtype=np.int32)
        tree_type = Octree
    else:
        with stage("score_cpu"):
            scores = _leaf_scores_cpu(tree_or_cuda_tree, sigma, leaf_scores)
        with stage("plan_and_emit_cpu"):
            (
                new_coords, new_depths, new_payload_indices, old_to_new, new_from_old, merge_rows, stats,
            ) = _build_refined_specs(tree_or_cuda_tree, scores, **options)

        with stage("old_host_tree_copy"):
            cpu_tree = tree_or_cuda_tree.to("cpu") if tensor_mode else tree_or_cuda_tree
            tree_type = type(cpu_tree)

    provisional_new_from_old = new_from_old
    with stage("host_build"):
        provisional_tree = tree_type.from_leaf_specs(
            new_coords,
            new_depths,
            new_payload_indices,
            max_depth=int(tree_or_cuda_tree.max_depth),
            root_bounds=tree_or_cuda_tree.root_bounds,
            branching="octree8",
        )
    with stage("host_canonicalize"):
        new_tree, payload_order, old_to_new, canonical_new_from_old = _canonicalize_refined_tree(
            tree_type,
            provisional_tree,
            old_to_new,
            new_from_old,
            tree_or_cuda_tree.root_bounds,
        )

    if backend == "gpu":
        new_sigma, new_color = _remap_compact_payloads(
            sigma, color, scores, canonical_new_from_old, old_to_new[merge_representatives], merge_groups, stage,
        )
        with stage("tree_h2d"), torch.cuda.device(sigma.device):
            cuda_tree = new_tree.to("cuda")
    elif tensor_mode:
        new_sigma, new_color = _remap_torch_payloads(sigma, color, scores, provisional_new_from_old, merge_rows, stage)
        import torch

        with stage("order_h2d"):
            payload_order_tensor = torch.as_tensor(payload_order, device=new_sigma.device, dtype=torch.long)
        with stage("payload_order_gather"):
            new_sigma = new_sigma.index_select(0, payload_order_tensor)
            new_color = new_color.index_select(0, payload_order_tensor)
        with stage("tree_h2d"):
            cuda_tree = new_tree.to("cuda")
    else:
        new_sigma, new_color = _remap_numpy_payloads(sigma, color, scores, provisional_new_from_old, merge_rows)
        new_sigma = new_sigma[payload_order]
        new_color = new_color[payload_order]
        cuda_tree = None
    new_from_old = canonical_new_from_old

    return RefinementResult(
        tree=new_tree,
        cuda_tree=cuda_tree,
        sigma=new_sigma,
        color=new_color,
        old_to_new_leaf=old_to_new,
        new_from_old_leaf=new_from_old,
        stats=stats,
    )
