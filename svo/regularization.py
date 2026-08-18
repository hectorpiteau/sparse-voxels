"""Topology-aware voxel regularization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._svo import _build_voxel_adjacency_cpu, _voxel_neighbor_loss_cpu


def _is_torch_tensor(value: Any) -> bool:
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return torch.is_tensor(value)


def _normalize_penalty(penalty: str) -> str:
    if not isinstance(penalty, str):
        raise TypeError("penalty must be a string")
    normalized = penalty.lower()
    if normalized not in {"l1", "l2", "huber"}:
        raise ValueError("penalty must be 'l1', 'l2', or 'huber'")
    return normalized


def _normalize_reduction(reduction: str) -> str:
    if not isinstance(reduction, str):
        raise TypeError("reduction must be a string")
    normalized = reduction.lower()
    if normalized not in {"sum", "mean"}:
        raise ValueError("reduction must be 'sum' or 'mean'")
    return normalized


def _normalize_sample_count(sample_count: int | None) -> int:
    if sample_count is None:
        return 0
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer or None")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive when provided")
    return sample_count


def _normalize_axis_weights(axis_weights: tuple[float, float, float]) -> tuple[float, float, float]:
    try:
        normalized = tuple(float(value) for value in axis_weights)
    except (TypeError, ValueError) as error:
        raise TypeError("axis_weights must be a sequence of three numbers") from error
    if len(normalized) != 3:
        raise ValueError("axis_weights must contain exactly three values")
    if any(not np.isfinite(value) or value < 0.0 for value in normalized):
        raise ValueError("axis_weights must be finite and non-negative")
    return normalized


@dataclass(frozen=True)
class VoxelAdjacency:
    """Immutable Python owner for CPU or CUDA native adjacency."""

    _native: Any

    @property
    def num_edges(self) -> int:
        return int(self._native.num_edges)

    @property
    def num_leaves(self) -> int:
        return int(self._native.num_leaves)

    @property
    def memory_bytes(self) -> int:
        return int(self._native.memory_bytes)

    @property
    def topology_signature(self) -> int:
        return int(self._native.topology_signature)

    @property
    def device(self) -> str:
        return str(self._native.device)

    def to(self, device: str) -> VoxelAdjacency:
        if device == self.device:
            return self
        if not hasattr(self._native, "to"):
            raise NotImplementedError("CPU voxel adjacency cannot be uploaded without its source tree")
        return VoxelAdjacency(self._native.to(device))


def build_voxel_adjacency(tree: Any) -> VoxelAdjacency:
    """Build immutable face adjacency for an Octree8 topology.

    CUDA-owned trees return CUDA-resident adjacency. CPU trees return CPU
    adjacency. The result must be rebuilt after topology refinement.
    """

    if hasattr(tree, "_build_voxel_adjacency"):
        return VoxelAdjacency(tree._build_voxel_adjacency())
    return VoxelAdjacency(_build_voxel_adjacency_cpu(tree))


class _VoxelNeighborLossFunction:
    @staticmethod
    def apply(
        adjacency: VoxelAdjacency,
        values: Any,
        importance: Any | None,
        penalty: str,
        huber_delta: float,
        axis_weights: tuple[float, float, float],
        reduction: str,
        sample_count: int,
        seed: int,
    ) -> Any:
        import torch

        class _Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, values_tensor, importance_tensor):
                contiguous_values = values_tensor.contiguous()
                contiguous_importance = (
                    None if importance_tensor is None else importance_tensor.detach().contiguous()
                )
                value, normalizer = adjacency._native._loss_forward_torch(
                    contiguous_values,
                    contiguous_importance,
                    penalty,
                    huber_delta,
                    axis_weights,
                    reduction,
                    sample_count,
                    seed,
                )
                ctx.adjacency = adjacency
                ctx.importance = contiguous_importance
                ctx.penalty = penalty
                ctx.huber_delta = huber_delta
                ctx.axis_weights = axis_weights
                ctx.reduction = reduction
                ctx.sample_count = sample_count
                ctx.seed = seed
                ctx.save_for_backward(contiguous_values, normalizer)
                return value

            @staticmethod
            def backward(ctx, grad_output):
                values_tensor, normalizer = ctx.saved_tensors
                grad_values = ctx.adjacency._native._loss_backward_torch(
                    values_tensor,
                    ctx.importance,
                    grad_output.contiguous(),
                    normalizer,
                    ctx.penalty,
                    ctx.huber_delta,
                    ctx.axis_weights,
                    ctx.reduction,
                    ctx.sample_count,
                    ctx.seed,
                )
                ctx.adjacency = None
                ctx.importance = None
                return grad_values, None

        return _Function.apply(values, importance)


def voxel_neighbor_loss(
    adjacency: VoxelAdjacency,
    values: Any,
    *,
    penalty: str = "l2",
    huber_delta: float = 0.1,
    axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    reduction: str = "mean",
    importance: Any | None = None,
    sample_count: int | None = None,
    seed: int = 0,
) -> Any:
    """Regularize payload values across occupied leaf-to-leaf faces.

    NumPy values use the CPU reference. CUDA Torch float32 values use native
    CUDA autograd. ``importance`` is detached and receives no gradient.
    """

    normalized_penalty = _normalize_penalty(penalty)
    normalized_reduction = _normalize_reduction(reduction)
    normalized_axis_weights = _normalize_axis_weights(axis_weights)
    normalized_sample_count = _normalize_sample_count(sample_count)
    huber_delta = float(huber_delta)
    if not np.isfinite(huber_delta) or huber_delta <= 0.0:
        raise ValueError("huber_delta must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed > np.iinfo(np.uint64).max:
        raise ValueError("seed must be representable as uint64")
    if not isinstance(adjacency, VoxelAdjacency):
        raise TypeError("adjacency must come from svo.build_voxel_adjacency")

    if isinstance(values, np.ndarray):
        if adjacency.device != "cpu":
            raise TypeError("NumPy voxel loss requires CPU adjacency")
        if importance is not None and not isinstance(importance, np.ndarray):
            raise TypeError("importance must be a NumPy array when values is a NumPy array")
        return _voxel_neighbor_loss_cpu(
            adjacency._native,
            values,
            importance,
            normalized_penalty,
            huber_delta,
            normalized_axis_weights,
            normalized_reduction,
            normalized_sample_count,
            seed,
        )

    if _is_torch_tensor(values):
        import torch

        if not hasattr(adjacency._native, "_loss_forward_torch"):
            raise TypeError("Torch voxel loss requires CUDA adjacency")
        if not values.is_cuda:
            raise TypeError("Torch voxel loss requires a CUDA tensor")
        if values.dtype != torch.float32:
            raise TypeError("CUDA voxel loss requires values with dtype torch.float32")
        if importance is not None:
            if not torch.is_tensor(importance):
                raise TypeError("importance must be a Torch tensor when values is a Torch tensor")
            if not importance.is_cuda or importance.device != values.device:
                raise TypeError("importance must be on the same CUDA device as values")
            if importance.dtype != torch.float32:
                raise TypeError("importance must have dtype torch.float32")
        return _VoxelNeighborLossFunction.apply(
            adjacency,
            values,
            importance,
            normalized_penalty,
            huber_delta,
            normalized_axis_weights,
            normalized_reduction,
            normalized_sample_count,
            seed,
        )

    raise TypeError("values must be a NumPy array or CUDA Torch tensor")
