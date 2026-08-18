from __future__ import annotations

import numpy as np
import pytest

import svo


def _dense_depth_one_tree() -> svo.Octree:
    return svo.Octree.from_voxels(
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1],
            ],
            dtype=np.int32,
        ),
        max_depth=1,
    )


def _torch_cuda():
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled():
        pytest.skip("SVO extension was not built with CUDA")
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA is not available")
    return torch


def test_build_voxel_adjacency_metadata_and_determinism() -> None:
    tree = _dense_depth_one_tree()

    first = svo.build_voxel_adjacency(tree)
    second = svo.build_voxel_adjacency(tree)

    assert isinstance(first, svo.VoxelAdjacency)
    assert first.device == "cpu"
    assert first.num_leaves == 8
    assert first.num_edges == 12
    assert first.memory_bytes == 12 * 13
    assert first.topology_signature == second.topology_signature


def test_mixed_depth_adjacency_and_topology_signature() -> None:
    tree = svo.Octree.from_leaf_specs(
        np.array(
            [
                [0, 0, 0],
                [2, 0, 0],
                [2, 1, 0],
                [2, 0, 1],
                [2, 1, 1],
            ],
            dtype=np.int32,
        ),
        np.array([1, 2, 2, 2, 2], dtype=np.int32),
        np.arange(5, dtype=np.int32),
        max_depth=2,
    )
    adjacency = svo.build_voxel_adjacency(tree)

    assert adjacency.num_leaves == 5
    assert adjacency.num_edges == 8
    assert adjacency.topology_signature != svo.build_voxel_adjacency(_dense_depth_one_tree()).topology_signature


def test_voxel_neighbor_loss_numpy_penalties_and_importance() -> None:
    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
        max_depth=1,
    )
    adjacency = svo.build_voxel_adjacency(tree)
    values = np.array([1.0, 3.0], dtype=np.float32)

    assert svo.voxel_neighbor_loss(adjacency, values) == pytest.approx(4.0)
    assert svo.voxel_neighbor_loss(adjacency, values, penalty="l1") == pytest.approx(2.0)
    assert svo.voxel_neighbor_loss(
        adjacency,
        values,
        penalty="huber",
        huber_delta=0.5,
    ) == pytest.approx(0.875)
    assert svo.voxel_neighbor_loss(
        adjacency,
        values,
        penalty="huber",
        huber_delta=0.5,
        importance=np.array([0.0, 0.5], dtype=np.float32),
    ) == pytest.approx(0.21875)
    assert svo.voxel_neighbor_loss(adjacency, values, reduction="sum") == pytest.approx(2.0)


def test_voxel_neighbor_loss_numpy_multichannel_axis_and_sampling() -> None:
    adjacency = svo.build_voxel_adjacency(_dense_depth_one_tree())
    values = np.arange(16, dtype=np.float64).reshape(8, 2)

    x_only = svo.voxel_neighbor_loss(adjacency, values, axis_weights=(1.0, 0.0, 0.0))
    assert x_only > 0.0
    assert svo.voxel_neighbor_loss(adjacency, values, axis_weights=(0.0, 0.0, 0.0)) == 0.0

    first = svo.voxel_neighbor_loss(adjacency, values, sample_count=5, seed=123)
    second = svo.voxel_neighbor_loss(adjacency, values, sample_count=5, seed=123)
    assert first == second
    assert svo.voxel_neighbor_loss(adjacency, values, sample_count=100, seed=123) == pytest.approx(
        svo.voxel_neighbor_loss(adjacency, values)
    )


def test_voxel_neighbor_loss_rejects_invalid_inputs() -> None:
    adjacency = svo.build_voxel_adjacency(_dense_depth_one_tree())
    values = np.ones(8, dtype=np.float32)

    with pytest.raises(ValueError, match="penalty"):
        svo.voxel_neighbor_loss(adjacency, values, penalty="bad")
    with pytest.raises(ValueError, match="sample_count"):
        svo.voxel_neighbor_loss(adjacency, values, sample_count=0)
    with pytest.raises(ValueError, match="axis_weights"):
        svo.voxel_neighbor_loss(adjacency, values, axis_weights=(1.0, -1.0, 1.0))
    with pytest.raises(svo.ValidationError, match="importance"):
        svo.voxel_neighbor_loss(
            adjacency,
            values,
            importance=np.full(8, -1.0, dtype=np.float32),
        )

    wide = svo.Octree.from_voxels(
        np.array([[0, 0, 0]], dtype=np.int32),
        max_depth=2,
        branching="wide4",
    )
    with pytest.raises(svo.ValidationError, match="octree8"):
        svo.build_voxel_adjacency(wide)


def test_voxel_neighbor_loss_torch_cuda_forward_backward() -> None:
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
        max_depth=1,
    ).to("cuda")
    adjacency = svo.build_voxel_adjacency(tree)
    values = torch.tensor([1.0, 3.0], device="cuda", dtype=torch.float32, requires_grad=True)

    loss = svo.voxel_neighbor_loss(adjacency, values)
    loss.backward()

    assert loss.item() == pytest.approx(4.0, abs=1e-6)
    np.testing.assert_allclose(values.grad.cpu().numpy(), [-4.0, 4.0], atol=1e-6)


def test_voxel_neighbor_loss_torch_cuda_current_stream_and_refinement_rebuild() -> None:
    torch = _torch_cuda()
    cpu_tree = _dense_depth_one_tree()
    cuda_tree = cpu_tree.to("cuda")
    first_adjacency = svo.build_voxel_adjacency(cuda_tree)
    values = torch.arange(8, device="cuda", dtype=torch.float32, requires_grad=True)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        loss = svo.voxel_neighbor_loss(
            first_adjacency,
            values,
            penalty="huber",
            sample_count=5,
            seed=7,
        )
        loss.backward()
    stream.synchronize()

    assert values.grad is not None
    result = svo.refine_octree(
        cuda_tree,
        torch.ones(8, device="cuda"),
        torch.zeros((8, 3), device="cuda"),
        split_threshold=2.0,
        prune_threshold=-1.0,
        merge_threshold=None,
    )
    second_adjacency = svo.build_voxel_adjacency(result.cuda_tree)
    assert second_adjacency.topology_signature == first_adjacency.topology_signature
    assert second_adjacency is not first_adjacency
