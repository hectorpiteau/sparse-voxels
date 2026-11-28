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


def _remapped_tree(branching: str, payload_indices: tuple[int, ...] = (4, 1, 3, 0, 2)) -> svo.Octree:
    return svo.Octree.from_voxels(
        np.array([[3, 2, 1], [4, 2, 1], [4, 3, 1], [4, 3, 2], [6, 3, 2]], dtype=np.int32),
        max_depth=4,
        root_bounds=np.array([[-2, -4, -8], [14, 28, 56]], dtype=np.float32),
        payload_indices=np.array(payload_indices, dtype=np.int32),
        branching=branching,
    )


def _wide4_tree_with_shared_row() -> svo.Octree:
    return svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
        max_depth=2,
        payload_indices=np.array([0, 0], dtype=np.int32),
        branching="wide4",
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


def test_wide4_adjacency_survives_serialization(tmp_path) -> None:
    tree = _remapped_tree("wide4")
    path = tmp_path / "wide4.svo"
    svo.save(path, tree)
    restored = svo.build_voxel_adjacency(svo.load(path).tree)
    wide = svo.build_voxel_adjacency(tree)
    binary = svo.build_voxel_adjacency(_remapped_tree("octree8"))
    remapped = svo.build_voxel_adjacency(_remapped_tree("wide4", (1, 4, 3, 0, 2)))
    values = np.arange(10, dtype=np.float64).reshape(5, 2)

    assert restored.num_edges == wide.num_edges == binary.num_edges == 3
    assert restored.topology_signature == wide.topology_signature
    assert wide.topology_signature != remapped.topology_signature
    assert svo.voxel_neighbor_loss(restored, values) == pytest.approx(
        svo.voxel_neighbor_loss(binary, values)
    )


@pytest.mark.parametrize("rows", [1, 0])
def test_wide4_empty_adjacency_numpy(rows: int) -> None:
    adjacency = svo.build_voxel_adjacency(_wide4_tree_with_shared_row())
    assert adjacency.num_leaves == 2
    assert adjacency.num_edges == 0
    assert svo.voxel_neighbor_loss(adjacency, np.full(rows, 3.0, dtype=np.float32)) == 0.0


@pytest.mark.parametrize("rows", [1, 0])
def test_wide4_empty_adjacency_torch_cuda(rows: int) -> None:
    torch = _torch_cuda()
    adjacency = svo.build_voxel_adjacency(_wide4_tree_with_shared_row().to("cuda"))
    assert adjacency.num_edges == 0
    values = torch.full((rows,), 3.0, device="cuda", dtype=torch.float32, requires_grad=True)

    loss = svo.voxel_neighbor_loss(adjacency, values)
    loss.backward()

    assert loss.item() == 0.0
    torch.testing.assert_close(values.grad, torch.zeros_like(values))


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

    with pytest.raises(svo.ValidationError, match="adjacency payload row"):
        svo.voxel_neighbor_loss(adjacency, values[:-1])
    with pytest.raises(ValueError, match="values must have shape"):
        svo.voxel_neighbor_loss(adjacency, values.reshape(8, 1, 1))
    with pytest.raises(TypeError, match="dtype"):
        svo.voxel_neighbor_loss(adjacency, values.astype(np.int32))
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


def test_wide4_voxel_neighbor_loss_torch_cuda_parity() -> None:
    torch = _torch_cuda()
    values = np.arange(10, dtype=np.float32).reshape(5, 2) / 4
    options = {"penalty": "huber", "huber_delta": 0.75, "axis_weights": (0.5, 1.5, 2.0)}
    losses = []
    gradients = []
    for branching in ("octree8", "wide4"):
        tree = _remapped_tree(branching)
        cpu = svo.build_voxel_adjacency(tree)
        cuda = svo.build_voxel_adjacency(tree.to("cuda"))
        assert cuda.device == "cuda"
        assert cuda.topology_signature == cpu.topology_signature

        tensor = torch.tensor(values, device="cuda", requires_grad=True)
        loss = svo.voxel_neighbor_loss(cuda, tensor, **options)
        loss.backward()
        assert loss.item() == pytest.approx(svo.voxel_neighbor_loss(cpu, values, **options), abs=1e-6)
        losses.append(loss)
        gradients.append(tensor.grad)

    torch.testing.assert_close(*losses)
    torch.testing.assert_close(*gradients)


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
