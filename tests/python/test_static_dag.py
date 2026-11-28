from __future__ import annotations

import struct

import numpy as np
import pytest

import svo
from svo.static_dag import archive_stats, encode, restore


def test_mixed_depth_shared_payload_round_trip(tmp_path) -> None:
    coords = np.array([[4, 4, 0], [0, 0, 0], [4, 0, 0], [0, 2, 0], [4, 2, 0], [0, 4, 0]])
    depths = np.array([1, 2, 2, 3, 3, 1])
    rows = np.array([3, 2, 1, 0, 2, 0])
    bounds = np.array([[-2, 1, -3], [6, 5, 13]], dtype=np.float32)
    tree = svo.Octree.from_leaf_specs(coords, depths, rows, max_depth=3, root_bounds=bounds)
    named = {
        "color": np.arange(12, dtype=np.float32).reshape(4, 3) / 12,
        "sigma": np.array([0.5, 0.25, 1.0, 2.0], dtype=np.float32),
        "other": np.arange(8, dtype=np.float32).reshape(4, 1, 2),
    }
    source, output = tmp_path / "source.svo", tmp_path / "restored.svo"
    svo.save(source, tree, named)
    original = source.read_bytes()
    archive = encode(original)
    assert encode(original) == archive
    assert archive_stats(archive)["dag_nodes"] < tree.num_nodes
    assert archive_stats(archive)["occurrence_map_bytes"] == 4 * tree.num_leaves
    output.write_bytes(restore(archive))
    assert output.read_bytes() == original
    loaded = svo.load(output)
    for expected, actual in zip(tree.leaf_specs, loaded.tree.leaf_specs, strict=True):
        np.testing.assert_array_equal(expected, actual)
    for name, expected in named.items():
        np.testing.assert_array_equal(loaded.payloads[name], expected)
    centers = bounds[0] + (coords + (2.0 ** (2 - depths))[:, None]) / 8 * (bounds[1] - bounds[0])
    points = np.vstack((centers, [5.0, 4.5, 12.0], [20.0, 20.0, 20.0])).astype(np.float32)
    np.testing.assert_array_equal(loaded.tree.query(points), tree.query(points))
    np.testing.assert_array_equal(loaded.tree.query(points, return_payload_indices=True), [*rows, -1, -1])
    origins = points.copy()
    origins[:, 0] = -3
    directions = np.tile(np.array([[1, 0, 0]], dtype=np.float32), (len(points), 1))
    expected = svo.render_volume(tree, origins, directions, named["sigma"], named["color"])
    actual = svo.render_volume(loaded.tree, origins, directions, loaded.payloads["sigma"], loaded.payloads["color"])
    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize(
    ("depth", "coords"),
    [(0, []), (3, []), (0, [[0, 0, 0]]), (3, [[1, 0, 0], [3, 5, 1], [7, 7, 7]])],
)
def test_uniform_builder_and_empty_round_trip(tmp_path, depth, coords) -> None:
    tree = svo.Octree.from_voxels(np.array(coords, dtype=np.int32).reshape(-1, 3), max_depth=depth)
    path = tmp_path / "scene.svo"
    svo.save(path, tree)
    original = path.read_bytes()
    archive = encode(original)
    assert restore(archive) == original
    assert archive_stats(archive)["expanded_nodes"] == tree.num_nodes
    assert archive_stats(archive)["occurrence_map_bytes"] == 0


def test_different_masks_and_depths_are_not_merged(tmp_path) -> None:
    # Two identical 1-bit terminal masks occur at different depths. The
    # two terminal masks at depth 2 differ by slot and must remain distinct.
    coords = np.array([[0, 0, 0], [4, 0, 0], [5, 4, 0]])
    tree = svo.Octree.from_leaf_specs(coords, np.array([2, 3, 3]), np.arange(3), max_depth=3)
    path = tmp_path / "depths.svo"
    svo.save(path, tree)
    original = path.read_bytes()
    archive = encode(original)
    assert archive_stats(archive)["dag_nodes"] == tree.num_nodes
    assert restore(archive) == original


def test_different_descendants_are_not_merged(tmp_path) -> None:
    # The two depth-1 nodes have the same masks, but differing descendants.
    path = tmp_path / "scene.svo"
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0], [5, 0, 0]]), max_depth=3)
    svo.save(path, tree)
    original = path.read_bytes()
    archive = encode(original)
    assert archive_stats(archive)["dag_nodes"] == tree.num_nodes == 5
    assert restore(archive) == original


def test_round_trips_v1_without_optional_leaf_specs(tmp_path) -> None:
    path = tmp_path / "scene.svo"
    tree = svo.Octree.from_voxels(np.array([[1, 2, 3]]), max_depth=2)
    svo.save(path, tree, {"sigma": np.ones(1, dtype=np.float32)})
    original = bytearray(path.read_bytes())
    struct.pack_into("<Q", original, 72, 0)
    spec_start = 88 + 8 * tree.num_nodes + 4 * tree.num_leaves
    del original[spec_start : spec_start + 20]
    path.write_bytes(original)
    assert svo.load(path).tree.num_leaves == 1
    assert restore(encode(bytes(original))) == original


def test_reject_invalid_or_unsupported_data(tmp_path) -> None:
    path = tmp_path / "scene.svo"
    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]]), max_depth=2, branching="wide4")
    svo.save(path, tree)
    with pytest.raises(ValueError, match="Octree8"):
        encode(path.read_bytes())
    tree = svo.Octree.from_voxels(np.array([[1, 2, 3]]), max_depth=2)
    svo.save(path, tree, {"sigma": np.ones(1, dtype=np.float32)})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        encode(original[:90])
    archive = encode(original)
    for invalid in (archive[:20], archive[:-1], archive[:-1] + bytes([archive[-1] ^ 1])):
        with pytest.raises(ValueError):
            restore(invalid)
    # The two records are the terminal at ID 0 and the parent at ID 1.
    # Turn the parent's one child reference into a self-edge.
    cycle = bytearray(archive)
    cycle[109 + 2 + 2] = 1
    with pytest.raises(ValueError, match="earlier nodes"):
        restore(bytes(cycle))
    # Inflate the embedded V1 node count beyond the bounded workspace.
    oversized = bytearray(archive)
    struct.pack_into("<Q", oversized, 8 + 48, 1 << 30)
    with pytest.raises(ValueError, match="limit"):
        restore(bytes(oversized))
