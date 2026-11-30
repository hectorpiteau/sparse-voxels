"""Host construction, query, and packed topology validation."""

from types import SimpleNamespace

import numpy as np
import pytest

from svo import Octree
from svo.brick_grid import BrickGrid


def _mixed_grid(directory="direct"):
    return BrickGrid.from_leaf_specs(
        [[16, 0, 0], [8, 0, 0], [10, 0, 0], [0, 0, 0]],
        [1, 5, 4, 2], [4, 0, 3, 4], max_depth=5, directory=directory,
    )


def _packed_args(grid):
    return dict(
        max_depth=grid.max_depth,
        brick_bits=grid.brick_bits,
        root_bounds=grid.root_bounds.copy(),
        directory=grid.directory,
        num_payload_rows=grid.num_payload_rows,
        buffers={name: values.copy() for name, values in grid._buffers.items()},
    )


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_queries_match_dense_reference_for_mixed_cells(directory):
    grid = _mixed_grid(directory)
    points = (np.indices((32, 32, 32)).transpose(1, 2, 3, 0) + 0.5) / 32
    expected = np.full(points.shape[:-1], -1, dtype=np.int32)
    expected[:8, :8, :8] = 4
    expected[8, 0, 0] = 0
    expected[10:12, :2, :2] = 3
    expected[16:, :16, :16] = 4
    np.testing.assert_array_equal(grid.query(points), expected)


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_packed_buffers_are_immutable_independent_and_match_the_directory(directory):
    source = _mixed_grid(directory)
    args = _packed_args(source)
    grid = BrickGrid._from_packed(**args)
    names = {"directory", "masks", "bases", "runs"}
    if directory == "hash":
        names.add("hash_keys")
    assert grid._buffers.keys() == names
    assert grid.topology_bytes == sum(array.nbytes for array in args["buffers"].values())
    assert grid.device == "cpu" and grid.to("cpu") is grid
    assert grid._svo_brick_grid is True
    for name, array in grid._buffers.items():
        np.testing.assert_array_equal(array, args["buffers"][name])
        args["buffers"][name].fill(0)
        np.testing.assert_array_equal(array, source._buffers[name])
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.setflags(write=True)
    with pytest.raises(TypeError):
        grid._buffers["runs"] = np.empty(0, dtype=np.int32)
    with pytest.raises(ValueError, match="WRITEABLE"):
        grid.root_bounds.setflags(write=True)
    args["root_bounds"].fill(7)
    np.testing.assert_array_equal(grid.root_bounds, source.root_bounds)


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_depth_zero_empty_and_single_cell(directory):
    empty = BrickGrid.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=0, directory=directory)
    root = BrickGrid.from_voxels([[0, 0, 0]], max_depth=0, directory=directory)
    points = [[0, 0, 0], [0.999, 0.999, 0.999], [1, 0, 0], [np.inf, 0, 0]]
    assert empty.num_payload_rows == 0 and root.num_payload_rows == 1
    np.testing.assert_array_equal(empty.query(points), [-1, -1, -1, -1])
    np.testing.assert_array_equal(root.query(points), [0, 0, -1, -1])
    assert root.query(np.empty((0, 3))).shape == (0,)


def test_high_depth_sparse_hash_keeps_only_a_small_directory():
    grid = BrickGrid.from_voxels(
        np.array([[1023, 1023, 1023], [0, 0, 0]], dtype=np.uint64), max_depth=np.uint64(10), directory="hash",
    )
    assert grid._buffers["directory"].size == 4
    assert grid._buffers["hash_keys"].size == 4
    np.testing.assert_array_equal(grid.query([[0.9999] * 3, [0.0] * 3, [0.5] * 3]), [0, 1, -1])


def test_half_open_faces_with_nonunit_bounds():
    grid = BrickGrid.from_voxels([[0, 0, 0], [1, 0, 0]], max_depth=1, root_bounds=[[-1, 2, 3], [1, 6, 9]])
    below = np.nextafter(0, -1.0)
    np.testing.assert_array_equal(grid.query([[below, 2, 3], [0, 2, 3], [0, 4, 3], [1, 2, 3]]), [0, 1, -1, -1])


def test_from_octree_validates_stored_leaf_spec_count():
    empty = Octree.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=3)
    assert empty.num_leaves == 0
    assert BrickGrid.from_octree(empty).query([[0, 0, 0]])[0] == -1
    descriptor_only = SimpleNamespace(leaf_specs=empty.leaf_specs, num_leaves=1)
    with pytest.raises(ValueError, match="one stored leaf spec per leaf"):
        BrickGrid.from_octree(descriptor_only)


@pytest.mark.parametrize(
    ("name", "mutate", "message"),
    [
        ("directory", lambda array: array[1:], "wrong size"),
        ("directory", lambda array: np.where(np.arange(array.size) == 9, np.int32(-1), array), "coarse cell"),
        ("masks", lambda array: array.astype(np.int64), "uint64"),
        ("masks", lambda array: array & np.uint64(0xFFFFFFFFFFFFFFFE), "start with a run"),
        ("bases", lambda array: array + 1, "population counts"),
        ("runs", lambda array: array[:-1], "population counts"),
        ("runs", lambda array: np.where(np.arange(array.size) == 0, array | np.int32(1), array), "dyadic cell widths"),
    ],
)
def test_rejects_invalid_direct_packed_buffers(name, mutate, message):
    args = _packed_args(_mixed_grid())
    args["buffers"][name] = mutate(args["buffers"][name])
    with pytest.raises(ValueError, match=message):
        BrickGrid._from_packed(**args)


def test_rejects_unreachable_hash_key():
    args = _packed_args(BrickGrid.from_voxels([[0, 0, 0]], max_depth=5, directory="hash"))
    for name in ("directory", "hash_keys"):
        args["buffers"][name] = args["buffers"][name][::-1].copy()
    with pytest.raises(ValueError, match="unreachable key"):
        BrickGrid._from_packed(**args)


def test_rejects_wrong_payload_row_count():
    args = _packed_args(_mixed_grid())
    args["num_payload_rows"] += 1
    with pytest.raises(ValueError, match="highest encoded payload row"):
        BrickGrid._from_packed(**args)


def test_build_rejects_invalid_input_before_casting_to_packed_types():
    with pytest.raises(TypeError, match="integer arrays"):
        BrickGrid.from_voxels([[0.0, 0, 0]], max_depth=3)
    with pytest.raises(ValueError, match="within the grid"):
        BrickGrid.from_leaf_specs([[0, 0, 0]], np.array([2**64 - 1], dtype=np.uint64), max_depth=3)
    with pytest.raises(ValueError, match="aligned dyadic"):
        BrickGrid.from_leaf_specs([[1, 0, 0]], [2], max_depth=3)
    with pytest.raises(ValueError, match="packed row range"):
        BrickGrid.from_voxels([[0, 0, 0]], max_depth=3, payload_indices=[(1 << 26) - 1])
