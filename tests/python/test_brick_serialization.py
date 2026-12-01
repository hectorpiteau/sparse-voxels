"""Binary BrickGrid I/O, including malformed files and device transfers."""

import struct

import numpy as np
import pytest

from svo import Octree, save
from svo import brick_serialization as svb
from svo.brick_grid import BrickGrid
from svo.convert_brick_grid import main as convert

_BOUNDS = np.array([[-1, -2, -3], [1, 2, 3]], dtype=np.float32)
_COORDS = np.array([[0, 0, 0], [8, 0, 0], [9, 0, 0]], dtype=np.int32)
_DEPTHS = np.array([1, 4, 4], dtype=np.int32)
_ROWS = np.array([4, 1, 4], dtype=np.int32)


def mixed_grid(directory="direct"):
    return BrickGrid.from_leaf_specs(
        _COORDS, _DEPTHS, _ROWS, max_depth=4, root_bounds=_BOUNDS, directory=directory,
    )


def assert_same_packed(actual, expected):
    assert actual.directory == expected.directory
    assert actual.max_depth == expected.max_depth
    assert actual.brick_bits == expected.brick_bits
    assert actual.num_payload_rows == expected.num_payload_rows
    assert actual.topology_bytes == expected.topology_bytes
    np.testing.assert_array_equal(actual.root_bounds, expected.root_bounds)
    assert actual._buffers.keys() == expected._buffers.keys()
    for name, expected_array in expected._buffers.items():
        actual_array = actual._buffers[name]
        np.testing.assert_array_equal(actual_array, expected_array)
        assert actual_array.dtype == expected_array.dtype
        assert not actual_array.flags.writeable


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_roundtrip_is_deterministic_and_loads_packed_buffers(tmp_path, monkeypatch, directory):
    grid = mixed_grid(directory)
    path = tmp_path / "grid.svb"
    values = {
        "σ": np.arange(5, dtype=">f4"),
        "features": np.arange(60, dtype=np.float32).reshape(5, 3, 4)[:, ::-1, ::2],
        "empty_features": np.empty((5, 0, 1), np.float32),
    }
    svb.save_brick_grid(path, grid, values)
    encoded = path.read_bytes()
    svb.save_brick_grid(path, grid, dict(reversed(list(values.items()))))
    assert path.read_bytes() == encoded
    assert encoded.startswith(b"SVO-SVB\x00\x01\x00")
    assert encoded.endswith(struct.pack("<5f", *values["σ"]))

    def unexpected_builder(*args, **kwargs):
        pytest.fail("loading a packed file called a builder")

    for name in ("from_octree", "from_leaf_specs", "from_voxels"):
        monkeypatch.setattr(BrickGrid, name, unexpected_builder)
    loaded = svb.load_brick_grid(path)
    assert loaded.grid.device == "cpu"
    assert_same_packed(loaded.grid, grid)
    assert loaded.payloads.keys() == values.keys()
    for name, array in values.items():
        np.testing.assert_array_equal(loaded.payloads[name], array)
        assert loaded.payloads[name].dtype == np.float32


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_empty_grid_with_zero_row_payload(tmp_path, directory):
    grid = BrickGrid.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=0, directory=directory)
    path = tmp_path / "empty.svb"
    svb.save_brick_grid(path, grid, {"color": np.empty((0, 3), dtype=np.float32)})
    loaded = svb.load_brick_grid(path)
    assert_same_packed(loaded.grid, grid)
    assert loaded.payloads["color"].shape == (0, 3)


@pytest.mark.parametrize(
    "field,value,message",
    [
        (0, b"badmagic", "magic"),
        (1, 2, "version"),
        (2, 11, "depth"),
        (3, 1, "brick bits"),
        (4, 2, "header metadata"),
        (5, 1, "header metadata"),
        (6, 1 << 26, "header metadata"),
        (7, float("nan"), "root bounds"),
        (10, -2.0, "root bounds"),
        (13, 0xFFFFFFFF, "direct directory lengths"),
        (16, 0xFFFFFFFF, "run lengths"),
        (18, 0xFFFFFFFF, "too many payloads"),
    ],
)
def test_rejects_invalid_header(tmp_path, field, value, message):
    path = tmp_path / "bad.svb"
    svb.save_brick_grid(path, mixed_grid())
    data = path.read_bytes()
    fields = list(svb._HEADER.unpack_from(data))
    fields[field] = value
    path.write_bytes(svb._HEADER.pack(*fields) + data[svb._HEADER.size:])
    with pytest.raises(ValueError, match=message):
        svb.load_brick_grid(path, device="cuda")


def test_rejects_mismatched_hash_directory_lengths(tmp_path):
    path = tmp_path / "bad.svb"
    svb.save_brick_grid(path, mixed_grid("hash"))
    data = path.read_bytes()
    fields = list(svb._HEADER.unpack_from(data))
    fields[17] //= 2
    path.write_bytes(svb._HEADER.pack(*fields) + data[svb._HEADER.size:])
    with pytest.raises(ValueError, match="hash directory lengths"):
        svb.load_brick_grid(path)


@pytest.mark.parametrize("damage", ["header", "data", "trailing", "topology"])
def test_rejects_corrupt_file_before_transfer(tmp_path, monkeypatch, damage):
    grid = BrickGrid.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    path = tmp_path / "bad.svb"
    svb.save_brick_grid(path, grid)
    data = path.read_bytes()
    if damage == "header":
        data = data[: svb._HEADER.size - 1]
    elif damage == "data":
        data = data[:-1]
    elif damage == "trailing":
        data += b"\x00"
    else:
        data = data[:svb._HEADER.size] + struct.pack("<i", 0)
    path.write_bytes(data)

    def unexpected_transfer(*args, **kwargs):
        pytest.fail("invalid files must fail before device transfer")

    monkeypatch.setattr(BrickGrid, "to", unexpected_transfer)
    message = "invalid packed topology" if damage == "topology" else "Brick grid"
    with pytest.raises(ValueError, match=message):
        svb.load_brick_grid(path, device="cuda:0")


@pytest.mark.parametrize(
    "damage,message",
    [
        ("duplicate", "duplicate payload name"),
        ("encoding", "invalid UTF-8"),
        ("rank", "invalid payload name length or rank"),
        ("shape", "dimensions exceed"),
        ("size", "size does not match"),
    ],
)
def test_rejects_invalid_payload_metadata(tmp_path, damage, message):
    path = tmp_path / "bad.svb"
    values = np.ones((5, 1), dtype=np.float32)
    svb.save_brick_grid(path, mixed_grid(), {"a": values, "b": values})
    data = bytearray(path.read_bytes())
    first_name = svb._HEADER.size + svb._PAYLOAD_HEADER.size
    second_name = first_name + 1 + 8 + svb._PAYLOAD_HEADER.size
    if damage == "duplicate":
        data[second_name] = ord("a")
    elif damage == "encoding":
        data[first_name] = 0xFF
    elif damage == "rank":
        data[first_name - 1] = 255
    else:
        struct.pack_into("<Q", data, first_name + 1, 2**64 - 1 if damage == "shape" else 2)
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        svb.load_brick_grid(path, device="cuda")


def test_failed_save_preserves_original_file_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "grid.svb"
    grid = mixed_grid()
    svb.save_brick_grid(path, grid)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="payload row count"):
        svb.save_brick_grid(path, grid, {"sigma": np.ones(4, dtype=np.float32)})
    with pytest.raises(TypeError, match="float32"):
        svb.save_brick_grid(path, grid, {"sigma": np.ones(5, dtype=np.float64)})
    with pytest.raises(ValueError, match="non-empty"):
        svb.save_brick_grid(path, grid, {"": np.ones(5, dtype=np.float32)})

    def fail_replace(*args):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(svb.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        svb.save_brick_grid(path, grid, {"sigma": np.ones(5, dtype=np.float32)})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".svb-*"))


def test_convert_svo_preserves_original_scene(tmp_path):
    tree = Octree.from_leaf_specs(_COORDS, _DEPTHS, _ROWS, max_depth=4, root_bounds=_BOUNDS)
    source, output = tmp_path / "source.svo", tmp_path / "output.svb"
    values = np.arange(5, dtype=np.float32)
    save(source, tree, {"sigma": values})
    original = source.read_bytes()
    convert([str(source), str(output), "--directory", "hash"])
    assert source.read_bytes() == original
    assert_same_packed(svb.load_brick_grid(output).grid, mixed_grid("hash"))
    np.testing.assert_array_equal(svb.load_brick_grid(output).payloads["sigma"], values)
    with pytest.raises(SystemExit, match="2"):
        convert([str(source), str(source)])
    assert source.read_bytes() == original


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_grid_and_payload_roundtrip(tmp_path, directory):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    device = f"cuda:{torch.cuda.current_device()}"
    grid = mixed_grid(directory)
    path = tmp_path / "gpu.svb"
    values = torch.arange(30, dtype=torch.float32, device=device).reshape(5, 2, 3).requires_grad_()
    svb.save_brick_grid(path, grid.to(device), {"features": values})

    on_cpu = svb.load_brick_grid(path)
    assert_same_packed(on_cpu.grid, grid)
    np.testing.assert_array_equal(on_cpu.payloads["features"], values.detach().cpu().numpy())

    on_cuda = svb.load_brick_grid(path, device=device)
    assert str(on_cuda.grid.device) == device
    assert_same_packed(on_cuda.grid.to("cpu"), grid)
    torch.testing.assert_close(on_cuda.payloads["features"], values)
