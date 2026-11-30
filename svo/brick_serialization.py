"""Versioned binary I/O for packed BrickGrid scenes.

Version 1 stores a fixed header, variable-length payload descriptors, and then
contiguous topology and payload arrays. All numeric fields are little-endian.
Payloads are ordered by name, with their leading dimension stored once in the
header. The file contains only the selected directory representation.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Mapping

import numpy as np

if TYPE_CHECKING:
    from ._brick_grid_cuda import CudaBrickGrid
    from .brick_grid import BrickGrid


_MAGIC = b"SVO-SVB\x00"
_VERSION = 1
# Magic, version, depth, brick bits, directory tag, reserved, payload rows,
# minimum and maximum corners, five topology lengths, and payload count.
_HEADER = struct.Struct("<8sHBBBBI6f6I")
_DIRECTORIES = ("direct", "hash")
_BUFFERS = (
    ("directory", np.dtype("<i4")),
    ("masks", np.dtype("<u8")),
    ("bases", np.dtype("<i4")),
    ("runs", np.dtype("<i4")),
    ("hash_keys", np.dtype("<i4")),
)
_FP32 = np.dtype("<f4")
# UTF-8 name length and trailing rank, followed by the name and uint64 dimensions.
_PAYLOAD_HEADER = struct.Struct("<HB")
_MAX_PAYLOADS = 65_535
_MAX_NAME_BYTES = 4096
_MAX_TRAILING_RANK = 63
_MAX_ARRAY_ELEMENTS = np.iinfo(np.intp).max // _FP32.itemsize
_MAX_PAYLOAD_ROWS = (1 << 26) - 1


@dataclass(frozen=True)
class LoadedBrickGrid:
    """A packed grid and its named NumPy arrays or CUDA Torch tensors."""

    grid: BrickGrid | CudaBrickGrid
    payloads: dict[str, Any]


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Brick grid file is truncated")
    return data


def _read_array(stream: BinaryIO, dtype: np.dtype, size: int) -> np.ndarray:
    array = np.fromfile(stream, dtype=dtype, count=size)
    if array.size != size:
        raise ValueError("Brick grid file is truncated")
    return array.astype(dtype.newbyteorder("="), copy=False)


def _topology_size(depth: int, brick_bits: int, directory: str, counts: tuple[int, ...]) -> int:
    if not 0 <= depth <= 10 or brick_bits != min(3, depth):
        raise ValueError("Brick grid file has invalid depth or brick bits")

    entries, masks, bases, runs, keys = counts
    domain = 1 << (3 * (depth - brick_bits))
    if directory == "direct":
        if entries != domain or keys:
            raise ValueError("Brick grid file has invalid direct directory lengths")
    elif entries != keys or not 2 <= entries <= 2 * domain or entries & (entries - 1):
        raise ValueError("Brick grid file has invalid hash directory lengths")

    brick_volume = 1 << (3 * brick_bits)
    words_per_brick = max(1, brick_volume // 64)
    bricks, remainder = divmod(masks, words_per_brick)
    if masks != bases or remainder or bricks > min(domain, entries) or runs > bricks * brick_volume:
        raise ValueError("Brick grid file has invalid mask, base, or run lengths")
    return sum(count * dtype.itemsize for count, (_, dtype) in zip(counts, _BUFFERS, strict=True))


def _payload_elements(shape: tuple[int, ...]) -> int:
    # NumPy requires the span of nonzero dimensions to be representable even
    # when a zero dimension makes the array empty.
    if math.prod(max(1, dimension) for dimension in shape) > _MAX_ARRAY_ELEMENTS:
        raise ValueError("Brick grid payload dimensions exceed the supported array size")
    return math.prod(shape)


def _payload_array(name: str, value: Any, rows: int) -> np.ndarray:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        if value.dtype != torch.float32:
            raise TypeError(f"payload {name!r} must have dtype float32")
        value = value.detach().cpu().resolve_neg().numpy()
    array = np.asarray(value)
    if array.dtype.kind != "f" or array.dtype.itemsize != _FP32.itemsize:
        raise TypeError(f"payload {name!r} must have dtype float32")
    if not array.ndim or array.shape[0] != rows:
        raise ValueError(f"payload {name!r} first dimension must match payload row count {rows}")
    if array.ndim - 1 > _MAX_TRAILING_RANK:
        raise ValueError(f"payload {name!r} has too many dimensions")
    return np.ascontiguousarray(array, dtype=_FP32)


def save_brick_grid(
    path: str | Path, grid: BrickGrid | CudaBrickGrid, payloads: Mapping[str, Any] | None = None
) -> None:
    """Save a packed grid and optional named FP32 payloads to an `.svb` file.

    Each payload's leading dimension must equal ``grid.num_payload_rows``.
    CUDA grids and CUDA tensors are copied to CPU for writing.
    """
    if grid.device != "cpu":
        grid = grid.to("cpu")
    rows = grid.num_payload_rows
    if payloads is not None and len(payloads) > _MAX_PAYLOADS:
        raise ValueError("too many Brick grid payloads")
    names: dict[str, bytes] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, value in (payloads or {}).items():
        if not isinstance(name, str) or not name:
            raise ValueError("payload names must be non-empty strings")
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > _MAX_NAME_BYTES:
            raise ValueError(f"payload names may contain at most {_MAX_NAME_BYTES} UTF-8 bytes")
        names[name] = name_bytes
        arrays[name] = _payload_array(name, value, rows)

    topology: list[np.ndarray] = []
    counts: list[int] = []
    for name, dtype in _BUFFERS:
        if name == "hash_keys" and grid.directory == "direct":
            counts.append(0)
            continue
        array = np.asarray(grid._buffers[name], dtype=dtype)
        topology.append(array)
        counts.append(array.size)

    header = _HEADER.pack(
        _MAGIC, _VERSION, grid.max_depth, grid.brick_bits, _DIRECTORIES.index(grid.directory), 0,
        rows, *grid.root_bounds.ravel(), *counts, len(names),
    )
    ordered_names = sorted(names)
    path = Path(path)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".svb-", delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(header)
            for name in ordered_names:
                trailing_shape = arrays[name].shape[1:]
                stream.write(_PAYLOAD_HEADER.pack(len(names[name]), len(trailing_shape)))
                stream.write(names[name])
                stream.write(struct.pack(f"<{len(trailing_shape)}Q", *trailing_shape))
            for array in topology:
                array.tofile(stream)
            for name in ordered_names:
                arrays[name].tofile(stream)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_payload_specs(stream: BinaryIO, rows: int, count: int) -> dict[str, tuple[int, ...]]:
    specs = {}
    for _ in range(count):
        name_size, trailing_rank = _PAYLOAD_HEADER.unpack(_read_exact(stream, _PAYLOAD_HEADER.size))
        if not 0 < name_size <= _MAX_NAME_BYTES or trailing_rank > _MAX_TRAILING_RANK:
            raise ValueError("Brick grid file has an invalid payload name length or rank")
        try:
            name = _read_exact(stream, name_size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Brick grid file has an invalid UTF-8 payload name") from error
        if name in specs:
            raise ValueError(f"Brick grid file has duplicate payload name {name!r}")
        trailing_shape = struct.unpack(f"<{trailing_rank}Q", _read_exact(stream, 8 * trailing_rank))
        specs[name] = (rows, *trailing_shape)
    return specs


def load_brick_grid(path: str | Path, *, device: str = "cpu") -> LoadedBrickGrid:
    """Load an `.svb` file on CPU or CUDA.

    The default returns a host grid and NumPy arrays. A device such as
    ``"cuda"`` or ``"cuda:0"`` transfers the validated grid and payloads to CUDA.
    """
    with Path(path).open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        magic, version, depth, brick_bits, tag, reserved, rows, *fields = _HEADER.unpack(
            _read_exact(stream, _HEADER.size)
        )
        if magic != _MAGIC:
            raise ValueError("Brick grid file has an invalid magic number")
        if version != _VERSION:
            raise ValueError(f"Brick grid file version {version} is unsupported")
        if reserved or tag >= len(_DIRECTORIES) or rows > _MAX_PAYLOAD_ROWS:
            raise ValueError("Brick grid file has invalid header metadata")
        bounds = np.asarray(fields[:6], dtype=np.float32).reshape(2, 3)
        if not np.isfinite(bounds).all() or not np.all(bounds[0] < bounds[1]):
            raise ValueError("Brick grid file has invalid root bounds")
        directory = _DIRECTORIES[tag]
        *counts, payload_count = fields[6:]
        topology_size = _topology_size(depth, brick_bits, directory, tuple(counts))
        if payload_count > _MAX_PAYLOADS:
            raise ValueError("Brick grid file has too many payloads")
        if stream.tell() + topology_size + payload_count * (_PAYLOAD_HEADER.size + 1) > file_size:
            raise ValueError("Brick grid file is truncated")
        specs = _read_payload_specs(stream, rows, payload_count)
        payload_counts = {name: _payload_elements(shape) for name, shape in specs.items()}
        expected_size = stream.tell() + topology_size + _FP32.itemsize * sum(payload_counts.values())
        if expected_size != file_size:
            raise ValueError("Brick grid file size does not match its metadata")

        buffers = {
            name: _read_array(stream, dtype, count)
            for (name, dtype), count in zip(_BUFFERS, counts, strict=True)
            if name != "hash_keys" or directory == "hash"
        }
        from .brick_grid import BrickGrid

        try:
            grid = BrickGrid._from_packed(
                max_depth=depth, brick_bits=brick_bits, root_bounds=bounds, directory=directory,
                num_payload_rows=rows, buffers=buffers,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Brick grid file has invalid packed topology: {error}") from error

        payloads = {}
        for name, shape in specs.items():
            array = _read_array(stream, _FP32, payload_counts[name])
            try:
                payloads[name] = array.reshape(shape)
            except ValueError as error:
                raise ValueError(f"Brick grid file has unsupported dimensions for payload {name!r}") from error
        if stream.read(1):
            raise ValueError("Brick grid file has unexpected trailing data")

    if device == "cpu":
        return LoadedBrickGrid(grid, payloads)
    if not isinstance(device, str) or not (device == "cuda" or device.startswith("cuda:")):
        raise ValueError("device must be 'cpu' or a CUDA device string")

    cuda_grid = grid.to(device)
    import torch

    cuda_payloads = {name: torch.from_numpy(array).to(cuda_grid.device) for name, array in payloads.items()}
    return LoadedBrickGrid(cuda_grid, cuda_payloads)
