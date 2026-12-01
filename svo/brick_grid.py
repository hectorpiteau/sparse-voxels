"""Immutable host topology for the Morton brick renderer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from ._brick_grid_layout import (
    BRICK_BITS,
    BUFFER_DTYPES,
    DIRECTORIES,
    MAX_DEPTH,
    MORTON_SPREAD,
)
from ._brick_grid_layout import (
    EMPTY_ENTRY as _EMPTY_ENTRY,
)
from ._brick_grid_layout import (
    HASH_MULTIPLIER as _HASH_MULTIPLIER,
)
from ._brick_grid_layout import (
    MAX_PAYLOAD_ROWS as _MAX_ROWS,
)
from ._brick_grid_layout import (
    RUN_LOG_BITS as _LOG_BITS,
)
from ._brick_grid_layout import (
    RUN_LOG_MASK as _LOG_MASK,
)

if TYPE_CHECKING:
    from ._brick_grid_cuda import CudaBrickGrid

_BRICK_BATCH = 4096


def _morton(x, y, z):
    def spread(value):
        value = np.asarray(value, dtype=np.uint32)
        for shift, mask in MORTON_SPREAD:
            value = (value | (value << shift)) & mask
        return value

    return spread(x) | (spread(y) << 1) | (spread(z) << 2)


def _expand_ranges(starts, lengths):
    return np.arange(int(lengths.sum())) + np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)


def _hash_slots(keys, capacity):
    # Fold high product bits down before linear probing, matching the CUDA lookup.
    product = (keys * _HASH_MULTIPLIER) & 0xFFFFFFFF
    return (product ^ (product >> 16)) & (capacity - 1)


def _integer_in_range(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if not minimum <= int(value) <= maximum:
        raise ValueError(f"{name} must be within [{minimum}, {maximum}]")
    return int(value)


def _check_directory(directory):
    if not isinstance(directory, str) or directory not in DIRECTORIES:
        raise ValueError("directory must be 'direct' or 'hash'")


def _immutable(array):
    # A bytes-backed array cannot have its WRITEABLE flag re-enabled.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _bounds_array(root_bounds):
    bounds = np.asarray(root_bounds if root_bounds is not None else ((0, 0, 0), (1, 1, 1)))
    if bounds.dtype.kind not in "iuf":
        raise TypeError("root_bounds must contain real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        bounds = bounds.astype(np.float32, copy=False)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("root_bounds must contain finite, ordered minimum and maximum corners of shape (2, 3)")
    return _immutable(bounds)


def _pack_fine_bricks(starts, spans, packed, brick_bits):
    shift = 3 * brick_bits
    volume = 1 << shift
    word_count = max(1, volume // 64)
    brick_keys, first_leaf, brick_indices = np.unique(starts >> shift, return_index=True, return_inverse=True)
    first_leaf = np.append(first_leaf, starts.size)
    masks = np.empty((brick_keys.size, word_count), dtype=np.uint64)
    bases = np.empty(masks.shape, dtype=np.int32)
    run_batches = []
    run_offset = 0

    # The temporary dense fine cells are limited to a batch of occupied bricks.
    for first in range(0, brick_keys.size, _BRICK_BATCH):
        last = min(first + _BRICK_BATCH, brick_keys.size)
        leaves = slice(first_leaf[first], first_leaf[last])
        dense = np.zeros((last - first, word_count * 64), dtype=np.int32)
        local = starts[leaves] & (volume - 1)
        offsets = (brick_indices[leaves] - first) * dense.shape[1] + local
        dense.ravel()[_expand_ranges(offsets, spans[leaves])] = np.repeat(packed[leaves], spans[leaves])

        # Record the largest aligned empty subcube so traversal can skip it.
        for log_width in range(1, brick_bits):
            cells = 1 << (3 * log_width)
            subcubes = dense.reshape(last - first, dense.shape[1] // cells, cells)
            subcubes[~(subcubes > _LOG_MASK).any(axis=2)] = log_width
        flags = np.ones_like(dense, dtype=bool)
        flags[:, 1:] = dense[:, 1:] != dense[:, :-1]
        flags[:, volume:] = False
        words = flags.reshape(last - first, word_count, 64)
        masks[first:last] = np.packbits(words, axis=-1, bitorder="little").view("<u8").reshape(-1, word_count)
        counts = words.sum(axis=2, dtype=np.int32).ravel()
        bases[first:last] = (np.cumsum(counts, dtype=np.int32) - counts + run_offset).reshape(-1, word_count)
        runs = dense[flags]
        run_batches.append(runs)
        run_offset += runs.size

    runs = np.concatenate(run_batches) if run_batches else np.empty(0, dtype=np.int32)
    return brick_keys, {"masks": masks.ravel(), "bases": bases.ravel(), "runs": runs}


def _pack_directory(directory, directory_size, coarse_keys, coarse_entries, fine_keys):
    fine_entries = np.arange(fine_keys.size, dtype=np.int32)
    if directory == "direct":
        entries = np.full(directory_size, _EMPTY_ENTRY, dtype=np.int32)
        entries[coarse_keys] = coarse_entries
        entries[fine_keys] = fine_entries
        return {"directory": entries}

    keys = np.concatenate((coarse_keys, fine_keys))
    entries = np.concatenate((coarse_entries, fine_entries))
    order = np.argsort(keys)
    capacity = 1 << max(1, (2 * keys.size - 1).bit_length())
    hash_keys = np.full(capacity, _EMPTY_ENTRY, dtype=np.int32)
    hash_entries = np.full_like(hash_keys, _EMPTY_ENTRY)
    for index in order:
        key = int(keys[index])
        slot = _hash_slots(key, capacity)
        while hash_keys[slot] != _EMPTY_ENTRY:
            slot = (slot + 1) & (capacity - 1)
        hash_keys[slot] = key
        hash_entries[slot] = entries[index]
    return {"directory": hash_entries, "hash_keys": hash_keys}


def _directory_items(buffers, kind, directory_size):
    entries = buffers["directory"]
    if kind == "direct":
        if entries.size != directory_size:
            raise ValueError("direct directory has the wrong size for the grid depth")
        keys = np.flatnonzero(entries != _EMPTY_ENTRY)
        return keys, entries[keys]

    keys = buffers["hash_keys"]
    capacity = entries.size
    if keys.size != capacity or capacity < 2 or capacity & (capacity - 1):
        raise ValueError("hash keys and directory must have matching power-of-two capacity")
    slots = np.flatnonzero(keys != _EMPTY_ENTRY)
    used_keys = keys[slots]
    if (slots.size > capacity // 2 or np.any(used_keys < 0) or np.any(used_keys >= directory_size)
            or np.any((entries == _EMPTY_ENTRY) != (keys == _EMPTY_ENTRY))):
        raise ValueError("hash directory contains invalid keys or empty entries")

    # An entry must be reachable from its initial slot without crossing an empty slot.
    empty = np.flatnonzero(keys == _EMPTY_ENTRY)
    previous_empty = empty[np.searchsorted(empty, slots) - 1]
    initial = _hash_slots(used_keys.astype(np.int64), capacity)
    if np.any(((slots - initial) & (capacity - 1)) >= ((slots - previous_empty) & (capacity - 1))):
        raise ValueError("hash directory contains an unreachable key")
    order = np.argsort(used_keys)
    sorted_keys = used_keys[order]
    if np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise ValueError("hash directory contains duplicate keys")
    return sorted_keys, entries[slots[order]]


def _validate_coarse(keys, entries, max_depth, brick_bits):
    coarse = entries < _EMPTY_ENTRY
    keys = keys[coarse]
    codes = -1 - entries[coarse]
    if not codes.size:
        return 0
    sizes = codes & _LOG_MASK
    rows = codes >> _LOG_BITS
    if np.any(sizes < brick_bits) or np.any(sizes > max_depth) or np.any(rows == 0):
        raise ValueError("directory contains an invalid whole-brick run")

    # Every brick in a coarse cell must carry the same code, since traversal can skip the entire cell.
    spans = 1 << (3 * (sizes - brick_bits))
    offsets = keys & (spans - 1)
    adjacent = (keys[1:] == keys[:-1] + 1) & (codes[1:] == codes[:-1])
    if (np.any((offsets != 0) & ~np.r_[False, adjacent])
            or np.any((offsets != spans - 1) & ~np.r_[adjacent, False])):
        raise ValueError("directory does not cover a complete coarse cell")
    return int(rows.max())


def _validate_fine(entries, buffers, brick_bits):
    masks, bases, runs = (buffers[name] for name in ("masks", "bases", "runs"))
    fine = entries[entries >= 0]
    volume = 1 << (3 * brick_bits)
    word_count = max(1, volume // 64)
    if (masks.size != fine.size * word_count or bases.shape != masks.shape
            or not np.array_equal(fine, np.arange(fine.size, dtype=np.int32))):
        raise ValueError("directory fine-brick indices do not match masks and bases")
    if not fine.size:
        if runs.size:
            raise ValueError("runs require a fine brick")
        return 0
    if not brick_bits or np.any((masks[::word_count] & np.uint64(1)) == 0):
        raise ValueError("each fine brick must start with a run and have room for smaller cells")
    if volume < 64 and np.any(masks >> np.uint64(volume)):
        raise ValueError("fine masks mark cells outside the brick")
    if np.any(runs < 0) or np.any((runs & _LOG_MASK) >= brick_bits):
        raise ValueError("fine runs contain invalid packed codes or cell widths")

    run_offset = 0
    for first in range(0, fine.size, _BRICK_BATCH):
        words = slice(first * word_count, min(first + _BRICK_BATCH, fine.size) * word_count)
        mask_bytes = masks[words].astype("<u8", copy=False).view(np.uint8)
        flags = np.unpackbits(mask_bytes.reshape(-1, 8), axis=1, bitorder="little")
        counts = flags.sum(axis=1, dtype=np.int32)
        ends = counts.cumsum(dtype=np.int64) + run_offset
        if ends[-1] > runs.size or not np.array_equal(bases[words], ends - counts):
            raise ValueError("fine run bases do not match the mask population counts")

        codes = runs[run_offset:ends[-1]]
        brick_bases = bases[words][::word_count] - run_offset
        if not np.logical_or.reduceat(codes > _LOG_MASK, brick_bases).all():
            raise ValueError("fine bricks must contain an occupied cell")
        starts = np.flatnonzero(flags)
        stops = np.append(starts[1:], flags.size)
        spans = 1 << (3 * (codes & _LOG_MASK))
        if np.any(((starts | stops) & (spans - 1)) != 0):
            raise ValueError("fine run boundaries must align with their dyadic cell widths")
        run_offset = int(ends[-1])
    if run_offset != runs.size:
        raise ValueError("fine run count does not match the masks")
    return int(runs.max() >> _LOG_BITS)


def _popcount(words):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(words)
    # NumPy 1.x fallback. Count each byte in parallel, then sum the bytes.
    words = words - ((words >> np.uint64(1)) & np.uint64(0x5555555555555555))
    words = (words & np.uint64(0x3333333333333333)) + ((words >> np.uint64(2)) & np.uint64(0x3333333333333333))
    words = (words + (words >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (words * np.uint64(0x0101010101010101)) >> np.uint64(56)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class BrickGrid:
    """A fixed-topology, half-open voxel grid with shared external payload rows.

    Create a host grid with :meth:`from_voxels`, :meth:`from_leaf_specs`, or
    :meth:`from_octree`. Use :meth:`to` to transfer the packed topology for CUDA rendering.
    """

    device = "cpu"

    max_depth: int
    brick_bits: int
    root_bounds: np.ndarray = field(repr=False)
    directory: str
    num_payload_rows: int
    _buffers: Mapping[str, np.ndarray] = field(repr=False)

    def __init__(self):
        raise TypeError("use BrickGrid.from_voxels, from_leaf_specs, or from_octree")

    @classmethod
    def from_voxels(cls, coords, *, max_depth, root_bounds=None, payload_indices=None, directory="direct"):
        """Build from occupied integer coordinates at the finest grid resolution."""
        max_depth = _integer_in_range(max_depth, "max_depth", 0, MAX_DEPTH)
        coords = np.asarray(coords)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords must have shape (N, 3)")
        depths = np.full(coords.shape[0], max_depth, dtype=np.int32)
        return cls.from_leaf_specs(
            coords, depths, payload_indices, max_depth=max_depth, root_bounds=root_bounds, directory=directory,
        )

    @classmethod
    def from_leaf_specs(cls, coords, depths, payload_indices=None, *, max_depth, root_bounds=None, directory="direct"):
        """Build from aligned integer cell minima at finest resolution and per-cell depths.

        The default bounds are the unit cube. If payload indices are omitted,
        cells refer to rows in input order. Indices may be shared or contain gaps.
        """
        max_depth = _integer_in_range(max_depth, "max_depth", 0, MAX_DEPTH)
        _check_directory(directory)
        bounds = _bounds_array(root_bounds)
        coords, depths = np.asarray(coords), np.asarray(depths)
        rows = np.arange(depths.size) if payload_indices is None else np.asarray(payload_indices)
        if any(array.dtype.kind not in "iu" for array in (coords, depths, rows)):
            raise TypeError("coordinates, depths, and payload indices must be integer arrays")
        if depths.ndim != 1 or coords.shape != (depths.size, 3) or rows.shape != depths.shape:
            raise ValueError("expected coordinates (N, 3), depths (N,), and payload indices (N,)")
        if np.any(depths < 0) or np.any(depths > max_depth):
            raise ValueError("leaf depth must be within the grid")
        if np.any(rows < 0) or np.any(rows >= _MAX_ROWS):
            raise ValueError("payload index exceeds the packed row range")

        sizes = max_depth - depths.astype(np.int32)
        widths = 1 << sizes
        if np.any(coords < 0) or np.any(coords >= (1 << max_depth)):
            raise ValueError("coordinates must be aligned dyadic minima within the grid")
        coords = coords.astype(np.int32, copy=False)
        if np.any(coords % widths[:, None]):
            raise ValueError("coordinates must be aligned dyadic minima within the grid")
        starts = _morton(*coords.T).astype(np.int64)
        order = np.argsort(starts)
        starts, sizes = starts[order], sizes[order]
        spans = 1 << (3 * sizes)
        if np.any(starts[:-1] + spans[:-1] > starts[1:]):
            raise ValueError("cells overlap")
        packed = ((rows[order].astype(np.int32) + 1) << _LOG_BITS) | sizes

        brick_bits = min(max_depth, BRICK_BITS)
        shift = 3 * brick_bits
        whole = sizes >= brick_bits
        coarse_spans = spans[whole] >> shift
        coarse_keys = _expand_ranges(starts[whole] >> shift, coarse_spans)
        coarse_entries = np.repeat(-1 - packed[whole], coarse_spans)
        fine_keys, buffers = _pack_fine_bricks(starts[~whole], spans[~whole], packed[~whole], brick_bits)
        directory_size = 1 << (3 * (max_depth - brick_bits))
        buffers.update(_pack_directory(directory, directory_size, coarse_keys, coarse_entries, fine_keys))
        return cls._from_packed(
            max_depth=max_depth, brick_bits=brick_bits, root_bounds=bounds, directory=directory,
            num_payload_rows=int(rows.max()) + 1 if rows.size else 0, buffers=buffers,
        )

    @classmethod
    def from_octree(cls, tree, *, directory="direct"):
        """Copy an octree's leaf topology and external payload indices into bricks."""
        coords, depths, payload_indices = tree.leaf_specs
        if any(len(array) != tree.num_leaves for array in (coords, depths, payload_indices)):
            raise ValueError("octree conversion requires one stored leaf spec per leaf (leaf_specs must match num_leaves)")
        return cls.from_leaf_specs(
            coords, depths, payload_indices, max_depth=tree.max_depth, root_bounds=tree.root_bounds, directory=directory,
        )

    @classmethod
    def _from_packed(cls, *, max_depth, brick_bits, root_bounds, directory, num_payload_rows, buffers):
        """Validate and own already-packed topology from storage or a device transfer."""
        max_depth = _integer_in_range(max_depth, "max_depth", 0, MAX_DEPTH)
        expected_bits = min(max_depth, BRICK_BITS)
        brick_bits = _integer_in_range(brick_bits, "brick_bits", expected_bits, expected_bits)
        num_payload_rows = _integer_in_range(num_payload_rows, "num_payload_rows", 0, _MAX_ROWS)
        _check_directory(directory)
        bounds = _bounds_array(root_bounds)
        dtypes = {name: dtype for name, dtype in BUFFER_DTYPES.items() if name != "hash_keys" or directory == "hash"}
        if not isinstance(buffers, Mapping) or buffers.keys() != dtypes.keys():
            raise ValueError("packed buffers must match the selected directory layout")
        arrays = {}
        for name, dtype in dtypes.items():
            array = buffers[name]
            if not isinstance(array, np.ndarray) or array.dtype != dtype or array.ndim != 1:
                raise ValueError(f"packed {name} must be a one-dimensional {np.dtype(dtype).name} array")
            arrays[name] = _immutable(array)

        keys, entries = _directory_items(arrays, directory, 1 << (3 * (max_depth - brick_bits)))
        coarse_rows = _validate_coarse(keys, entries, max_depth, brick_bits)
        fine_rows = _validate_fine(entries, arrays, brick_bits)
        if num_payload_rows != max(coarse_rows, fine_rows):
            raise ValueError("num_payload_rows must match the highest encoded payload row plus one")

        grid = object.__new__(cls)
        object.__setattr__(grid, "max_depth", max_depth)
        object.__setattr__(grid, "brick_bits", brick_bits)
        object.__setattr__(grid, "root_bounds", bounds)
        object.__setattr__(grid, "directory", directory)
        object.__setattr__(grid, "num_payload_rows", num_payload_rows)
        object.__setattr__(grid, "_buffers", MappingProxyType(arrays))
        return grid

    @property
    def topology_bytes(self):
        """Number of bytes in the resident packed topology arrays."""
        return sum(array.nbytes for array in self._buffers.values())

    def query(self, points):
        """Return int32 payload rows for points of shape (..., 3), with -1 for misses."""
        points = np.asarray(points)
        if points.ndim == 0 or points.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        if points.dtype.kind not in "iuf":
            raise TypeError("points must contain real numbers")
        flat = points.reshape(-1, 3)
        lo, hi = self.root_bounds.astype(np.float64)
        inside = np.all((flat >= lo) & (flat < hi), axis=1)
        result = np.full(flat.shape[0], -1, dtype=np.int32)
        if inside.any():
            # Compare to the actual dyadic faces, including when subtracting the
            # root minimum would round a point just below a face onto that face.
            fraction = np.arange(1, 1 << self.max_depth, dtype=np.float64) / (1 << self.max_depth)
            faces = (1 - fraction[:, None]) * lo + fraction[:, None] * hi
            x, y, z = (np.searchsorted(axis_faces, values, side="right")
                       for axis_faces, values in zip(faces.T, flat[inside].T, strict=True))
            result[inside] = self._query_morton(_morton(x, y, z))
        return result.reshape(points.shape[:-1])

    def _query_morton(self, codes):
        shift = 3 * self.brick_bits
        keys = (codes >> shift).astype(np.int64)
        entries = self._buffers["directory"]
        if self.directory == "direct":
            entries = entries[keys]
        else:
            table = self._buffers["hash_keys"]
            slots = _hash_slots(keys, table.size)
            stored = table[slots]
            collision = (stored != _EMPTY_ENTRY) & (stored != keys)
            while collision.any():
                slots[collision] = (slots[collision] + 1) & (table.size - 1)
                stored[collision] = table[slots[collision]]
                collision &= (stored != _EMPTY_ENTRY) & (stored != keys)
            entries = np.where(stored == keys, entries[slots], _EMPTY_ENTRY)

        rows = ((-1 - entries) >> _LOG_BITS) - 1
        fine = entries >= 0
        if fine.any():
            local = codes[fine] & ((1 << shift) - 1)
            word = entries[fine] * max(1, (1 << shift) // 64) + (local >> 6).astype(np.int32)
            mask = self._buffers["masks"][word]
            rank = _popcount(mask << (63 - (local & 63)).astype(np.uint64)).astype(np.int32)
            run = self._buffers["runs"][self._buffers["bases"][word] + rank - 1]
            rows[fine] = (run >> _LOG_BITS) - 1
        return rows

    def to(self, device) -> BrickGrid | CudaBrickGrid:
        """Return this host grid on CPU or upload it to a CUDA device."""
        name = str(device)
        if name == "cpu":
            return self
        if name != "cuda" and not (name.startswith("cuda:") and name[5:].isascii() and name[5:].isdecimal()):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:<index>'")

        from ._brick_grid_cuda import CudaBrickGrid

        return CudaBrickGrid.from_grid(self, device)
