"""Experimental offline archive for builder-produced, little-endian Octree8 V1 files."""

from __future__ import annotations

import argparse
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_MAGIC = b"SVODAG1\0"
_V1 = struct.Struct("<8sIIIi6f5Q")
_ARCHIVE = struct.Struct("<IIIB")
_DESCRIPTOR = struct.Struct("<Q")
_MAX_BASE = (1 << 24) - 1
_MAX_NODES = 1 << 20
_MAX_V1_BYTES = 128 * 1024 * 1024
_MAX_ARCHIVE_BYTES = 2 * _MAX_V1_BYTES
_ADAPTIVE = 1
_EXPLICIT_MAP = 2

# Child mask, terminal mask, ordered internal child IDs.
_Node = tuple[int, int, tuple[int, ...]]


@dataclass(frozen=True)
class _Scene:
    depth: int
    nodes: int
    leaves: int
    specs: int
    arrays: int

    @property
    def topology_end(self) -> int:
        return _V1.size + 8 * self.nodes + 4 * self.leaves + 20 * self.specs


def _read_v1_header(data: memoryview) -> _Scene:
    if len(data) < _V1.size:
        raise ValueError("truncated V1 header")
    magic, version, endian, branching, depth, *fields = _V1.unpack_from(data)
    if (magic, version, endian) != (b"SVOBIN1\0", 1, 0x01020304):
        raise ValueError("expected a little-endian SVO V1 header")
    *bounds, nodes, wide, leaves, specs, arrays = fields
    if branching != 0 or wide:
        raise ValueError("static DAG requires Octree8 branching")
    if not (0 <= depth <= 30 and nodes <= _MAX_NODES and leaves <= _MAX_BASE):
        raise ValueError("V1 depth or count exceeds static DAG limit")
    if not all(map(math.isfinite, bounds)) or not all(a < b for a, b in zip(bounds[:3], bounds[3:], strict=True)):
        raise ValueError("invalid V1 root bounds")
    if specs not in (0, leaves) or bool(nodes) != bool(leaves):
        raise ValueError("invalid V1 node, leaf, or spec counts")
    return _Scene(depth, nodes, leaves, specs, arrays)


def _validate_arrays(tail: memoryview, array_count: int) -> None:
    # Payload bytes are opaque. Walk only the V1 array envelopes and retain
    # their original order, names, shapes, and float bit patterns.
    offset = 0
    for _ in range(array_count):
        if offset + 8 > len(tail):
            raise ValueError("truncated V1 array header")
        (name_size,) = struct.unpack_from("<Q", tail, offset)
        offset += 8 + name_size
        if not 0 < name_size <= 4096 or offset + 12 > len(tail):
            raise ValueError("invalid V1 array name or header")
        dtype, dimensions = struct.unpack_from("<IQ", tail, offset)
        offset += 12
        if dtype != 1 or dimensions > 8 or offset + 8 * (dimensions + 1) > len(tail):
            raise ValueError("invalid V1 array type or dimensions")
        *shape, size = struct.unpack_from(f"<{dimensions + 1}Q", tail, offset)
        offset += 8 * (dimensions + 1)
        if size != 4 * math.prod(shape) or offset + size > len(tail):
            raise ValueError("invalid V1 array size")
        offset += size
    if offset != len(tail):
        raise ValueError("trailing V1 array data")


def _intern_tree(descriptors: memoryview, scene: _Scene) -> list[_Node]:
    words = np.frombuffer(descriptors, dtype="<u8").tolist()
    visited = bytearray(scene.nodes)
    by_depth: list[dict[_Node, int]] = [{} for _ in range(scene.depth + 1)]
    dag: list[_Node] = []

    def visit(index: int, depth: int) -> int:
        if index >= scene.nodes or visited[index]:
            raise ValueError("V1 descriptors must form a tree")
        visited[index] = 1
        word = words[index]
        children, terminal = word & 255, (word >> 8) & 255
        if not children or terminal & ~children:
            raise ValueError("invalid V1 node masks")
        start = (word >> 16) & _MAX_BASE
        count = (children ^ terminal).bit_count()
        if count and depth + 1 >= scene.depth:
            raise ValueError("V1 internal child beyond the depth limit")
        refs = tuple(visit(start + rank, depth + 1) for rank in range(count))
        # Dict lookup hashes the candidate, then compares the complete tuple.
        # Matching child IDs already imply exact equality of those subtrees.
        key = (children, terminal, refs)
        table = by_depth[depth]
        node_id = table.get(key)
        if node_id is None:
            node_id = len(dag)
            table[key] = node_id
            dag.append(key)
        return node_id

    if scene.nodes:
        visit(0, 0)
        if 0 in visited:
            raise ValueError("V1 has unreachable descriptors")
    return dag


def _ref_width(count: int) -> int:
    return max(1, ((count - 1).bit_length() + 7) // 8)


def _dag_bytes(dag: list[_Node]) -> bytearray:
    width = _ref_width(len(dag))
    result = bytearray()
    for children, terminal, refs in dag:
        result.extend((children, terminal))
        for ref in refs:
            result.extend(ref.to_bytes(width, "little"))
    return result


def _read_dag(data: memoryview, count: int) -> list[_Node]:
    width = _ref_width(count)
    dag: list[_Node] = []
    offset = 0
    for node_id in range(count):
        if offset + 2 > len(data):
            raise ValueError("truncated DAG node")
        children, terminal = data[offset : offset + 2]
        offset += 2
        end = offset + width * (children ^ terminal).bit_count()
        if not children or terminal & ~children or end > len(data):
            raise ValueError("invalid DAG node masks or reference span")
        refs = tuple(int.from_bytes(data[i : i + width], "little") for i in range(offset, end, width))
        if any(ref >= node_id for ref in refs):
            raise ValueError("DAG references must point to earlier nodes")
        dag.append((children, terminal, refs))
        offset = end
    if offset != len(data):
        raise ValueError("trailing DAG node data")
    return dag


def _leaf_specs(terminals: list[tuple[int, ...]], mapping: bytes | memoryview, scene: _Scene) -> bytes:
    if not scene.specs:
        return b""
    specs = np.empty((scene.specs, 5), dtype="<i4")
    specs[:, 4] = np.frombuffer(mapping, dtype="<i4")
    x, y, z, depth, masks, leaf_ids = np.asarray(terminals, dtype=np.int32).T
    sizes = 1 << (scene.depth - depth)
    for slot in range(8):
        present = (masks & (1 << slot)) != 0
        rows = leaf_ids[present]
        steps = sizes[present]
        specs[rows, 0] = x[present] + (slot & 1) * steps
        specs[rows, 1] = y[present] + ((slot >> 1) & 1) * steps
        specs[rows, 2] = z[present] + (slot >> 2) * steps
        specs[rows, 3] = depth[present]
        leaf_ids += present
    return specs.tobytes()


def _expand(
    dag: list[_Node], scene: _Scene, mapping: bytes | memoryview, adaptive: bool
) -> tuple[bytearray, bytes]:
    descriptors = bytearray(8 * scene.nodes)
    terminals: list[tuple[int, ...]] = []
    depths = bytearray(len(dag))
    next_node = int(bool(dag))
    next_leaf = 0

    def emit(node_id: int, index: int, depth: int, x: int, y: int, z: int) -> None:
        nonlocal next_node, next_leaf
        if depths[node_id] not in (0, depth + 1):
            raise ValueError("DAG node cannot be shared across depths")
        depths[node_id] = depth + 1
        children, terminal, refs = dag[node_id]
        leaf_depth = depth + 1
        if scene.depth == 0:
            if (children, terminal) != (1, 1):
                raise ValueError("invalid root-only DAG")
            leaf_depth = 0
        elif leaf_depth > scene.depth or (refs and leaf_depth == scene.depth):
            raise ValueError("DAG child beyond V1 maximum depth")
        if terminal and not adaptive and leaf_depth != scene.depth:
            raise ValueError("uniform V1 layout cannot contain coarse leaves")

        child_base, leaf_base = next_node, next_leaf
        next_node += len(refs)
        next_leaf += terminal.bit_count()
        if next_node > scene.nodes or next_leaf > scene.leaves:
            raise ValueError("DAG expansion exceeds V1 section counts")

        # Both builders reserve sibling node slots before recursively
        # emitting them. The uniform builder zeros otherwise unused bases.
        word = children | (terminal << 8)
        if (adaptive and scene.depth > 0) or refs:
            word |= child_base << 16
        if adaptive or terminal:
            word |= leaf_base << 40
        _DESCRIPTOR.pack_into(descriptors, 8 * index, word)
        if terminal and scene.specs:
            terminals.append((x, y, z, leaf_depth, terminal, leaf_base))

        mask = children ^ terminal
        size = 1 << (scene.depth - leaf_depth)
        for rank, ref in enumerate(refs):
            bit = mask & -mask
            slot = bit.bit_length() - 1
            mask ^= bit
            emit(
                ref,
                child_base + rank,
                leaf_depth,
                x + (slot & 1) * size,
                y + ((slot >> 1) & 1) * size,
                z + (slot >> 2) * size,
            )

    if dag:
        emit(len(dag) - 1, 0, 0, 0, 0, 0)
    if next_node != scene.nodes or next_leaf != scene.leaves or 0 in depths:
        raise ValueError("DAG expansion does not match V1 counts or has unreachable nodes")
    return descriptors, _leaf_specs(terminals, mapping, scene)


def _identity_map(leaves: int) -> bytes:
    return np.arange(leaves, dtype="<u4").tobytes()


def encode(v1: bytes) -> bytes:
    """Build a deterministic occupancy archive from an exact-restorable V1 file."""
    data = memoryview(v1)
    scene = _read_v1_header(data)
    if len(data) > _MAX_V1_BYTES or scene.topology_end > _MAX_V1_BYTES:
        raise ValueError("V1 size exceeds static DAG limit")
    if scene.topology_end > len(data):
        raise ValueError("truncated V1 topology")
    nodes_end = _V1.size + 8 * scene.nodes
    map_end = nodes_end + 4 * scene.leaves
    descriptors, mapping = data[_V1.size : nodes_end], data[nodes_end : map_end]
    tail = data[scene.topology_end :]
    _validate_arrays(tail, scene.arrays)
    dag = _intern_tree(descriptors, scene)

    words = np.frombuffer(descriptors, dtype="<u8")
    # A builder-produced adaptive terminal node has a nonzero child base,
    # including at the deepest level. The depth-zero layouts are identical.
    adaptive = bool(np.any(((words & 255) == ((words >> 8) & 255)) & (((words >> 16) & _MAX_BASE) != 0)))
    expected_nodes, expected_specs = _expand(dag, scene, mapping, adaptive)
    if descriptors != expected_nodes or data[map_end : scene.topology_end] != expected_specs:
        raise ValueError("V1 descriptors or leaf specs are outside the canonical builder layouts")

    flags = _ADAPTIVE if adaptive else 0
    explicit_map = mapping != _identity_map(scene.leaves)
    if explicit_map:
        flags |= _EXPLICIT_MAP
    topology = _dag_bytes(dag)
    header = _ARCHIVE.pack(len(dag), len(topology), zlib.crc32(data), flags)
    return b"".join((_MAGIC, data[:_V1.size], header, topology, mapping if explicit_map else b"", tail))


@dataclass(frozen=True)
class _ArchiveParts:
    scene: _Scene
    v1_header: memoryview
    dag_count: int
    checksum: int
    flags: int
    dag: memoryview
    mapping: memoryview
    arrays: memoryview


def _archive_parts(archive: bytes) -> _ArchiveParts:
    data = memoryview(archive)
    fixed = len(_MAGIC) + _V1.size + _ARCHIVE.size
    if len(data) < fixed or data[: len(_MAGIC)] != _MAGIC:
        raise ValueError("invalid static DAG archive header")
    if len(data) > _MAX_ARCHIVE_BYTES:
        raise ValueError("archive size exceeds static DAG limit")
    v1_header = data[len(_MAGIC) : len(_MAGIC) + _V1.size]
    scene = _read_v1_header(v1_header)
    count, dag_size, checksum, flags = _ARCHIVE.unpack_from(data, len(_MAGIC) + _V1.size)
    if flags & ~(_ADAPTIVE | _EXPLICIT_MAP) or not 0 <= count <= scene.nodes or bool(count) != bool(scene.nodes):
        raise ValueError("invalid static DAG flags or node count")
    if not 2 * count <= dag_size <= (2 + 8 * _ref_width(count)) * count:
        raise ValueError("invalid static DAG topology size")
    dag_end = fixed + dag_size
    map_end = dag_end + (4 * scene.leaves if flags & _EXPLICIT_MAP else 0)
    if map_end > len(data):
        raise ValueError("truncated static DAG sections")
    arrays = data[map_end:]
    if scene.topology_end + len(arrays) > _MAX_V1_BYTES:
        raise ValueError("expanded V1 size exceeds static DAG limit")
    return _ArchiveParts(scene, v1_header, count, checksum, flags, data[fixed:dag_end], data[dag_end:map_end], arrays)


def restore(archive: bytes) -> bytes:
    """Expand an archive to the original V1 bytes and verify its checksum."""
    parts = _archive_parts(archive)
    _validate_arrays(parts.arrays, parts.scene.arrays)
    dag = _read_dag(parts.dag, parts.dag_count)
    mapping = parts.mapping if parts.flags & _EXPLICIT_MAP else _identity_map(parts.scene.leaves)
    nodes, specs = _expand(dag, parts.scene, mapping, bool(parts.flags & _ADAPTIVE))
    v1 = b"".join((parts.v1_header, nodes, mapping, specs, parts.arrays))
    if zlib.crc32(v1) != parts.checksum:
        raise ValueError("restored V1 checksum mismatch")
    return v1


def archive_stats(archive: bytes) -> dict[str, int]:
    """Describe archived sections and estimate topology with fixed 32-bit child IDs."""
    parts = _archive_parts(archive)
    dag = _read_dag(parts.dag, parts.dag_count)
    edges = sum(len(refs) for _, _, refs in dag)
    scene = parts.scene
    return {
        "archive_bytes": len(archive),
        "v1_bytes": scene.topology_end + len(parts.arrays),
        "v1_descriptor_bytes": 8 * scene.nodes,
        "v1_occurrence_map_bytes": 4 * scene.leaves,
        "v1_leaf_spec_bytes": 20 * scene.specs,
        "dag_topology_bytes": len(parts.dag),
        "dag_topology_estimate_u32_bytes": 2 * len(dag) + 4 * edges,
        "dag_nodes": len(dag),
        "dag_internal_edges": edges,
        "expanded_nodes": scene.nodes,
        "leaves": scene.leaves,
        "occurrence_map_bytes": len(parts.mapping),
        "array_section_bytes": len(parts.arrays),
        "archive_header_bytes": len(archive) - len(parts.dag) - len(parts.mapping) - len(parts.arrays),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "unpack"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack = args.operation == "pack"
    limit = _MAX_V1_BYTES if pack else _MAX_ARCHIVE_BYTES
    try:
        with args.source.open("rb") as source:
            contents = source.read(limit + 1)
        if len(contents) > limit:
            raise ValueError("input size exceeds static DAG limit")
        output = encode(contents) if pack else restore(contents)
        with args.destination.open("xb") as destination:
            destination.write(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
