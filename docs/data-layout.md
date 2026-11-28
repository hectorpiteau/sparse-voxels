# Data Layout

## Coordinate Convention

Voxel coordinates are integer cells in `[0, 2^max_depth)` for each axis.
Normalized query/render coordinates use root bounds `[0, 1]^3` by default.

## Octree8 Descriptor

The default topology uses a compact 64-bit node descriptor:

```cpp
class NodeDescriptor {
    uint64_t bits;
};
```

Packed fields:

- 8-bit child mask.
- 8-bit leaf mask.
- 24-bit child base.
- 24-bit payload base.

Bitwise accessors are used on CPU and CUDA.

### Morton order for uniform construction

The CPU builder sorts uniform Octree8 voxels by their 3D Morton (Z-order)
keys. Each group of three key bits stores the child slot
`x_bit | (y_bit << 1) | (z_bit << 2)` at one level. Counting groups from the
least significant bits, group `max_depth - 1` selects the root child. Voxels in
the same subtree occupy a contiguous range in the sorted input. This gives the
existing ascending child-slot leaf IDs and preserves descriptor layout, payload
mapping, and serialized bytes.

C++ callers can include `<svo/Morton.hpp>` and use
`svo::morton_encode_3d(glm::ivec3)` to sort regular-grid voxels or group them
by a shared octree prefix. Shifting a key right by three bits drops the
finest child slot. The function accepts coordinates in `[0, 2^21)` per axis
and returns a `std::uint64_t` key with 63 usable bits.
`svo::morton_decode_3d(std::uint64_t)` recovers the original coordinate.
Encoding is `constexpr`. Decoding is `constexpr` when GLM enables
`constexpr` vector constructors, as it does in the default build. Both
functions throw `svo::ValidationError` for inputs outside their ranges.
The builder supports grid depths up to 30 by sorting on the upper coordinate
bits first, followed by the low 21 bits per axis.

Wide4 uses its own child-slot order. Adaptive Octree8 keeps the leaf-spec
builder's ordering, which emits a node's direct leaves before descending
into its internal children.

## Wide4 Descriptor

`branching="wide4"` uses a 4x4x4 child grid per node:

```cpp
class WideNodeDescriptor {
    uint64_t child_mask;
    uint64_t leaf_mask;
    uint32_t child_base;
    uint32_t payload_base;
};
```

The child index is:

```text
x2 | (y2 << 2) | (z2 << 4)
```

Each component is in `[0, 3]`. `wide4` consumes two coordinate bits per axis per
level, so `max_depth` must be even.

## Payload Indirection

Leaves map to user payloads through `leaf_payload_indices`:

```text
leaf_id -> payload_index
```

This allows users to compact, reorder, or share payload buffers independently of
topology.

## Adaptive Leaf Specs

Adaptive `Octree8` trees can be rebuilt from variable-depth leaves:

```text
LeafSpec = coord_min: int3, depth: int, payload_index: uint32
```

`coord_min` is expressed in the global `[0, 2^max_depth)` coordinate grid and
must be aligned to the leaf cell size for `depth`. V1 adaptive refinement uses
a rebuild-and-replace model: split/prune/merge decisions create a new leaf spec
list, compact descriptors are rebuilt, and payload tensors are remapped outside
the descriptor storage. `Wide4` adaptive refinement is intentionally deferred.
Root-level adaptive leaves with a deeper split budget are also deferred; use
`leaf_depth >= 1` for reconstruction initialization.

## Current and Future Layout Phases

Current:

- Bit-packed octree8 descriptors.
- Wide4 descriptors for 64-child nodes.
- Compact child and leaf spans.
- CPU/CUDA traversal dispatch by branching mode.
- Wide4 raycast and volume rendering step through each local `4 x 4 x 4`
  child grid with DDA, then use masks and popcount/rank only after an occupied
  child cell is known.
- Experimental CUDA render intervals use a structure-of-arrays layout:
  `ray_index: uint32_t`, `leaf_id: int32_t`, `payload_index: uint32_t`,
  `t_start/t_end: float`, and forward aux `alpha/transmittance: float`.
  Per-ray interval `counts` and prefix-sum `offsets` are `uint32_t`; interval
  mode rejects scenes whose emitted interval stream would overflow that range.
- Optional coarse occupancy acceleration uses a separate CUDA-resident packed
  bitset over `16^3`, `32^3`, or `64^3` macro cells. It is derived from the
  existing tree topology and does not change descriptors, payload ordering, or
  public octree semantics.
- Experimental adaptive `Octree8` topology rebuilds support variable-depth
  leaves through leaf specs. The topology update is non-differentiable; payload
  tensors are copied, split, pruned, or merged between optimization phases.

Planned/future:

- Brick leaves for dense local payloads.
- Homogeneous tile values.
- Relative child pointers.
- Page/block-local offsets.
- Optional compressed attributes.
- Serialization format.
