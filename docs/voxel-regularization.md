# Voxel Regularization

Voxel regularization operates on neighboring occupied leaves, independently of
the rays or pixels used for rendering. It is useful for smoothing density,
color, or arbitrary feature payloads during reconstruction.

## Build Adjacency

Build adjacency from an `Octree8` or `Wide4` tree.

```python
adjacency = svo.build_voxel_adjacency(cuda_tree)
print(adjacency.num_edges, adjacency.memory_bytes)
```

CPU trees produce CPU adjacency. CUDA trees build the same topology-derived
graph on CPU and upload it once. The graph connects payload rows across shared
faces of occupied leaves. If a coarse face touches several finer leaves, each
contact contributes its own edge, weighted by the overlapping face area divided
by the distance between leaf centers along the face normal. Both quantities use
the physical root bounds, including when the axis lengths differ. Contacts
between leaves mapped to the same payload row contribute no edge.

Octree8 adjacency uses leaf specs for leaf geometry and payload rows. Wide4
adjacency reads the packed descriptors and payload mapping directly. It
supports mixed-depth descriptors at even binary depths and can rebuild the
graph after loading an existing Wide4 `.svo` file. The Wide4 voxel builder emits
uniform-depth leaves.

Splitting, pruning, and merging invalidate adjacency. Rebuild it after replacing
the active tree. With Octree8 refinement, use the tree returned by
`svo.refine_octree`.

```python
result = svo.refine_octree(...)
cuda_tree = result.cuda_tree
adjacency = svo.build_voxel_adjacency(cuda_tree)
```

## Evaluate A Loss

```python
density_tv = svo.voxel_neighbor_loss(
    adjacency,
    sigma,
    penalty="l2",
)

color_tv = svo.voxel_neighbor_loss(
    adjacency,
    color,
    penalty="huber",
    huber_delta=0.1,
    importance=sigma.detach(),
)

loss = image_loss + 1.0e-4 * density_tv + 1.0e-4 * color_tv
```

Payloads have shape `(P,)` or `(P, C)`. NumPy values use the CPU reference
implementation. CUDA Torch float32 values use native CUDA forward and backward
kernels. Gradients are produced only for `values`; adjacency, topology,
importance, and sampling decisions are non-differentiable.

Provide enough rows to cover the largest payload index referenced by an edge.
An adjacency with no edges accepts zero rows and yields zero loss and zero
CUDA gradients.

Supported penalties:

- `l2`: squared difference, the default.
- `l1`: absolute difference, with zero derivative at an exact match.
- `huber`: quadratic near zero and linear beyond `huber_delta`.

`axis_weights=(x, y, z)` controls directional regularization. `reduction` may
be `mean` or `sum`.

## Large Trees

Exact evaluation uses every face edge. To approximate the loss on a large tree,
select a deterministic subset:

```python
loss = svo.voxel_neighbor_loss(
    adjacency,
    sigma,
    sample_count=50_000,
    seed=step,
)
```

Sampling depends on the traversal order for a given tree layout. The selected
edge indices contain no duplicates for a given call. No edge-index tensor
or CPU-GPU transfer is created per optimization step.

CUDA backward uses atomic accumulation when several edges update the same
payload row. The gradient is mathematically correct, but the lowest floating
point bits may vary between executions.

## Current Limits

- Missing children and root boundaries do not create virtual neighbors.
- Adjacency is derived and is not stored in `.svo` files.
- CUDA regularization supports float32 payloads.
- Arbitrary Python callbacks are not executed inside the native loss kernel.
