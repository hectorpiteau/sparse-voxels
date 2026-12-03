# Python API

The Python package is a thin pybind11 layer over the C++/CUDA core. CPU paths use
NumPy arrays. CUDA hot paths use a CUDA-owned octree and CUDA Torch tensors.

## Public Imports

```python
import svo

svo.Octree
svo.PackedSHScene
svo.Camera
svo.CameraIntrinsics
svo.CameraConvention
svo.BranchingMode
svo.VolumeRenderer
svo.render_volume
svo.refine_octree
svo.build_voxel_adjacency
svo.voxel_neighbor_loss
svo.sample_trilinear
svo.gather_payload
svo.cuda_enabled
svo.build_info
```

## Build

```python
tree = svo.Octree.from_voxels(coords, max_depth=8, device="cpu")
```

Optional payload remapping:

```python
tree = svo.Octree.from_voxels(
    coords,
    max_depth=8,
    payload_indices=payload_indices,
)
```

Branching modes:

```python
octree8 = svo.Octree.from_voxels(coords, max_depth=8, branching="octree8")
wide4 = svo.Octree.from_voxels(coords, max_depth=8, branching="wide4")
```

`wide4` requires an even `max_depth`.

Adaptive `Octree8` construction can use variable-depth leaf specs:

```python
tree = svo.Octree.from_leaf_specs(
    coord_min,
    depths,
    payload_indices,
    max_depth=8,
)
```

`tree.leaf_specs` returns `(coord_min, depths, payload_indices)` in leaf order.
For reconstruction experiments, initialize a coarse grid while preserving a
deeper split budget:

```python
tree = svo.Octree.full_grid(max_depth=8, leaf_depth=3)
```

`leaf_depth=0` is only supported when `max_depth=0` in the current descriptor
model; use `leaf_depth=1` or deeper for adaptive reconstruction.

## Query

```python
leaf_ids = tree.query(points)
payload_indices = tree.query(points, return_payload_indices=True)
```

Input shape is `(N, 3)` with dtype `float32` or `float64`.

## CUDA-Owned Tree

```python
cuda_tree = tree.to("cuda")
```

CUDA query with Torch tensors:

```python
points = torch.rand(100_000, 3, device="cuda")
ids = cuda_tree.query(points)
```

CUDA outputs stay on GPU for Torch input.

## Raycast

```python
hit_mask, leaf_ids, t, positions, depths = tree.raycast(origins, directions)
```

`origins` and `directions` can be shaped `(N, 3)` or `(H, W, 3)`.

## Payload Gather

```python
features = torch.randn(tree.num_leaves, 16, device="cuda")
sampled = svo.gather_payload(features, leaf_ids_cuda, fill_value=0.0)
```

`gather_payload` supports NumPy and Torch tensors and uses `-1` as miss.

## Rendering

```python
rgb, depth, opacity = svo.render_volume(
    tree,
    origins,
    directions,
    sigma,
    color,
    render_strategy="direct",
)
```

CPU rendering uses NumPy. CUDA autograd rendering uses Torch CUDA tensors with a
CUDA-owned tree. `render_strategy="intervals"` is an experimental CUDA Torch
path that saves compact interval buffers for backward reuse; CPU interval
rendering is not implemented. Supply `bounded_interval_capacity` with that
strategy to try bounded emission with exact fallback on overflow. The option is
also available on `VolumeRenderer`. `render_strategy="auto"` currently maps to
`"direct"`. See [PyTorch rendering](pytorch-rendering.md#render-strategies) for
capacity sizing and memory costs.

## Packed SH inference

`PackedSHScene` quantizes fitted first-order spherical harmonics for direct
CUDA rendering of an Octree8. Start with a CPU Octree8 and finite NumPy FP32
arrays in payload order. Density has shape `(P,)`, base RGB logits have shape
`(P, 3)`, and SH coefficients have shape `(P, 3, 3)` with axes XYZ and
channels RGB. The renderer evaluates each leaf's color as
`sigmoid(base + sum(coefficients * basis, axis=XYZ))`, with
`basis = -sqrt(3 / (4*pi)) * normalize(ray_direction)` in world coordinates.

```python
scene = svo.PackedSHScene(tree, sigma, color_logits, sh_l1)
scene.save("packed.svo")

packed = svo.PackedSHScene.load("packed.svo").to("cuda")
rgb, depth, opacity = packed.render(
    origins, directions, background_color=(1.0, 1.0, 1.0)
)
```

Upload once and reuse the CUDA scene. It owns the device topology, FP32
density, packed words, and affine table. Pass contiguous FP32 Torch CUDA ray
tensors of the same shape with last dimension 3, on the device used for upload.
Outputs follow the ray batch shape and use the current PyTorch CUDA stream.
When using multiple streams, establish dependencies for the ray producers and
output consumers with the usual PyTorch stream waits.

A single ray with shape `(3,)` returns RGB with shape `(3,)` and scalar
depth and opacity. Packed rendering requires rays without gradients. Upload
and render on a stream outside CUDA graph capture. Packed rendering supports
direct Octree8 traversal, near and far planes, background color, and early
stopping. Coefficient fitting uses the original floating-point parameters.
See the [packed file layout](file-format.md#packed-sh-inference-scenes).

## Adaptive Refinement

`svo.refine_octree(...)` performs a discrete rebuild-and-replace topology step:

```python
result = svo.refine_octree(
    tree,
    sigma,
    color,
    split_threshold=1.0,
    prune_threshold=0.01,
    merge_threshold=0.05,
    growth_policy="ranked",
)
tree = result.tree
sigma = result.sigma
color = result.color
```

CUDA Torch payload remapping stays on CUDA when called with a CUDA-owned tree.
The compact topology is rebuilt on CPU from leaf specs and reuploaded. V1 is
experimental, `Octree8`-only, and requires one payload row per leaf.
The default `growth_policy="error"` rejects rebuilds above
`max_leaf_growth`. Use `"ranked"` to select the highest-scoring splits that fit
the limit and defer the remaining candidates.

## BrickGrid

`svo.BrickGrid` stores fixed voxel topology in a packed Morton brick layout.
Build, query, and save a grid with NumPy on CPU:

```python
import numpy as np
import svo

coords = np.array([[0, 0, 0], [2, 1, 0]], dtype=np.int32)
grid = svo.BrickGrid.from_voxels(coords, max_depth=2, directory="direct")
rows = grid.query(np.array([[0.125, 0.125, 0.125], [0.625, 0.375, 0.125]], dtype=np.float32))
assert rows.tolist() == [0, 1]
```

`from_voxels` takes integer coordinates at `max_depth`.
`from_leaf_specs(coords, depths, ...)` takes aligned cell minima on the same
integer lattice and accepts a separate depth for each cell. The maximum depth
range is 0 through 10. Queries use half-open cells and return `-1` for empty
space or points outside the root. Supply `payload_indices` to share rows or
keep gaps. Allocate payloads using `grid.num_payload_rows`, which is one past
the highest encoded row, or zero for an empty grid.

The default `directory="direct"` indexes a dense array of brick slots.
`directory="hash"` stores occupied brick slots in a hash table, which can save
topology memory when relatively few slots are occupied. Coarse leaves can span
many brick slots. In that case a hash table can take more memory and time to
build. Inspect `grid.directory` and `grid.topology_bytes` to compare layouts.

`grid.to("cuda")` returns a `svo.CudaBrickGrid` with the packed topology on the
selected device. Use it to render, inspect topology size, or transfer back to
CPU with `owner.to("cpu")`. Point queries are available on the host grid.

### Convert and save a scene

`BrickGrid.from_octree` preserves the source scene's root bounds and payload row
indices. A standalone `.svb` stores the selected brick directory, topology,
and optional named FP32 payload arrays. Each array's leading dimension must
equal `grid.num_payload_rows`.

```python
import svo

scene = svo.load("scene.svo")
grid = svo.BrickGrid.from_octree(scene.tree, directory="hash")
svo.save_brick_grid("scene.svb", grid, scene.payloads)

loaded = svo.load_brick_grid("scene.svb")
assert loaded.grid.directory == "hash"
```

`load_brick_grid` returns a `svo.LoadedBrickGrid`. Its `grid` and `payloads`
are a host `BrickGrid` and NumPy arrays by default. With `device="cuda"` they
are a `CudaBrickGrid` and Torch tensors on the selected device.

See [PyTorch rendering](pytorch-rendering.md#brickgrid-rendering) for CUDA
usage and [Examples](examples.md#realtime-viewer) for opening the scene.

### RGB24 inference

For a fixed scene with normalized RGB, use `RGB24BrickGrid` to store each
payload row's color in three bytes on disk and on CUDA. It keeps topology
and FP32 sigma byte-exact. The CUDA renderer decodes colors during traversal
and returns RGB, depth, and opacity without gradients.

```python
import svo

source = svo.load_brick_grid("scene.svb")
scene = svo.RGB24BrickGrid.from_rgb(source.grid, source.payloads["sigma"], source.payloads["color"])
svo.save_rgb24_brick_grid("scene.svbr", scene)

model = svo.load_rgb24_brick_grid("scene.svbr", device="cuda:0")
# Both ray tensors are contiguous FP32 on cuda:0, shaped (N, 3) or (H, W, 3).
rgb, depth, opacity = model.render(origins, directions, background_color=(1, 1, 1))
```

Encoding takes one FP32 sigma and three finite FP32 color components in
`[0, 1]` per payload row. NumPy arrays and Torch tensors are accepted. Torch
inputs are detached and copied to CPU as needed. The host scene owns
read-only copies of sigma and RGB24. Use `scene.decode_rgb()` to inspect
the quantized color as a new NumPy FP32 array.

Archive creation and loading on CPU only require NumPy. CUDA rendering uses
the [BrickGrid Torch and Triton dependencies](pytorch-rendering.md#brickgrid-rendering).
`scene.to("cuda:0")` uploads the compact scene, and `model.to("cpu")` copies it
back for inspection or saving. Render uses the model device's current
PyTorch stream. Order producers on other streams before rendering or copying
between devices. Render options match `CudaBrickGrid.render`.

See the [.svbr file layout](file-format.md#rgb24-brickgrid-inference-archives).
Run `python benchmarks/python/brickgrid_rgb24_benchmark.py --help` for the
source benchmark.
