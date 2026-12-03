# Examples

This page lists runnable examples in the repository.

## Point Query

```bash
./.venv/bin/python examples/python/point_query.py
```

Builds a small tree and queries points against it.

## Sphere Slice

```bash
./.venv/bin/python examples/python/sphere_slice.py
```

Builds a sparse sphere and queries a 2D slice.

## Forward Render

```bash
./.venv/bin/python examples/python/forward_render.py --device auto --output docs/assets/forward_render.png
```

Builds a sparse sphere, creates smooth density/color payloads, renders camera
rays, prints timing, and writes a PNG.

![Forward render of a colored sparse sphere](assets/forward_render.png)

## Realtime Viewer

```bash
UV_CACHE_DIR=/tmp/uv-cache uv sync --extra viewer
./.venv/bin/python examples/python/realtime_viewer.py --device auto
```

Useful options:

```bash
./.venv/bin/python examples/python/realtime_viewer.py --device cuda
./.venv/bin/python examples/python/realtime_viewer.py --device cuda --branching wide4
./.venv/bin/python examples/python/realtime_viewer.py --device cuda --scene outputs/nerf_octree/model.svo
```

The viewer defaults to the Octree backend. Use `--backend bricks` to open a
standalone `.svb` or convert a `.svo` scene in memory. Brick rendering requires
CUDA. Scene files need FP32 `sigma` and `color` payloads.

```bash
uv sync --extra viewer --extra bricks
./.venv/bin/python examples/python/realtime_viewer.py --backend bricks --scene scene.svb
```

See [Convert and save a scene](python-api.md#convert-and-save-a-scene) to create
a standalone file from an octree.

Controls:

- Left-click drag orbits around the scene. Brick scenes use the center of their root bounds.
- Mouse wheel: zoom.
- `R`: reset camera.
- `Q` or `Esc`: exit.

## NeRF Octree Reconstruction

```bash
./.venv/bin/python examples/python/reconstruct_nerf_octree.py \
  --data data/nerf \
  --save-svo outputs/nerf_octree/model.svo
```

Optimizes density/color payloads from calibrated Blender/NeRF images, refines
the Octree8 topology between optimization phases, writes debug PNGs, and can
save the final scene as a `.svo` file for the viewer or benchmarks.

## Matched-view Lego evaluation

Compare two trained Blender/NeRF checkpoints with finite FP32 `sigma` and
`color` payloads. The benchmark needs Pillow 10.1 or later. CUDA rendering requires
PyTorch with CUDA support. Octree CUDA rendering also requires a CUDA-enabled
SVO build. Install the `bricks` extra when either scene uses BrickGrid.

```bash
python benchmarks/python/lego_matched_evaluation.py evaluate \
  --data data/nerf \
  --tested scene.svb --tested-label "BrickGrid" \
  --baseline scene.svo --baseline-label "Octree" \
  --output outputs/lego-matched
```

The default is eight Lego test cameras (0, 13, 25, 38, 50, 63, 75, 88) at
800 × 800. Use `--size 200` for a quicker comparison or `--device cpu` for
a pair of Octrees. Set `--scene-scale` to the camera translation scale used
to train both checkpoints. It defaults to 1.0. Both models render identical
rays in chunks with white backgrounds and early stopping disabled. The
benchmark warms up both models on the first view and alternates their timing
order across views and repeats.
CUDA timings synchronize before and after each frame and include assembling
its chunks. Camera generation, data transfer to the host, scoring, and image
writing happen outside the measured interval.

`comparison.png` shows tested output, baseline output, then pixelwise CIELAB
D65 Delta E76 between the two clipped sRGB renders. The legend uses one fixed
scale across the views and saturates at 16 by default (`--max-delta-e`).
Each view directory includes full-size PNGs and an unclipped `delta_e.npy`.
Use the `report` subcommand with `metrics.json` to regenerate the montage.
Evaluation publishes the output directory after all images and metrics have
been written.

The JSON records checkpoint hashes, camera IDs, transforms and scene scale, render
settings, raw timing samples, and per-view and aggregate metrics. PSNR uses
the Blender reference composited over white and resampled to the render
resolution. Rays preserve the source camera field of view when resizing.
Opacity error uses the resampled reference alpha. Foreground PSNR
uses reference alpha above 0.5. Silhouette IoU applies the same threshold to
rendered opacity and reference alpha. The summary averages per-view scores
and takes the median of per-view median render times. Maximum pixel errors
are reported across all views.

Reported CUDA memory peaks cover the paired PyTorch allocations, including
both scenes' tensors. Octree topology allocated by native CUDA code lies
outside those counters.

## Brick Payload Optimization

```bash
uv sync --extra bricks
./.venv/bin/python examples/python/optimize_brick_payloads.py --output fitted.svb
```

Fits density and RGB to synthetic ray observations using CUDA Torch. The script
prints the loss before and after optimization and saves the fitted payloads to
an optional standalone scene for the viewer.

## Experimental Sparse Surface Export

Build the opt-in C++ example and use it to write an indexed triangle OBJ.
The exporter runs on the CPU.

```bash
cmake -S . -B build-sparse-surface -DCMAKE_BUILD_TYPE=Release \
  -DSVO_BUILD_SPARSE_SURFACE=ON -DSVO_ENABLE_CUDA=OFF
cmake --build build-sparse-surface --target svo_sparse_surface -j 2
./build-sparse-surface/svo_sparse_surface sphere 64 0.017 sparse sphere.obj
./build-sparse-surface/svo_sparse_surface density outputs/nerf_octree/model.svo sigma 12 0 sparse model.obj
```

For the analytic `sphere` and `shell` modes, specify a power-of-two grid
resolution and an isovalue. For `density`, specify a V1 `.svo` scene, a named
float32 payload of shape `(N,)` or `(N, 1)`, an isovalue, and a background.
Stored values strictly above the isovalue count as inside. The background must
be below the isovalue. Choose the threshold for the specific scene and payload.

Use `--help` for the argument order and `-` as the output for JSON metrics
without writing an OBJ. A completed OBJ replaces the destination after the write
succeeds. Use `sparse` to skip uniform regions or `dense` to scan
the full lattice with the same contourer. The dense reference is limited to a
resolution of 256 per axis, corresponding to a maximum octree depth of 8 for
density scenes.

Density extraction samples at finest-voxel centers in world coordinates. Each
adaptive leaf contributes its stored value throughout its extent, and empty
space and a one-sample exterior halo use the background. The halo can put
crossings up to half a finest voxel beyond the scene bounds. The interpolated
level set represents a chosen density threshold, with topology sensitive to the
threshold and grid spacing. Thin features can be missed, and exact threshold
ties can produce nonmanifold contacts. Sparse search still emits finest-grid
triangles, so large above-threshold leaves or high triangle counts can be
expensive. Extraction reports an error if the grid samples or surface crossings
are too close to form distinct coordinates in double precision.
