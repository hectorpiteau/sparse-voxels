# SVO File Format

The project uses a small custom binary `.svo` file for saved scenes. It is
intended for local experiments, realtime viewer inspection, and benchmark input.

V1 is deliberately plain:

- uncompressed binary data
- little-endian host format
- one octree topology
- optional named payload arrays
- `float32` payload arrays only

The file stores compact runtime topology directly: branching mode, max depth,
root bounds, node descriptors, leaf payload indices, and leaf specs. It does not
store original input voxels or optimizer state.

## Python Usage

Save a tree and payload arrays:

```python
svo.save("model.svo", tree, {"sigma": sigma, "color": color})
```

Load on CPU:

```python
loaded = svo.load("model.svo")
tree = loaded.tree
sigma = loaded.payloads["sigma"]
color = loaded.payloads["color"]
```

Load on CUDA:

```python
loaded = svo.load("model.svo", device="cuda")
cuda_tree = loaded.cuda_tree
sigma = loaded.payloads["sigma"]
color = loaded.payloads["color"]
```

CUDA loading requires a CUDA-enabled `svo` build and CUDA-enabled PyTorch.

## Packed SH inference scenes

`svo.PackedSHScene.save` writes SVO version 2. Version 2 uses the same
topology and array headers as version 1. Its array type IDs include FP32 (1),
uint32 (2), and IEEE binary16 (3). The packed appearance schema is identified
by the version in the array names:

| Name | Type and shape | Contents |
|---|---|---|
| `sigma` | FP32 `(P,)` | Density in payload order |
| `packed_sh_l1_v1_words` | uint32 `(P,)` | One appearance word per payload row |
| `packed_sh_l1_v1_affine` | FP16 `(ceil(P/64), 12, 2)` | Offset and scale for each field in each group of 64 payload rows |

Bits are assigned from least to most significant. The base RGB logits use
5, 5 and 4 bits. The nine SH coefficients then use two bits each, ordered
by world axis XYZ and then color RGB. The affine table uses the same field
order. A decoded value is `offset + scale * code`.

Open these files with `svo.PackedSHScene.load`. Ordinary `svo.save`
continues to produce version 1 files for FP32 payloads. See the
[packed SH Python API](python-api.md#packed-sh-inference) for preparation
and rendering.

## Examples And Benchmarks

The reconstruction example can save the final optimized scene:

```bash
./.venv/bin/python examples/python/reconstruct_nerf_octree.py \
  --data data/nerf \
  --save-svo outputs/nerf_octree/model.svo
```

The realtime viewer can load that scene:

```bash
./.venv/bin/python examples/python/realtime_viewer.py \
  --device cuda \
  --scene outputs/nerf_octree/model.svo
```

Render and raycast benchmarks can consume saved scenes:

```bash
./build-cuda/svo_render_benchmark --scene-file outputs/nerf_octree/model.svo --operation forward
./build-cuda/svo_raycast_benchmark --scene-file outputs/nerf_octree/model.svo
```

Render benchmarks require `sigma` with shape `(P,)` and `color` with shape
`(P, 3)`, where `P` is the payload row count.

## Current Limits

- The format is versioned but not promised stable before `1.0.0`.
- General-purpose compression, memory mapping, checksums, optimizer state, and arbitrary payload
  dtypes are deferred.
- Saving CUDA tensors copies payload data to CPU because file I/O is host-side.

## BrickGrid scenes

Use `.svb` for a standalone brick grid. Version 1 uses little-endian binary
storage for the root bounds, depth, one selected directory, packed run
buffers, and optional named FP32 payloads. Opening the file validates the
packed topology before any requested CUDA upload.
The reader checks the format version. Layout changes require a new format
version. The v1 byte layout is preserved by internal refactors.

```bash
python -m svo.convert_brick_grid model.svo model.svb --directory direct
```

Conversion uses the source octree's leaf specifications and preserves its
payload row IDs. A descriptor-only scene with missing leaf specifications
must be rebuilt with leaf specs before conversion. See the
[BrickGrid Python API](python-api.md#brickgrid) for direct construction and
save/load examples.

### RGB24 BrickGrid inference archives

An `.svbr` version 1 file has an 18-byte little-endian header, a complete
sigma-only `.svb` v1 file, and a compact RGB body.

| Header field | Type | Value |
| --- | --- | --- |
| Magic | 8 bytes | ASCII `SVO-SVBR` |
| Version | uint16 | 1 |
| Embedded size | uint64 | Byte count of the embedded `.svb` |

The embedded grid has exactly one payload, `sigma`, with shape `(P,)`, where
`P` is the grid's payload row count. The RGB body has exactly `3 * P` bytes in
payload row order, with red, green, and blue channels in that order. There
is no padding. Encoding multiplies each normalized FP32 channel by 255 and
rounds to the nearest integer with ties to even. Decoding maps byte values
linearly to `[0, 1]`. Open and save archives through
[the RGB24 Python API](python-api.md#rgb24-inference).
