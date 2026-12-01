"""Reconstruct a Blender/NeRF scene with an adaptive sparse voxel octree.

This is a small CUDA-first experiment script. It optimizes view-independent
density and RGB payloads from photometric RGB loss, periodically rebuilds the
Octree8 topology from density thresholds, and saves PNG checkpoints.

Example:
    ./.venv/bin/python examples/python/reconstruct_nerf_octree.py --data data/nerf --steps 2000

    ./.venv/bin/python examples/python/reconstruct_nerf_octree.py \
        --transforms-json datab/pierredata_processed/transforms.json \
        --image-root datab/pierredata_processed \
        --scene-scale 0.01 \
        --root-size 5.0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import time
import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import svo

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class NerfFrame:
    image_path: Path
    transform_matrix: np.ndarray


@dataclass(frozen=True)
class NerfDataset:
    images: np.ndarray
    origins: np.ndarray
    directions: np.ndarray
    foreground_indices: np.ndarray
    background_indices: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class LoadedFrame:
    image: np.ndarray
    foreground_mask: np.ndarray
    origins: np.ndarray
    directions: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class CudaNerfDataset:
    images: Any
    origins: Any
    directions: Any
    foreground_indices: Any
    background_indices: Any
    width: int
    height: int
    image_count: int
    pixels_per_image: int


class RayTileGrouping:
    """Stable grouping by camera and Morton-ordered image tiles."""

    def __init__(self, torch: Any, width: int, height: int, tile_size: int, device: str) -> None:
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")

        tile_x = np.arange(width, dtype=np.int64) // tile_size
        tile_y = np.arange(height, dtype=np.int64) // tile_size
        bits = ((max(width, height) - 1) // tile_size).bit_length()
        morton_x = np.zeros_like(tile_x)
        morton_y = np.zeros_like(tile_y)
        for bit in range(bits):
            morton_x |= ((tile_x >> bit) & 1) << (2 * bit)
            morton_y |= ((tile_y >> bit) & 1) << (2 * bit + 1)
        pixel_keys = (morton_y[:, None] | morton_x[None, :]).reshape(-1)
        self._pixel_keys = torch.as_tensor(pixel_keys, device=device)
        self._camera_stride = 1 << (2 * bits)

    def permutation(self, image_indices: Any, pixel_indices: Any) -> Any:
        """Return indices into the original batch in grouped order."""
        keys = image_indices * self._camera_stride + self._pixel_keys.index_select(0, pixel_indices)
        return keys.argsort(stable=True)


def invert_ray_permutation(torch: Any, order: Any) -> Any:
    """Return indices that restore the original order via index_select."""
    positions = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    return torch.empty_like(order).scatter_(0, order, positions)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", checksum)


def _paeth_predictor(left: int, above: int, upper_left: int) -> int:
    estimate = left + above - upper_left
    dist_left = abs(estimate - left)
    dist_above = abs(estimate - above)
    dist_upper_left = abs(estimate - upper_left)
    if dist_left <= dist_above and dist_left <= dist_upper_left:
        return left
    if dist_above <= dist_upper_left:
        return above
    return upper_left


def read_png_rgba(path: Path) -> np.ndarray:
    """Read a non-interlaced 8-bit RGB/RGBA PNG as float32 RGBA in [0, 1]."""
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path} is not a PNG file")

    offset = len(PNG_SIGNATURE)
    width = height = color_type = bit_depth = interlace = None
    compressed_parts: list[bytes] = []
    while offset < len(data):
        chunk_size = struct.unpack(">I", data[offset : offset + 4])[0]
        tag = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + chunk_size]
        offset += 12 + chunk_size
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _compression, _filter, interlace = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            compressed_parts.append(payload)
        elif tag == b"IEND":
            break

    if width is None or height is None or color_type is None or bit_depth is None or interlace is None:
        raise ValueError(f"{path} is missing PNG header data")
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        raise ValueError("only non-interlaced 8-bit RGB/RGBA PNGs are supported")

    channels = 4 if color_type == 6 else 3
    row_bytes = width * channels
    raw = zlib.decompress(b"".join(compressed_parts))
    expected = height * (row_bytes + 1)
    if len(raw) != expected:
        raise ValueError(f"{path} has unexpected decompressed PNG size")

    rows = np.empty((height, row_bytes), dtype=np.uint8)
    previous = np.zeros(row_bytes, dtype=np.uint8)
    cursor = 0
    for row_index in range(height):
        filter_type = raw[cursor]
        cursor += 1
        encoded = np.frombuffer(raw[cursor : cursor + row_bytes], dtype=np.uint8).copy()
        cursor += row_bytes
        decoded = np.empty_like(encoded)
        for byte_index in range(row_bytes):
            left = decoded[byte_index - channels] if byte_index >= channels else np.uint8(0)
            above = previous[byte_index]
            upper_left = previous[byte_index - channels] if byte_index >= channels else np.uint8(0)
            encoded_value = int(encoded[byte_index])
            if filter_type == 0:
                value = encoded_value
            elif filter_type == 1:
                value = encoded_value + int(left)
            elif filter_type == 2:
                value = encoded_value + int(above)
            elif filter_type == 3:
                value = encoded_value + ((int(left) + int(above)) // 2)
            elif filter_type == 4:
                value = encoded_value + _paeth_predictor(int(left), int(above), int(upper_left))
            else:
                raise ValueError(f"{path} uses unsupported PNG filter {filter_type}")
            decoded[byte_index] = value & 0xFF
        rows[row_index] = decoded
        previous = decoded

    image = rows.reshape(height, width, channels).astype(np.float32) / 255.0
    if channels == 3:
        alpha = np.ones((height, width, 1), dtype=np.float32)
        image = np.concatenate([image, alpha], axis=-1)
    return image


def write_png_rgb(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a uint8 RGB array")

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _channels = image.shape
    raw_rows = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    png = PNG_SIGNATURE
    png += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(raw_rows, level=9))
    png += _png_chunk(b"IEND", b"")
    path.write_bytes(png)


def composite_rgba_white(image: np.ndarray) -> np.ndarray:
    rgb = image[..., :3]
    alpha = image[..., 3:4]
    return rgb * alpha + (1.0 - alpha)


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(float(mse), 1.0e-12))


def make_root_bounds(root_center: tuple[float, float, float] | list[float], root_size: float) -> np.ndarray:
    center = np.asarray(root_center, dtype=np.float32)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("root_center must contain three finite values")
    if not np.isfinite(root_size) or root_size <= 0.0:
        raise ValueError("root_size must be finite and positive")
    half_extent = np.float32(root_size * 0.5)
    return np.stack([center - half_extent, center + half_extent]).astype(np.float32)


def image_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def _sample_flat_indices(total_count: int, sample_count: int, seed: int) -> np.ndarray:
    if sample_count <= 0 or sample_count >= total_count:
        return np.arange(total_count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.choice(total_count, size=sample_count, replace=False).astype(np.int64)


def _ray_aabb_intersections(origins: np.ndarray, directions: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origins = np.asarray(origins, dtype=np.float32)
    directions = np.asarray(directions, dtype=np.float32)
    bounds = np.asarray(bounds, dtype=np.float32)
    eps = np.float32(1.0e-8)
    t_near = np.full(origins.shape[0], -np.inf, dtype=np.float32)
    t_far = np.full(origins.shape[0], np.inf, dtype=np.float32)
    valid = np.ones(origins.shape[0], dtype=bool)

    for axis in range(3):
        ray_o = origins[:, axis]
        ray_d = directions[:, axis]
        slab_min = bounds[0, axis]
        slab_max = bounds[1, axis]
        parallel = np.abs(ray_d) < eps
        valid &= ~parallel | ((ray_o >= slab_min) & (ray_o <= slab_max))

        non_parallel = ~parallel
        t0 = np.full(origins.shape[0], -np.inf, dtype=np.float32)
        t1 = np.full(origins.shape[0], np.inf, dtype=np.float32)
        inv_d = np.empty(origins.shape[0], dtype=np.float32)
        inv_d[non_parallel] = 1.0 / ray_d[non_parallel]
        t_axis0 = (slab_min - ray_o[non_parallel]) * inv_d[non_parallel]
        t_axis1 = (slab_max - ray_o[non_parallel]) * inv_d[non_parallel]
        t0[non_parallel] = np.minimum(t_axis0, t_axis1)
        t1[non_parallel] = np.maximum(t_axis0, t_axis1)
        t_near = np.maximum(t_near, t0)
        t_far = np.minimum(t_far, t1)

    hit = valid & (t_far >= np.maximum(t_near, 0.0))
    return hit, t_near, t_far


def _print_float_stats(name: str, values: np.ndarray) -> None:
    if values.size == 0:
        print(f"{name}=empty")
        return
    print(
        f"{name}_min={float(values.min()):.6g} "
        f"{name}_mean={float(values.mean()):.6g} "
        f"{name}_p95={float(np.percentile(values, 95)):.6g} "
        f"{name}_max={float(values.max()):.6g}"
    )


def print_root_diagnostics(dataset: NerfDataset, root_bounds: np.ndarray, sample_count: int, seed: int) -> None:
    total_rays = int(dataset.image_count * dataset.pixels_per_image) if hasattr(dataset, "image_count") else int(
        dataset.origins.shape[0] * dataset.origins.shape[1]
    )
    flat_indices = _sample_flat_indices(total_rays, sample_count, seed)
    image_indices = flat_indices // dataset.origins.shape[1]
    pixel_indices = flat_indices % dataset.origins.shape[1]
    origins = dataset.origins[image_indices, pixel_indices]
    directions = dataset.directions[image_indices, pixel_indices]
    direction_norms = np.linalg.norm(directions, axis=1)
    hit, t_near, t_far = _ray_aabb_intersections(origins, directions, root_bounds)
    t_enter = np.maximum(t_near[hit], 0.0)
    segment_lengths = t_far[hit] - t_enter

    center_pixel = (dataset.height // 2) * dataset.width + (dataset.width // 2)
    center_origins = dataset.origins[:, center_pixel]
    center_directions = dataset.directions[:, center_pixel]
    center_hit, center_t_near, center_t_far = _ray_aabb_intersections(center_origins, center_directions, root_bounds)
    center_t_enter = np.maximum(center_t_near[center_hit], 0.0)
    center_lengths = center_t_far[center_hit] - center_t_enter

    image_signal = np.any(np.abs(dataset.images - 1.0) > 0.02, axis=-1)
    print(
        "root_diag "
        f"sampled_rays={flat_indices.size} total_rays={total_rays} "
        f"root_bounds={np.asarray(root_bounds).tolist()}"
    )
    print(
        "root_diag "
        f"ray_hit_fraction={float(hit.mean()):.6f} hit_rays={int(hit.sum())} "
        f"center_hit_fraction={float(center_hit.mean()):.6f} center_hits={int(center_hit.sum())}/{center_hit.size}"
    )
    _print_float_stats("root_diag_direction_norm", direction_norms)
    _print_float_stats("root_diag_segment_length", segment_lengths)
    _print_float_stats("root_diag_center_segment_length", center_lengths)
    print(
        "root_diag "
        f"target_rgb_min={float(dataset.images.min()):.6g} "
        f"target_rgb_mean={float(dataset.images.mean()):.6g} "
        f"target_rgb_max={float(dataset.images.max()):.6g} "
        f"non_white_pixel_fraction={float(image_signal.mean()):.6f}"
    )


def load_transforms(
    data_dir: Path,
    split: str,
    *,
    transforms_json: Path | None,
    image_root: Path | None,
    scene_scale: float,
) -> tuple[float, list[NerfFrame]]:
    if not math.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("scene_scale must be finite and positive")
    transform_path = transforms_json if transforms_json is not None else data_dir / f"transforms_{split}.json"
    root = image_root if image_root is not None else transform_path.parent
    with transform_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    camera_angle_x = float(metadata["camera_angle_x"])
    frames = []
    for frame in metadata["frames"]:
        relative_path = Path(frame["file_path"])
        image_path = relative_path if relative_path.is_absolute() else root / relative_path
        if image_path.suffix == "":
            image_path = image_path.with_suffix(".png")
        elif not image_path.exists():
            png_path = Path(f"{image_path}.png")
            if png_path.exists():
                image_path = png_path
        transform_matrix = np.asarray(frame["transform_matrix"], dtype=np.float32).copy()
        transform_matrix[:3, 3] *= np.float32(scene_scale)
        frames.append(
            NerfFrame(
                image_path=image_path,
                transform_matrix=transform_matrix,
            )
        )
    return camera_angle_x, frames


def camera_rays_from_blender(
    transform_matrix: np.ndarray,
    *,
    width: int,
    height: int,
    camera_angle_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    c2w = np.asarray(transform_matrix, dtype=np.float32)
    origin = c2w[:3, 3]
    forward = -c2w[:3, 2]
    up = c2w[:3, 1]
    target = origin + forward
    focal = 0.5 * float(width) / math.tan(0.5 * float(camera_angle_x))
    intrinsics = svo.CameraIntrinsics(width, height, focal, focal, 0.5 * width, 0.5 * height)
    camera = svo.Camera.from_intrinsics(
        origin=origin,
        target=target,
        up=up,
        intrinsics=intrinsics,
        convention=svo.CameraConvention.OpenGL,
    )
    return camera.generate_rays()



def load_frame(frame: NerfFrame, camera_angle_x: float, foreground_alpha_threshold: float) -> LoadedFrame:
    rgba = read_png_rgba(frame.image_path)
    rgb = composite_rgba_white(rgba)
    foreground_mask = rgba[..., 3] > foreground_alpha_threshold
    height, width = rgb.shape[:2]
    ray_origins, ray_directions = camera_rays_from_blender(
        frame.transform_matrix,
        width=int(width),
        height=int(height),
        camera_angle_x=camera_angle_x,
    )
    return LoadedFrame(
        image=rgb.astype(np.float32),
        foreground_mask=foreground_mask.reshape(-1),
        origins=ray_origins.reshape(-1, 3).astype(np.float32),
        directions=ray_directions.reshape(-1, 3).astype(np.float32),
        width=int(width),
        height=int(height),
    )


def _load_frame_worker(args: tuple[NerfFrame, float, float]) -> LoadedFrame:
    frame, camera_angle_x, foreground_alpha_threshold = args
    return load_frame(frame, camera_angle_x, foreground_alpha_threshold)


def _default_load_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def load_frames_parallel(
    frames: list[NerfFrame],
    camera_angle_x: float,
    *,
    foreground_alpha_threshold: float,
    workers: int,
    backend: str,
) -> list[LoadedFrame]:
    if workers <= 1 or len(frames) <= 1:
        return [load_frame(frame, camera_angle_x, foreground_alpha_threshold) for frame in frames]

    if backend == "threads":
        executor_type = concurrent.futures.ThreadPoolExecutor
    elif backend == "processes":
        executor_type = concurrent.futures.ProcessPoolExecutor
    else:
        raise ValueError("load_backend must be 'threads' or 'processes'")

    worker_args = [(frame, camera_angle_x, foreground_alpha_threshold) for frame in frames]
    with executor_type(max_workers=workers) as executor:
        return list(executor.map(_load_frame_worker, worker_args))


def load_nerf_dataset(
    data_dir: Path,
    split: str,
    transforms_json: Path | None = None,
    image_root: Path | None = None,
    scene_scale: float = 1.0,
    foreground_alpha_threshold: float = 0.0,
    max_images: int | None = None,
    load_workers: int | None = None,
    load_backend: str = "threads",
) -> NerfDataset:
    camera_angle_x, frames = load_transforms(
        data_dir,
        split,
        transforms_json=transforms_json,
        image_root=image_root,
        scene_scale=scene_scale,
    )
    if max_images is not None:
        frames = frames[:max_images]
    if not frames:
        raise ValueError("dataset split contains no frames")

    workers = _default_load_workers() if load_workers is None else int(load_workers)
    load_start = time.perf_counter()
    loaded_frames = load_frames_parallel(
        frames,
        camera_angle_x,
        foreground_alpha_threshold=foreground_alpha_threshold,
        workers=workers,
        backend=load_backend,
    )
    print(
        f"loaded {len(loaded_frames)} frames with {load_backend}/{max(1, workers)} "
        f"in {(time.perf_counter() - load_start) * 1000.0:.3f} ms"
    )

    width = loaded_frames[0].width
    height = loaded_frames[0].height
    for frame in loaded_frames:
        if frame.width != width or frame.height != height:
            raise ValueError("all training images must share the same resolution")

    foreground_masks = np.stack([frame.foreground_mask for frame in loaded_frames])
    foreground_indices = np.flatnonzero(foreground_masks.reshape(-1)).astype(np.int64)
    background_indices = np.flatnonzero(~foreground_masks.reshape(-1)).astype(np.int64)
    print(
        f"foreground pixels={foreground_indices.size} background pixels={background_indices.size} "
        f"foreground_fraction={foreground_indices.size / foreground_masks.size:.6f}"
    )

    return NerfDataset(
        images=np.stack([frame.image for frame in loaded_frames]).astype(np.float32),
        origins=np.stack([frame.origins for frame in loaded_frames]).astype(np.float32),
        directions=np.stack([frame.directions for frame in loaded_frames]).astype(np.float32),
        foreground_indices=foreground_indices,
        background_indices=background_indices,
        width=width,
        height=height,
    )


def require_cuda_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("this reconstruction example requires PyTorch") from error
    if not svo.cuda_enabled():
        raise RuntimeError("this reconstruction example requires SVO_ENABLE_CUDA=ON")
    if not torch.cuda.is_available():
        raise RuntimeError("this reconstruction example requires torch.cuda")
    return torch


def dataset_to_cuda(torch: Any, dataset: NerfDataset, device: str) -> CudaNerfDataset:
    image_count = dataset.images.shape[0]
    pixels_per_image = dataset.width * dataset.height
    return CudaNerfDataset(
        images=torch.as_tensor(dataset.images.reshape(image_count, pixels_per_image, 3), device=device),
        origins=torch.as_tensor(dataset.origins, device=device),
        directions=torch.as_tensor(dataset.directions, device=device),
        foreground_indices=torch.as_tensor(dataset.foreground_indices, device=device, dtype=torch.long),
        background_indices=torch.as_tensor(dataset.background_indices, device=device, dtype=torch.long),
        width=dataset.width,
        height=dataset.height,
        image_count=image_count,
        pixels_per_image=pixels_per_image,
    )


def make_parameters(torch: Any, leaf_count: int, device: str) -> tuple[Any, Any]:
    raw_sigma = torch.full((leaf_count,), -4.0, device=device, dtype=torch.float32, requires_grad=True)
    raw_color = torch.zeros((leaf_count, 3), device=device, dtype=torch.float32, requires_grad=True)
    return raw_sigma, raw_color


def positive_sigma(torch: Any, raw_sigma: Any) -> Any:
    return torch.nn.functional.softplus(raw_sigma)


def bounded_color(torch: Any, raw_color: Any) -> Any:
    return torch.sigmoid(raw_color)


def render_payloads(torch: Any, raw_sigma: Any, raw_color: Any) -> tuple[Any, Any]:
    return positive_sigma(torch, raw_sigma), bounded_color(torch, raw_color)


def tv_regularization_enabled(args: argparse.Namespace) -> bool:
    return args.tv_sigma_weight > 0.0 or args.tv_color_weight > 0.0


def ray_color_regularization_enabled(args: argparse.Namespace) -> bool:
    return args.ray_color_weight > 0.0


def make_tv_adjacency(tree: Any, *, profile: Any = None) -> Any:
    start = time.perf_counter()
    adjacency = svo.build_voxel_adjacency(tree) if profile is None else profile.build_adjacency(tree)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    print(
        "tv_adjacency built "
        f"edges={adjacency.num_edges} leaves={adjacency.num_leaves} "
        f"memory_mb={adjacency.memory_bytes / (1024.0 * 1024.0):.3f} "
        f"build_ms={elapsed_ms:.3f}"
    )
    return adjacency


def maybe_make_tv_adjacency(tree: Any, max_build_leaves: int, *, profile: Any = None) -> Any | None:
    leaf_count = int(tree.num_leaves)
    if max_build_leaves > 0 and leaf_count > max_build_leaves:
        print(
            "tv_adjacency skipped "
            f"leaves={leaf_count} max_build_leaves={max_build_leaves}; "
            "increase --tv-max-build-leaves or set it to 0 to force a full rebuild"
        )
        return None
    return make_tv_adjacency(tree, profile=profile)


def active_tv_edge_count(tv_adjacency: Any | None, edge_samples: int) -> int:
    if tv_adjacency is None:
        return 0
    edge_count = int(tv_adjacency.num_edges)
    if edge_samples <= 0:
        return edge_count
    return min(edge_count, edge_samples)


def octree_tv_loss(
    torch: Any,
    sigma: Any,
    color: Any,
    tv_adjacency: Any,
    *,
    sigma_weight: float,
    color_weight: float,
    edge_samples: int,
    penalty: str,
    huber_delta: float,
    seed: int,
) -> Any:
    loss = sigma.new_zeros(())
    if tv_adjacency.num_edges == 0:
        return loss
    sample_count = None if edge_samples <= 0 else edge_samples
    if sigma_weight > 0.0:
        loss = loss + float(sigma_weight) * svo.voxel_neighbor_loss(
            tv_adjacency,
            sigma,
            penalty=penalty,
            huber_delta=huber_delta,
            sample_count=sample_count,
            seed=seed,
        )
    if color_weight > 0.0:
        loss = loss + float(color_weight) * svo.voxel_neighbor_loss(
            tv_adjacency,
            color,
            penalty=penalty,
            huber_delta=huber_delta,
            importance=sigma.detach(),
            sample_count=sample_count,
            seed=seed,
        )
    return loss


def make_optimizer(torch: Any, raw_sigma: Any, raw_color: Any, learning_rate: float) -> Any:
    return torch.optim.Adam([raw_sigma, raw_color], lr=learning_rate)


def _sample_from_flat_pool(torch: Any, pool: Any, count: int, device: str) -> Any:
    if count <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    choices = torch.randint(int(pool.numel()), (count,), device=device)
    return pool[choices]


def sample_training_indices(
    torch: Any,
    dataset: CudaNerfDataset,
    rays_per_step: int,
    device: str,
    foreground_fraction: float,
) -> tuple[Any, Any]:
    use_balanced = foreground_fraction > 0.0 and dataset.foreground_indices.numel() > 0 and dataset.background_indices.numel() > 0
    if use_balanced:
        foreground_count = min(rays_per_step, int(round(rays_per_step * foreground_fraction)))
        background_count = rays_per_step - foreground_count
        flat_indices = torch.cat(
            [
                _sample_from_flat_pool(torch, dataset.foreground_indices, foreground_count, device),
                _sample_from_flat_pool(torch, dataset.background_indices, background_count, device),
            ]
        )
        if flat_indices.numel() > 1:
            flat_indices = flat_indices[torch.randperm(flat_indices.numel(), device=device)]
        image_indices = flat_indices // dataset.pixels_per_image
        pixel_indices = flat_indices % dataset.pixels_per_image
    else:
        image_indices = torch.randint(dataset.image_count, (rays_per_step,), device=device)
        pixel_indices = torch.randint(dataset.pixels_per_image, (rays_per_step,), device=device)

    return image_indices, pixel_indices


def gather_training_rays(dataset: CudaNerfDataset, image_indices: Any, pixel_indices: Any) -> tuple[Any, Any, Any]:
    origins = dataset.origins[image_indices, pixel_indices]
    directions = dataset.directions[image_indices, pixel_indices]
    target = dataset.images[image_indices, pixel_indices]
    return origins.contiguous(), directions.contiguous(), target.contiguous()


def sample_training_rays(
    torch: Any,
    dataset: CudaNerfDataset,
    rays_per_step: int,
    device: str,
    foreground_fraction: float,
    *,
    grouping: RayTileGrouping | None = None,
) -> tuple[Any, Any, Any]:
    image_indices, pixel_indices = sample_training_indices(torch, dataset, rays_per_step, device, foreground_fraction)
    if grouping is not None:
        order = grouping.permutation(image_indices, pixel_indices)
        image_indices = image_indices.index_select(0, order)
        pixel_indices = pixel_indices.index_select(0, order)
    return gather_training_rays(dataset, image_indices, pixel_indices)


def render_debug_image(
    torch: Any,
    cuda_tree: Any,
    dataset: CudaNerfDataset,
    raw_sigma: Any,
    raw_color: Any,
    *,
    image_index: int,
    device: str,
    render_strategy: str,
    early_stop_transmittance: float,
) -> np.ndarray:
    origins = dataset.origins[image_index]
    directions = dataset.directions[image_index]
    sigma, color = render_payloads(torch, raw_sigma, raw_color)
    with torch.no_grad():
        rgb, _depth, _opacity = svo.render_volume(
            cuda_tree,
            origins,
            directions,
            sigma,
            color,
            background_color=(1.0, 1.0, 1.0),
            early_stop_transmittance=early_stop_transmittance,
            render_strategy=render_strategy,
        )
    return rgb.reshape(dataset.height, dataset.width, 3).detach().cpu().numpy()


def build_ray_color_interval_buffer(
    torch: Any,
    cuda_tree: Any,
    origins: Any,
    directions: Any,
    sigma: Any,
    color: Any,
    *,
    early_stop_transmittance: float,
) -> Any:
    if not hasattr(cuda_tree, "_render_volume_intervals_torch"):
        raise RuntimeError("ray color consistency requires CUDA interval rendering support")
    with torch.no_grad():
        _rgb, _depth, _opacity, intervals = cuda_tree._render_volume_intervals_torch(
            origins.detach(),
            directions.detach(),
            sigma.detach(),
            color.detach(),
            0.0,
            math.inf,
            (1.0, 1.0, 1.0),
            float(early_stop_transmittance),
            False,
            False,
        )
    return intervals


def print_interval_diagnostics(
    torch: Any,
    cuda_tree: Any,
    origins: Any,
    directions: Any,
    sigma: Any,
    color: Any,
    *,
    early_stop_transmittance: float,
) -> None:
    if not hasattr(cuda_tree, "_render_volume_intervals_torch"):
        return
    with torch.no_grad():
        _rgb, _depth, opacity, intervals = cuda_tree._render_volume_intervals_torch(
            origins.detach(),
            directions.detach(),
            sigma.detach(),
            color.detach(),
            0.0,
            math.inf,
            (1.0, 1.0, 1.0),
            float(early_stop_transmittance),
            False,
            False,
        )
    counts = np.asarray(intervals.counts_cpu(), dtype=np.uint32)
    alpha = np.asarray(intervals.alpha_cpu(), dtype=np.float32)
    opacity_cpu = opacity.detach().flatten().cpu().numpy()
    active_counts = np.zeros_like(counts)
    if counts.size != 0 and alpha.size != 0:
        offsets = np.empty(counts.size + 1, dtype=np.uint64)
        offsets[0] = 0
        np.cumsum(counts.astype(np.uint64), out=offsets[1:])
        active = alpha > 0.0
        for ray_index in range(counts.size):
            active_counts[ray_index] = int(active[offsets[ray_index] : offsets[ray_index + 1]].sum())

    if counts.size == 0:
        print("ray_diag intervals=0")
        return
    p95 = float(np.percentile(counts, 95))
    active_p95 = float(np.percentile(active_counts, 95))
    opacity_p95 = float(np.percentile(opacity_cpu, 95)) if opacity_cpu.size != 0 else 0.0
    stopped = int((opacity_cpu >= 1.0 - early_stop_transmittance).sum())
    print(
        "ray_diag "
        f"rays={counts.size} intervals_total={int(counts.sum())} "
        f"interval_avg={float(counts.mean()):.2f} interval_p95={p95:.1f} interval_max={int(counts.max())} "
        f"active_avg={float(active_counts.mean()):.2f} active_p95={active_p95:.1f} active_max={int(active_counts.max())} "
        f"opacity_avg={float(opacity_cpu.mean()):.4f} opacity_p95={opacity_p95:.4f} "
        f"opacity_max={float(opacity_cpu.max()):.4f} stopped={stopped} early_stop={early_stop_transmittance:g}"
    )


def refine_training_state(
    torch: Any,
    cuda_tree: Any,
    raw_sigma: Any,
    raw_color: Any,
    *,
    learning_rate: float,
    split_threshold: float,
    prune_threshold: float,
    merge_threshold: float | None,
    min_depth: int,
    max_leaf_growth: float,
    growth_policy: str,
    backend: str = "reference",
    profile_stage: Any = None,
) -> tuple[Any, Any, Any, Any, dict[str, int]]:
    stage = profile_stage or nullcontext
    with torch.no_grad():
        with stage("constrain_payloads"):
            sigma, color = render_payloads(torch, raw_sigma, raw_color)
        result = svo.refine_octree(
            cuda_tree,
            sigma,
            color,
            split_threshold=split_threshold,
            prune_threshold=prune_threshold,
            merge_threshold=merge_threshold,
            min_depth=min_depth,
            leaf_scores=sigma.detach(),
            max_leaf_growth=max_leaf_growth,
            growth_policy=growth_policy,
            backend=backend,
            _profile_stage=profile_stage,
        )
        with stage("unconstrain_payloads"):
            # Convert constrained payload values back to unconstrained optimizer parameters.
            new_sigma = torch.clamp(result.sigma.detach(), min=1.0e-6)
            new_color = torch.clamp(result.color.detach(), min=1.0e-6, max=1.0 - 1.0e-6)
            raw_sigma = torch.log(torch.expm1(new_sigma)).detach().requires_grad_(True)
            raw_color = torch.logit(new_color).detach().requires_grad_(True)
        with stage("adam_reset"):
            optimizer = make_optimizer(torch, raw_sigma, raw_color, learning_rate)
    return result.cuda_tree, raw_sigma, raw_color, optimizer, result.stats


def train(args: argparse.Namespace, *, initial_state: Any = None, profile: Any = None) -> None:
    print("start train")
    torch = require_cuda_torch()
    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("start loading nerf dataset...")
    dataset_cpu = load_nerf_dataset(
        args.data,
        args.split,
        transforms_json=args.transforms_json,
        image_root=args.image_root,
        scene_scale=args.scene_scale,
        foreground_alpha_threshold=args.foreground_alpha_threshold,
        max_images=args.max_images,
        load_workers=args.load_workers,
        load_backend=args.load_backend,
    )
    print("dataset loaded on cpu")
    if args.debug_image >= dataset_cpu.images.shape[0]:
        raise ValueError("debug-image must be smaller than the number of loaded images")

    root_bounds = make_root_bounds(args.root_center, args.root_size)
    if args.root_diagnostics_rays > 0:
        print_root_diagnostics(dataset_cpu, root_bounds, args.root_diagnostics_rays, args.seed)
    if args.diagnostics_only:
        return

    dataset = dataset_to_cuda(torch, dataset_cpu, device)
    grouping = (
        RayTileGrouping(torch, dataset.width, dataset.height, args.ray_group_tile_size, device)
        if args.ray_group_tile_size > 0
        else None
    )
    print("dataset on cuda")
    if profile is not None:
        profile.record_dataset(dataset)
    if initial_state is None:
        tree = svo.Octree.full_grid(max_depth=args.max_depth, leaf_depth=args.leaf_depth, root_bounds=root_bounds)
        print(f"svo created with root_bounds={root_bounds.tolist()}")
        cuda_tree = tree.to("cuda")
        initial_description = f"max_depth={args.max_depth} leaf_depth={args.leaf_depth}"
    else:
        cuda_tree, raw_sigma, raw_color = initial_state(torch, device)
        initial_description = f"max_depth={cuda_tree.max_depth} initial=saved"
    tv_adjacency = (
        maybe_make_tv_adjacency(cuda_tree, args.tv_max_build_leaves, profile=profile)
        if tv_regularization_enabled(args)
        else None
    )
    if initial_state is None:
        raw_sigma, raw_color = make_parameters(torch, cuda_tree.num_leaves, device)
    optimizer = make_optimizer(torch, raw_sigma, raw_color, args.learning_rate)

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f"loaded {dataset.images.shape[0]} images at {dataset.width}x{dataset.height}; "
        f"initial leaves={cuda_tree.num_leaves} nodes={cuda_tree.num_nodes}"
    )
    print(
        "refinement config "
        f"{initial_description} "
        f"every={args.refine_every} warmup={args.refine_warmup} "
        f"split={args.split_threshold:g} prune={args.prune_threshold:g} "
        f"merge={args.merge_threshold:g} max_leaf_growth={args.max_leaf_growth:g} "
        f"growth_policy={args.growth_policy}"
    )
    if profile is not None:
        profile.record_checkpoint(0, cuda_tree, tv_adjacency, raw_sigma, raw_color)

    for step in range(1, args.steps + 1):
        step_start = time.perf_counter() if profile is not None else 0.0
        should_log = step == 1 or step % args.log_every == 0
        origins, directions, target = sample_training_rays(
            torch,
            dataset,
            args.rays_per_step,
            device,
            args.foreground_ray_fraction,
            grouping=grouping,
        )
        sigma, color = render_payloads(torch, raw_sigma, raw_color)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_start = time.perf_counter()
        pred, _depth, _opacity = svo.render_volume(
            cuda_tree,
            origins,
            directions,
            sigma,
            color,
            background_color=(1.0, 1.0, 1.0),
            early_stop_transmittance=args.early_stop_transmittance,
            render_strategy=args.render_strategy,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        render_ms = (time.perf_counter() - render_start) * 1000.0
        if args.ray_diagnostics_every > 0 and (step == 1 or step % args.ray_diagnostics_every == 0):
            print_interval_diagnostics(
                torch,
                cuda_tree,
                origins,
                directions,
                sigma,
                color,
                early_stop_transmittance=args.early_stop_transmittance,
            )

        photo_loss = torch.nn.functional.mse_loss(pred, target)
        ray_color_loss = sigma.new_zeros(())
        ray_color_ms = 0.0
        if ray_color_regularization_enabled(args):
            if should_log and torch.cuda.is_available():
                torch.cuda.synchronize()
            ray_color_start = time.perf_counter()
            intervals = build_ray_color_interval_buffer(
                torch,
                cuda_tree,
                origins,
                directions,
                sigma,
                color,
                early_stop_transmittance=args.early_stop_transmittance,
            )
            ray_color_loss = svo.ray_color_consistency_loss(
                intervals,
                color,
                target,
                loss=args.ray_color_loss,
                huber_delta=args.ray_color_huber_delta,
            )
            if should_log:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ray_color_ms = (time.perf_counter() - ray_color_start) * 1000.0

        tv_loss = sigma.new_zeros(())
        tv_ms = 0.0
        if tv_adjacency is not None:
            if should_log and torch.cuda.is_available():
                torch.cuda.synchronize()
            tv_start = time.perf_counter()
            tv_loss = octree_tv_loss(
                torch,
                sigma,
                color,
                tv_adjacency,
                sigma_weight=args.tv_sigma_weight,
                color_weight=args.tv_color_weight,
                edge_samples=args.tv_edge_samples,
                penalty=args.tv_penalty,
                huber_delta=args.tv_huber_delta,
                seed=args.seed + step,
            )
            if should_log:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tv_ms = (time.perf_counter() - tv_start) * 1000.0
        loss = photo_loss + tv_loss + float(args.ray_color_weight) * ray_color_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if profile is not None:
            profile.optimizer_start.record()
        optimizer.step()
        if profile is not None:
            profile.optimizer_end.record()

        photo_mse = float(photo_loss.detach().item())
        tv_value = float(tv_loss.detach().item())
        ray_color_value = float(ray_color_loss.detach().item())
        total_loss = float(loss.detach().item())
        if profile is not None:
            profile.record_step(
                step,
                wall_ms=(time.perf_counter() - step_start) * 1000.0,
                render_ms=render_ms,
                logged=should_log,
                active_edges=active_tv_edge_count(tv_adjacency, args.tv_edge_samples),
                photo_loss=photo_mse,
                tv_loss=tv_value,
            )
        if should_log:
            print(
                f"step={step:05d} loss={total_loss:.6f} photo={photo_mse:.6f} "
                f"ray_color={ray_color_value:.6f} tv={tv_value:.6f} psnr={psnr_from_mse(photo_mse):.2f}dB "
                f"leaves={cuda_tree.num_leaves} nodes={cuda_tree.num_nodes} render_ms={render_ms:.3f} "
                f"ray_color_ms={ray_color_ms:.3f} "
                f"tv_edges={active_tv_edge_count(tv_adjacency, args.tv_edge_samples)} tv_ms={tv_ms:.3f}"
            )

        if args.save_every > 0 and (step == 1 or step % args.save_every == 0):
            image = render_debug_image(
                torch,
                cuda_tree,
                dataset,
                raw_sigma,
                raw_color,
                image_index=args.debug_image,
                device=device,
                render_strategy=args.render_strategy,
                early_stop_transmittance=args.early_stop_transmittance,
            )
            write_png_rgb(args.output / f"step_{step:06d}.png", image_to_uint8(image))

        if args.refine_every > 0 and step >= args.refine_warmup and step % args.refine_every == 0:
            refine_start = time.perf_counter() if profile is not None else 0.0
            cuda_tree, raw_sigma, raw_color, optimizer, stats = refine_training_state(
                torch,
                cuda_tree,
                raw_sigma,
                raw_color,
                learning_rate=args.learning_rate,
                split_threshold=args.split_threshold,
                prune_threshold=args.prune_threshold,
                merge_threshold=args.merge_threshold,
                min_depth=args.min_depth,
                max_leaf_growth=args.max_leaf_growth,
                growth_policy=args.growth_policy,
                backend=getattr(args, "refinement_backend", "reference"),
                profile_stage=getattr(profile, "refinement_stage", None),
            )
            if profile is not None:
                torch.cuda.synchronize()
                replacement_ms = (time.perf_counter() - refine_start) * 1000.0
            print(
                "refine "
                f"old={stats['old_leaves']} new={stats['new_leaves']} "
                f"split={stats['split_leaves']}/{stats['split_candidates']} "
                f"deferred={stats['deferred_split_leaves']} "
                f"prune={stats['pruned_leaves']} merge={stats['merged_groups']}"
            )
            tv_adjacency = (
                maybe_make_tv_adjacency(cuda_tree, args.tv_max_build_leaves, profile=profile)
                if tv_regularization_enabled(args)
                else None
            )
            if profile is not None:
                torch.cuda.synchronize()
                profile.record_checkpoint(
                    step,
                    cuda_tree,
                    tv_adjacency,
                    raw_sigma,
                    raw_color,
                    replacement_ms=replacement_ms,
                    pause_ms=(time.perf_counter() - refine_start) * 1000.0,
                    refinement=stats,
                )

    if args.save_svo is not None:
        with torch.no_grad():
            sigma, color = render_payloads(torch, raw_sigma, raw_color)
            args.save_svo.parent.mkdir(parents=True, exist_ok=True)
            svo.save(args.save_svo, cuda_tree, {"sigma": sigma, "color": color})
        print(f"saved SVO scene to {args.save_svo}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nerf"), help="Default dataset directory.")
    parser.add_argument("--split", default="train", help="Dataset split name used when --transforms-json is omitted.")
    parser.add_argument(
        "--transforms-json",
        type=Path,
        default=None,
        help="Explicit NeRF/Blender transforms JSON path; defaults to --data/transforms_<split>.json.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Root used to resolve relative frame file_path entries; defaults to the transforms JSON directory.",
    )
    parser.add_argument(
        "--scene-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to camera translations from transforms JSON, useful for converting millimetres.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/nerf_octree"), help="Output checkpoint PNG directory.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rays-per-step", type=int, default=8192)
    parser.add_argument(
        "--ray-group-tile-size",
        type=int,
        default=0,
        help="Experimentally group sampled rays by camera and square image tiles of this size. 0 disables grouping.",
    )
    parser.add_argument(
        "--foreground-ray-fraction",
        type=float,
        default=0.0,
        help="Fraction of training rays sampled from alpha-foreground pixels; 0 keeps uniform sampling, 0.5 balances foreground/background.",
    )
    parser.add_argument(
        "--foreground-alpha-threshold",
        type=float,
        default=0.0,
        help="Pixels with alpha above this threshold are eligible for foreground ray sampling.",
    )
    parser.add_argument("--learning-rate", type=float, default=5.0e-2)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--leaf-depth", type=int, default=3)
    parser.add_argument(
        "--root-center",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="World-space center of the octree root bounds.",
    )
    parser.add_argument(
        "--root-size",
        type=float,
        default=3.0,
        help="World-space side length of the cubic octree root bounds.",
    )
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--save-svo", type=Path, default=None, help="Optional final .svo scene output path.")
    parser.add_argument(
        "--render-strategy",
        choices=("direct", "intervals", "auto"),
        default="intervals",
        help="CUDA render strategy for training. intervals avoids the fixed direct-backward per-ray segment cache.",
    )
    parser.add_argument(
        "--early-stop-transmittance",
        type=float,
        default=1.0e-2,
        help="Stop compositing a ray once remaining transmittance falls at or below this value.",
    )
    parser.add_argument(
        "--ray-diagnostics-every",
        type=int,
        default=0,
        help="Every N steps, print interval and active compositing counts for the sampled rays; 0 disables it.",
    )
    parser.add_argument(
        "--root-diagnostics-rays",
        type=int,
        default=0,
        help="Sample N loaded rays and print octree-root intersection diagnostics before training; 0 disables it.",
    )
    parser.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Load the dataset, print requested diagnostics, and exit before creating the CUDA dataset/tree.",
    )
    parser.add_argument("--ray-color-weight", type=float, default=0.0, help="Ray color consistency loss weight.")
    parser.add_argument(
        "--ray-color-loss",
        choices=("huber", "l2"),
        default="huber",
        help="Ray color consistency residual norm.",
    )
    parser.add_argument(
        "--ray-color-huber-delta",
        type=float,
        default=0.1,
        help="Huber delta for ray color consistency when --ray-color-loss huber is used.",
    )
    parser.add_argument("--tv-sigma-weight", type=float, default=0.0, help="Sparse leaf-neighbor TV weight for density.")
    parser.add_argument(
        "--tv-color-weight",
        type=float,
        default=0.0,
        help="Density-weighted sparse leaf-neighbor TV weight for RGB color.",
    )
    parser.add_argument(
        "--tv-edge-samples",
        type=int,
        default=0,
        help="Deterministically sampled TV edges per step; 0 uses all edges.",
    )
    parser.add_argument(
        "--tv-penalty",
        choices=("l1", "l2", "huber"),
        default="huber",
        help="Native voxel-neighbor penalty used for density and color TV.",
    )
    parser.add_argument(
        "--tv-huber-delta",
        type=float,
        default=0.1,
        help="Huber delta used when --tv-penalty huber is selected.",
    )
    parser.add_argument(
        "--tv-max-build-leaves",
        type=int,
        default=0,
        help="Skip CPU TV edge rebuild above this leaf count; 0 forces rebuilding at any size.",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--refinement-backend", choices=("reference", "gpu"), default="reference",
        help="Use experimental CUDA active-cell compaction for refinement.",
    )
    parser.add_argument("--refine-every", type=int, default=500)
    parser.add_argument("--refine-warmup", type=int, default=500)
    parser.add_argument("--split-threshold", type=float, default=0.5)
    parser.add_argument("--prune-threshold", type=float, default=0.01)
    parser.add_argument("--merge-threshold", type=float, default=0.02)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--max-leaf-growth", type=float, default=2.0)
    parser.add_argument(
        "--growth-policy",
        choices=("ranked", "error"),
        default="ranked",
        help="Rank and defer excess split candidates, or reject a rebuild that exceeds max-leaf-growth.",
    )
    parser.add_argument("--debug-image", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap for quick experiments/tests.")
    parser.add_argument("--load-workers", type=int, default=None, help="Parallel dataset loading workers.")
    parser.add_argument(
        "--load-backend",
        choices=("threads", "processes"),
        default="threads",
        help="Use threads for low overhead or processes to bypass the GIL in the pure-Python PNG decoder.",
    )
    parser.add_argument("--seed", type=int, default=20260714)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    if args.rays_per_step <= 0:
        raise ValueError("rays-per-step must be positive")
    if args.ray_group_tile_size < 0:
        raise ValueError("ray-group-tile-size must be non-negative")
    if not 0.0 <= args.foreground_ray_fraction <= 1.0:
        raise ValueError("foreground-ray-fraction must be in [0, 1]")
    if not 0.0 <= args.foreground_alpha_threshold < 1.0:
        raise ValueError("foreground-alpha-threshold must be in [0, 1)")
    if not 0.0 <= args.early_stop_transmittance < 1.0:
        raise ValueError("early-stop-transmittance must be in [0, 1)")
    if args.ray_diagnostics_every < 0:
        raise ValueError("ray-diagnostics-every must be non-negative")
    if args.root_diagnostics_rays < 0:
        raise ValueError("root-diagnostics-rays must be non-negative")
    if args.ray_color_weight < 0.0:
        raise ValueError("ray-color-weight must be non-negative")
    if args.ray_color_huber_delta <= 0.0:
        raise ValueError("ray-color-huber-delta must be positive")
    if args.debug_image < 0:
        raise ValueError("debug-image must be non-negative")
    if args.load_workers is not None and args.load_workers <= 0:
        raise ValueError("load-workers must be positive")
    if not math.isfinite(args.scene_scale) or args.scene_scale <= 0.0:
        raise ValueError("scene-scale must be finite and positive")
    if args.tv_sigma_weight < 0.0 or args.tv_color_weight < 0.0:
        raise ValueError("TV weights must be non-negative")
    if args.tv_edge_samples < 0:
        raise ValueError("tv-edge-samples must be non-negative")
    if not math.isfinite(args.tv_huber_delta) or args.tv_huber_delta <= 0.0:
        raise ValueError("tv-huber-delta must be finite and positive")
    if args.tv_max_build_leaves < 0:
        raise ValueError("tv-max-build-leaves must be non-negative")
    train(args)


if __name__ == "__main__":
    main()
