"""Shared Blender/NeRF camera and image helpers for repository examples."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import svo


@dataclass(frozen=True)
class NerfFrame:
    image_path: Path
    transform_matrix: np.ndarray


def composite_rgba_white(image: np.ndarray) -> np.ndarray:
    rgb = image[..., :3]
    alpha = image[..., 3:4]
    return rgb * alpha + (1.0 - alpha)


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(float(mse), 1.0e-12))


def image_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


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
    image_aspect: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate rays, preserving the source image aspect if resized independently by axis."""
    c2w = np.asarray(transform_matrix, dtype=np.float32)
    origin = c2w[:3, 3]
    forward = -c2w[:3, 2]
    up = c2w[:3, 1]
    target = origin + forward
    focal_x = 0.5 * float(width) / math.tan(0.5 * float(camera_angle_x))
    focal_y = focal_x if image_aspect is None else focal_x * (image_aspect * height / width)
    intrinsics = svo.CameraIntrinsics(width, height, focal_x, focal_y, 0.5 * width, 0.5 * height)
    camera = svo.Camera.from_intrinsics(
        origin=origin,
        target=target,
        up=up,
        intrinsics=intrinsics,
        convention=svo.CameraConvention.OpenGL,
    )
    return camera.generate_rays()
