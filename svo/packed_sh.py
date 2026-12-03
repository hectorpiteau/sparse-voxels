"""Packed first-order spherical harmonics for native Octree8 inference."""

from __future__ import annotations

import os
import tempfile
from math import inf
from pathlib import Path

import numpy as np

from . import _svo

_BLOCK_ROWS = 64
_WIDTHS = (5, 5, 4) + (2,) * 9
_WORDS = "packed_sh_l1_v1_words"
_AFFINE = "packed_sh_l1_v1_affine"


def _rows(tree: _svo.Octree) -> int:
    if not isinstance(tree, _svo.Octree) or tree.device != "cpu" or tree.branching != "octree8":
        raise TypeError("packed SH requires a CPU Octree8")
    if tree.num_leaves == 0:
        return 0
    # The binding exposes the bits of the native uint32 payload IDs as int32.
    return int(tree.leaf_payload_indices.view(np.uint32).max()) + 1


def _check_array(name: str, array: np.ndarray, dtype: type, shape: tuple[int, ...]) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != dtype:
        raise TypeError(f"{name} must be a NumPy array with dtype {np.dtype(dtype).name}")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")


def _pack(base: np.ndarray, sh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = len(base)
    groups = (rows + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    fields = len(_WIDTHS)
    words = np.zeros(rows, dtype=np.uint32)
    affine = np.empty((groups, fields, 2), dtype=np.float16)
    if rows == 0:
        return words, affine

    values = np.empty((groups * _BLOCK_ROWS, fields), dtype=np.float32)
    values[:rows, :3] = base
    values[:rows, 3:] = sh.reshape(rows, 9)
    values[rows:] = values[rows - 1]
    blocks = values.reshape(groups, _BLOCK_ROWS, fields)
    levels = np.array([(1 << width) - 1 for width in _WIDTHS], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        minima = blocks.min(axis=1)
        maxima = blocks.max(axis=1)
        offset_half = affine[..., 0]
        offset_half[...] = minima
        offsets = offset_half.astype(np.float32)
        # Use the lower FP16 neighbor when rounding up would collapse a
        # varying block to a single value.
        next_lower = np.nextafter(offset_half, np.float16(-np.inf))
        use_lower = (minima < maxima) & (maxima <= offsets) & np.isfinite(offset_half) & np.isfinite(next_lower)
        np.copyto(offset_half, next_lower, where=use_lower)
        offsets = offset_half.astype(np.float32)
        affine[..., 1] = np.maximum(0, maxima - offsets) / levels
    if not np.isfinite(affine).all():
        raise ValueError("SH coefficient range exceeds FP16 affine calibration")

    shift = 0
    for field, (width, level) in enumerate(zip(_WIDTHS, levels, strict=True)):
        scale = affine[:, field, 1].astype(np.float32)
        divisor = np.where(scale > 0, scale, np.float32(1))
        codes = np.rint((blocks[:, :, field] - offsets[:, field, None]) / divisor[:, None])
        codes = np.clip(codes, 0, level).astype(np.uint32)
        words |= codes.ravel()[:rows] << shift
        shift += width
    return words, affine


class PackedSHScene:
    """CPU scene with FP32 density and packed degree-one SH appearance.

    Supply NumPy FP32 arrays in payload row order. ``sigma`` is ``(P,)``,
    ``color_logits`` is ``(P, 3)``, and ``sh_l1`` is ``(P, 3, 3)`` ordered
    by world axis XYZ and then color RGB. The basis looks toward the camera.
    """

    def __init__(self, tree: _svo.Octree, sigma: np.ndarray, color_logits: np.ndarray, sh_l1: np.ndarray):
        rows = _rows(tree)
        _check_array("sigma", sigma, np.float32, (rows,))
        _check_array("color_logits", color_logits, np.float32, (rows, 3))
        _check_array("sh_l1", sh_l1, np.float32, (rows, 3, 3))
        if not (np.isfinite(sigma).all() and np.isfinite(color_logits).all() and np.isfinite(sh_l1).all()):
            raise ValueError("density and SH coefficients must be finite")
        self._tree = tree
        self._sigma = np.array(sigma, copy=True, order="C")
        self._words, self._affine = _pack(color_logits, sh_l1)

    @property
    def tree(self) -> _svo.Octree:
        return self._tree

    def save(self, path: str | Path) -> None:
        """Save the complete scene as a versioned packed ``.svo`` file."""
        path = Path(path)
        fd, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".svo.tmp")
        os.close(fd)
        try:
            arrays = {"sigma": self._sigma, _WORDS: self._words, _AFFINE: self._affine}
            _svo._save_svo(temporary_name, self._tree, arrays, True)
            os.replace(temporary_name, path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> PackedSHScene:
        """Load and validate a packed ``.svo`` file on the CPU."""
        tree, arrays = _svo._load_svo(str(path), True)
        if arrays.keys() != {"sigma", _WORDS, _AFFINE}:
            raise ValueError("expected a packed SH v1 appearance payload and sigma")
        rows = _rows(tree)
        groups = (rows + _BLOCK_ROWS - 1) // _BLOCK_ROWS
        sigma, words, affine = arrays["sigma"], arrays[_WORDS], arrays[_AFFINE]
        _check_array("sigma", sigma, np.float32, (rows,))
        _check_array(_WORDS, words, np.uint32, (rows,))
        _check_array(_AFFINE, affine, np.float16, (groups, len(_WIDTHS), 2))
        if not np.isfinite(sigma).all() or not np.isfinite(affine).all() or np.any(affine[..., 1] < 0):
            raise ValueError("packed SH requires finite density and affine parameters with nonnegative scales")
        scene = cls.__new__(cls)
        scene._tree, scene._sigma, scene._words, scene._affine = tree, sigma, words, affine
        return scene

    def to(self, device: str) -> _CudaPackedSHScene:
        """Upload the complete scene to the current CUDA device for repeated rendering."""
        if device != "cuda":
            raise ValueError("packed SH rendering requires device='cuda'")
        if not _svo.cuda_enabled():
            raise RuntimeError("packed SH rendering requires a build with SVO_ENABLE_CUDA=ON")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("packed SH rendering requires CUDA-enabled PyTorch")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("packed SH upload requires a stream outside CUDA graph capture")
        owner = _svo._upload_packed_sh(self._tree, self._sigma, self._words, self._affine)
        return _CudaPackedSHScene(owner)


class _CudaPackedSHScene:
    def __init__(self, owner):
        self._owner = owner

    @property
    def device_bytes(self) -> int:
        """Bytes of resident scene buffers, including topology, density and appearance."""
        return self._owner._packed_sh_device_bytes

    def render(
        self,
        origins,
        directions,
        *,
        near: float = 0.0,
        far: float | None = None,
        background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        early_stop_transmittance: float = 1.0e-4,
    ):
        """Render contiguous CUDA FP32 ray tensors shaped ``(..., 3)`` to RGB, depth and opacity."""
        return self._owner._render_packed_sh_torch(
            origins, directions, near, inf if far is None else far, background_color, early_stop_transmittance,
        )
