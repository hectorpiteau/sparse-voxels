"""CUDA ownership and rendering entry point for packed brick grids."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from math import inf, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

import numpy as np

from .brick_grid import BrickGrid

if TYPE_CHECKING:
    import torch


def _check_ray_shape(origins, directions):
    if origins.ndim not in (2, 3) or origins.shape[-1] != 3 or origins.shape != directions.shape:
        raise ValueError("origins and directions must have equal shape (N, 3) or (H, W, 3)")


def _check_tensors(inputs, device, names, label):
    import torch

    if any(not torch.is_tensor(tensor) for tensor in inputs):
        raise TypeError(f"{names} must be Torch tensors")
    if any(tensor.device != device or tensor.dtype != torch.float32 or not tensor.is_contiguous()
           for tensor in inputs):
        raise ValueError(f"{label} must be contiguous float32 tensors on the grid device")


@dataclass(frozen=True, eq=False)
class CudaBrickGrid:
    """Own one packed BrickGrid directory and its run data on a CUDA device."""

    max_depth: int
    brick_bits: int
    root_bounds: np.ndarray
    directory: str
    num_payload_rows: int
    _buffers: Mapping[str, torch.Tensor]

    @cached_property
    def _axis_parameters(self):
        """Return per-axis lower bounds, upper bounds, spacing, and FP32 exactness."""
        resolution = 1 << self.max_depth
        indices = np.arange(resolution + 1, dtype=np.float64)
        axes = []
        for lo, hi in self.root_bounds.T.tolist():
            scale = (hi - lo) / resolution
            faces = lo + indices * scale
            exact = resolution == 1 or (np.float32(scale) == scale and np.array_equal(faces, faces.astype(np.float32)))
            axes.append((lo, hi, scale, bool(exact)))
        return tuple(zip(*axes, strict=True))

    @classmethod
    def from_grid(cls, grid: BrickGrid, device) -> CudaBrickGrid:
        """Copy a host BrickGrid's selected packed layout to CUDA."""
        import torch

        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("CudaBrickGrid requires a CUDA device")
        if not isinstance(grid, BrickGrid):
            raise TypeError("from_grid requires a CPU BrickGrid")
        if not torch.cuda.is_available():
            raise RuntimeError("CudaBrickGrid requires PyTorch with an available CUDA device")

        # Torch owns a copy of each buffer. The host arrays may be read-only.
        buffers = {name: torch.tensor(array, device=target)
                   for name, array in grid._buffers.items()}
        root_bounds = np.frombuffer(grid.root_bounds.tobytes(), dtype=grid.root_bounds.dtype).reshape(2, 3)
        return cls(grid.max_depth, grid.brick_bits, root_bounds, grid.directory,
                   grid.num_payload_rows, MappingProxyType(buffers))

    @property
    def device(self) -> str:
        return str(self._buffers["directory"].device)

    @property
    def topology_bytes(self) -> int:
        return sum(buffer.nbytes for buffer in self._buffers.values())

    def to(self, device) -> BrickGrid | CudaBrickGrid:
        """Move packed topology to another device."""
        import torch

        target = torch.device(device)
        if target.type == "cpu":
            return BrickGrid._from_packed(
                max_depth=self.max_depth, brick_bits=self.brick_bits,
                root_bounds=self.root_bounds, directory=self.directory,
                num_payload_rows=self.num_payload_rows,
                buffers={name: buffer.cpu().numpy() for name, buffer in self._buffers.items()},
            )
        if target.type != "cuda":
            raise ValueError("BrickGrid devices must be CPU or CUDA")
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        if str(target) == self.device:
            return self
        buffers = {name: buffer.to(target) for name, buffer in self._buffers.items()}
        return replace(self, _buffers=MappingProxyType(buffers))

    def render(
        self, origins, directions, sigma, color, *, near=0.0, far=None,
        background_color=(0.0, 0.0, 0.0), early_stop_transmittance=1.0e-4,
    ):
        """Render flat or image-shaped CUDA FP32 rays with payload gradients.

        Directions are normalized and depth is the opacity-weighted distance
        along each ray. Misses have infinite depth. Cells are half-open on
        stationary axes, and only sigma and color are differentiable.
        """
        _check_tensors(
            (origins, directions, sigma, color), self._buffers["directory"].device,
            "origins, directions, sigma, and color", "inputs",
        )
        _check_ray_shape(origins, directions)
        if sigma.ndim != 1 or color.shape != (sigma.size(0), 3) or sigma.size(0) < self.num_payload_rows:
            raise ValueError("expected sigma (P,) and color (P, 3) covering every payload row")

        return self._render_rays(
            origins, directions, sigma, color, near, far, background_color, early_stop_transmittance,
        )

    def _render_rgb24(self, origins, directions, sigma, rgb24, *, near, far, background_color,
                      early_stop_transmittance):
        _check_tensors((origins, directions), self._buffers["directory"].device, "origins and directions", "rays")
        _check_ray_shape(origins, directions)
        return self._render_rays(
            origins, directions, sigma, rgb24,
            near, far, background_color, early_stop_transmittance, rgb24=True,
        )

    def _render_rays(self, origins, directions, sigma, color, near, far, background_color,
                     early_stop_transmittance, *, rgb24=False):
        near = float(near)
        far = inf if far is None else float(far)
        stop = float(early_stop_transmittance)
        background = tuple(float(component) for component in background_color)
        if not isfinite(near) or near < 0 or not near < far:
            raise ValueError("expected finite non-negative near and far greater than near")
        if not 0 <= stop < 1:
            raise ValueError("early_stop_transmittance must be in [0, 1)")
        if len(background) != 3 or not all(map(isfinite, background)):
            raise ValueError("background_color must contain three finite components")

        from ._brick_grid_triton import _Render, _rgb24_forward

        params = (near, far, stop, *background)
        if rgb24 and origins.ndim == 2:
            return _rgb24_forward(origins, directions, sigma, color, self, params)
        if rgb24:
            origins, directions = origins.detach(), directions.detach()
        ray_shape = origins.shape[:-1]
        forward = _rgb24_forward if rgb24 else _Render.apply
        rgb, depth, opacity = forward(
            origins.view(-1, 3), directions.view(-1, 3), sigma, color, self, params,
        )
        return rgb.view(*ray_shape, 3), depth.view(ray_shape), opacity.view(ray_shape)
