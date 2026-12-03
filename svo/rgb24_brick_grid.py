"""Opt-in BrickGrid inference with immutable host data and packed RGB on CUDA."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .brick_grid import BrickGrid, _immutable
from .brick_serialization import (
    _atomic_writer,
    _payload_array,
    _prepare_brick_grid,
    _read_brick_grid,
    _read_exact,
    _write_brick_grid,
)

if TYPE_CHECKING:
    import torch

    from ._brick_grid_cuda import CudaBrickGrid

_MAGIC = b"SVO-SVBR"
_VERSION = 1
# Magic, version, byte length of the embedded sigma-only v1 .svb.
_HEADER = struct.Struct("<8sHQ")


@dataclass(frozen=True, slots=True, eq=False)
class RGB24BrickGrid:
    """Host topology, exact FP32 sigma, and three uint8 channels per payload row.

    The constructor accepts encoded colors with shape (P, 3). Use
    :meth:`from_rgb` to quantize normalized FP32 RGB.
    """

    grid: BrickGrid
    sigma: np.ndarray
    rgb24: np.ndarray

    def __post_init__(self):
        if not isinstance(self.grid, BrickGrid):
            raise TypeError("expected a host BrickGrid")
        rows = self.grid.num_payload_rows
        sigma = _payload_array("sigma", self.sigma, rows)
        if sigma.ndim != 1:
            raise ValueError("sigma must have shape (P,)")
        colors = np.asarray(self.rgb24)
        if colors.dtype != np.uint8:
            raise TypeError("rgb24 must have dtype uint8")
        if colors.shape != (rows, 3):
            raise ValueError("rgb24 must have shape (P, 3) matching the grid payload rows")
        object.__setattr__(self, "sigma", _immutable(sigma.astype(np.float32, copy=False)))
        object.__setattr__(self, "rgb24", _immutable(colors))

    @classmethod
    def from_rgb(cls, grid: BrickGrid, sigma, color) -> RGB24BrickGrid:
        """Freeze scalar FP32 sigma and encode finite FP32 RGB in [0, 1].

        NumPy arrays and Torch tensors are accepted. Torch payloads are
        detached and copied to CPU as needed.
        """
        if not isinstance(grid, BrickGrid):
            raise TypeError("expected a host BrickGrid")
        color = _payload_array("color", color, grid.num_payload_rows)
        if color.ndim != 2 or color.shape[1] != 3:
            raise ValueError("color must have shape (P, 3)")
        if not np.all((color >= 0) & (color <= 1)):
            raise ValueError("RGB24 requires finite color components in [0, 1]")
        return cls(grid, sigma, np.rint(color * 255).astype(np.uint8))

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def color_bytes(self) -> int:
        return self.rgb24.nbytes

    @property
    def model_bytes(self) -> int:
        """Logical bytes occupied by topology, sigma, and RGB."""
        return self.grid.topology_bytes + self.sigma.nbytes + self.color_bytes

    def decode_rgb(self) -> np.ndarray:
        """Return a new host FP32 RGB array for inspection or comparison."""
        return self.rgb24.astype(np.float32) / 255

    def to(self, device) -> RGB24BrickGrid | _CudaRGB24BrickGrid:
        """Return this host scene or upload compact data to the requested CUDA device."""
        grid = self.grid.to(device)
        if grid is self.grid:
            return self

        import torch

        sigma = torch.tensor(self.sigma, device=grid.device)
        rgb24 = torch.tensor(self.rgb24, device=grid.device)
        return _CudaRGB24BrickGrid(grid, sigma, rgb24)


@dataclass(frozen=True, slots=True, eq=False)
class _CudaRGB24BrickGrid:
    """Own CUDA inference buffers. Construct via RGB24BrickGrid.to."""

    grid: CudaBrickGrid
    _sigma: torch.Tensor
    _rgb24: torch.Tensor

    @property
    def device(self) -> str:
        return self.grid.device

    @property
    def color_bytes(self) -> int:
        return self._rgb24.nbytes

    @property
    def model_bytes(self) -> int:
        return self.grid.topology_bytes + self._sigma.nbytes + self.color_bytes

    def to(self, device) -> RGB24BrickGrid | _CudaRGB24BrickGrid:
        """Copy the compact scene to CPU or another CUDA device."""
        grid = self.grid.to(device)
        if grid is self.grid:
            return self
        if isinstance(grid, BrickGrid):
            return RGB24BrickGrid(grid, self._sigma.cpu().numpy(), self._rgb24.cpu().numpy())
        return replace(self, grid=grid, _sigma=self._sigma.to(grid.device), _rgb24=self._rgb24.to(grid.device))

    def render(
        self, origins, directions, *, near=0.0, far=None, background_color=(0.0, 0.0, 0.0),
        early_stop_transmittance=1.0e-4,
    ):
        """Render flat or image-shaped FP32 CUDA rays without gradients.

        Launches on the grid device's current PyTorch stream. Callers must
        order any cross-stream producers before use.
        """
        return self.grid._render_rgb24(
            origins, directions, self._sigma, self._rgb24, near=near, far=far,
            background_color=background_color, early_stop_transmittance=early_stop_transmittance,
        )


def save_rgb24_brick_grid(path: str | Path, scene: RGB24BrickGrid | _CudaRGB24BrickGrid) -> None:
    """Atomically save a compact inference scene to an .svbr archive."""
    if not isinstance(scene, (RGB24BrickGrid, _CudaRGB24BrickGrid)):
        raise TypeError("expected an RGB24 BrickGrid scene")
    host = scene.to("cpu")
    encoded = _prepare_brick_grid(host.grid, {"sigma": host.sigma})
    with _atomic_writer(path, prefix=".svbr-") as stream:
        stream.write(bytes(_HEADER.size))
        _write_brick_grid(stream, *encoded)
        base_bytes = stream.tell() - _HEADER.size
        host.rgb24.tofile(stream)
        stream.seek(0)
        stream.write(_HEADER.pack(_MAGIC, _VERSION, base_bytes))


def load_rgb24_brick_grid(path: str | Path, *, device: str = "cpu") -> RGB24BrickGrid | _CudaRGB24BrickGrid:
    """Validate an .svbr archive and keep its RGB compact on CPU or CUDA."""
    with Path(path).open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        magic, version, base_bytes = _HEADER.unpack(_read_exact(stream, _HEADER.size))
        if magic != _MAGIC:
            raise ValueError("RGB24 BrickGrid file has an invalid magic number")
        if version != _VERSION:
            raise ValueError(f"RGB24 BrickGrid file version {version} is unsupported")
        base_end = _HEADER.size + base_bytes
        if base_end > file_size:
            raise ValueError("RGB24 BrickGrid base extends past end of file")
        color_bytes = file_size - base_end
        rows, remainder = divmod(color_bytes, 3)
        if remainder:
            raise ValueError("RGB24 BrickGrid file size does not match its color metadata")
        base = _read_brick_grid(stream, base_end, expected_sigma_rows=rows)
        rgb24 = np.frombuffer(_read_exact(stream, color_bytes), dtype=np.uint8).reshape(-1, 3)
        if stream.read(1):
            raise ValueError("RGB24 BrickGrid file has unexpected trailing data")
    return RGB24BrickGrid(base.grid, base.payloads["sigma"], rgb24).to(device)
