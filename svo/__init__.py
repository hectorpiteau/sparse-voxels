"""Python bindings for sparse-voxel-octree."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

try:
    __version__ = version("sparse-voxel-octree")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

from ._brick_grid_cuda import CudaBrickGrid
from ._svo import BranchingMode, Camera, CameraConvention, CameraIntrinsics, Octree, ValidationError
from .brick_grid import BrickGrid
from .brick_serialization import LoadedBrickGrid, load_brick_grid, save_brick_grid
from .interpolation import sample_trilinear
from .packed_sh import PackedSHScene
from .payload import gather_payload
from .refinement import RefinementResult, refine_octree
from .regularization import VoxelAdjacency, build_voxel_adjacency, voxel_neighbor_loss
from .rendering import ray_color_consistency_loss, render_volume
from .rgb24_brick_grid import RGB24BrickGrid, load_rgb24_brick_grid, save_rgb24_brick_grid
from .serialization import LoadedSvo, load, save

if TYPE_CHECKING:
    from .rendering import VolumeRenderer as VolumeRenderer

__all__ = [
    "__version__",
    "BranchingMode",
    "BrickGrid",
    "Camera",
    "CameraConvention",
    "CameraIntrinsics",
    "CudaBrickGrid",
    "LoadedBrickGrid",
    "LoadedSvo",
    "Octree",
    "PackedSHScene",
    "RefinementResult",
    "RGB24BrickGrid",
    "ValidationError",
    "VolumeRenderer",
    "VoxelAdjacency",
    "build_voxel_adjacency",
    "build_info",
    "gather_payload",
    "load",
    "load_brick_grid",
    "load_rgb24_brick_grid",
    "sample_trilinear",
    "save",
    "save_brick_grid",
    "save_rgb24_brick_grid",
    "refine_octree",
    "render_volume",
    "ray_color_consistency_loss",
    "voxel_neighbor_loss",
    "cuda_enabled",
]


def __getattr__(name: str):
    if name == "VolumeRenderer":
        from .rendering import VolumeRenderer

        globals()[name] = VolumeRenderer
        return VolumeRenderer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def build_info():
    from .info import build_info as _build_info

    return _build_info()


def cuda_enabled() -> bool:
    from .info import cuda_enabled as _cuda_enabled

    return _cuda_enabled()
