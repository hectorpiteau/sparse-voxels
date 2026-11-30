"""Python bindings for sparse-voxel-octree."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sparse-voxel-octree")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

from ._svo import BranchingMode, Camera, CameraConvention, CameraIntrinsics, Octree, ValidationError
from .brick_grid import BrickGrid
from .brick_serialization import load_brick_grid, save_brick_grid
from .interpolation import sample_trilinear
from .payload import gather_payload
from .refinement import RefinementResult, refine_octree
from .regularization import VoxelAdjacency, build_voxel_adjacency, voxel_neighbor_loss
from .rendering import VolumeRenderer, ray_color_consistency_loss, render_volume
from .serialization import LoadedSvo, load, save

__all__ = [
    "__version__",
    "BranchingMode",
    "BrickGrid",
    "Camera",
    "CameraConvention",
    "CameraIntrinsics",
    "Octree",
    "LoadedSvo",
    "RefinementResult",
    "ValidationError",
    "VolumeRenderer",
    "VoxelAdjacency",
    "build_voxel_adjacency",
    "build_info",
    "gather_payload",
    "load",
    "load_brick_grid",
    "sample_trilinear",
    "save",
    "save_brick_grid",
    "refine_octree",
    "render_volume",
    "ray_color_consistency_loss",
    "voxel_neighbor_loss",
    "cuda_enabled",
]


def build_info():
    from .info import build_info as _build_info

    return _build_info()


def cuda_enabled() -> bool:
    from .info import cuda_enabled as _cuda_enabled

    return _cuda_enabled()
