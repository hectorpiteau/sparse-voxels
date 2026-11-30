"""Interactive SVO forward-render viewer.

Controls:
    Left mouse drag: orbit around the scene
    Mouse wheel: zoom in/out
    R: reset camera
    Escape or Q: quit

Install viewer dependency:
    UV_CACHE_DIR=/tmp/uv-cache uv sync --extra viewer

Run:
    ./.venv/bin/python examples/python/realtime_viewer.py --device auto
    ./.venv/bin/python examples/python/realtime_viewer.py --device cuda --branching wide4
    ./.venv/bin/python examples/python/realtime_viewer.py --device cuda --branching wide4 --render-strategy intervals
    ./.venv/bin/python examples/python/realtime_viewer.py --backend bricks --scene scene.svb
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import numpy as np

import svo

Backend = Literal["octree", "bricks"]
RenderDevice = Literal["auto", "cpu", "cuda"]
BranchingMode = Literal["octree8", "wide4"]
RenderStrategy = Literal["direct", "intervals", "auto"]


@dataclass(frozen=True)
class ScenePayload:
    topology: svo.Octree | svo.BrickGrid
    sigma_np: np.ndarray
    color_np: np.ndarray


@dataclass
class CameraOrbit:
    yaw: float = 0.75
    pitch: float = 0.28
    distance: float = 2.7
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = 1.0

    def reset(self) -> None:
        self.yaw = 0.75
        self.pitch = 0.28
        self.distance = 2.7

    def origin(self) -> list[float]:
        cos_pitch = math.cos(self.pitch)
        radius = self.distance * self.scale
        return [
            self.center[0] + radius * cos_pitch * math.cos(self.yaw),
            self.center[1] + radius * math.sin(self.pitch),
            self.center[2] + radius * cos_pitch * math.sin(self.yaw),
        ]


@dataclass
class FrameProfile:
    render_ms: float = 0.0
    transfer_ms: float = 0.0
    readback_ms: float = 0.0
    tonemap_ms: float = 0.0
    display_ms: float = 0.0


def cuda_unavailable_reasons(backend: Backend) -> list[str]:
    reasons: list[str] = []
    if backend == "octree" and not svo.cuda_enabled():
        reasons.append("the installed `svo` extension was built without SVO_ENABLE_CUDA=ON")
    if backend == "bricks" and find_spec("triton") is None:
        reasons.append("Triton is required; install the bricks extra")
    if find_spec("torch") is None:
        reasons.append("PyTorch is not installed in this virtual environment")
    if reasons:
        return reasons

    import torch

    if not torch.cuda.is_available():
        reasons.append("PyTorch is installed but `torch.cuda.is_available()` is false")
    return reasons


def resolve_device(requested: RenderDevice, backend: Backend) -> str:
    if requested == "cpu":
        if backend == "bricks":
            raise ValueError("--backend bricks requires CUDA Torch rendering")
        return "cpu"
    reasons = cuda_unavailable_reasons(backend)
    if not reasons:
        return "cuda"
    if requested == "auto" and backend == "octree":
        return "cpu"
    details = "; ".join(reasons)
    raise RuntimeError(f"CUDA Torch rendering is unavailable for --backend {backend}: {details}")


def build_sphere_scene(
    grid_size: int, radius: float, branching: BranchingMode, backend: Backend = "octree"
) -> ScenePayload:
    inv_grid = 1.0 / float(grid_size)
    coords: list[tuple[int, int, int]] = []
    sigma_values: list[float] = []
    color_values: list[tuple[float, float, float]] = []

    for z_index in range(grid_size):
        z = -1.0 + (z_index + 0.5) * 2.0 * inv_grid
        for y_index in range(grid_size):
            y = -1.0 + (y_index + 0.5) * 2.0 * inv_grid
            for x_index in range(grid_size):
                x = -1.0 + (x_index + 0.5) * 2.0 * inv_grid
                distance = math.sqrt(x * x + y * y + z * z)
                if distance > radius:
                    continue

                coords.append((x_index, y_index, z_index))
                core = max(0.0, 1.0 - distance / radius)
                sigma_values.append(5.0 + 26.0 * core * core)
                color_values.append(
                    (
                        0.50 + 0.50 * math.sin(2.3 * x + 1.1 * y),
                        0.50 + 0.50 * math.sin(2.1 * y + 1.4 * z + 2.0),
                        0.50 + 0.50 * math.sin(2.2 * z + 1.2 * x + 4.0),
                    )
                )

    coords_np = np.asarray(coords, dtype=np.int32).reshape(-1, 3)
    payload_indices = np.arange(len(coords_np), dtype=np.int32)
    root_bounds = np.asarray([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    max_depth = grid_size.bit_length() - 1
    if backend == "bricks":
        topology = svo.BrickGrid.from_voxels(
            coords_np, max_depth=max_depth, root_bounds=root_bounds, payload_indices=payload_indices,
        )
    else:
        topology = svo.Octree.from_voxels(
            coords_np, max_depth=max_depth, root_bounds=root_bounds, payload_indices=payload_indices, branching=branching,
        )
    return ScenePayload(
        topology,
        np.asarray(sigma_values, dtype=np.float32),
        np.asarray(color_values, dtype=np.float32).reshape(-1, 3),
    )


def load_scene(path: Path, backend: Backend) -> ScenePayload:
    suffix = path.suffix.lower()
    if suffix == ".svb":
        if backend != "bricks":
            raise ValueError(".svb scenes require --backend bricks")
        loaded = svo.load_brick_grid(path)
        topology = loaded.grid
    else:
        loaded = svo.load(path, device="cpu")
        topology = loaded.tree
        if backend == "bricks":
            topology = svo.BrickGrid.from_octree(topology)
    payloads = loaded.payloads
    if "sigma" not in payloads or "color" not in payloads:
        raise ValueError("scene must contain 'sigma' and 'color' payload arrays for the viewer")
    sigma = np.ascontiguousarray(payloads["sigma"], dtype=np.float32)
    color = np.ascontiguousarray(payloads["color"], dtype=np.float32)
    if sigma.ndim != 1:
        raise ValueError("scene payload 'sigma' must have shape (P,)")
    if color.ndim != 2 or color.shape[1] != 3:
        raise ValueError("scene payload 'color' must have shape (P, 3)")
    if sigma.shape[0] != color.shape[0]:
        raise ValueError("scene payload row counts must match")
    return ScenePayload(topology, sigma, color)


def tonemap(rgb: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    image = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    image *= (0.70 + 0.30 * np.clip(opacity, 0.0, 1.0))[..., None]
    image = np.clip(image, 0.0, 1.0) ** (1.0 / 2.2)
    return np.round(image * 255.0).astype(np.uint8)


def generate_rays(width: int, height: int, orbit: CameraOrbit, fov_y: float) -> tuple[np.ndarray, np.ndarray]:
    camera = svo.Camera.look_at(
        origin=orbit.origin(),
        target=orbit.center,
        up=[0.0, 1.0, 0.0],
        width=width,
        height=height,
        vertical_fov_y_degrees=fov_y,
    )
    return camera.generate_rays()


def render_cpu(
    scene: ScenePayload,
    origins: np.ndarray,
    directions: np.ndarray,
    early_stop_transmittance: float,
) -> tuple[np.ndarray, np.ndarray, FrameProfile]:
    start = time.perf_counter()
    rgb, _depth, opacity = svo.render_volume(
        scene.topology,
        origins,
        directions,
        scene.sigma_np,
        scene.color_np,
        background_color=(0.015, 0.018, 0.026),
        early_stop_transmittance=early_stop_transmittance,
    )
    return rgb, opacity, FrameProfile(render_ms=(time.perf_counter() - start) * 1000.0)


def prepare_cuda_scene(scene: ScenePayload, empty_space_accelerator: str, coarse_resolution: int) -> tuple[Any, Any, Any, Any | None]:
    import torch

    cuda_topology = scene.topology.to("cuda")
    sigma = torch.as_tensor(scene.sigma_np, device="cuda")
    color = torch.as_tensor(scene.color_np, device="cuda")
    coarse_occupancy = None
    if empty_space_accelerator == "coarse":
        coarse_occupancy = cuda_topology._coarse_occupancy(coarse_resolution)
    return cuda_topology, sigma, color, coarse_occupancy


def render_cuda(
    cuda_topology: Any,
    sigma: Any,
    color: Any,
    origins: np.ndarray,
    directions: np.ndarray,
    early_stop_transmittance: float,
    render_strategy: RenderStrategy,
    coarse_occupancy: Any | None,
    profile: bool,
) -> tuple[np.ndarray, np.ndarray, FrameProfile]:
    import torch

    timings = FrameProfile()
    with torch.no_grad():
        if profile:
            torch.cuda.synchronize()
            transfer_start = time.perf_counter()
        origins_t = torch.as_tensor(origins, device="cuda")
        directions_t = torch.as_tensor(directions, device="cuda")
        if profile:
            torch.cuda.synchronize()
            timings.transfer_ms = (time.perf_counter() - transfer_start) * 1000.0
            render_start = time.perf_counter()
        rgb_t, _depth_t, opacity_t = svo.render_volume(
            cuda_topology,
            origins_t,
            directions_t,
            sigma,
            color,
            background_color=(0.015, 0.018, 0.026),
            early_stop_transmittance=early_stop_transmittance,
            render_strategy=render_strategy,
            coarse_occupancy=coarse_occupancy,
        )
        if profile:
            torch.cuda.synchronize()
            timings.render_ms = (time.perf_counter() - render_start) * 1000.0
            readback_start = time.perf_counter()
        rgb = rgb_t.detach().cpu().numpy()
        opacity = opacity_t.detach().cpu().numpy()
        if profile:
            torch.cuda.synchronize()
            timings.readback_ms = (time.perf_counter() - readback_start) * 1000.0
        return rgb, opacity, timings


def draw_overlay(
    pygame: Any,
    surface: Any,
    font: Any,
    fps: float,
    frame_ms: float,
    device: str,
    scene: ScenePayload,
    render_strategy: str,
    empty_space_accelerator: str,
    coarse_resolution: int,
    profile: FrameProfile | None = None,
) -> None:
    lines = [f"{fps:6.1f} FPS  {frame_ms:5.2f} ms"]
    topology = scene.topology
    if isinstance(topology, svo.BrickGrid):
        lines.extend([
            f"backend: bricks ({device})   directory: {topology.directory}",
            f"topology: {topology.topology_bytes:,} bytes   payload rows: {topology.num_payload_rows:,}",
        ])
    else:
        lines.extend([
            f"backend: octree ({device})   branching: {topology.branching}   strategy: {render_strategy}",
            f"accelerator: {empty_space_accelerator}"
            + (f"   coarse: {coarse_resolution}^3" if empty_space_accelerator == "coarse" else ""),
            f"nodes: {topology.num_nodes}   leaves: {topology.num_leaves}",
        ])
    lines.append("drag: orbit   wheel: zoom   R: reset   Q/Esc: quit")
    if profile is not None:
        lines[1:1] = [
            f"render: {profile.render_ms:5.2f} ms   transfer/readback: {profile.transfer_ms + profile.readback_ms:5.2f} ms",
            f"tonemap: {profile.tonemap_ms:5.2f} ms   display: {profile.display_ms:5.2f} ms",
        ]
    pad = 8
    line_height = font.get_linesize()
    box = pygame.Rect(8, 8, 620, pad * 2 + line_height * len(lines))
    overlay = pygame.Surface((box.width, box.height), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 150))
    surface.blit(overlay, box.topleft)
    for index, line in enumerate(lines):
        text = font.render(line, True, (235, 240, 245))
        surface.blit(text, (box.x + pad, box.y + pad + index * line_height))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=320, help="Viewer render width.")
    parser.add_argument("--height", type=int, default=240, help="Viewer render height.")
    parser.add_argument(
        "--scene", type=Path, help="Optional .svo scene, or a standalone .svb with --backend bricks.",
    )
    parser.add_argument("--backend", choices=("octree", "bricks"), default="octree", help="Scene rendering backend.")
    parser.add_argument("--grid-size", type=int, default=64, help="Sphere grid size. Must be a power of two.")
    parser.add_argument("--radius", type=float, default=0.68, help="Sphere radius in root coordinates.")
    parser.add_argument("--fov-y", type=float, default=38.0, help="Vertical camera FOV in degrees.")
    parser.add_argument(
        "--early-stop-transmittance",
        type=float,
        default=2.0e-3,
        help="Stop rays once remaining transmittance falls below this value.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device. For octrees, auto falls back to CPU.",
    )
    parser.add_argument(
        "--branching",
        choices=("octree8", "wide4"),
        default="octree8",
        help="Octree topology to build. wide4 requires an even log2(grid-size).",
    )
    parser.add_argument(
        "--render-strategy",
        choices=("direct", "intervals", "auto"),
        default="direct",
        help="CUDA render strategy. intervals is experimental and requires --device cuda; auto currently maps to direct.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Show detailed frame timing in the overlay.",
    )
    parser.add_argument(
        "--empty-space-accelerator",
        choices=("none", "coarse"),
        default="none",
        help="CUDA debug accelerator. coarse builds a packed macro-cell occupancy grid.",
    )
    parser.add_argument(
        "--coarse-resolution",
        type=int,
        choices=(16, 32, 64),
        default=32,
        help="Macro-cell resolution for --empty-space-accelerator coarse.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive")
    if args.backend == "bricks":
        if args.render_strategy == "intervals":
            raise ValueError("--render-strategy intervals requires --backend octree")
        if args.empty_space_accelerator == "coarse":
            raise ValueError("--empty-space-accelerator coarse requires --backend octree")

    if args.scene is None:
        if args.grid_size <= 0 or args.grid_size & (args.grid_size - 1):
            raise ValueError("grid-size must be a positive power of two")
        if args.radius <= 0.0:
            raise ValueError("radius must be positive")
        max_depth = args.grid_size.bit_length() - 1
        if args.branching == "wide4":
            if args.backend == "bricks":
                raise ValueError("--branching wide4 requires --backend octree for the demo sphere")
            if max_depth % 2 != 0:
                raise ValueError("wide4 requires an even log2(grid-size); use e.g. --grid-size 16, 64, or 256")
        if args.backend == "bricks" and max_depth > 10:
            raise ValueError("--backend bricks supports --grid-size up to 1024")

    scene = load_scene(args.scene, args.backend) if args.scene is not None else None
    device = resolve_device(args.device, args.backend)
    render_strategy = "direct" if args.render_strategy == "auto" else args.render_strategy
    if render_strategy == "intervals" and device != "cuda":
        raise ValueError("--render-strategy intervals requires --device cuda or --device auto resolving to CUDA")
    if args.empty_space_accelerator == "coarse" and device != "cuda":
        raise ValueError("--empty-space-accelerator coarse requires --device cuda or --device auto resolving to CUDA")
    if args.empty_space_accelerator == "coarse" and render_strategy != "direct":
        raise ValueError("--empty-space-accelerator coarse currently requires --render-strategy direct")

    try:
        import pygame
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "pygame is required for the real-time viewer; install it with `uv sync --extra viewer`"
        ) from error

    if scene is None:
        scene = build_sphere_scene(args.grid_size, args.radius, args.branching, args.backend)
    cuda_resources = prepare_cuda_scene(scene, args.empty_space_accelerator, args.coarse_resolution) if device == "cuda" else None

    pygame.init()
    pygame.display.set_caption("SVO real-time forward renderer")
    screen = pygame.display.set_mode((args.width, args.height))
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()
    orbit = CameraOrbit()
    if isinstance(scene.topology, svo.BrickGrid):
        lower, upper = np.asarray(scene.topology.root_bounds, dtype=np.float64)
        orbit.center = tuple((lower + upper) * 0.5)
        orbit.scale = float(np.max(upper - lower) * 0.5)
    dragging = False
    last_mouse = (0, 0)
    fps_ema = 0.0
    frame_ms_ema = 0.0
    running = True

    while running:
        frame_start = time.perf_counter()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    orbit.reset()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.button == 4:
                    orbit.distance = max(1.1, orbit.distance * 0.90)
                elif event.button == 5:
                    orbit.distance = min(6.0, orbit.distance * 1.10)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                last_mouse = event.pos
                orbit.yaw += dx * 0.007
                orbit.pitch = float(np.clip(orbit.pitch + dy * 0.007, -1.35, 1.35))
            elif event.type == pygame.MOUSEWHEEL:
                orbit.distance = float(np.clip(orbit.distance * math.exp(-0.10 * event.y), 1.1, 6.0))

        origins, directions = generate_rays(args.width, args.height, orbit, args.fov_y)
        if device == "cuda":
            assert cuda_resources is not None
            cuda_topology, sigma_t, color_t, coarse_occupancy = cuda_resources
            rgb, opacity, profile = render_cuda(
                cuda_topology,
                sigma_t,
                color_t,
                origins,
                directions,
                args.early_stop_transmittance,
                render_strategy=render_strategy,
                coarse_occupancy=coarse_occupancy,
                profile=args.profile,
            )
        else:
            rgb, opacity, profile = render_cpu(scene, origins, directions, args.early_stop_transmittance)
        tonemap_start = time.perf_counter()
        frame = tonemap(rgb, opacity)
        profile.tonemap_ms = (time.perf_counter() - tonemap_start) * 1000.0

        display_start = time.perf_counter()
        pygame.surfarray.blit_array(screen, np.swapaxes(frame, 0, 1))
        profile.display_ms = (time.perf_counter() - display_start) * 1000.0
        frame_seconds = time.perf_counter() - frame_start
        fps = 1.0 / max(frame_seconds, 1.0e-9)
        fps_ema = fps if fps_ema == 0.0 else 0.90 * fps_ema + 0.10 * fps
        frame_ms = frame_seconds * 1000.0
        frame_ms_ema = frame_ms if frame_ms_ema == 0.0 else 0.90 * frame_ms_ema + 0.10 * frame_ms
        draw_overlay(
            pygame,
            screen,
            font,
            fps_ema,
            frame_ms_ema,
            device,
            scene,
            render_strategy,
            args.empty_space_accelerator,
            args.coarse_resolution,
            profile if args.profile else None,
        )
        pygame.display.flip()
        clock.tick(0)

    pygame.quit()


if __name__ == "__main__":
    main()
