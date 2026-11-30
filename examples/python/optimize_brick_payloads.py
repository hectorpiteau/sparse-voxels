"""Fit density and RGB on one fixed brick cell using CUDA Torch and Triton."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import svo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80, help="Number of Adam updates.")
    parser.add_argument("--output", type=Path, help="Optional .svb scene to save.")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")

    import torch
    from torch.nn import functional as F

    device = "cuda"
    grid = svo.BrickGrid.from_voxels(
        np.array([[0, 0, 0]], dtype=np.int32),
        max_depth=1,
        root_bounds=((-1, -1, -1), (1, 1, 1)),
    )
    renderer = svo.VolumeRenderer(grid.to(device), early_stop_transmittance=0.0)
    origins = torch.tensor([[-2.0, -0.5, -0.5], [-0.5, 0.5, -0.5], [-2.0, 0.5, 0.5]], device=device)
    directions = torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], device=device)
    with torch.no_grad():
        target_rgb, _, target_opacity = renderer(
            origins,
            directions,
            torch.tensor([2.0], device=device),
            torch.tensor([[0.15, 0.65, 0.85]], device=device),
        )

    density_logits = torch.nn.Parameter(torch.zeros(1, device=device))
    color_logits = torch.nn.Parameter(torch.zeros((1, 3), device=device))
    optimizer = torch.optim.Adam([density_logits, color_logits], lr=0.08)

    def loss_for(sigma: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
        rgb, _, opacity = renderer(origins, directions, sigma, color)
        return F.mse_loss(rgb, target_rgb) + F.mse_loss(opacity, target_opacity)

    with torch.no_grad():
        initial_loss = loss_for(F.softplus(density_logits), color_logits.sigmoid()).item()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(F.softplus(density_logits), color_logits.sigmoid())
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        sigma = F.softplus(density_logits)
        color = color_logits.sigmoid()
        final_loss = loss_for(sigma, color).item()
    print(f"Loss after {args.steps} steps: {initial_loss:.6f} -> {final_loss:.6f}")
    if args.output is not None:
        svo.save_brick_grid(args.output, grid, {"sigma": sigma.cpu().numpy(), "color": color.cpu().numpy()})


if __name__ == "__main__":
    main()
