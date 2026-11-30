"""Focused checks of the benchmark's independent depth adjudication."""

import math
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BENCHMARK = Path(__file__).resolve().parents[2] / "benchmarks/python/brick_grid_benchmark.py"
SETTINGS = {"early_stop_transmittance": 0.0}


@pytest.fixture(scope="module")
def benchmark():
    return runpy.run_path(str(BENCHMARK))


@pytest.fixture
def reference(benchmark):
    tree = SimpleNamespace(
        max_depth=1,
        root_bounds=np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32),
        leaf_specs=(np.array([[0, 0, 0]], np.int32), np.array([1], np.int32), np.array([0], np.int32)),
    )
    return benchmark["SlabDepthReference"](tree, np.array([1e-7], np.float32))


def test_slab_depth_uses_positive_half_open_intervals(reference):
    direction = (1.0, 0.0, 0.0)
    trace = reference.trace((-1.0, 0.25, 0.25), direction, SETTINGS)
    assert trace["depth"] == pytest.approx(1.25)
    assert trace["opacity"] == pytest.approx(-math.expm1(-float(np.float32(1e-7)) * 0.5))
    assert len(trace["contributing_intervals"]) == 1
    interval = trace["contributing_intervals"][0]
    assert (interval["t_enter"], interval["t_exit"]) == (1.0, 1.5)
    assert interval["payload_row"] == 0
    assert reference.trace((-1.0, 0.5, 0.25), direction, SETTINGS)["depth"] is None
    assert reference.trace((-1.0, 0.25, 0.25), direction, {**SETTINGS, "near": 1.5})["depth"] is None


@pytest.mark.parametrize(
    ("brick_depth", "brick_opacity", "y", "status", "passes"),
    [
        (1.25, 5e-8, 0.25, "verified_faint_hit", True),
        (1.25, 5e-8, 0.5, "brick_hit_without_fp64_hit", False),
        (math.inf, 0.0, 0.25, "brick_missed_fp64_hit", False),
        (1.26, 5e-8, 0.25, "brick_depth_outside_tolerance", False),
        (1.25, 0.0, 0.25, "brick_depth_and_opacity_inconsistent", False),
    ],
)
def test_source_slab_must_verify_each_brick_layout(
    benchmark, reference, brick_depth, brick_opacity, y, status, passes,
):
    torch = pytest.importorskip("torch")

    def outputs(depth, opacity):
        return torch.zeros((1, 3)), torch.tensor([depth]), torch.tensor([opacity])

    rendered = {
        "octree8": outputs(math.inf, 0.0),
        "direct": outputs(1.25, 5e-8),
        "hash": outputs(brick_depth, brick_opacity),
    }
    rays = torch.tensor([[-1.0, y, 0.25]]), torch.tensor([[1.0, 0.0, 0.0]])
    errors = benchmark["forward_errors"](torch, rendered, rays, SETTINGS, reference, image_width=1)
    assert benchmark["forward_passes"](errors["hash"]) == passes
    case, = errors["hash"]["depth"]["fp64_slab_adjudication"]["cases"]
    assert case["status"] == status
    assert case["pixel_yx"] == (0, 0)
    hash_depth = errors["hash"]["depth"]
    if status == "verified_faint_hit":
        assert hash_depth["nonfinite_mismatch"] == 1
        assert hash_depth["unresolved_nonfinite_mismatch"] == 0
        errors["hash"]["rgb"]["max_abs"] = 1
        assert not benchmark["forward_passes"](errors["hash"])
    elif status == "brick_missed_fp64_hit":
        assert hash_depth["nonfinite_mismatch"] == 0
        assert benchmark["forward_passes"](errors["direct"])


def test_comparison_caps_candidates_and_preserves_other_nonfinite_failures(benchmark, reference):
    torch = pytest.importorskip("torch")
    n = benchmark["MAX_DEPTH_DISAGREEMENTS_PER_COMPARISON"] + 1
    rays = torch.tensor([[-1.0, 0.25, 0.25]]).expand(n, 3), torch.tensor([[1.0, 0.0, 0.0]]).expand(n, 3)
    rgb = torch.zeros((n, 3))
    rendered = {
        "octree8": (rgb, torch.full((n,), math.inf), torch.zeros(n)),
        "direct": (rgb, torch.full((n,), 1.25), torch.full((n,), 5e-8)),
    }
    errors = benchmark["forward_errors"](torch, rendered, rays, SETTINGS, reference)["direct"]
    assert not benchmark["forward_passes"](errors)
    assert errors["depth"]["fp64_slab_adjudication"]["status"] == "comparison_limit_exceeded"
    assert not reference.traces

    rendered["direct"] = rgb, torch.full((n,), math.nan), torch.zeros(n)
    errors = benchmark["forward_errors"](torch, rendered, rays, SETTINGS, reference)["direct"]
    assert not benchmark["forward_passes"](errors)
    assert errors["depth"]["unresolved_nonfinite_mismatch"] == n


def test_fixture_caps_distinct_rays_across_early_stop_modes(benchmark, reference):
    limit = benchmark["MAX_DEPTH_RAYS_PER_FIXTURE"]
    direction = (1.0, 0.0, 0.0)
    for index in range(limit):
        origin = (-1.0, 0.25, 0.25 + index * 0.01)
        trace = reference.trace(origin, direction, SETTINGS)
        assert trace["depth"] == pytest.approx(1.25)
        assert reference.trace(origin, direction, {"early_stop_transmittance": 1e-4}) == trace
    assert reference.trace((-1.0, 0.375, 0.25), direction, SETTINGS) is None
    assert len(reference.traces) == limit


def test_native_finite_and_brick_miss_is_a_hard_failure(benchmark, reference):
    torch = pytest.importorskip("torch")
    rgb = torch.zeros((1, 3))
    rendered = {
        "octree8": (rgb, torch.tensor([1.25]), torch.tensor([5e-8])),
        "direct": (rgb, torch.tensor([math.inf]), torch.zeros(1)),
    }
    rays = torch.tensor([[-1.0, 0.25, 0.25]]), torch.tensor([[1.0, 0.0, 0.0]])
    errors = benchmark["forward_errors"](torch, rendered, rays, SETTINGS, reference)["direct"]
    assert not benchmark["forward_passes"](errors)
    case, = errors["depth"]["fp64_slab_adjudication"]["cases"]
    assert case["status"] == "brick_missed_fp64_hit"
