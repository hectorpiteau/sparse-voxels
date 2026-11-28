from __future__ import annotations

import json

import numpy as np
import pytest

import svo
from examples.python import reconstruct_nerf_octree as example


def test_profiled_adjacency_matches_normal_path() -> None:
    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("requires the CUDA extension and device")

    tree = svo.Octree.full_grid(max_depth=2, leaf_depth=1)
    cuda_tree = tree.to("cuda")
    reference = svo.build_voxel_adjacency(tree)
    ordinary = svo.build_voxel_adjacency(cuda_tree)
    native, host_ms, upload_ms = cuda_tree._profile_voxel_adjacency()
    profiled = svo.VoxelAdjacency(native)
    assert host_ms > 0
    assert upload_ms > 0
    assert profiled.topology_signature == ordinary.topology_signature == reference.topology_signature
    assert profiled.num_edges == ordinary.num_edges == reference.num_edges == 12
    assert profiled.memory_bytes == ordinary.memory_bytes == reference.memory_bytes == 12 * 13

    values = np.arange(24, dtype=np.float32).reshape(8, 3) / 24
    cuda_values = torch.tensor(values, device="cuda", requires_grad=True)
    for requested, selected in [(0, 12), (5, 5), (20, 12)]:
        count = requested or None
        assert example.active_tv_edge_count(profiled, requested) == selected
        expected = svo.voxel_neighbor_loss(reference, values, sample_count=count, seed=37)
        actual = svo.voxel_neighbor_loss(profiled, cuda_values, sample_count=count, seed=37)
        baseline = svo.voxel_neighbor_loss(ordinary, cuda_values, sample_count=count, seed=37)
        torch.testing.assert_close(actual, baseline)
        assert actual.item() == pytest.approx(expected, rel=1e-5)
        torch.testing.assert_close(
            torch.autograd.grad(actual, cuda_values)[0],
            torch.autograd.grad(baseline, cuda_values)[0],
        )


def test_profile_accounts_for_real_refinement(tmp_path) -> None:
    from profile_adjacency import main

    torch = pytest.importorskip("torch")
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip("requires the CUDA extension and device")

    tree = svo.Octree.full_grid(max_depth=2, leaf_depth=1)
    scene = tmp_path / "tiny.svo"
    svo.save(
        scene,
        tree,
        {
            "sigma": np.full(8, 0.7, dtype=np.float32),
            "color": np.full((8, 3), 0.5, dtype=np.float32),
        },
    )
    camera = np.eye(4, dtype=np.float32)
    camera[2, 3] = 2
    example.write_png_rgb(tmp_path / "frame.png", np.full((2, 2, 3), 128, dtype=np.uint8))
    transforms = tmp_path / "transforms.json"
    transforms.write_text(
        json.dumps({"camera_angle_x": 0.7, "frames": [{"file_path": "frame", "transform_matrix": camera.tolist()}]}),
        encoding="utf-8",
    )
    samples = tmp_path / "samples.jsonl"
    main(
        [
            "--scene", str(scene), "--transforms-json", str(transforms), "--output", str(samples),
            "--refine-at", "3", "--warmup", "1", "--tv-repeats", "2", "--sample-edges", "5",
            "--rays", "8", "--max-images", "1",
        ]
    )
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    for variant in ("off", "sampled", "exact"):
        checkpoints = [r for r in rows if r["kind"] == "checkpoint" and r["variant"] == variant]
        initial, refined = checkpoints
        assert initial["step"] == 0
        assert refined["step"] == 3
        assert refined["leaves"] > initial["leaves"]
        assert refined["refinement"]["split_leaves"] > 0
        assert refined["pause_ms"] >= refined["replacement_ms"] > 0
        if variant != "off":
            assert refined["topology_signature"] != initial["topology_signature"]
            assert initial["graph_edges"] == 12
        steps = [r for r in rows if r["kind"] == "step" and r["variant"] == variant]
        assert [r["step"] for r in steps if not r["warmup"]] == [2, 3, 5]
        expected_edges = {"off": [0] * 5, "sampled": [5] * 5, "exact": [12] * 3 + [refined["graph_edges"]] * 2}
        assert [r["active_edges"] for r in steps] == expected_edges[variant]

    losses = [r for r in rows if r["kind"] == "isolated_tv" and not r["warmup"]]
    assert len(losses) == 2 * 2 * 2
    assert all(r["active_edges"] == (5 if r["variant"] == "sampled" else r["graph_edges"]) for r in losses)
