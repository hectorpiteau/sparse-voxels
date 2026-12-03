"""Numerical and integration checks for the matched Lego evaluator."""

import json

import numpy as np
import pytest


def test_cielab_delta_e_and_fixed_display_mapping():
    from benchmarks.python import lego_matched_evaluation as benchmark

    black, white, red, green = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0]])
    assert benchmark.delta_e(black, white) == pytest.approx(100.0, abs=2e-5)
    assert benchmark.delta_e(red, green) == pytest.approx(170.565, abs=0.1)
    assert benchmark.delta_e(red, green) == benchmark.delta_e(green, red)
    assert benchmark.delta_e(white, white) == 0
    with pytest.raises(ValueError, match="same shape"):
        benchmark.delta_e(red, green[None, :])

    errors = np.array([[0.0, 0.25, 0.5, 1.0, 16.0, 170.0]])
    expected = [[[0, 0, 0], [18, 7, 35], [35, 14, 70], [88, 24, 108], [252, 253, 164], [252, 253, 164]]]
    np.testing.assert_array_equal(benchmark.colorize(errors, 16), expected)
    assert errors[0, -1] == 170


def test_default_camera_order():
    from benchmarks.python import lego_matched_evaluation as benchmark

    assert benchmark.parse_views(benchmark.VIEWS, 200) == [0, 13, 25, 38, 50, 63, 75, 88]
    assert benchmark.parse_views("50,0,12", 200) == [50, 0, 12]
    for malformed in ("0,0", "-1", "200", "", "0,"):
        with pytest.raises(ValueError):
            benchmark.parse_views(malformed, 200)


@pytest.mark.parametrize("scene_scale", [None, 0.01], ids=["default", "scaled"])
def test_paired_evaluation_and_report_role_order(tmp_path, monkeypatch, scene_scale):
    pillow = pytest.importorskip("PIL.Image")
    import svo
    from benchmarks.python import lego_matched_evaluation as benchmark

    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0]], dtype=np.int32), max_depth=0,
        root_bounds=np.array([[0, -1, -3], [2, 1, -1]], dtype=np.float32),
    )
    paths = {}
    for role, rgb in (("tested", (0, 0, 0)), ("baseline", (0.25, 0.5, 1.0))):
        paths[role] = tmp_path / f"{role}.svo"
        svo.save(paths[role], tree, {
            "sigma": np.array([20], dtype=np.float32),
            "color": np.array([rgb], dtype=np.float32),
        })

    # The opaque left half is gray, the transparent right half contains hidden red.
    rgba = np.full((4, 4, 4), [128, 128, 128, 255], dtype=np.uint8)
    rgba[:, 2:] = [255, 0, 0, 0]
    pillow.fromarray(rgba).save(tmp_path / "frame.png")
    pose = np.eye(4)
    expected_scale = scene_scale if scene_scale is not None else 1.0
    pose[0, 3] = 1.0 / expected_scale
    frame = {"file_path": "frame", "transform_matrix": pose.tolist()}
    (tmp_path / "transforms_test.json").write_text(json.dumps({
        "camera_angle_x": 0.5, "frames": [frame, frame],
    }))

    calls = []
    render_volume = svo.render_volume

    def track_render(owner, origins, directions, sigma, color, **settings):
        calls.append((origins, directions, float(color[0, 0]), settings))
        return render_volume(owner, origins, directions, sigma, color, **settings)

    monkeypatch.setattr(svo, "render_volume", track_render)
    output = tmp_path / "output"
    benchmark.main([
        "evaluate", "--device", "cpu", "--data", str(tmp_path), "--views", "1,0",
        "--size", "2", "--render-chunk", "2", "--warmups", "0", "--repeats", "1",
        "--tested", str(paths["tested"]), "--tested-label", "Experiment",
        "--baseline", str(paths["baseline"]), "--baseline-label", "Control",
        "--output", str(output),
        *([] if scene_scale is None else ["--scene-scale", str(scene_scale)]),
    ])

    assert [call[2] for call in calls] == [0, 0, 0.25, 0.25, 0.25, 0.25, 0, 0]
    for step in (0, 4):
        for chunk in (0, 1):
            first, second = calls[step + chunk], calls[step + chunk + 2]
            assert first[0] is second[0] and first[1] is second[1]
            np.testing.assert_array_equal(first[0], [[1, 0, 0], [1, 0, 0]])
            assert first[3] == second[3] == benchmark.RENDER_SETTINGS

    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["view_ids"] == [1, 0]
    assert metrics["resolution"] == [2, 2]
    assert metrics["scene_scale"] == expected_scale
    assert metrics["views"][0]["camera_to_world"][0][3] == 1.0
    assert [metrics["models"][kind]["label"] for kind in ("tested", "baseline")] == ["Experiment", "Control"]
    assert metrics["views"][0]["tested"]["foreground_psnr_db"] == pytest.approx(5.9866, abs=0.001)
    assert metrics["views"][0]["tested"]["silhouette_iou"] == pytest.approx(0.5)
    assert metrics["views"][0]["error"]["mean_delta_e"] > 0

    montage = np.asarray(pillow.open(output / "comparison.png"))
    with pillow.open(output / "test_001" / "baseline.png") as baseline_png:
        baseline_rgb = np.asarray(baseline_png)[0, 0]
    with pillow.open(output / "test_001" / "delta_e.png") as error_png:
        error_rgb = np.asarray(error_png)[0, 0]
    pixels = [np.argwhere((montage == rgb).all(axis=-1)) for rgb in ([0, 0, 0], baseline_rgb, error_rgb)]
    # Select the largest row of each distinct tile color. Error color also occurs in the legend.
    rows = [np.bincount(matches[:, 0]).argmax() for matches in pixels]
    assert rows[0] < rows[1] < rows[2]


def test_reference_resizing_composites_before_filtering(tmp_path):
    pillow = pytest.importorskip("PIL.Image")

    from benchmarks.python import lego_matched_evaluation as benchmark

    rgba = np.full((2, 2, 4), [0, 0, 255, 0], dtype=np.uint8)
    rgba[0, 0] = [0, 0, 0, 255]
    path = tmp_path / "frame.png"
    pillow.fromarray(rgba).save(path)
    rgb, alpha, image_aspect = benchmark.read_reference(path, 1)
    assert image_aspect == 1.0
    np.testing.assert_array_equal(rgb, [[[0.75, 0.75, 0.75]]])
    np.testing.assert_array_equal(alpha, [[0.25]])


def test_rectangular_reference_preserves_camera_field_of_view(tmp_path):
    pillow = pytest.importorskip("PIL.Image")

    from benchmarks.python import lego_matched_evaluation as benchmark
    from examples.python.nerf_helpers import camera_rays_from_blender

    width, height, size = 6, 2, 2
    pillow.new("RGBA", (width, height)).save(tmp_path / "frame.png")
    pose = np.eye(4)
    angle = 0.5
    (tmp_path / "transforms_test.json").write_text(json.dumps({
        "camera_angle_x": angle,
        "frames": [{"file_path": "frame", "transform_matrix": pose.tolist()}],
    }))
    _, views = benchmark.prepare_views(tmp_path, "test", "0", size)
    _, original_directions = camera_rays_from_blender(pose, width=width, height=height, camera_angle_x=angle)
    # The centers of the two three-pixel-wide source boxes are at columns 1 and 4.
    np.testing.assert_allclose(
        views[0].rays[1].reshape(size, size, 3), original_directions[:, [1, 4], :], atol=1e-7,
    )


@pytest.mark.parametrize("filename", ["scene.svo", "scene.svb"])
@pytest.mark.parametrize("payload", ["sigma", "color"])
def test_nonfinite_checkpoint_payload_is_rejected(tmp_path, filename, payload):
    import svo
    from benchmarks.python import lego_matched_evaluation as benchmark

    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=1)
    payloads = {"sigma": np.array([3], dtype=np.float32), "color": np.array([[0.3, 0.4, 0.5]], dtype=np.float32)}
    payloads[payload].flat[0] = np.inf
    path = tmp_path / filename
    if path.suffix == ".svo":
        svo.save(path, tree, payloads)
    else:
        svo.save_brick_grid(path, svo.BrickGrid.from_octree(tree, directory="hash"), payloads)
    with pytest.raises(ValueError, match=rf"{payload}.*finite"):
        benchmark.load_scene(path, "cuda")


def test_evaluate_can_retry_after_report_write_failure(tmp_path, monkeypatch):
    pillow = pytest.importorskip("PIL.Image")
    import svo
    from benchmarks.python import lego_matched_evaluation as benchmark

    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=0)
    checkpoint = tmp_path / "scene.svo"
    svo.save(checkpoint, tree, {
        "sigma": np.array([3], dtype=np.float32),
        "color": np.array([[0.3, 0.4, 0.5]], dtype=np.float32),
    })
    pillow.new("RGBA", (2, 2)).save(tmp_path / "frame.png")
    (tmp_path / "transforms_test.json").write_text(json.dumps({
        "camera_angle_x": 0.5,
        "frames": [{"file_path": "frame", "transform_matrix": np.eye(4).tolist()}],
    }))
    output = tmp_path / "nested" / "output"
    command = [
        "evaluate", "--device", "cpu", "--data", str(tmp_path), "--views", "0", "--size", "2",
        "--warmups", "0", "--repeats", "1",
        "--tested", str(checkpoint), "--tested-label", "Experiment",
        "--baseline", str(checkpoint), "--baseline-label", "Control", "--output", str(output),
    ]
    save = pillow.Image.save

    def fail_montage_save(image, path, *args, **kwargs):
        if getattr(path, "name", None) == "comparison.png":
            raise OSError("montage write failed")
        return save(image, path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pillow.Image, "save", fail_montage_save)
        with pytest.raises(OSError, match="montage write failed"):
            benchmark.main(command)
    assert not output.exists()
    assert list(output.parent.iterdir()) == []

    benchmark.main(command)
    assert sorted(path.name for path in output.iterdir()) == ["comparison.png", "metrics.json", "test_000"]
    assert sorted(path.name for path in output.parent.iterdir()) == ["output"]


def test_report_preserves_previous_montages_if_a_later_page_fails(tmp_path):
    pillow = pytest.importorskip("PIL.Image")
    from benchmarks.python import lego_matched_evaluation as benchmark

    first_view, last_view = tmp_path / "first", tmp_path / "last"
    first_view.mkdir()
    stats = {"psnr_db": 30, "foreground_psnr_db": None}
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({
        "split": "test", "resolution": [2, 2], "display_scale": [0, 16],
        "models": {role: {"label": role} for role in benchmark.ROLES},
        "summary": {"tested": stats, "baseline": stats, "error": {"mean_delta_e": 1}},
        "views": [{"view": view, "path": "first" if view < 8 else "last"} for view in range(9)],
    }))

    def write_panels(folder, color):
        for name in ("tested.png", "baseline.png", "delta_e.png"):
            pillow.new("RGB", (2, 2), color).save(folder / name)

    write_panels(first_view, "red")
    old_report = tmp_path / "comparison_01.png"
    pillow.new("RGB", (2, 2), "blue").save(old_report)
    original = old_report.read_bytes()
    with pytest.raises(FileNotFoundError):
        benchmark.main(["report", str(metrics_path)])
    assert old_report.read_bytes() == original
    assert {path.name for path in tmp_path.iterdir()} == {"comparison_01.png", "metrics.json", "first"}

    last_view.mkdir()
    write_panels(last_view, "red")
    benchmark.main(["report", str(metrics_path)])
    assert old_report.read_bytes() != original
    with pillow.open(tmp_path / "comparison_02.png") as new_report:
        assert new_report.getpixel((20, 99)) == (255, 0, 0)


@pytest.mark.parametrize("with_octree", [True, False], ids=["octree-brick", "brick-brick"])
def test_same_scene_formats_render_in_parity(tmp_path, with_octree):
    import svo
    from benchmarks.python import lego_matched_evaluation as benchmark

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("CUDA BrickGrid is unavailable")
    if with_octree and not svo.cuda_enabled():
        pytest.skip("CUDA Octree is unavailable")

    tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=1)
    payloads = {"sigma": np.array([3], dtype=np.float32), "color": np.array([[0.3, 0.4, 0.5]], dtype=np.float32)}
    octree, brick = tmp_path / "scene.svo", tmp_path / "scene.svb"
    svo.save(octree, tree, payloads)
    svo.save_brick_grid(brick, svo.BrickGrid.from_octree(tree, directory="hash"), payloads)
    baseline_path = octree if with_octree else brick
    scenes = {
        role: benchmark.load_scene(path, "cuda")[0]
        for role, path in (("tested", brick), ("baseline", baseline_path))
    }
    origins = np.array([[-1, 0.25, 0.25], [-1, 0.75, 0.75]], dtype=np.float32)
    directions = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32)
    view = benchmark.View(0, octree, np.eye(4), np.zeros((1, 2, 3)), np.zeros((1, 2)), (origins, directions))
    pairs, _ = benchmark.render_views(scenes, [view], device="cuda", chunk=1, warmups=1, repeats=2)
    tested, baseline = pairs[0]["tested"], pairs[0]["baseline"]
    np.testing.assert_allclose(tested.rgb, baseline.rgb, atol=1e-6)
    np.testing.assert_allclose(tested.opacity, baseline.opacity, atol=1e-6)
    assert 0.7 < tested.opacity[0, 0] < 0.9 and tested.opacity[0, 1] == 0
    assert len(tested.render_ms_samples) == len(baseline.render_ms_samples) == 2
