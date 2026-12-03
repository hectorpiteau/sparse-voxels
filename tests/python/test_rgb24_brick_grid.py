"""Storage and native CUDA contracts for opt-in RGB24 BrickGrid inference."""

import struct
import subprocess
import sys

import numpy as np
import pytest


def scene_data(directory="direct"):
    from svo import BrickGrid

    grid = BrickGrid.from_leaf_specs(
        [[0, 0, 0], [4, 0, 0], [5, 0, 0]], [1, 3, 3], [4, 1, 4], max_depth=3, directory=directory,
    )
    sigma = np.array([3, 0x3F000001, 0x80000000, 0x7FC00042, 0x41000000], dtype=np.uint32).view(np.float32)
    rgb = np.arange(15, dtype=np.float32).reshape(5, 3) / 14
    return grid, sigma, rgb


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_archive_is_compact_and_embeds_exact_v1(tmp_path, directory):
    import svo

    grid, sigma, rgb = scene_data(directory)
    exact = tmp_path / "sigma.svb"
    path = tmp_path / "scene.svbr"
    svo.save_brick_grid(exact, grid, {"sigma": sigma})
    model = svo.RGB24BrickGrid.from_rgb(grid, sigma, rgb)
    svo.save_rgb24_brick_grid(path, model)
    header = struct.Struct("<8sHQ")
    data = path.read_bytes()
    base = exact.read_bytes()
    assert header.unpack_from(data) == (b"SVO-SVBR", 1, len(base))
    assert data[header.size:] == base + np.rint(rgb * 255).astype(np.uint8).tobytes()

    restored = svo.load_rgb24_brick_grid(path)
    assert restored.device == "cpu" and restored.to("cpu") is restored
    assert restored.grid.directory == directory
    assert restored.color_bytes == 15
    assert restored.model_bytes == grid.topology_bytes + sigma.nbytes + 15
    sigma.view(np.uint32)[:] = 0
    assert restored.sigma.tobytes() == model.sigma.tobytes()
    for array in (model.sigma, restored.sigma, restored.rgb24):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    np.testing.assert_array_equal(restored.decode_rgb(), restored.rgb24.astype(np.float32) / 255)
    svo.save_rgb24_brick_grid(path, restored)
    assert path.read_bytes() == data

    with pytest.raises(ValueError, match="magic"):
        svo.load_brick_grid(path)
    with pytest.raises(ValueError, match="magic"):
        svo.load_rgb24_brick_grid(exact)


def test_archive_rejects_bad_envelope_and_metadata(tmp_path):
    import svo

    grid, sigma, rgb = scene_data()
    path = tmp_path / "scene.svbr"
    svo.save_rgb24_brick_grid(path, svo.RGB24BrickGrid.from_rgb(grid, sigma, rgb))
    valid = path.read_bytes()
    base_size, = struct.unpack_from("<Q", valid, 10)
    bad_files = [
        valid[:17], valid[:-1], valid + b"\x00",
        valid[:8] + b"\x02\x00" + valid[10:],
        valid[:10] + struct.pack("<Q", base_size + 1) + valid[18:],
        valid[:10] + struct.pack("<Q", 63) + valid[18:],
    ]
    for bad in bad_files:
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="[Bb]rick"):
            svo.load_rgb24_brick_grid(path, device="cuda")

    base = tmp_path / "wrong.svb"
    for payloads in ({"other": sigma}, {"sigma": sigma[:, None]}, {"sigma": sigma, "extra": rgb}):
        svo.save_brick_grid(base, grid, payloads)
        base_bytes = base.read_bytes()
        path.write_bytes(struct.pack("<8sHQ", b"SVO-SVBR", 1, len(base_bytes)) + base_bytes + bytes(15))
        with pytest.raises(ValueError, match="sigma"):
            svo.load_rgb24_brick_grid(path)


def test_archive_rejects_wrong_color_length_before_reading_arrays(tmp_path, monkeypatch):
    import svo
    from svo import brick_serialization

    path = tmp_path / "scene.svbr"
    svo.save_rgb24_brick_grid(path, svo.RGB24BrickGrid.from_rgb(*scene_data()))
    path.write_bytes(path.read_bytes()[:-3])

    def unexpected_read(*args):
        pytest.fail("invalid color length should be rejected before reading large arrays")

    monkeypatch.setattr(brick_serialization, "_read_array", unexpected_read)
    with pytest.raises(ValueError, match="color"):
        svo.load_rgb24_brick_grid(path)


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ("sigma_rank", ValueError, "sigma"),
        ("sigma_type", TypeError, "sigma"),
        ("rgb_type", TypeError, "color"),
        ("rgb_rank", ValueError, "color"),
        ("rgb_rows", ValueError, "color"),
        ("negative", ValueError, "finite.*0, 1"),
        ("overflow", ValueError, "finite.*0, 1"),
        ("nan", ValueError, "finite.*0, 1"),
    ],
)
def test_encode_validates_inputs(change, error, match):
    from svo import RGB24BrickGrid

    grid, sigma, rgb = scene_data()
    if change == "sigma_rank":
        sigma = sigma[:, None]
    elif change == "sigma_type":
        sigma = sigma.astype(np.float64)
    elif change == "rgb_type":
        rgb = rgb.astype(np.float64)
    elif change == "rgb_rank":
        rgb = rgb.ravel()
    elif change == "rgb_rows":
        rgb = rgb[:-1]
    else:
        rgb[0, 0] = {"negative": -0.01, "overflow": 1.01, "nan": np.nan}[change]
    with pytest.raises(error, match=match):
        RGB24BrickGrid.from_rgb(grid, sigma, rgb)


def test_host_api_keeps_torch_and_triton_optional(tmp_path):
    script = """
import sys
import numpy as np
import svo

grid = svo.BrickGrid.from_voxels([[0, 0, 0]], max_depth=0)
scene = svo.RGB24BrickGrid.from_rgb(grid, np.ones(1, np.float32), np.zeros((1, 3), np.float32))
svo.save_rgb24_brick_grid(sys.argv[1], scene)
assert svo.load_rgb24_brick_grid(sys.argv[1]).color_bytes == 3
assert 'torch' not in sys.modules and 'triton' not in sys.modules
"""
    flags = ["-S"] if sys.flags.no_site else []
    subprocess.run([sys.executable, *flags, "-c", script, str(tmp_path / "scene.svbr")], check=True)


def test_accepts_torch_training_payloads_without_aliasing():
    from svo import RGB24BrickGrid

    torch = pytest.importorskip("torch")
    grid, sigma, rgb = scene_data()
    density = torch.tensor(sigma, requires_grad=True)
    colors = torch.tensor(rgb.T.copy(), requires_grad=True).T
    assert not colors.is_contiguous()
    model = RGB24BrickGrid.from_rgb(grid, density, colors)
    with torch.no_grad():
        density.zero_()
        colors.zero_()
    assert model.sigma.tobytes() == sigma.tobytes()
    np.testing.assert_array_equal(model.rgb24, np.rint(rgb * 255).astype(np.uint8))


@pytest.fixture
def torch_cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    return torch


@pytest.mark.parametrize("directory", ["direct", "hash"])
def test_cuda_compact_render_matches_decoded_fp32(torch_cuda, tmp_path, directory, monkeypatch):
    import svo

    torch = torch_cuda
    grid, sigma, rgb = scene_data(directory)
    host = svo.RGB24BrickGrid.from_rgb(grid, sigma, rgb)
    path = tmp_path / "scene.svbr"
    svo.save_rgb24_brick_grid(path, host)
    model = svo.load_rgb24_brick_grid(path, device="cuda")
    assert model.to(model.device) is model
    assert model.color_bytes == 15 and model.model_bytes == host.model_bytes
    assert model._rgb24.dtype == torch.uint8 and model._rgb24.shape == (5, 3)
    assert model.to("cpu").sigma.tobytes() == host.sigma.tobytes()
    np.testing.assert_array_equal(model.to("cpu").rgb24, host.rgb24)

    stream = torch.cuda.Stream(device=model.device)
    stream.wait_stream(torch.cuda.current_stream(device=model.device))
    recorded = set()
    original_record_stream = torch.Tensor.record_stream

    def record_stream(tensor, recorded_stream):
        assert recorded_stream == stream
        recorded.add(tensor.data_ptr())
        return original_record_stream(tensor, recorded_stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    with torch.cuda.stream(stream):
        origins = torch.tensor([[-1., .07, .07], [2., .07, .07], [-1., 2., 0.]], device=model.device)
        directions = torch.tensor([[2., 0., 0.], [-1., 0., 0.], [1., 0., 0.]], device=model.device)
        fp32_sigma = torch.tensor(sigma, device=model.device)
        decoded = torch.tensor(host.decode_rgb(), device=model.device)
        kwargs = dict(near=1.1, far=1.85, background_color=(.2, .4, .9), early_stop_transmittance=.1)
        for shape in ((1, 3), (3, 3), (1, 33, 3)):
            size = np.prod(shape[:-1]).item()
            rays = origins.repeat((size + 2) // 3, 1)[:size].view(shape)
            vectors = directions.repeat((size + 2) // 3, 1)[:size].view(shape)
            expected = model.grid.render(rays, vectors, fp32_sigma, decoded, **kwargs)
            recorded.clear()
            rendered = model.render(rays.requires_grad_(), vectors, **kwargs)
            assert {tensor.data_ptr() for tensor in (model._sigma, model._rgb24, rays, vectors)} <= recorded
            assert not any(output.requires_grad for output in rendered)
            torch.testing.assert_close(rendered[0], expected[0], rtol=2e-6, atol=1e-7)
            for actual, target in zip(rendered[1:], expected[1:], strict=True):
                assert torch.equal(actual.view(torch.int32), target.view(torch.int32))
        for shape in ((0, 3), (2, 0, 3), (0, 2, 3)):
            empty = origins.new_empty(shape)
            rgb, depth, opacity = model.render(empty, empty)
            assert rgb.shape == shape and depth.shape == opacity.shape == shape[:-1]
    stream.synchronize()


def test_cuda_empty_grid_and_validation(torch_cuda):
    import svo

    torch = torch_cuda
    grid = svo.BrickGrid.from_voxels(np.empty((0, 3), np.int32), max_depth=3, directory="hash")
    model = svo.RGB24BrickGrid(grid, np.empty(0, np.float32), np.empty((0, 3), np.uint8)).to("cuda")
    assert model.color_bytes == 0
    origins = torch.tensor([[-1., .5, .5]], device=model.device)
    directions = origins.new_tensor([[1., 0., 0.]])
    bg = (.2, .4, .9)
    rgb, depth, opacity = model.render(origins, directions, background_color=bg)
    torch.testing.assert_close(rgb, origins.new_tensor([bg]))
    assert depth.isinf().all() and opacity.eq(0).all()
    with pytest.raises(ValueError, match="float32"):
        model.render(origins.cpu(), directions)
    with pytest.raises(ValueError, match="equal shape"):
        model.render(origins, directions.ravel())
    with pytest.raises(ValueError, match="near"):
        model.render(origins, directions, near=-1)


@pytest.mark.parametrize("shape", [(1, 3), (1, 1, 3)])
def test_cuda_render_uses_logical_values_of_negative_ray_views(torch_cuda, shape):
    import svo

    torch = torch_cuda
    grid = svo.BrickGrid.from_voxels([[0, 0, 0]], max_depth=0)
    model = svo.RGB24BrickGrid.from_rgb(grid, np.ones(1, np.float32), np.ones((1, 3), np.float32)).to("cuda")
    origins = torch.tensor([2., .5, .5], device=model.device).reshape(shape)
    directions = origins.new_tensor([1., 0., 0.]).reshape(shape)
    origins = torch._neg_view(-origins)
    directions = torch._neg_view(directions)
    assert origins.is_contiguous() and origins.is_neg()
    assert directions.is_contiguous() and directions.is_neg()

    expected = model.render(origins.resolve_neg(), directions.resolve_neg())
    assert expected[2].item() > 0
    for actual, target in zip(model.render(origins, directions), expected, strict=True):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


def test_cuda_cross_device_transfer(torch_cuda):
    import svo

    torch = torch_cuda
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices are required")
    host = svo.RGB24BrickGrid.from_rgb(*scene_data())
    model = host.to("cuda:0").to("cuda:1")
    assert model.device == "cuda:1" and model._rgb24.device.index == 1
    assert model.to("cpu").sigma.tobytes() == host.sigma.tobytes()
    np.testing.assert_array_equal(model.to("cpu").rgb24, host.rgb24)
    with torch.cuda.device(0):
        origins = torch.tensor([[-1., .07, .07]], device=model.device)
        rgb, _, opacity = model.render(origins, origins.new_tensor([[1., 0., 0.]]))
        assert torch.isfinite(rgb).all() and opacity.item() > 0
