import math
import struct
from pathlib import Path

import numpy as np
import pytest
from svo._svo import _load_svo, _save_svo

import svo
from svo.packed_sh import _pack


def _scene_inputs():
    # Sparse/shared payload IDs, including the first row in a partial second block.
    tree = svo.Octree.from_voxels(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int32),
        max_depth=1,
        payload_indices=np.array([63, 64, 64], dtype=np.int32),
    )
    sigma = np.full(65, 2, dtype=np.float32)
    rgb = np.zeros((65, 3), dtype=np.float32)
    sh = np.zeros((65, 3, 3), dtype=np.float32)
    rgb[63] = (1, 2, -1)
    rgb[64] = (-1, 0, 1)
    sh[63, 0] = (1, -1, 2)
    sh[64, 0] = (-1, 1, -2)
    return tree, sigma, rgb, sh


def test_packed_file_roundtrip_and_bit_layout(tmp_path):
    tree, sigma, rgb, sh = _scene_inputs()
    scene = svo.PackedSHScene(tree, sigma, rgb, sh)
    path, copy = tmp_path / 'packed.svo', tmp_path / 'copy.svo'
    scene.save(path)
    svo.PackedSHScene.load(path).save(copy)
    assert path.read_bytes() == copy.read_bytes()
    assert struct.unpack_from('<I', path.read_bytes(), 8) == (2,)
    restored, arrays = _load_svo(str(path), True)
    np.testing.assert_array_equal(restored.leaf_payload_indices, tree.leaf_payload_indices)
    np.testing.assert_array_equal(arrays['sigma'], sigma)
    words = arrays['packed_sh_l1_v1_words']
    affine = arrays['packed_sh_l1_v1_affine']
    assert words.dtype == np.uint32 and words.shape == (65,)
    assert affine.dtype == np.float16 and affine.shape == (2, 12, 2)
    # Row 63 has maximum R/G/XR/XB and minimum B/XG; all Y and Z codes are zero.
    assert int(words[63]) == 31 | (31 << 5) | (3 << 14) | (3 << 18)
    np.testing.assert_array_equal(affine[1, :, 0], np.r_[rgb[64], sh[64].ravel()])
    assert words[64] == 0 and not affine[1, :, 1].any()
    with pytest.raises(svo.ValidationError, match='PackedSHScene'):
        svo.load(path)


def test_packed_affine_preserves_variation_below_rounded_offset():
    base = np.full((2, 3), 16008, dtype=np.float32)
    sh = np.zeros((2, 3, 3), dtype=np.float32)
    sh[:, 0, 0] = [32761, 32767]

    words, affine = _pack(base, sh)
    codes = ((words >> 14) & 3).astype(np.float32)
    offset, scale = affine[0, 3].astype(np.float32)
    decoded = offset + scale * codes
    basis = np.float32(math.sqrt(3 / (4 * math.pi)))
    fitted_red = 1 / (1 + np.exp(basis * sh[:, 0, 0] - base[:, 0]))
    packed_red = 1 / (1 + np.exp(basis * decoded - base[:, 0]))
    assert codes[0] != codes[1]
    np.testing.assert_allclose(packed_red, fitted_red, atol=.12)


def test_packed_save_preserves_previous_file_on_error(tmp_path, monkeypatch):
    scene = svo.PackedSHScene(*_scene_inputs())
    path = tmp_path / "packed.svo"
    scene.save(path)
    original = path.read_bytes()

    def fail_write(temporary_path, *args):
        Path(temporary_path).write_bytes(b"partial output")
        raise svo.ValidationError("test write error")

    monkeypatch.setattr(svo._svo, "_save_svo", fail_write)
    with pytest.raises(svo.ValidationError, match="test write error"):
        scene.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('bad', ['shape', 'dtype', 'nan', 'half_overflow', 'sigma', 'wide4'])
def test_packer_checks_inputs(bad):
    tree, sigma, rgb, sh = _scene_inputs()
    if bad == 'shape':
        sh = sh.reshape(-1, 9)
    elif bad == 'dtype':
        rgb = rgb.astype(np.float64)
    elif bad == 'nan':
        sh[0, 0, 0] = np.nan
    elif bad == 'half_overflow':
        rgb[0, 0] = -1.e10
    elif bad == 'sigma':
        sigma[0] = np.inf
    elif bad == 'wide4':
        tree = svo.Octree.from_voxels(np.array([[0, 0, 0]], dtype=np.int32), max_depth=2, branching='wide4')
    with pytest.raises((TypeError, ValueError)):
        svo.PackedSHScene(tree, sigma, rgb, sh)


@pytest.mark.parametrize('bad', ['truncated', 'unknown_version', 'dtype_wrap', 'huge_array_count', 'duplicate',
                                 'missing_words', 'wrong_rows', 'wrong_dtype', 'wrong_affine_shape',
                                 'nan_affine', 'negative_scale'])
def test_malformed_packed_checkpoint(tmp_path, bad):
    tree, sigma, rgb, sh = _scene_inputs()
    path = tmp_path / 'packed.svo'
    svo.PackedSHScene(tree, sigma, rgb, sh).save(path)
    if bad in {'truncated', 'unknown_version', 'dtype_wrap', 'huge_array_count', 'duplicate'}:
        data = bytearray(path.read_bytes())
        if bad == 'truncated':
            del data[-1:]
        elif bad == 'unknown_version':
            struct.pack_into('<I', data, 8, 3)
        elif bad == 'dtype_wrap':
            offset = data.index(b'packed_sh_l1_v1_words') + len(b'packed_sh_l1_v1_words')
            data[offset + 1] = 1
        elif bad == 'huge_array_count':
            struct.pack_into('<Q', data, 80, 1 << 61)
        else:
            offset = data.index(b'packed_sh_l1_v1_words') - 8
            struct.pack_into('<Q', data, 80, 5)
            data.extend(data[offset:])
        path.write_bytes(data)
    else:
        _, arrays = _load_svo(str(path), True)
        w, a = 'packed_sh_l1_v1_words', 'packed_sh_l1_v1_affine'
        if bad == 'missing_words':
            del arrays[w]
        elif bad == 'wrong_rows':
            arrays[w] = arrays[w][:-1]
        elif bad == 'wrong_dtype':
            arrays[w] = arrays[w].astype(np.float32)
        elif bad == 'wrong_affine_shape':
            arrays[a] = arrays[a].reshape(2, 24)
        elif bad == 'nan_affine':
            arrays[a][0, 0, 0] = np.nan
        else:
            arrays[a][0, 0, 1] = -1
        _save_svo(str(path), tree, arrays, True)
    with pytest.raises((svo.ValidationError, TypeError, ValueError)):
        svo.PackedSHScene.load(path)


def test_empty_packed_affine_rejects_overflowing_numpy_strides(tmp_path):
    tree = svo.Octree.from_voxels(np.empty((0, 3), dtype=np.int32), max_depth=1)
    scene = svo.PackedSHScene(
        tree, np.empty(0, dtype=np.float32), np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3, 3), dtype=np.float32),
    )
    path = tmp_path / 'empty-packed.svo'
    scene.save(path)
    assert svo.PackedSHScene.load(path).tree.num_leaves == 0

    data = bytearray(path.read_bytes())
    affine_name = b'packed_sh_l1_v1_affine'
    shape_offset = data.index(affine_name) + len(affine_name) + 4 + 8
    struct.pack_into('<QQQ', data, shape_offset, 0, 1 << 61, 16)
    path.write_bytes(data)
    with pytest.raises(ValueError, match='shape is too large for NumPy'):
        svo.PackedSHScene.load(path)


def _torch_cuda():
    torch = pytest.importorskip('torch')
    if not svo.cuda_enabled() or not torch.cuda.is_available():
        pytest.skip('CUDA extension and CUDA Torch are required')
    return torch


def _unit_root_scene():
    tree = svo.Octree.from_voxels(np.zeros((1, 3), dtype=np.int32), max_depth=0)
    return svo.PackedSHScene(
        tree, np.ones(1, dtype=np.float32), np.zeros((1, 3), dtype=np.float32),
        np.zeros((1, 3, 3), dtype=np.float32),
    )


def _unit_root_rays(torch):
    return torch.tensor([[-1., .5, .5]], device='cuda'), torch.tensor([[1., 0, 0]], device='cuda')


def test_cuda_packed_accepts_single_ray():
    torch = _torch_cuda()
    packed = _unit_root_scene().to('cuda')
    origin, direction = _unit_root_rays(torch)
    batched = packed.render(origin, direction)
    single = packed.render(origin[0], direction[0])

    assert tuple(value.shape for value in single) == ((3,), (), ())
    for value, reference in zip(single, batched, strict=True):
        torch.testing.assert_close(value, reference[0])
    assert single[2].item() == pytest.approx(1 - math.exp(-1))


def test_cuda_packed_rejects_forward_ad_rays():
    torch = _torch_cuda()
    packed = _unit_root_scene().to('cuda')
    origin, direction = _unit_root_rays(torch)
    with torch.autograd.forward_ad.dual_level():
        dual_origin = torch.autograd.forward_ad.make_dual(origin, torch.ones_like(origin))
        dual_direction = torch.autograd.forward_ad.make_dual(direction, torch.ones_like(direction))
        with pytest.raises(ValueError, match='without gradients'):
            packed.render(dual_origin, direction)
        with pytest.raises(ValueError, match='without gradients'):
            packed.render(origin, dual_direction)
    if hasattr(torch, 'func'):
        with pytest.raises(ValueError, match='without gradients'):
            torch.func.jvp(lambda ray: packed.render(ray, direction), (origin,), (torch.ones_like(origin),))


def test_cuda_packed_rejects_graph_capture_without_invalidating_it():
    torch = _torch_cuda()
    scene = _unit_root_scene()
    packed = scene.to('cuda')
    origin, direction = _unit_root_rays(torch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(ValueError, match='upload requires a stream outside CUDA graph capture'):
            scene.to('cuda')
        with pytest.raises(ValueError, match='rendering requires a stream outside CUDA graph capture'):
            packed.render(origin, direction)
        result = direction + 1
    del packed

    graph.replay()
    torch.testing.assert_close(result, torch.tensor([[2., 1., 1.]], device='cuda'))


def test_cuda_packed_keeps_dlpack_rays_live():
    torch = _torch_cuda()
    packed = _unit_root_scene().to('cuda')
    origins = torch.full((32768, 3), .5, device='cuda')
    origins[:, 0] = -1
    directions = torch.zeros_like(origins)
    directions[:, 0] = 1
    borrowed_origins = torch.from_dlpack(torch.utils.dlpack.to_dlpack(origins))
    borrowed_directions = torch.from_dlpack(torch.utils.dlpack.to_dlpack(directions))
    del origins, directions

    source = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(source)
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        _, _, opacity = packed.render(borrowed_origins, borrowed_directions)
    del borrowed_origins, borrowed_directions
    # Try to recycle the producer allocations while the consumer is pending.
    churn = [torch.full((32768, 3), -2., device='cuda') for _ in range(8)]
    source.wait_stream(stream)
    torch.testing.assert_close(opacity, torch.full_like(opacity, 1 - math.exp(-1)))
    del churn


def test_cuda_packed_multileaf_parity_and_lifetimes(tmp_path):
    torch = _torch_cuda()
    tree, sigma, rgb, sh = _scene_inputs()
    path = tmp_path / 'packed.svo'
    svo.PackedSHScene(tree, sigma, rgb, sh).save(path)
    _, arrays = _load_svo(str(path), True)
    words = arrays['packed_sh_l1_v1_words']
    affine = arrays['packed_sh_l1_v1_affine'].astype(np.float32)
    shifts = np.array([0, 5, 10, 14, 16, 18, 20, 22, 24, 26, 28, 30], dtype=np.uint32)
    masks = np.array([31, 31, 15] + [3] * 9, dtype=np.uint32)
    codes = (words[:, None] >> shifts) & masks
    table = affine[np.arange(len(words)) // 64]
    values = (table[..., 0] + codes.astype(np.float32) * table[..., 1])
    origins = torch.tensor([[[-1, .25, .25], [2, .25, .25], [-1, .75, .25], [-1, .75, .75]]],
                           dtype=torch.float32, device='cuda')
    directions = torch.tensor([[[2, 0, 0], [-4, 0, 0], [1, 0, 0], [1, 0, 0]]],
                              dtype=torch.float32, device='cuda')
    background = (.25, .5, .75)
    cpu = svo.PackedSHScene.load(path)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        packed = cpu.to('cuda')
        del cpu
        actual = packed.render(origins, directions, far=2.25, background_color=background,
                               early_stop_transmittance=.2)
        for malformed in (directions.cpu(), directions.double(), directions[..., :2], directions.requires_grad_()):
            with pytest.raises((TypeError, ValueError)):
                packed.render(origins, malformed)
        directions = directions.detach()
        assert packed.render(origins[:, :0], directions[:, :0])[0].shape == (1, 0, 3)
        del packed
    torch.cuda.current_stream().wait_stream(stream)
    for i, sign in enumerate((1, -1, 1, 1)):
        logits = values[:, :3] - sign * np.float32(math.sqrt(3 / (4 * math.pi))) * values[:, 3:6]
        expected = svo.render_volume(
            tree, origins[0, i:i+1].cpu().numpy(), directions[0, i:i+1].cpu().numpy(),
            sigma, 1 / (1 + np.exp(-logits)), far=2.25, background_color=background,
            early_stop_transmittance=.2,
        )
        for result, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(result[0, i:i+1].cpu().numpy(), ref, atol=1e-6)


def test_cuda_packed_root_and_empty_tree():
    torch = _torch_cuda()
    origin = torch.tensor([[-1., .5, .5]], device='cuda')
    direction = torch.tensor([[1., 0, 0]], device='cuda')
    for count in (0, 1):
        tree = svo.Octree.from_voxels(np.zeros((count, 3), dtype=np.int32), max_depth=1-count)
        density = np.ones(count, dtype=np.float32)
        packed = svo.PackedSHScene(tree, density, np.zeros((count, 3), dtype=np.float32),
                                   np.zeros((count, 3, 3), dtype=np.float32)).to('cuda')
        actual = packed.render(origin, direction)
        expected = svo.render_volume(tree.to('cuda'), origin, direction, torch.from_numpy(density).cuda(),
                                     torch.full((count, 3), .5, device='cuda'))
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_cuda_packed_uses_current_stream_and_keeps_rays_live():
    torch = _torch_cuda()
    tree = svo.Octree.from_voxels(np.zeros((1, 3), dtype=np.int32), max_depth=0)
    packed = svo.PackedSHScene(
        tree, np.ones(1, dtype=np.float32), np.zeros((1, 3), dtype=np.float32),
        np.zeros((1, 3, 3), dtype=np.float32),
    ).to("cuda")
    source = torch.cuda.current_stream()
    origins = torch.full((64, 3), -1.0, device="cuda")
    directions = torch.zeros_like(origins)
    stream = torch.cuda.Stream()
    stream.wait_stream(source)
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        origins[:, 1:] = 0.5
        directions[:, 0] = 1.0
        _, _, opacity = packed.render(origins, directions)
        result = opacity.clone()
    del origins, directions
    # Compete for the source stream's freed blocks while the ray consumer runs.
    churn = [torch.full((64, 3), -2.0, device="cuda") for _ in range(8)]
    source.wait_stream(stream)
    torch.testing.assert_close(result, torch.full_like(result, 1 - math.exp(-1)), rtol=0, atol=1e-6)
    del churn
