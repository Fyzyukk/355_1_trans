# SPDX-License-Identifier: MIT
"""CPU by default: python -m pytest --noconftest op_tests/test_shuffle_iod_gfx1250.py

Only under an external guard with one idle, exclusively leased ROCm GPU:
set AITER_TEST_IOD_GPU=1 for that command and add -k test_iod_gpu.
"""

import ast
import inspect
import os
from pathlib import Path

import pytest
import torch


# Avoid importing aiter (GPU runtime detection). Execute the actual source functions.
def _load_shuffle():
    path = Path(__file__).resolve().parents[1] / "aiter/ops/shuffle.py"
    tree = ast.parse(path.read_text())
    names = {"_iod_gather", "_shuffle_weight_iod", "shuffle_weight_gfx1250"}
    tree.body = [
        f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names
    ]
    ns = {"torch": torch}
    exec(compile(tree, str(path), "exec"), ns)
    return ns["shuffle_weight_gfx1250"]


shuffle = _load_shuffle()
FP4 = getattr(torch, "float4_e2m1fn_x2", None)


def _weight(shape, dtype):
    if dtype is None:
        pytest.skip("no native packed FP4")
    size = torch.empty((), dtype=dtype, device="cpu").element_size()
    gen = torch.Generator(device="cpu").manual_seed(1250)
    raw = torch.randint(
        256,
        (*shape[:-1], shape[-1] * size),
        generator=gen,
        dtype=torch.uint8,
        device="cpu",
    )
    return raw.view(dtype)


def test_signature():
    params = inspect.signature(shuffle).parameters
    assert tuple(params) == ("w", "mode", "tile")
    assert params["mode"].default == "shuffle"
    assert params["tile"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["tile"].default is None
    with pytest.raises(TypeError):
        shuffle(None, "iod", (128, 256))


@pytest.mark.parametrize("shape", [(32, 96), (3, 96, 32)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8, FP4]
)
def test_original(shape, dtype):
    w = _weight(shape, dtype)
    nk = w if w.ndim == 2 else w.transpose(-1, -2).contiguous()
    # Legacy tiles count 16 storage elements, not 16 bytes.
    width = 16 * w.element_size()
    ref = nk.view(torch.uint8).unfold(-2, 16, 16).unfold(-2, width, width)
    ref = ref.flatten(-3).view(dtype)
    if w.ndim == 3:
        ref = ref.transpose(-1, -2)
    for got in (shuffle(w), shuffle(w, "shuffle")):
        assert got.dtype == dtype and got.stride() == ref.stride()
        assert torch.equal(
            got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
        )


def _check_forward(w, mode, tile, got):
    # §5 b_offset: walk logical blocks, never invert a physical slot.
    bn, width = tile
    rows = 16384 // width
    raw = w.view(torch.uint8)
    nt_count, kt_count = raw.size(0) // bn, raw.size(1) // width
    s = bn // rows
    assert got.shape == (nt_count * kt_count * s, 16384)
    assert got.dtype == torch.uint8 and got.is_contiguous()
    # Take whole K panels from the original Shuffle, not the V4 fused view.
    if mode == "iod_shuffle":
        raw = shuffle(w).view(torch.uint8)
        rows //= 16
        width *= 16
    seen = set()
    for nt in range(nt_count):
        lu = (nt // 8) * 4 + nt % 4
        for kt in range(kt_count):
            for h in range(s):
                q = lu * (s * kt_count) + (kt // 2) * (2 * s) + 2 * h + kt % 2
                f = ((q >> 2) ^ (q >> 5) ^ (q >> 8) ^ (q >> 11)) & 1
                slot = 2 * q + (((nt >> 2) & 1) ^ f)
                assert 0 <= slot < len(got) and slot not in seen
                seen.add(slot)
                n, k = (nt * s + h) * rows, kt * width
                block = raw[n : n + rows, k : k + width]
                assert torch.equal(got[slot].view_as(block), block), (nt, kt, h, slot)
    assert len(seen) == len(got)


# Same BN and logical BK=128 give S=8, 4, 2 respectively. Also vary the
# byte width for the very same dtype and include S=1 and non-power-of-two S.
IOD_CASES = [
    (torch.float16, (512, 256)),
    (torch.bfloat16, (512, 256)),
    (torch.bfloat16, (128, 256)),
    (torch.float16, (128, 128)),
    (torch.float8_e4m3fn, (512, 128)),
    (torch.float8_e4m3fnuz, (512, 128)),
    (torch.float8_e5m2, (512, 128)),
    (torch.float8_e5m2fnuz, (512, 128)),
    (FP4, (512, 64)),
    (FP4, (512, 128)),
    (torch.uint8, (512, 64)),
    (torch.uint8, (512, 128)),
    (torch.uint8, (512, 256)),
    (torch.uint8, (384, 128)),
    (torch.uint8, (1024, 16)),
]


def _check_modes(dtype, tile, nt, kt, device):
    bn, width = tile
    if dtype is None:
        pytest.skip("no native packed FP4")
    raw = _weight((nt * bn, kt * width), torch.uint8)
    # Transfer bytes, not FP4/FP8, so this needs no special copy kernels.
    w = raw.to(device).view(dtype)
    modes = ("iod",) if w.element_size() == 2 else ("iod", "iod_shuffle")
    for mode in modes:
        got = shuffle(w, mode, tile=tile)
        assert got.device == w.device
        got = got.cpu()
        _check_forward(raw.view(dtype), mode, tile, got)
        if device == "cuda":
            assert torch.equal(got, shuffle(raw.view(dtype), mode, tile=tile))


@pytest.mark.parametrize("nt,kt", [(8, 2), (16, 6)])
@pytest.mark.parametrize("dtype,tile", IOD_CASES)
def test_iod(dtype, tile, nt, kt):
    _check_modes(dtype, tile, nt, kt, "cpu")


@pytest.mark.skipif(
    os.getenv("AITER_TEST_IOD_GPU") != "1", reason="guarded GPU test is opt-in"
)
@pytest.mark.parametrize("dtype,tile", IOD_CASES)
def test_iod_gpu(dtype, tile):
    if torch.version.hip is None or torch.cuda.device_count() != 1:
        pytest.skip("requires a single visible ROCm GPU")
    _check_modes(dtype, tile, 8, 4, "cuda")


def test_bf16_666_all_blocks_v3():
    w = _weight((32768, 2048), torch.bfloat16)
    got = shuffle(w, "iod", tile=(128, 256))
    assert got.shape == (8192, 16384)
    _check_forward(w, "iod", (128, 256), got)
    # Frozen V3 mapping: 512 row groups of 64 rows, 16 steps of 256 bytes.
    x = w.view(torch.uint8).view(512, 64, 16, 256).transpose(1, 2)
    i = torch.arange(8192, dtype=torch.int64, device="cpu")
    q = i // 2
    u, v = q // 32, q % 32
    home = (i ^ (i >> 3) ^ (i >> 6) ^ (i >> 9) ^ (i >> 12)) & 1
    nt = 8 * (u // 4) + 4 * home + u % 4
    group = 2 * nt + (v // 2) % 2
    step = 2 * (v // 4) + v % 2
    assert torch.equal(got, x[group, step].view(8192, 16384))


@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_gather_reads_original_storage(monkeypatch, mode):
    w = _weight((4096, 512), torch.uint8)
    gather = torch.ops.aten.index.Tensor_out
    outputs = []

    def check_view(x, indices, *, out):
        assert x.data_ptr() == w.data_ptr() and not x.is_contiguous()
        assert x.shape[:3] == (8, 4, 4)
        assert len(indices) == 3 and out.device == w.device
        assert all(i.device == w.device and i.dtype == torch.int64 for i in indices)
        outputs.append(out.data_ptr())
        return gather(x, indices, out=out)

    monkeypatch.setattr(torch.ops.aten.index, "Tensor_out", check_view)
    got = shuffle(w, mode, tile=(512, 128))
    assert outputs == [got.data_ptr()]


@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_requires_explicit_tile(mode):
    w = _weight((2048, 256), torch.uint8)
    with pytest.raises(ValueError, match="tile"):
        shuffle(w, mode)
    for tile in (
        None,
        (),
        (256,),
        (256, 128, 1),
        [256, 128],
        128,
        "128",
        (0, 128),
        (-256, 128),
        (256, 0),
        (256, -128),
        (True, 128),
        (256, False),
        (256.0, 128),
        (256, 128.0),
        (256, "128"),
    ):
        with pytest.raises(ValueError, match="tile"):
            shuffle(w, mode, tile=tile)


@pytest.mark.parametrize(
    "shape,tile,reason",
    [
        ((2048, 256), (256, 8), "BK_bytes"),
        ((2048, 256), (256, 48), "BK_bytes"),
        ((2048, 256), (64, 128), "BN"),
        ((2048, 256), (192, 128), "BN"),
        ((0, 256), (256, 128), "positive"),
        ((2048, 0), (256, 128), "positive"),
        ((2049, 256), (256, 128), "multiples"),
        ((2048, 257), (256, 128), "multiples"),
        ((3072, 256), (256, 128), "NT"),
        ((2048, 384), (256, 128), "KT"),
    ],
)
def test_invalid_dimensions(shape, tile, reason):
    w = torch.empty(shape, dtype=torch.uint8, device="cpu")
    for mode in ("iod", "iod_shuffle"):
        with pytest.raises(ValueError, match=reason):
            shuffle(w, mode, tile=tile)


def test_invalid_input():
    w = torch.zeros((2048, 256), dtype=torch.uint8, device="cpu")
    for x, mode in [
        (None, "iod"),
        (w.to_sparse(), "iod"),
        (w, "unknown"),
        (w.t().contiguous().t(), "iod_shuffle"),
        (w.unsqueeze(0), "iod_shuffle"),
        (w.float(), "iod"),
        (w.half(), "iod_shuffle"),
        (w.bfloat16(), "iod_shuffle"),
        (torch.empty((2048, 256), device="meta", dtype=torch.float16), "iod"),
    ]:
        with pytest.raises(ValueError):
            shuffle(x, mode, tile=(256, 128))
    with pytest.raises(ValueError, match="16 rows"):
        shuffle(_weight((128, 4096), torch.uint8), "iod_shuffle", tile=(16, 2048))
