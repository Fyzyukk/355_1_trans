# SPDX-License-Identifier: MIT
"""Standalone checks of the fixed gfx1250 packer. GPU checks are opt-in."""
import ast
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_shuffle():
    # Import the actual implementation without initializing the AITER HIP runtime.
    src = Path(__file__).resolve().parents[1] / "aiter/ops/shuffle.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module.startswith("aiter."))
    ]
    ns = {}
    exec(compile(tree, str(src), "exec"), ns)
    return ns["shuffle_weight"]


shuffle = _load_shuffle()
scale_shuffle = shuffle.__globals__["shuffle_mxfp8fp4_scale"]
FP4 = getattr(torch, "float4_e2m1fn_x2", None)
FP8 = torch.float8_e4m3fn
E8M0 = getattr(torch, "float8_e8m0fnu", torch.uint8)


@pytest.fixture(scope="module", autouse=True)
def local_iod_checks():
    """Load the real host helpers without requiring HIP for the offline tests."""
    if os.getenv("AITER_TEST_IOD_GPU") == "1":
        yield
        return
    path = Path(__file__).resolve().parents[1] / "aiter/ops/opus/gemm_gfx1250_iod.py"
    name = "aiter.ops.opus.gemm_gfx1250_iod"
    spec = importlib.util.spec_from_file_location(name, path)
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, name, checks)
        yield


def _raw(rows=1024, cols=128):
    return torch.randint(
        256, (rows, cols), dtype=torch.uint8, device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(1250),
    )


def test_public_api():
    params = inspect.signature(shuffle).parameters
    assert tuple(params) == (
        "x", "layout", "use_int4", "is_guinterleave", "gate_up", "pad_k_to",
        "allow_unaligned_k", "alloc", "mode", "out",
    )
    assert params["mode"].default == "shuffle"
    assert params["alloc"].default is None and params["out"].default is None
    for key in ("mode", "out"):
        assert params[key].kind == inspect.Parameter.KEYWORD_ONLY
    scale_params = inspect.signature(scale_shuffle).parameters
    assert tuple(scale_params) == ("src", "mode", "weight", "out")
    assert scale_params["mode"].default == "shuffle"
    for fn in (shuffle, scale_shuffle):
        with pytest.raises(TypeError, match="weight_bits"):
            fn(_raw(), mode="iod", weight_bits=4)
        with pytest.raises(ValueError, match="mode"):
            fn(_raw(), mode="none")
    with pytest.raises(ValueError, match="weight="):
        scale_shuffle(_raw(), mode="iod")
    with pytest.raises(ValueError, match="B is required"):
        shuffle(None, mode="iod")


@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_weight_rejects_combined_call(mode):
    b, s = _raw(), _raw(1024, 4)
    dst_b = torch.full((b.nbytes,), 67, dtype=torch.uint8, device="cpu")
    dst_s = torch.full((32768,), 83, dtype=torch.uint8, device="cpu")
    with pytest.raises(TypeError, match="scale"):
        shuffle(b, mode=mode, scale=s)
    with pytest.raises((TypeError, ValueError)):
        shuffle(b, mode=mode, out=(dst_b, dst_s))
    assert (dst_b == 67).all() and (dst_s == 83).all()


def test_default_shuffle(monkeypatch):
    # The ordinary path must work without an IOD module or architecture query.
    monkeypatch.setitem(sys.modules, "aiter.ops.opus.gemm_gfx1250_iod", None)
    b, s = _raw(32, 128), _raw(33, 8)
    padded = torch.nn.functional.pad(s, (0, 0, 0, 31), value=0x7F)
    expect_b = b.unfold(0, 16, 16).unfold(1, 16, 16).reshape_as(b)
    expect_s = padded.unfold(0, 32, 32).unfold(1, 4, 4).reshape_as(padded)
    for kwargs in ({}, {"mode": "shuffle"}):
        assert torch.equal(shuffle(b, **kwargs), expect_b)
        assert torch.equal(scale_shuffle(s, **kwargs), expect_s)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_separate_scale(bits, mode):
    b, s = _raw(), _raw(1024, 32 // bits)
    packed_b = shuffle(b, mode=mode)
    before = packed_b.clone()
    actual = scale_shuffle(s, weight=packed_b, mode=mode)
    assert actual.aiter_iod_bits == bits and actual.aiter_iod_role == "ScaleB"
    external = torch.empty(32768, dtype=torch.uint8, device="cpu")
    got = scale_shuffle(s, weight=b, mode=mode, out=external)
    assert got.data_ptr() == external.data_ptr() and torch.equal(got, actual)
    with pytest.raises(ValueError, match="overlap"):
        scale_shuffle(s, weight=packed_b, mode=mode, out=packed_b.flatten()[:32768])
    with pytest.raises(TypeError, match="alloc"):
        scale_shuffle(s, weight=b, mode=mode, alloc=torch.empty)
    with pytest.raises(ValueError, match="ScaleB"):
        scale_shuffle(_raw(1024, 6), weight=packed_b, mode=mode)
    with pytest.raises(ValueError, match="raw"):
        scale_shuffle(actual, weight=packed_b, mode=mode)
    with pytest.raises(ValueError, match="weight"):
        scale_shuffle(s, weight=actual, mode=mode)
    with pytest.raises(ValueError, match="raw"):
        scale_shuffle(actual)
    assert torch.equal(before, packed_b)


@pytest.mark.parametrize("rows", [32, 33, 1024])
@pytest.mark.parametrize("dtype", list(dict.fromkeys((torch.uint8, E8M0))))
def test_ordinary_scale_keeps_upstream_return(rows, dtype):
    s = _raw(rows, 8)
    raw = s.view(dtype)
    padded = torch.nn.functional.pad(s, (0, 0, 0, (-rows) % 32), value=0x7F)
    expected = padded.unfold(0, 32, 32).unfold(1, 4, 4).reshape_as(padded)
    for kwargs in ({}, {"mode": "shuffle"}):
        result = scale_shuffle(raw, **kwargs)
        assert result.dtype == dtype and result.shape == expected.shape
        assert torch.equal(result.view(torch.uint8), expected)
        assert not hasattr(result, "aiter_mx_scale_shuffled")
        assert not hasattr(result, "aiter_iod_packed")


def test_single_gather_per_entry(monkeypatch):
    raw = _raw().view(FP8)
    s = _raw(1024, 4)
    ns = scale_shuffle.__globals__
    gather = ns["_iod_gather"]
    calls = []

    def observe(src, *args, **kwargs):
        calls.append((src is raw, src is s, kwargs.get("is_scale", False)))
        return gather(src, *args, **kwargs)

    monkeypatch.setitem(ns, "_iod_gather", observe)
    b = shuffle(raw, mode="iod_shuffle")
    assert isinstance(b, torch.Tensor) and b.aiter_iod_role == "B"
    assert calls == [(True, False, False)]
    calls.clear()
    result = scale_shuffle(s, weight=b, mode="iod")
    assert calls == [(False, True, True)]
    assert result.aiter_iod_mode == "iod" and b.aiter_iod_mode == "iod_shuffle"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, FP4, FP8, torch.uint8])
@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_weight_only(dtype, mode):
    if dtype is None:
        pytest.skip("no packed FP4 dtype")
    raw = _raw(2048, 384)
    b = raw.view(dtype)
    if dtype in (torch.bfloat16, torch.float16) and mode == "iod_shuffle":
        with pytest.raises(ValueError, match="16-bit"):
            shuffle(b, mode=mode)
        return
    before = raw.clone()
    result = shuffle(b, mode=mode)
    assert torch.equal(before, raw)
    assert result.dtype == dtype and result.shape == b.shape
    assert result.aiter_iod_packed and result.aiter_iod_mode == mode
    # Check each original unit against the address model, independently of the packer.
    slots = result.view(torch.uint8).view(-1, 16384)
    for i in range(16):
        for j in range(3):
            q = (i // 8 * 4 + i % 4) * 3 + j
            addr = q * 32768
            home = sum((addr >> bit) & 1 for bit in (14, 17, 20, 23, 26)) % 2
            slot = 2 * q + (home ^ ((i // 4) % 2))
            x = raw[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128]
            if mode == "iod_shuffle":
                x = x.unfold(0, 16, 16).unfold(1, 16, 16)
            assert torch.equal(slots[slot], x.flatten())


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_independent_storage_and_inference(bits, mode):
    b = _raw()
    scale = _raw(1024, 32 // bits).view(E8M0)
    old_scale = scale.view(torch.uint8).clone()
    raw_b = shuffle(b, mode=mode)
    raw_s = scale_shuffle(scale, weight=raw_b, mode=mode)
    assert raw_b.aiter_iod_bits is None and raw_s.aiter_iod_bits == bits
    assert torch.equal(old_scale, scale.view(torch.uint8))
    assert raw_s.dtype == scale.dtype and raw_s.shape == (2, 16384)
    assert raw_s.aiter_iod_source_shape == scale.shape
    dtype = FP4 if bits == 4 else FP8
    if dtype is not None:
        bp = shuffle(b.view(dtype), mode=mode)
        sp = scale_shuffle(scale, weight=bp, mode=mode)
        assert bp.aiter_iod_bits == sp.aiter_iod_bits == bits
        assert torch.equal(bp.view(torch.uint8), raw_b)
        assert torch.equal(sp.view(torch.uint8), raw_s.view(torch.uint8))
        with pytest.raises(ValueError, match="ScaleB"):
            scale_shuffle(_raw(1024, 4 if bits == 4 else 8), weight=bp, mode=mode)

    storage = torch.empty(b.nbytes + 32768, dtype=torch.uint8, device="cpu")
    b_out, s_out = storage[:b.nbytes], storage[b.nbytes:]
    bp = shuffle(b, mode=mode, out=b_out)
    sp = scale_shuffle(scale, weight=bp, mode=mode, out=s_out)
    assert bp.data_ptr() == b_out.data_ptr() and sp.data_ptr() == s_out.data_ptr()
    assert torch.equal(bp, raw_b) and torch.equal(sp.view(torch.uint8), raw_s.view(torch.uint8))
    calls = []

    def alloc(shape, dtype, device):
        calls.append(torch.empty(shape, dtype=dtype, device=device))
        return calls[-1]

    bp = shuffle(b, mode=mode, alloc=alloc)
    assert len(calls) == 1 and bp.data_ptr() == calls[0].data_ptr()
    assert torch.equal(bp, raw_b)
    with pytest.raises(ValueError, match="raw"):
        shuffle(bp, mode=mode)
    with pytest.raises(ValueError, match="raw"):
        scale_shuffle(sp, weight=bp, mode=mode)


def test_reject_invalid_before_write():
    b = _raw().view(FP8)
    s = _raw(1024, 4)
    out = torch.full((b.nbytes,), 67, dtype=torch.uint8, device="cpu")
    other = torch.full((2, 16384), 83, dtype=torch.uint8, device="cpu")
    for invalid in (s.float(), s[:, ::2], s[:512], _raw(1024, 8)):
        with pytest.raises(ValueError):
            scale_shuffle(invalid, weight=b, mode="iod", out=other)
    with pytest.raises(ValueError, match="ScaleB"):
        scale_shuffle(_raw(1024, 6), weight=b.view(torch.uint8), mode="iod")
    for invalid in (out, other[:1], b.view(torch.uint8).flatten()[:32768]):
        with pytest.raises(ValueError):
            scale_shuffle(s, weight=b, mode="iod", out=invalid)
    with pytest.raises(ValueError, match="overlap"):
        scale_shuffle(other.flatten()[:4096].view_as(s), weight=b, mode="iod", out=other)
    assert (other == 83).all()
    with pytest.raises(ValueError, match="overlap"):
        shuffle(b, mode="iod", out=b.view(torch.uint8).flatten())
    with pytest.raises(ValueError, match="out or alloc"):
        shuffle(b, mode="iod", out=out, alloc=torch.empty)
    with pytest.raises(ValueError):
        shuffle(b, mode="iod", alloc=lambda *args: None)
    with pytest.raises(ValueError):
        scale_shuffle(s, weight=_raw().view(torch.float16), mode="iod")
    with pytest.raises(ValueError):
        shuffle(b, mode="iod", pad_k_to=128)
    for invalid in (b[:512], b[:, :64], b.float(), b.T):
        with pytest.raises(ValueError):
            shuffle(invalid, mode="iod", out=out)
    assert (out == 67).all()


@pytest.mark.parametrize("arch", ["gfx950", "gfx12500", "gfx1250:xnack-"])
@pytest.mark.parametrize("entry", ["weight", "scale"])
def test_device_gate(monkeypatch, arch, entry):
    class DeviceOne(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:1")

    def props(device):
        assert device == torch.device("cuda:1")
        return SimpleNamespace(gcnArchName=arch)

    class Allocated(Exception):
        pass

    def alloc(*args, **kwargs):
        raise Allocated()

    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    b = _raw().view(FP8).as_subclass(DeviceOne)
    error = Allocated if arch == "gfx1250:xnack-" else RuntimeError
    if entry == "weight":
        with pytest.raises(error):
            shuffle(b, mode="iod", alloc=alloc)
    else:
        s = _raw(1024, 4).as_subclass(DeviceOne)
        # The ScaleB entry allocates internally. Stop before the first device write.
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", alloc)
            with pytest.raises(error):
                scale_shuffle(s, weight=b, mode="iod_shuffle")


@pytest.mark.skipif(os.getenv("AITER_TEST_IOD_GPU") != "1", reason="opt-in gfx1250 test")
@pytest.mark.parametrize("bits", [4, 8, 16])
@pytest.mark.parametrize("mode", ["iod", "iod_shuffle"])
def test_iod_gpu(bits, mode):
    assert torch.version.hip and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1250"
    from aiter.ops.shuffle import shuffle_mxfp8fp4_scale, shuffle_weight

    if bits == 16:
        b = _raw().view(torch.bfloat16)
        if mode == "iod_shuffle":
            with pytest.raises(ValueError):
                shuffle_weight(b.cuda(), mode=mode)
        else:
            result = shuffle_weight(b.cuda(), mode=mode)
            assert torch.equal(result.view(torch.uint8).cpu(), shuffle(b, mode=mode).view(torch.uint8))
        return
    dtype = (FP4 or torch.uint8) if bits == 4 else FP8
    for n, kt in ((1024, 3), (8192, 1)):
        b, s = _raw(n, 128 * kt), _raw(n, (32 // bits) * kt)
        bp = shuffle(b.view(dtype), mode=mode)
        sp = scale_shuffle(s.view(E8M0), weight=bp, mode=mode)
        raw_b = b.cuda().view(dtype)
        raw_s = s.cuda().view(E8M0)
        gpu_b = shuffle_weight(raw_b, mode=mode)
        gpu_s = shuffle_mxfp8fp4_scale(raw_s, weight=gpu_b, mode=mode)
        b_out = torch.empty(b.nbytes, dtype=torch.uint8, device=raw_b.device)
        s_out = torch.empty(sp.nbytes, dtype=torch.uint8, device=raw_s.device)
        ext_b = shuffle_weight(raw_b, mode=mode, out=b_out)
        ext_s = shuffle_mxfp8fp4_scale(raw_s, weight=raw_b, mode=mode, out=s_out)
        assert ext_b.data_ptr() == b_out.data_ptr() and ext_s.data_ptr() == s_out.data_ptr()
        for a, ref in ((gpu_b, bp), (gpu_s, sp), (ext_b, bp), (ext_s, sp)):
            assert a.shape == ref.shape and a.dtype == ref.dtype
            assert torch.equal(a.view(torch.uint8).cpu(), ref.view(torch.uint8))
