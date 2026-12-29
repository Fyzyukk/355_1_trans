# SPDX-License-Identifier: MIT
"""CPU reader for the fixed MX B and 1x32 E8M0 ScaleB storage contracts.

These checks derive offsets from logical coordinates without the packer's
layout helpers. Predicted homes refer to byte offsets with zero base phase.
"""

import runpy
from pathlib import Path

import pytest
import torch


_api = runpy.run_path(str(Path(__file__).with_name("test_shuffle_iod_gfx1250.py")))
shuffle, scale_shuffle = _api["shuffle"], _api["scale_shuffle"]
local_iod_checks = _api["local_iod_checks"]
MODES = ("iod", "iod_shuffle")


@pytest.fixture(scope="module", params=[8, 4], ids=["mxfp8", "mxfp4"])
def fixed_mx(request):
    """Pack each pair once, then share it across every BN and BK below."""
    bits = request.param
    # Three 1024-row pairs leave the last 32 KiB scale pair partially full.
    n, k = 3072, 512
    gen = torch.Generator(device="cpu").manual_seed(1250 + bits)

    def integers(low, high, shape):
        return torch.randint(low, high, shape, device="cpu", generator=gen)

    a = integers(-2, 3, (5, k)).float()
    values = integers(-3, 4, (n, k))
    if bits == 8:
        raw = values.float().to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        # E2M1 codes for -3, -2, -1, 0, 1, 2, 3. Even K is the low nibble.
        codes = torch.tensor([13, 12, 10, 0, 2, 4, 5], dtype=torch.uint8, device="cpu")
        nibble = codes[values + 3]
        raw = nibble[:, ::2] | (nibble[:, 1::2] << 4)
    exponents = integers(0, 3, (n, k // 32))
    scale = (127 + exponents).byte()
    scale_input = scale.view(getattr(torch, "float8_e8m0fnu", torch.uint8))
    factors = torch.tensor([1, 2, 4], device="cpu")[exponents]
    scaled = values.view(n, -1, 32) * factors.unsqueeze(-1)
    reference = a @ scaled.reshape(n, k).float().T
    weights, scales = {}, {}
    for weight_mode in MODES:
        # Both MX widths use uint8 B here. Scale shape disambiguates them.
        b = shuffle(raw, mode=weight_mode)
        assert b.aiter_iod_mode == weight_mode and b.aiter_iod_bits is None
        assert b.shape == raw.shape and b.dtype == raw.dtype
        weights[weight_mode] = b
        for scale_mode in MODES:
            s = scale_shuffle(scale_input, weight=b, mode=scale_mode)
            assert s.aiter_iod_mode == scale_mode and s.aiter_iod_bits == bits
            assert s.shape == (4, 16384) and s.dtype == scale_input.dtype
            blocks = s.view(torch.uint8)
            assert (blocks[-2:, 8192:] == 0x7F).all()
            if scale_mode in scales:
                assert torch.equal(scales[scale_mode], blocks)
            scales[scale_mode] = blocks
    # Fixed FP8 scale units have just four columns, so the 32x4
    # permutation leaves them unchanged. FP4 units span two panels in K.
    assert torch.equal(scales["iod"], scales["iod_shuffle"]) == (bits == 8)
    assert not torch.equal(weights["iod"], weights["iod_shuffle"])
    return bits, raw, scale, weights, scales, a, reference


def _home(address):
    return sum((address >> bit) & 1 for bit in (14, 17, 20, 23, 26)) % 2


def _slot(pair, target):
    slot = 2 * pair
    if _home(slot * 16384) != target:
        slot += 1
    assert _home(slot * 16384) == _home((slot + 1) * 16384 - 1) == target
    return slot


def _decode(raw, scale, bits):
    if bits == 8:
        w = raw.contiguous().view(torch.float8_e4m3fn).float()
    else:
        magnitude = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device="cpu"
        )
        code = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1)
        w = magnitude[(code & 7).long()] * (1 - 2 * (code >> 3).float())
    factors = torch.exp2(scale.float() - 127).unsqueeze(-1)
    return (w.view(w.size(0), -1, 32) * factors).flatten(1)


@pytest.mark.parametrize("bn", [128, 256, 512])
@pytest.mark.parametrize("bk", [128, 256, 512])
@pytest.mark.parametrize("weight_mode", MODES)
@pytest.mark.parametrize("scale_mode", MODES)
def test_fixed_mx_reader(fixed_mx, bn, bk, weight_mode, scale_mode):
    bits, raw, scale, weights, scale_buffers, a, reference = fixed_mx
    packed, packed_scale = weights[weight_mode], scale_buffers[scale_mode]
    n, k = raw.size(0), a.size(1)
    unit_k = 1024 // bits
    scale_unit = 128 * (unit_k // 32)
    if weight_mode == "iod":
        boxes = packed.view(-1, 128, 128)
    else:
        boxes = packed.view(-1, 8, 8, 16, 16)
    if scale_mode == "iod":
        scales = packed_scale.view(-1, 128, unit_k // 32)
    else:
        scales = packed_scale.view(-1, 4, unit_k // 128, 32, 4)
    assert boxes.data_ptr() == packed.data_ptr()
    assert scales.data_ptr() == packed_scale.data_ptr()
    y = torch.zeros_like(reference)
    for n0 in range(0, n, bn):
        ns = slice(n0, n0 + bn)
        for k0 in range(0, k, bk):
            b_tile = torch.empty((bn, bk * bits // 8), dtype=torch.uint8, device="cpu")
            s_tile = torch.empty((bn, bk // 32), dtype=torch.uint8, device="cpu")
            for r in range(0, bn, 128):
                nt = (n0 + r) // 128
                local_n = nt // 8 * 4 + nt % 4
                target = (n0 + r) // 512 % 2
                for c in range(0, bk, 128):
                    # A 128-K read uses one FP8 box or half of one FP4 box.
                    kt, inner_k = divmod(k0 + c, unit_k)
                    q = local_n * (k // unit_k) + kt
                    b_slot = _slot(q, target)
                    qs, lane = divmod(q, 16384 // scale_unit)
                    s_slot = _slot(qs, target)
                    s_index = s_slot * (16384 // scale_unit) + lane
                    assert _home(s_index * scale_unit) == _home(b_slot * 16384)
                    if weight_mode == "iod":
                        j = inner_k * bits // 8
                        panel = boxes[b_slot, :, j : j + 16 * bits]
                    else:
                        j = inner_k * bits // 128  # 16-byte vectors within each row
                        panel = boxes[b_slot, :, j : j + bits].transpose(1, 2)
                    start = c * bits // 8
                    b_tile[r : r + 128, start : start + 16 * bits] = panel.reshape(
                        128, 16 * bits
                    )
                    if scale_mode == "iod":
                        g = inner_k // 32
                        sf = scales[s_index, :, g : g + 4]
                    else:
                        sf = scales[s_index, :, inner_k // 128].reshape(128, 4)
                    s_tile[r : r + 128, c // 32 : c // 32 + 4] = sf

            assert torch.equal(b_tile, raw[ns, k0 * bits // 8 : (k0 + bk) * bits // 8])
            assert torch.equal(s_tile, scale[ns, k0 // 32 : (k0 + bk) // 32])
            y[:, ns] += a[:, k0 : k0 + bk] @ _decode(b_tile, s_tile, bits).T
    assert torch.equal(y, reference)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("scale_mode", MODES)
def test_odd_kt_scale_slots(bits, scale_mode):
    # KT=33 spans PA[17] and PA[20] in the ScaleB stream for either precision.
    n, steps = 8192, 33
    groups = 32 // bits
    dtype = torch.float8_e4m3fn if bits == 8 else getattr(torch, "float4_e2m1fn_x2", None)
    if dtype is None:
        pytest.skip("no native packed FP4")
    b = torch.zeros((n, steps * 128), dtype=torch.uint8, device="cpu").view(dtype)
    s = torch.randint(
        256, (n, steps * groups), generator=torch.Generator(device="cpu").manual_seed(64),
        dtype=torch.uint8, device="cpu",
    )
    packed_b = shuffle(b, mode="iod_shuffle")
    packed_s = scale_shuffle(s, weight=packed_b, mode=scale_mode)
    assert packed_b.aiter_iod_bits == packed_s.aiter_iod_bits == bits
    assert packed_s.aiter_iod_mode == scale_mode
    assert packed_b.dtype == dtype and packed_b.shape == b.shape
    assert packed_s.shape == s.shape and packed_s.dtype == s.dtype
    slots = packed_s.view(-1, 16384)
    width = 128 * groups
    # Forward map every original scale unit into a pair of 16 KiB slots.
    for nt in range(n // 128):
        rows = s[nt * 128 : (nt + 1) * 128]
        for kt in range(steps):
            q = (nt // 8 * 4 + nt % 4) * steps + kt
            pair, start = divmod(q * width, 16384)
            slot = _slot(pair, (nt // 4) % 2)
            panel = rows[:, kt * groups : (kt + 1) * groups]
            if scale_mode == "iod_shuffle":
                panel = panel.unfold(0, 32, 32).unfold(1, 4, 4)
            assert torch.equal(slots[slot, start : start + width], panel.flatten())
