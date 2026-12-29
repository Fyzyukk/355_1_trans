# SPDX-License-Identifier: MIT
"""Host checks and output allocation for gfx1250 OPUS IOD preprocessing.

Only the IOD paths in aiter.ops.shuffle import this module. It has no HIP
initialization, GEMM launch, or dependencies on the shuffle implementation.
The fixed storage mapping requires a matching GEMM reader and physical phase.
"""

import torch


def _iod_check_input(t, name, *, reference=False):
    if not (
        isinstance(t, torch.Tensor)
        and t.device.type in ("cpu", "cuda")
        and t.layout == torch.strided
        and t.ndim == 2
        and t.is_contiguous()
        and t.numel() > 0
    ):
        raise ValueError(f"{name} must be a nonempty contiguous 2D tensor")
    if reference and getattr(t, "aiter_iod_packed", False):
        if (
            getattr(t, "aiter_iod_role", None) != "B"
            or getattr(t, "aiter_iod_source_shape", None) != tuple(t.shape)
        ):
            raise ValueError("weight must be the returned IOD B tensor, not a scale or block view")
        return
    if (
        getattr(t, "aiter_iod_packed", False)
        or getattr(t, "is_shuffled", False)
        or getattr(t, "aiter_shuffle_layout", None) is not None
        or getattr(t, "aiter_gfx1250_shuffled", False)
    ):
        raise ValueError(f"IOD requires raw {name}")


def _iod_geometry(w, *, reference=False):
    if w is None:
        raise ValueError("B is required")
    _iod_check_input(w, "B", reference=reference)
    if w.device.type == "cuda":
        if torch.version.hip is None:
            raise RuntimeError("GPU IOD requires ROCm gfx1250")
        props = torch.cuda.get_device_properties(w.device)
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx1250":
            raise RuntimeError("GPU IOD requires ROCm gfx1250")

    n, width = w.shape[0], w.shape[1] * w.element_size()
    if n % 1024 or width % 128:
        raise ValueError("IOD requires N divisible by 1024 and row bytes divisible by 128")
    if w.dtype in (torch.bfloat16, torch.float16):
        bits = 16
    elif w.dtype == getattr(torch, "float4_e2m1fn_x2", None):
        bits = 4
    elif w.dtype in (
        torch.float8_e4m3fn, torch.float8_e4m3fnuz,
        torch.float8_e5m2, torch.float8_e5m2fnuz,
    ):
        bits = 8
    elif w.dtype == torch.uint8:
        # For B alone, the 128-byte row layout is identical for MX4 and MX8.
        bits = getattr(w, "aiter_iod_bits", None) if reference else None
        if bits not in (None, 4, 8):
            raise ValueError("invalid uint8 weight precision")
    else:
        raise ValueError(f"unsupported IOD weight dtype: {w.dtype}")

    return n // 128, width // 128, bits


def _iod_buffer(src, out, alloc=None, *, weight=None):
    if out is not None and alloc is not None:
        raise ValueError("use either out or alloc")
    # Each home uses one slot of a 32 KiB pair, including the final partial pair.
    size = ((src.nbytes + 32767) // 32768) * 32768
    shape = torch.Size((size // 16384, 16384))
    if out is None:
        out = (
            torch.empty(shape, dtype=torch.uint8, device=src.device)
            if alloc is None
            else alloc(shape, torch.uint8, src.device)
        )
    if (
        not isinstance(out, torch.Tensor)
        or out.dtype != torch.uint8 or out.device != src.device
        or out.layout != torch.strided or not out.is_contiguous()
        or out.shape not in ((size,), shape)
        or out.storage_offset() % src.element_size()
        or out.data_ptr() % src.element_size()
    ):
        raise ValueError(f"expected contiguous, aligned uint8 output of shape {shape} or ({size},)")
    # A caller-supplied buffer or allocator may alias an input.
    for other in (src, weight):
        if other is not None and -out.nbytes < out.data_ptr() - other.data_ptr() < other.nbytes:
            raise ValueError("IOD output must not overlap an input")
    return out


def _check_mode(mode):
    if mode == "shuffle":
        raise ValueError("ordinary shuffle expects raw input without IOD packing options")
    if mode not in ("iod", "iod_shuffle"):
        raise ValueError("mode must be 'shuffle', 'iod' or 'iod_shuffle'")


def prepare_weight(
    w, mode, out, alloc, layout, use_int4, is_guinterleave,
    gate_up, pad_k_to, allow_unaligned_k,
):
    """Validate B and prepare its single IOD output."""
    _check_mode(mode)
    if (
        layout != (16, 16) or use_int4 or is_guinterleave
        or gate_up or pad_k_to or allow_unaligned_k
    ):
        raise ValueError("ordinary shuffle flags require mode='shuffle'")
    nt, kt, bits = _iod_geometry(w)
    if bits == 16 and mode != "iod":
        raise ValueError("16-bit B requires mode='iod'")
    return nt, kt, bits, _iod_buffer(w, out, alloc)


def prepare_scale(scale, weight, mode, out):
    """Use B only as a shape/dtype reference. Never re-pack or write B."""
    _check_mode(mode)
    if weight is None:
        raise ValueError("ScaleB IOD requires the corresponding weight= tensor")
    if scale is None:
        raise ValueError("expected raw ScaleB")
    nt, kt, bits = _iod_geometry(weight, reference=True)
    if bits == 16:
        raise ValueError("16-bit B does not support MX ScaleB")
    _iod_check_input(scale, "ScaleB")
    if (
        scale.device != weight.device
        or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        or scale.shape[0] != weight.shape[0]
    ):
        raise ValueError("expected E8M0 or uint8 ScaleB [N,K/32] on B's device")
    # For uint8 B, only the 1x32 scale shape disambiguates MXFP4 and MXFP8.
    k = scale.shape[1] * 32
    width = weight.shape[1] * weight.element_size()
    if bits is None:
        bits = 4 if k == 2 * width else 8
    if k * bits != width * 8:
        raise ValueError("ScaleB must match B's logical K with one scale per 32 elements")
    return nt, kt, bits, _iod_buffer(scale, out, weight=weight)
