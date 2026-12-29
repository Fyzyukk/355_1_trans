# SPDX-License-Identifier: MIT
"""Validate the experimental OPUS IOD WS reader against the checkout in --root.

CPU: compile reader_host.cpp, then pass --host <executable>.
GPU: compile ws_smoke.hip, then pass --gpu <shared library>.
"""
import argparse
import ctypes
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys

import torch


def load_pack(root):
    # Use the same isolated import as the offline pack tests. This loads
    # the actual shuffle and checks without initializing unrelated ops.
    api = runpy.run_path(str(root / "op_tests/test_shuffle_iod_gfx1250.py"))
    key = "aiter.ops.opus.gemm_gfx1250_iod"
    spec = importlib.util.spec_from_file_location(key, root / "aiter/ops/opus/gemm_gfx1250_iod.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[key] = mod
    return api["shuffle"], api["scale_shuffle"]


def offsets(host, nt, kt):
    rows = subprocess.check_output([str(host), str(nt), str(kt)], text=True)
    return torch.tensor([list(map(int, r.split())) for r in rows.splitlines()]).T


def raw(rows, cols):
    return torch.randint(256, (rows, cols), dtype=torch.uint8)


def check_bytes(host, pack_b, pack_s):
    cases = 0
    for n, kt in ((1024, 1), (2048, 3), (3072, 5), (8192, 33), (8192, 128)):
        nt = n // 128
        bo, s4, s8 = offsets(host, nt, kt)
        assert bo.numel() == nt * kt
        for bits, so in ((4, s4), (8, s8)):
            cols = 32 // bits
            b, s = raw(n, kt * 128), raw(n, kt * cols)
            for mode in ("iod", "iod_shuffle"):
                bp = pack_b(b, mode=mode)
                sp = pack_s(s, mode=mode, weight=bp)
                assert sp.aiter_iod_bits == bits
                for x, y, off, width, row, col in (
                    (b, bp, bo, 128, 16, 16),
                    (s, sp, so, cols, 32, 4),
                ):
                    size = 128 * width
                    assert (off % size == 0).all()
                    actual = y.view(-1, size)[off // size]
                    logical = x.unfold(0, 128, 128).unfold(1, width, width)
                    if mode == "iod_shuffle":
                        logical = logical.unfold(2, row, row).unfold(3, col, col)
                    assert torch.equal(actual, logical.reshape(-1, size))
                cases += 1
    print(f"PASS {cases} MXFP4/MXFP8 pack cases, C++ offsets vs V6.6 B and ScaleB bytes")


def cases():
    # Includes one/short/triple slot fills, wrap, multiple M tiles, tail
    # clusters, multi-octet permutation and nonuniform Split-K partitions.
    return [
        (1, 1024, 128, 1),
        (64, 4096, 256, 1),
        (65, 5120, 384, 1),
        (63, 4096, 512, 1),
        (64, 4096, 640, 3),
        (128, 8192, 1024, 1),
        (97, 5120, 1152, 2),
        (64, 4096, 1664, 3),
    ]


def make_case(m, n, k):
    # All products and partial sums are exact FP32 integers.
    a = torch.randint(-3, 4, (m, k)).bfloat16()
    b = torch.randint(-3, 4, (n, k)).bfloat16()
    return a, b, a.float() @ b.float().T


def intervals(k, split):
    step = ((k // 128 + split - 1) // split) * 128
    for i in range(split):
        yield slice(i * step, min(k, (i + 1) * step))


def check_cpu(host, pack_b, pack_s):
    subprocess.run([str(host)], check=True)
    check_bytes(host, pack_b, pack_s)
    for m, n, k, split in cases():
        a, b, ref = make_case(m, n, k)
        p = pack_b(b, mode="iod")
        bo = offsets(host, n // 128, k // 64)[0]
        units = p.view(-1, 128, 64)[bo // 16384].view(n // 128, k // 128, 2, 128, 64)
        # Join the two K halves of each WG tile before multiplying.
        rebuilt = units.permute(0, 3, 1, 2, 4).reshape(n, k)
        assert torch.equal(rebuilt, b)
        parts = [a[:, s].float() @ rebuilt[:, s].float().T for s in intervals(k, split)]
        assert torch.equal(sum(parts), ref)
    print(f"PASS {len(cases())} CPU BF16 cases, two-source readback and Split-K vs plain matmul")


def check_gpu(path, pack_b):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("requires ROCm and a visible gfx1250")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx1250":
        raise RuntimeError("gfx1250 required")
    dll = ctypes.CDLL(str(path))
    launch = dll.launch_ws
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr, ptr, ptr] + [ctypes.c_int] * 5 + [ptr]
    launch.restype = ctypes.c_int
    count = 0
    for m, n, k, split in cases():
        a, b, ref = make_case(m, n, k)
        partials = torch.stack([a[:, s].float() @ b[:, s].float().T for s in intervals(k, split)])
        ga, gb = a.cuda(), b.cuda()
        packed = pack_b(gb, mode="iod")
        assert packed.aiter_iod_role == "B" and packed.aiter_iod_mode == "iod"
        for v in ([0, 1, 2] if k // 128 <= 2 * split else [1, 2]):
            data = gb if v == 0 else packed
            ws = torch.full((split, (m + 63) // 64 * 64, n), float("nan"),
                            dtype=torch.float32, device=ga.device)
            stream = torch.cuda.current_stream()
            rc = launch(ga.data_ptr(), data.data_ptr(), ws.data_ptr(),
                        m, n, k, split, v, stream.cuda_stream)
            if rc:
                raise RuntimeError(f"launch_ws returned {rc}, variant={v}, shape={(m,n,k,split)}")
            stream.synchronize()
            actual = ws[:, :m, :].cpu()
            torch.testing.assert_close(actual, partials, rtol=0, atol=0)
            torch.testing.assert_close(actual.sum(dim=0), ref, rtol=0, atol=0)
            count += 1
    print(f"PASS {count} HIP workspace launches, each partial and full result matched")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without python -O so checks remain enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--host", type=Path)
    run.add_argument("--gpu", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1250)
    pack, scales = load_pack(args.root.resolve())
    if args.host:
        check_cpu(args.host.resolve(), pack, scales)
    else:
        check_gpu(args.gpu.resolve(), pack)
