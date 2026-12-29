# SPDX-License-Identifier: MIT
"""Compile and check the BF16 WS experiment without modifying the AITER checkout."""
import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

KIT = Path(__file__).resolve().parent
PIN = "20829516a99efdca11434fa924c83a2d20416225"
HEADERS = {
    "csrc/include/opus/opus.hpp": "ee3cb41d35ddf21797f9d6422b096e86a2053dfe9e3b1d6c119646655a904575",
    "csrc/include/opus/hip_minimal.hpp": "57b91fa1f071186edce3ab39fecb84e8be55185047bce7d127ee566ecda6ff74",
    "csrc/opus_gemm/include/opus_gemm_utils.cuh": "aedb3423b21f3eb0e448d3f55a15e3c33f6c9f79a89b7832d5c44d0f78a1f3f5",
    "csrc/opus_gemm/include/gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh": "bd24b7d87aca20d37f1b0df697d84b1b90bf561f0df7cc121278d257674ffffd",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aiter", type=Path, help="ROCm/aiter checkout containing csrc/")
    parser.add_argument("--phase", type=int, choices=range(8), default=0)
    parser.add_argument("--hipcc", default="hipcc")
    parser.add_argument("--dry-run", action="store_true", help="check headers and display commands only")
    args = parser.parse_args()
    root = args.aiter.resolve()
    for file, expected in HEADERS.items():
        path = root / file
        if not path.is_file():
            parser.error(f"missing {path}. Use the AITER repository root, revision {PIN}.")
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            print(f"Warning: {file} differs from {PIN}. Results may differ.", file=sys.stderr)
    if not args.dry_run:
        import torch
        if not torch.version.hip or not torch.cuda.is_available():
            parser.error("requires ROCm PyTorch and a visible gfx1250 GPU")
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        if arch.split(":")[0] != "gfx1250":
            parser.error(f"expected gfx1250, got {arch}")
        print(f"Device {arch}, PyTorch {torch.__version__}, HIP {torch.version.hip}", flush=True)

    inc = root / "csrc/opus_gemm/include"
    # Prefer the two headers in this kit. Resolve their unchanged dependencies
    # from AITER. The offline shuffle loader also points at the packaged code.
    scratch = nullcontext("/tmp/opus_iod_dry_run") if args.dry_run else tempfile.TemporaryDirectory(prefix="opus_iod_")
    with scratch as tmp:
        lib = Path(tmp) / "ws.so"
        build = [args.hipcc, "-x", "hip", "--offload-arch=gfx1250", "-std=c++20",
                 "-O3", "-fPIC", "-shared", "-Werror=ignored-attributes",
                 f"-DOPUS_TEST_PHASE={args.phase}", "-I", KIT / "src/csrc/opus_gemm/include",
                 "-I", inc, "-I", inc / "gfx1250", "-I", root / "csrc/include",
                 KIT / "checks/ws_smoke.hip", "-o", lib]
        test = [sys.executable, "-B", KIT / "checks/verify_ws.py", "--root", KIT / "src", "--gpu", lib]
        for command in (build, test):
            print(shlex.join(list(map(str, command))), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
