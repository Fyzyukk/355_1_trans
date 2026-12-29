# SPDX-License-Identifier: MIT
"""Run the pipeline's B producer on a host event recorder. No HIP emulation."""
import argparse
from pathlib import Path
import subprocess
import tempfile

PRELUDE = r"""
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <type_traits>
#include <utility>
#include "gfx1250/opus_gemm_iod_gfx1250.cuh"
using u32_t = unsigned int;
using u64_t = unsigned long long;
using DataB = unsigned short;
struct T {
    static constexpr int kBlockN=128, kSmemPitch=136, kKHalfElems=64, kTdmK=128, kNumSlots=3;
    struct PaddingAB {};
};
constexpr int slot_b_e = T::kBlockN*T::kSmemPitch;
static unsigned char input[1024*1024*16];
static int issued, done, published, waits, k0, total, n_unit;
using namespace std;
namespace opus {
template<int N> using number = integral_constant<int,N>;
template<int...> struct seq {};
template<int N, class F, int... I> void unroll(F f, integer_sequence<int,I...>) {
    (f(number<I>{}), ...);
}
template<int N, class F> void static_for(F f) {
    unroll<N>(f, make_integer_sequence<int,N>{});
}
template<int Remaining> void s_wait_tensorcnt() {
    done = max(done, issued - Remaining);
}
template<class D, class Shape, class Pad> struct tdm {
    static_assert(is_same_v<Shape,seq<128,64>> && is_same_v<D,DataB>);
    const unsigned char* src;
    void set_workgroup_mask(int mask) { assert(mask == 0); }
    void async_load(int dst) {
        const int step = issued / 2, half = issued % 2;
        assert(dst == step % 3 * slot_b_e + half * 64 * T::kSmemPitch);
        assert(src == input + iod::b_offset(n_unit, 2*(k0+step)+half, 2*total));
        if (step >= 3) assert(waits == step - 2);
        ++issued;
        assert(issued - done <= 3);
    }
};
template<class W> W make_tdm(u32_t, const unsigned char* p, int a, int b, int stride) {
    assert(a==128 && b==64 && stride==128);
    return {p};
}
}
void run(int k_steps, int k_step_beg, int tile_col) {
    issued=done=published=waits=0;
    k0=k_step_beg; total=k0+k_steps+1; n_unit=tile_col/128;
    struct { int k; const void* ptr_b; } kargs{128*total, input};
    DataB* smem_b = nullptr;
    constexpr int mask_b=0;
    auto bjsw = [](auto id) {
        assert(id == 7 + waits % 3);
        assert(issued == (waits+3)*2 && published > waits);
        ++waits;
    };
    auto bjs = [](auto id) {
        assert(id == 1 + published % 3 && done >= (published+1)*2);
        ++published;
    };
"""
POSTLUDE = r"""
    assert(issued == k_steps*2 && done == issued);
    assert(published == k_steps && waits == max(0,k_steps-3));
}
int main() {
    for (int n=1; n<=23; ++n)
        for (int beg : {0,1,4,7})
            for (int r=0;r<16;++r) run(n,beg,128*r);
    puts("PASS 1472 host B-producer traces: global K halves, padded LDS, FREE/DATA, waits, ring reuse and tail");
}
"""


def source(root):
    p = root / "csrc/opus_gemm/include/gfx1250/opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh"
    pipeline = p.read_text(encoding="utf-8")
    begin = "        } else if constexpr (Iod::kIodB) {"
    end = "        } else {  // wave_id == 1 -> B"
    if pipeline.count(begin) != 1 or pipeline.count(end) != 1:
        raise ValueError(f"cannot isolate the packed B producer in {p}")
    return PRELUDE + pipeline.split(begin)[1].split(end)[0] + POSTLUDE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--emit", type=Path, help="write the translation unit only")
    args = parser.parse_args()
    code = source(args.root)
    if args.emit:
        args.emit.write_text(code, encoding="utf-8")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "schedule.cpp"
            exe = Path(tmp) / "schedule"
            src.write_text(code, encoding="utf-8")
            subprocess.run([args.cxx, "-std=c++17", "-O2", str(src),
                            "-I", str(args.root / "csrc/opus_gemm/include"),
                            "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
