// SPDX-License-Identifier: MIT
// Standalone gfx1250 BF16 WS smoke test. All variants use the same OPUS kernel
// template, launch geometry and FP32 workspace. The caller reduces the splits.
#include <climits>
#include <cstdint>
#include "gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1250__) && !defined(__gfx1250_strict__)
#error "Use --offload-arch=gfx1250 for the OPUS IOD smoke test"
#endif
#if __clang_major__ < 22
#error "The gfx1250 OPUS TDM types require ROCm clang 22 or newer"
#endif

// hip_minimal.hpp supplies this macro only on the gfx1250 device pass.
// The host launch stub must see the same cluster geometry as the device.
#ifndef __cluster_dims__
#define __cluster_dims__(...) __attribute__((cluster_dims(__VA_ARGS__)))
#endif
#include "gfx1250/opus_gemm_iod_gfx1250.cuh"
#include "gfx1250/opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh"

#ifndef OPUS_TEST_PHASE
#define OPUS_TEST_PHASE 0
#endif
static_assert(OPUS_TEST_PHASE >= 0 && OPUS_TEST_PHASE < 8);

namespace {
using Base = opus_cluster_tdm_splitk_ws_traits_gfx1250<
    128, 64, 128, 128, opus_gfx1250::kCtdmLayoutTileM,
    bf16_t, bf16_t, fp32_t, fp32_t, false, 3, 1, 1, 4>;
using Args = opus_gemm_cluster_tdm_ws_kargs_gfx1250;

template <class Traits>
int launch(const Args& args, dim3 grid, hipStream_t stream) {
    hipLaunchKernelGGL(gemm_a16w16_clusterlaunch_tdm_splitk_ws_kernel_gfx1250<Traits>,
                       grid, dim3(Base::BLOCK_SIZE), 0, stream, args);
    return static_cast<int>(hipGetLastError());
}
}  // namespace

// Inputs are contiguous BF16 A[M,K] and B[N,K]. B uses the original layout
// for variant 0 and V6.6 pure IOD for variants 1/2. Workspace is a separate
// contiguous FP32[split, ceil(M/64)*64, N] allocation. Launch is asynchronous.
// Return -1 for invalid arguments, otherwise the HIP launch status.
extern "C" int launch_ws(const void* a, const void* b, void* ws,
                         int m, int n, int k, int split, int variant, void* stream) {
    if (!a || !b || !ws || variant < 0 || variant > 2 ||
        !opus::iod::valid_ws_shape(m, n, k, split))
        return -1;
    if ((reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b) |
         reinterpret_cast<std::uintptr_t>(ws)) & 15u)
        return -1;

    // Batch strides are signed int elements. The workspace store also uses
    // a uint32_t byte extent for the remainder of each split slice.
    const int mx = 1 + (m - 1) / Base::kBlockM;
    const int ny = n / Base::kBlockN;
    const std::int64_t slice = std::int64_t(mx) * Base::kBlockM * n;
    if (ny > 65535 || split > 65535 || m > INT_MAX / k || n > INT_MAX / k ||
        slice > UINT32_MAX / sizeof(fp32_t))
        return -1;

    // Limit the unsplit 32 KiB B producer to two in-flight requests per
    // wave. The IOD path uses its own schedule for 16 KiB halves.
    if (variant == 0 && k / Base::kBlockK > 2 * split)
        return -1;

    Args args{};
    args.ptr_a = a;
    args.ptr_b = b;
    args.ptr_ws = ws;
    args.m = m;
    args.n = n;
    args.k = k;
    args.batch = 1;
    args.split_k = split;
    args.stride_a = args.stride_b = k;
    args.stride_ws = args.stride_c = n;
    args.stride_a_batch = m * k;
    args.stride_b_batch = n * k;
    args.stride_ws_batch = static_cast<int>(slice);
    args.stride_c_batch = m * n;

    const dim3 grid(mx, ny, split);
    auto s = reinterpret_cast<hipStream_t>(stream);
    if (variant == 0) return launch<Base>(args, grid, s);
    if (variant == 1) return launch<opus::iod::WithIodB<Base>>(args, grid, s);
    return launch<opus::iod::WithIodB<Base, OPUS_TEST_PHASE>>(args, grid, s);
}
