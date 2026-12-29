// SPDX-License-Identifier: MIT
// Run without arguments for host checks. With NT and KT, emit byte offsets
// for the BF16 / MX B, MXFP4 scale and MXFP8 scale storage units, in order.
#ifdef NDEBUG
#undef NDEBUG  // Always run the checks, even in optimized builds.
#endif
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "gfx1250/opus_gemm_iod_gfx1250.cuh"
namespace iod = opus::iod;
using u64 = iod::u64;
struct Dummy {};
static_assert(!iod::Config<Dummy>::kIodB);
static_assert(iod::Config<iod::WithIodB<Dummy>>::kIodB);
static_assert(iod::Config<iod::WithIodB<Dummy>>::kPhase == -1);
static_assert(iod::Config<iod::WithIodB<Dummy, 3>>::kPhase == 3);
static_assert(iod::valid_ws_shape(17, 1024, 128, 1));
static_assert(!iod::valid_ws_shape(64, 512, 128, 1));
static_assert(!iod::valid_ws_shape(64, 1024, 64, 1));
static_assert(!iod::valid_ws_shape(64, 1024, 128, 0));
static_assert(!iod::valid_ws_shape(64, 1024, 5 * 128, 4));
static_assert(iod::valid_ws_shape(64, 1024, 5 * 128, 3));
static_assert(iod::b_offset(0, 0, 2) == 0 && iod::b_offset(4, 0, 2) == 16384);
static_assert(iod::b_offset(0, 1, 2) == 32768);
static_assert(iod::b_offset(0, 4, 8) == 144 * 1024);
static_assert(iod::b_offset(262144, 0, 16) > 0xffffffffull);

static unsigned home(u64 off) {
    unsigned x = 0;
    for (int i : {14, 17, 20, 23, 26}) x ^= unsigned((off >> i) & 1);
    return x;
}

static void check_map(unsigned nt_count, unsigned kt_count, unsigned unit) {
    const unsigned count = nt_count * kt_count;
    const unsigned per = 16384 / unit;
    std::vector<bool> seen(((count + 2 * per - 1) / (2 * per)) * 2 * per);
    for (unsigned nt = 0; nt < nt_count; ++nt) {
        for (unsigned kt = 0; kt < kt_count; ++kt) {
            const auto off = unit == 16384 ? iod::b_offset(nt, kt, kt_count)
                           : unit == 1024 ? iod::scale_offset<4>(nt, kt, kt_count)
                                          : iod::scale_offset<8>(nt, kt, kt_count);
            const auto i = off / unit;
            assert(i < seen.size() && !seen[i] && off % unit == 0);
            seen[i] = true;
            assert(home(off) == (nt / 4) % 2 && home(off + unit - 1) == home(off));
            // Independently invert the destination, as the Python packer does.
            const auto q = i / (2 * per) * per + i % per;
            const auto ln = q / kt_count;
            assert(q % kt_count == kt);
            assert(ln / 4 * 8 + home(off) * 4 + ln % 4 == nt);
        }
    }
    assert(unsigned(std::count(seen.begin(), seen.end(), true)) == count);
}

int main(int argc, char** argv) {
    if (argc == 3) {
        const int nt = std::atoi(argv[1]), kt = std::atoi(argv[2]);
        if (nt <= 0 || nt % 8 || kt <= 0) return 2;
        for (int r = 0; r < nt; ++r)
            for (int c = 0; c < kt; ++c)
                std::printf("%llu %llu %llu\n", iod::b_offset(r, c, kt),
                            iod::scale_offset<4>(r, c, kt), iod::scale_offset<8>(r, c, kt));
        return 0;
    }
    for (unsigned count = 1; count <= 257; ++count) {
        for (unsigned phase = 0; phase < 8; ++phase) {
            std::vector<bool> seen(count);
            for (unsigned c = 0; c < count; ++c) {
                const unsigned task = iod::remap_cluster(c, count, phase);
                assert(task < count && !seen[task]);
                seen[task] = true;
                if (c / 8 == count / 8) assert(task == c);
                else assert(task % 2 == ((c + phase) % 8) / 4);
            }
        }
    }
    for (unsigned kt : {1, 2, 3, 17, 33, 128, 257})
        for (unsigned unit : {16384, 1024, 512}) check_map(64, kt, unit);

    // Simulate the two padded TDM writes, then enumerate every read made
    // by the 16x16x32 WMMA B layout. Offsets here are in BF16 elements.
    constexpr int pitch = 136;
    std::vector<int> lds(128 * pitch, -1);
    for (int h = 0; h < 2; ++h)
        for (int j = 0; j < 8192; ++j)
            lds[(h * 64 + j / 128) * pitch + j % 128] = (j / 64) * 128 + h * 64 + j % 64;
    std::vector<bool> read(128 * 128);
    for (int lane = 0; lane < 32; ++lane)
        for (int h = 0; h < 2; ++h)
            for (int y = 0; y < 8; ++y)
                for (int k = 0; k < 64; ++k) {
                    if ((k / 8) % 2 != lane / 16) continue;
                    const int i = iod::bf16_lds_base(lane, h, pitch)
                                + (y * 8 + (lane / 2) % 8) * pitch + k;
                    const int expected = (y * 16 + lane % 16) * 128 + h * 64 + k;
                    assert(lds.at(i) == expected && !read[expected]);
                    read[expected] = true;
                }
    assert(std::count(read.begin(), read.end(), true) == 128 * 128);
    std::puts("PASS C++17: task permutations/tails, 64-bit B and MX scale offsets, model home, all 16384 BF16 LDS reads");
}
