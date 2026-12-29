// SPDX-License-Identifier: MIT
#pragma once

// Fixed layout shared with shuffle_weight(mode="iod" / "iod_shuffle").
// All global offsets are byte offsets relative to the packed buffer. The
// caller must separately establish the physical page phase for locality.
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define OPUS_IOD_HD __attribute__((host, device, always_inline))
#else
#define OPUS_IOD_HD
#endif

namespace opus::iod {
using u64 = unsigned long long;
inline constexpr unsigned kSlotBytes = 16 * 1024;
inline constexpr unsigned kUnitN = 128;
inline constexpr unsigned kUnitRowBytes = 128;
inline constexpr unsigned kStripeN = 512;

// Plain traits retain the original path. Wrapping the traits selects packed
// B. Phase = -1 keeps the stock grid order; 0..7 permute complete octets of
// N clusters. Phase is uniform across the entire launch, never per-WG.
template<class Base, int Phase = -1>
struct WithIodB : Base {
    static_assert(Phase >= -1 && Phase < 8, "expected -1 (linear) or a launch phase 0..7");
};

template<class T> struct Config {
    static constexpr bool kIodB = false;
    static constexpr int kPhase = -1;
};
template<class Base, int Phase> struct Config<WithIodB<Base, Phase>> {
    static constexpr bool kIodB = true;
    static constexpr int kPhase = Phase;
};

// The first WS reader consumes two whole 128x64 BF16 units per K step.
// Reject an empty last split: the stock reducer expects all partials.
OPUS_IOD_HD constexpr bool valid_ws_shape(int m, int n, int k, int split) {
    if (m <= 0 || n <= 0 || n % 1024 || k <= 0 || k % 128 || split <= 0) return false;
    const int steps = k / 128;
    const int per = 1 + (steps - 1) / split;
    return u64(split - 1) * per < u64(steps);
}

// One cluster spans one 512-column stripe. This permutation is bijective
// for each M tile and split, even for a final incomplete group of eight.
// The chosen phase affects placement only; it cannot guarantee a local AID.
OPUS_IOD_HD constexpr unsigned remap_cluster(unsigned c, unsigned count, unsigned phase) {
    const unsigned base = c & ~7u;
    if (count - base < 8) return c;
    const unsigned x = (c + phase) & 7u;
    return base | ((x & 3u) << 1) | (x >> 2);
}

// nt, kt are zero-based 128-row / 128-byte *storage* coordinates.
// KT counts storage units along the entire K axis, including all splits.
OPUS_IOD_HD constexpr u64 local_index(unsigned nt, unsigned kt, unsigned KT) {
    return (u64(nt / 8) * 4 + nt % 4) * KT + kt;
}

OPUS_IOD_HD constexpr u64 slot(unsigned nt, u64 pair) {
    // Bit 14 selects a slot within the pair. Offset bits 17,20,23,26
    // are pair bits 2,5,8,11. Solve for bit 14 for the desired stripe.
    const unsigned home = (nt / 4) & 1u;
    const u64 side = (home ^ (pair >> 2) ^ (pair >> 5) ^ (pair >> 8) ^ (pair >> 11)) & 1;
    return 2 * pair + side;
}

OPUS_IOD_HD constexpr u64 b_offset(unsigned nt, unsigned kt, unsigned KT) {
    return slot(nt, local_index(nt, kt, KT)) * kSlotBytes;
}

// MX 1x32 E8M0: base of one scale unit, not its intra-unit shuffle.
// The BF16 WS pipeline below does not consume scales.
template<unsigned Bits>
OPUS_IOD_HD constexpr u64 scale_offset(unsigned nt, unsigned kt, unsigned KT) {
    static_assert(Bits == 4 || Bits == 8, "MXFP4 / MXFP8 only");
    constexpr unsigned bytes = kUnitN * (kUnitRowBytes * 8 / Bits / 32);
    constexpr unsigned per_slot = kSlotBytes / bytes;
    const u64 q = local_index(nt, kt, KT);
    return slot(nt, q / per_slot) * kSlotBytes + q % per_slot * bytes;
}

// Each 128x64 BF16 transfer folds adjacent logical N rows into the two
// halves of one padded 128-element LDS row. Only change the B read layout,
// preserving the real WMMA shape, kGrpKB, kReptB and kExpN from T.
template<class T> struct PairedBRows : T {
    static_assert(T::kWmmaN == 16 && T::kKHalfElems == 64 && T::kBlockN == 128);
    static constexpr int kWmmaN = T::kWmmaN / 2;
};

// Returns an offset in BF16 elements, not bytes, within one ring slot.
// The remaining N row and K group coordinates come from lane_id / 2.
OPUS_IOD_HD constexpr int bf16_lds_base(int lane_id, int half, int pitch) {
    return half * 64 * pitch + (lane_id & 1) * 64;
}
} // namespace opus::iod
#undef OPUS_IOD_HD
