// preproc.cpp - see preproc.h. VENDORED from git f2b29a7 core/gcam63/sabre/cpu/preproc.cpp: mean_signal_level and
// estimate_snr unchanged except LIB.f32(0x170700) -> consts::kMissingSignalLevel (the value read from the library).
#include "preproc.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "../sabre63_consts.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre63 {

float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white) {
    (void)H;
    const int x0 = rect[0], w = rect[1] - rect[0], y0 = rect[2], h = rect[3] - rect[2];
    // central window: [x0 + w/8, x0 + 7w/8) rounded down to multiples of 4, rows to multiples of 2
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
    // column phase of the sampled green: 1 for RGGB / BGGR, 0 for GRBG / GBRG (green on row 0)
    const int phase = (bayer == 1 || bayer == 2) ? 1 : 0;
    const float blk = black[phase];
    const int wl = white < 0x400 ? 0x3ff : white;
    int shift = 0;
    if (wl > 0x7ff) { int t = (wl >> 10) - 1; do { t >>= 1; ++shift; } while (t != 0); }
    std::vector<long long> hist(0x800, 0);
    const int tasks = rows >> 3;
    for (int i = 0; i < tasks; ++i) {
        const uint16_t *row = raw + (size_t)(ys + i * 8) * W + xs;
        for (int x = phase; x < cols; x += 2) {
            int v = row[x];
            if (v > 0x3ff) v = ((v - 0x400) >> shift) + 0x400;
            if (v < 0x800) hist[v]++;   // values above the white level are outside the histogram (undefined in GCam)
        }
    }
    const int n = tasks * (cols >> 1);
    long long s = 0;
    for (int b = 0; b < 0x800; ++b) s += hist[b] * (long long)b;
    double m = (double)s / (double)n;
    double r = (m - (double)blk) / (double)((float)white - blk);
    if (r < 0.0) r = 0.0;      // fmax(r, 0): a NaN (no sampled rows) propagates
    if (std::isnan(r)) { const uint32_t qn = 0x7fc00000u; float f; std::memcpy(&f, &qn, 4); return f; }   // AArch64 default NaN
    return (float)r;
}

float estimate_snr(float msl, const float S[4], const float O[4], int bayer) {
    int a = 1, b = 2;                    // green CFA sites (row-major 2x2) per GCam bayer enum
    if (bayer == 3 || bayer == 4) { a = 0; b = 3; }
    const float scale = (S[a] + S[b]) * 0.5f, offset = (O[a] + O[b]) * 0.5f;
    float s = msl;
    if (s < 0.0f) s = consts::kMissingSignalLevel;   // missing mean signal level, no unapplied gain (LIB 0x170700)
    const float var = offset + scale * s;
    return s / std::sqrt(var);
}

}  // namespace sabre63
