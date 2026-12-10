// MeasureMeanSignalLevelNormalized (RCam 7.1.015 image_proc/measure_mean_signal_level.cc, 0x18aea5c), our
// re-implementation (ported from our 8.4 replica; 7.1's code has the same arithmetic, the per-row work is split into
// thread-pool tasks whose histogram sums are order-independent integers).  The oracle harness stores the result
// at FrameMetadata+0x1c before FinishImage (FinishRawParams+0x2e4), where it feeds the SNR estimate.
//
//   * central region of the raw rect: x in [x0 + w/8, x0 + 7w/8) rounded down to a multiple of 4,
//     y in [y0 + h/8, y0 + 7h/8) rounded down to even (C integer division);
//   * every 8th row from the region's first row, the samples of the green position of that (even) row: column
//     offset c = table[bayer - 1] (library table at 0x17e6a0, read at run time), step 2; black level index c;
//   * 2048-bin histogram: v < 1024 -> v, else 1024 + ((v - 1024) >> s), s = bit length of ((max(white, 1023) >> 10) - 1)
//     (0 when white < 2048); a compressed bin represents 1024 + (2^s >> 1) + ((bin - 1024) << s);
//   * mean = sum_bins (double)((float)sqrt(max(value - black, 0)) * (float)count) / (double)N, N = (count / 2) * rows;
//     result = (float)(mean^2 / (double)((float)white - black)).
#include "f71_finish.h"

#include <cmath>
#include <vector>

namespace f71 {

bool msl_channel_table(const Lib& lib, int table[4], std::string& err) {
    const uint64_t A = 0x18aeb18, B = 0x18aeb1c;
    const uint32_t a = lib.insn(A), b = lib.insn(B);
    if ((a & 0x9f00001fu) != 0x9000000au || (b & 0xffc003ffu) != 0x9100014au) {
        err = "MSL: unexpected code at 0x18aeb18 (adrp/add x10)";
        return false;
    }
    const uint64_t t = lib.adrp_target(A, B);
    for (int i = 0; i < 4; ++i) {
        table[i] = lib.at<int32_t>(t + 4 * i);
        if (table[i] < 0 || table[i] > 3) { err = "MSL: channel table out of range"; return false; }
    }
    return true;
}

float measure_mean_signal_level(const int table[4], const uint16_t* raw, int w, int h, ptrdiff_t row_stride,
                                int bayer, const float black_levels[4], int white_level) {
    const int x0 = 0, x1 = w, y0 = 0, y1 = h;
    auto cdiv8 = [](int v) { return v / 8; };
    const int xs = (x0 + cdiv8(x1 - x0)) & ~3;
    const int xe = (x0 + cdiv8((x1 - x0) * 7)) & ~3;
    const int count = xe - xs;
    if (count <= 0) return 0.0f;
    const int ys = (y0 + cdiv8(y1 - y0)) & ~1;
    const int ye = (y0 + cdiv8((y1 - y0) * 7)) & ~1;
    if (ye - ys <= 0) return 0.0f;
    if (bayer < 1 || bayer > 4) return 0.0f;
    const unsigned nrows = (unsigned)(ye - ys) >> 3;
    const int ch = table[bayer - 1];
    const float black = black_levels[ch];
    int shift = 0;
    const int wl = white_level > 0x3ff ? white_level : 0x3ff;
    if (wl >= 0x800) {
        int t = (wl >> 10) - 1;
        do { t >>= 1; ++shift; } while (t != 0);
    }
    std::vector<int> hist(2048, 0);
    for (unsigned i = 0; i < nrows; ++i) {
        const uint16_t* row = raw + (ptrdiff_t)(ys + 8 * (int)i) * row_stride + xs;
        for (int j = ch; j < count; j += 2) {
            const int v = row[j];
            const int b = v <= 0x3ff ? v : ((v - 0x400) >> shift) + 0x400;
            if (b < 2048) hist[b]++;
        }
    }
    int p2 = 1 << shift;
    const int half = (p2 + (p2 < 0 ? 1 : 0)) >> 1;
    double acc = 0.0;
    for (int k = 0; k < 2048; ++k) {
        const int val = k < 0x400 ? k : half + 0x400 + ((k - 0x400) << shift);
        float d = (float)val - black;
        if (!(d > 0.0f)) d = 0.0f;
        acc += (double)(std::sqrt(d) * (float)hist[k]);
    }
    const int n = (int)((unsigned)count >> 1) * (int)nrows;
    const double m = acc / (double)n;
    return (float)((m * m) / (double)((float)white_level - black));
}

}  // namespace f71
