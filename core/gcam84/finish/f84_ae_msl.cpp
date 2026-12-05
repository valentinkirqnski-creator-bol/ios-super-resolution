// MeasureMeanSignalLevelNormalized (GCam 8.4 image_proc/measure_mean_signal_level.cc, 0x2b82dd8), our
// re-implementation. The oracle harness stores its result at FrameMetadata+0x1c before FinishImage
// (FinishRawParams+0x2fc).
//
// Method (measured / read from the shipped code):
//   * central region of the raw rect: x in [x0 + w/8, x0 + 7w/8) rounded down to a multiple of 4,
//     y in [y0 + h/8, y0 + 7h/8) rounded down to even (C integer division);
//   * every 8th row from the region's first row, the green samples of that (even) row: column offset 1 for
//     RGGB / BGGR, 0 for GRBG / GBRG, step 2;
//   * 2048-bin histogram: v < 1024 -> v, else 1024 + ((v - 1024) >> s), s = bit length of ((white - 1024) >> 10)
//     (0 when white <= 2047); a compressed bin represents 1024 + (2^s >> 1) + ((bin - 1024) << s);
//   * mean = sum_bins (double)((float)sqrt(max(value - black_g, 0)) * (float)count) / (double)N, N = samples;
//     result = (float)(mean^2 / (double)((float)white - black_g)), black_g = black level of the sampled channel index.
#include "f84_ae.h"

#include <cmath>
#include <vector>

namespace f84 {

static int cdiv8(int v) { return v / 8; }   // C++ division truncates toward zero, as GCam's (v + 7 if negative) >> 3

float measure_mean_signal_level(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int bayer,
                                const float black_levels[4], int white_level) {
    const int x0 = 0, x1 = w, y0 = 0, y1 = h;
    const int xs = (x0 + cdiv8(x1 - x0)) & ~3;
    const int xe = (x0 + cdiv8((x1 - x0) * 7)) & ~3;
    const int count = xe - xs;
    if (count <= 0) return 0.0f;
    const int ys = (y0 + cdiv8(y1 - y0)) & ~1;
    const int ye = (y0 + cdiv8((y1 - y0) * 7)) & ~1;
    if (ye - ys <= 0) return 0.0f;
    const unsigned nrows = (unsigned)(ye - ys) >> 3;
    const int ch = (bayer == 1 || bayer == 2) ? 1 : 0;   // GCam's per-pattern table (library 0x36c5d0) = {1,1,0,0}
    const float black = black_levels[ch];
    int shift = 0;
    if (white_level >= 0x400 && (unsigned)(white_level - 1) > 0x7fe) {
        int t = (white_level - 0x400) >> 10;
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
    const int half = (1 << shift) >> 1;
    double acc = 0.0;
    for (int k = 0; k < 2048; ++k) {
        const int val = k < 0x400 ? k : half + 0x400 + ((k - 0x400) << shift);
        float d = (float)val - black;
        if (!(d > 0.0f)) d = 0.0f;
        acc += (double)(std::sqrt(d) * (float)hist[k]);
    }
    const int n = (count / 2) * (int)nrows;
    const double m = acc / (double)n;
    return (float)((m * m) / (double)((float)white_level - black));
}

}  // namespace f84
