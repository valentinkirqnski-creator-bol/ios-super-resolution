// FRONT stage: BoxDownsample (GCam 8.4 BoxDownsampleHalide equivalent, our own code).
// Output plane 0 from the Y plane, planes 1-2 from planes 1-2 of the YUV image. Output pixel (i, j) averages input
// rows/cols [F*i, F*i + F) (F = 2^k) with edge clamping; vertical sum first, rounded (s + F/2) >> k, then
// horizontal, same rounding. Columns are clamped to W - 2 (GCam's last usable input column, as in PrepForStrayLight):
// visible only when F * OW reaches the input width, i.e. an unpadded YUV image (width a multiple of 128, e.g. the
// 8064-wide full2x merge: output column OW - 1 then averages columns W - 4, W - 3, W - 2, W - 2).
#include "f84_front.h"
#include "f84_front_common.h"

namespace f84 {

static void box_plane(const int16_t* in, int W, int H, int k, int16_t* out, int OW, int OH) {
    const int F = 1 << k;
    std::vector<int32_t> col((size_t)F * OW);
    for (int i = 0; i < OH; ++i) {
        for (int x = 0; x < F * OW; ++x) {
            const int sx = std::min(std::max(x, 0), std::max(W - 2, 0));
            int32_t s = 0;
            for (int r = 0; r < F; ++r) {
                const int sy = std::min(std::max(F * i + r, 0), H - 1);
                s += in[(size_t)sy * W + sx];
            }
            col[x] = (s + F / 2) >> k;
        }
        for (int j = 0; j < OW; ++j) {
            int32_t s = 0;
            for (int r = 0; r < F; ++r) s += col[(size_t)F * j + r];
            out[(size_t)i * OW + j] = (int16_t)((s + F / 2) >> k);
        }
    }
}

void box_downsample(const int16_t* y, const int16_t* yuv, int W, int H, int log2f, int16_t* out, int OW, int OH) {
    const size_t on = (size_t)OW * OH, in_n = (size_t)W * H;
    box_plane(y, W, H, log2f, out, OW, OH);
    box_plane(yuv + in_n, W, H, log2f, out + on, OW, OH);
    box_plane(yuv + 2 * in_n, W, H, log2f, out + 2 * on, OW, OH);
}

}  // namespace f84
