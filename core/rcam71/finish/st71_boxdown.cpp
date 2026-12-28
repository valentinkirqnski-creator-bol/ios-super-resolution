// Stage BoxDownsample: RCam 7.1.015 the 7.1 library, Halide pipeline at 0x11a2e94.
//
// the reference's signature, as the pipeline reads it (x0 is the user context):
//   x1  input_y    halide_buffer_t  i16 [H][W]       constraints W % 128 == 0, H % 16 == 0
//   x2  input_uv_  halide_buffer_t  i16 [2][H][W]    channel dimension min must be 1 (channels 1, 2)
//   x3  log2 of the downsampling factor F = 1 << k (int)
//   x4  output     halide_buffer_t  i16 [3][OH][OW]  Y, U, V; any extent
// ProcessRaw passes x3 = 2 in the b12tr run.
//
// Per plane, separable box sum with rounding after each pass:
//   vertical:   c(i, x) = int16((sum_{r=0}^{F-1} p(clamp(F i + r, 0, H - 1), x) + F / 2) >> k)
//   horizontal: out(i, j) = int16((sum_{s=0}^{F-1} c(i, clamp(F j + s, 0, W - 2)) + F / 2) >> k)
// the reference clamps columns to W - 2, not W - 1: its x bound is (n << 7) - 2, so the last input column is never read.
// Checked against the emulator for k = 0..16.
#include "f71_common.h"
#include "st71_stages.h"

namespace f71 {
using namespace fc;

namespace {
void box_plane(const int16_t* a, int W, int H, int k, int16_t* out, int OW, int OH) {
    const int64_t F = (int64_t)1 << k, rnd = F / 2;
    std::vector<int16_t> col((size_t)W);
    for (int i = 0; i < OH; ++i) {
        for (int x = 0; x < W; ++x) {
            int64_t s = 0;
            for (int64_t r = 0; r < F; ++r) {
                const int64_t yy = std::min<int64_t>(std::max<int64_t>(F * i + r, 0), H - 1);
                s += a[(size_t)yy * W + x];
            }
            col[x] = wrap16((s + rnd) >> k);
        }
        for (int j = 0; j < OW; ++j) {
            int64_t s = 0;
            for (int64_t r = 0; r < F; ++r) s += col[(size_t)std::min<int64_t>(std::max<int64_t>(F * j + r, 0), W - 2)];
            out[(size_t)i * OW + j] = wrap16((s + rnd) >> k);
        }
    }
}
}  // namespace

int box_downsample(const int16_t* y, const int16_t* uv, int W, int H, int log2_factor, int16_t* out, int OW,
                   int OH) {
    if (W < 2 || H < 1 || OW < 1 || OH < 1 || log2_factor < 0 || log2_factor > 16) return -1;
    if (W % 128 != 0 || H % 16 != 0) return -8;
    const size_t ip = (size_t)W * H, op = (size_t)OW * OH;
    box_plane(y, W, H, log2_factor, out, OW, OH);
    box_plane(uv, W, H, log2_factor, out + op, OW, OH);
    box_plane(uv + ip, W, H, log2_factor, out + 2 * op, OW, OH);
    return 0;
}

}  // namespace f71
