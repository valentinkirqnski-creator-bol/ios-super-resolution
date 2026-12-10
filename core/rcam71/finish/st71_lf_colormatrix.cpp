// Stage: 3x3 colour matrix on int16 planar images (RCam ApplyColorMatrixHalide equivalent).
// out[c] = clamp(round_even(fma(M(c,2), in2, fma(M(c,0), in0, in1*M(c,1)))), -32768, 32767), then clamped to
// [lo[c], hi[c]].  Products accumulate in float with fused multiply-adds, in channel order 1, 0, 2.
// Matrix buffer: m[k*3 + c] = weight of input channel k for output channel c.
#include "st71_lf_common.h"
#include "st71_lf.h"

namespace f71lf {

void apply_color_matrix(const int16_t* in, int W, int H, const float* m, const int16_t* lo, const int16_t* hi,
                        int16_t* out) {
    const size_t n = (size_t)W * H;
    for (size_t i = 0; i < n; ++i) {
        float a = (float)in[i], b = (float)in[n + i], c2 = (float)in[2 * n + i];
        for (int c = 0; c < 3; ++c) {
            float acc = m[1 * 3 + c] * b;
            acc = fma_(m[0 * 3 + c], a, acc);
            acc = fma_(m[2 * 3 + c], c2, acc);
            float r = std::nearbyint(acc);
            r = a_fmax(a_fmin(r, 32767.0f), -32768.0f);
            int v = fcvtzs(r);
            v = std::min(v, (int)hi[c]);
            v = std::max(v, (int)lo[c]);
            out[c * n + i] = (int16_t)v;
        }
    }
}

}  // namespace f71lf
