// FRONT stages: ApplyColorMatrix (YUV -> RGB) and ApplyGainMapAndCcm (RCam 8.4 equivalents, our own code).
#include "f84_front.h"
#include "f84_front_common.h"

namespace f84 {

using namespace fr;

int g_front_variant = 0;

// out[c] = clamp(round_even(m(0,c)*in0 + m(1,c)*in1 + m(2,c)*in2), -32768, 32767), then clamped to [lo[c], hi[c]].
// matrix buffer m[k*3 + c] = weight of input channel k for output channel c.
void apply_color_matrix(const int16_t* in, int W, int H, const float* m, const int16_t* lo, const int16_t* hi,
                        int16_t* out) {
    const size_t n = (size_t)W * H;
    for (size_t i = 0; i < n; ++i) {
        const float a = (float)in[i], b = (float)in[n + i], c2 = (float)in[2 * n + i];
        int16_t r[3];
        for (int c = 0; c < 3; ++c) {
            // strict float: separate multiplies, summed in channel order
            const float acc = (m[0 * 3 + c] * a + m[1 * 3 + c] * b) + m[2 * 3 + c] * c2;
            float rr = rne(acc);
            rr = a_fmax(a_fmin(rr, 32767.0f), -32768.0f);
            int v = fcvtzs(rr);
            v = std::min(v, (int)hi[c]);
            v = std::max(v, (int)lo[c]);
            r[c] = (int16_t)v;
        }
        for (int c = 0; c < 3; ++c) out[c * n + i] = r[c];
    }
}

}  // namespace f84
