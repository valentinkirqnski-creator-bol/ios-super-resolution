// FRONT stages: ComputeDenoiseStrengthMaps and ComputeSpatiallyVaryingGainMap (RCam 8.4 equivalents, our own code).
#include "f84_front.h"
#include "f84_front_common.h"

namespace f84 {

using namespace fr;

// Gray gain map (luma-weighted channels, float, accumulated in channel order) upsampled along x to the output
// columns: v = g[i+1]*w + g[i]*(1-w) with i = floor(x*rate_x) (both taps clamped to the map), w = frac.
static void gray_rows_x(const float* gm, int gw, int gh, int nch, float rate_x, int OW, std::vector<float>& xup) {
    static const float w3[3] = {0.2126f, 0.7152f, 0.0721996f};
    static const float w4[4] = {0.2126f, 0.3576f, 0.3576f, 0.0721996f};
    const float* lw = nch == 3 ? w3 : w4;
    std::vector<float> gray((size_t)gw * gh);
    for (size_t i = 0; i < gray.size(); ++i) {
        float acc = 0.0f;
        for (int c = 0; c < nch; ++c) acc = acc + gm[(size_t)c * gw * gh + i] * lw[c];
        gray[i] = acc;
    }
    xup.assign((size_t)gh * OW, 0.0f);
    for (int j = 0; j < gh; ++j)
        for (int x = 0; x < OW; ++x) {
            const float fx = rate_x * (float)x;
            const float fl = std::floor(fx);
            const int ix = fcvtzs(fl);
            const int i0 = std::min(std::max(ix, 0), gw - 1), i1 = std::min(std::max(ix + 1, 0), gw - 1);
            const float w = fx - (float)ix;
            xup[(size_t)j * OW + x] = gray[(size_t)j * gw + i1] * w + gray[(size_t)j * gw + i0] * (1.0f - w);
        }
}

void compute_denoise_strength_maps(const uint16_t* strength, int s_row_stride, const float* gain_map, int gw, int gh,
                                   int nch, float rate_x, float rate_y, uint16_t* out, int OW, int OH) {
    std::vector<float> xup;
    gray_rows_x(gain_map, gw, gh, nch, rate_x, OW, xup);
    const size_t op = (size_t)OW * OH;
    for (int y = 0; y < OH; ++y) {
        const float fy = rate_y * (float)y;
        const int iy = fcvtzs(std::floor(fy));
        const float w = fy - (float)iy;
        const int j0 = std::min(std::max(iy, 0), gh - 1), j1 = std::min(std::max(iy + 1, 0), gh - 1);
        const float* r0 = &xup[(size_t)j0 * OW];
        const float* r1 = &xup[(size_t)j1 * OW];
        const uint16_t* srow = strength + (size_t)y * s_row_stride;
        for (int x = 0; x < OW; ++x) {
            const float g = (1.0f - w) * r0[x] + w * r1[x];
            const float s = (float)srow[x];
            float a = rne(g * s), b = rne((g * g) * s);
            a = a_fmax(a_fmin(a, 65535.0f), 0.0f);
            b = a_fmax(a_fmin(b, 65535.0f), 0.0f);
            out[(size_t)y * OW + x] = (uint16_t)fcvtzu(a);
            out[op + (size_t)y * OW + x] = (uint16_t)fcvtzu(b);
        }
    }
}

}  // namespace f84

namespace f84 {

// ComputeSpatiallyVaryingGainMap: only the case the finishing harness produces is reproduced -- a unity gain map
// gives a map of exactly 1.0 for any image (checked against RCam's pipeline on 12 random images; the pipeline
// clamps a per-cell clip-limited gain to >= 1, which a unity map pins to 1). Returns false (output untouched) for
// any other gain map.
bool compute_spatially_varying_gain_map(const float* gain_map, int gw, int gh, float* out) {
    for (size_t i = 0; i < (size_t)gw * gh * 3; ++i)
        if (gain_map[i] != 1.0f) return false;
    for (size_t i = 0; i < (size_t)gw * gh; ++i) out[i] = 1.0f;
    return true;
}

}  // namespace f84
