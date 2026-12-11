// FRONT stage: ApplyGainMapAndCcm (RCam 8.4 ApplyGainMapAndCcmHalide equivalent, our own code), strict float.
//
// per pixel, channels A, B, C = planes 0, 1, 2 of the input (RGB in the RgbRawToYuv "knee" domain):
//   unknee: v <= 29490 ? v : (v - 29490) * 8 + 29490;   x = (v * 0.5) * (1 / white)
//   highlight recovery (t = min(min_channel_gain, 1)):
//     clamped channels c = clamp(x, 0, t); range = max - min of x; crange = cmax - cmin of c
//     ratio = (crange + 1e-5) / (range + 1e-5);  a = clamp(-(cC - (cA + cB) * 0.5) / (crange + 1e-5), 0, 1)
//     k = ratio * a * 0.8333;  mean = ((A + B) + C) / 3
//     A' = A*ratio + (1-ratio)*((A+B)/2*k + mean*(1-k)), B' likewise, C' = C*ratio + (1-ratio)*(C*k + mean*(1-k))
//   gain map (bilinear; x pass to a per-row float table, y pass lerp) per channel, then the 3x3 CCM (row order
//   sum k=0..2), clamped at 0
//   tone: v <= 0.45 ? v : 1 - (exp(-(t + t*(t*0.3))) * 0.55), t = (v - 0.45) * 1.8181818 (Halide-style exp)
//   s = scale * clamp(tone, 0, 1) (scale = precision_gain * white)
//   output: linear -> sat16(rint(s)); log-linear -> s <= 2 (code <= 256) ? rint(128 s) : 256*e + top 8 mantissa bits
#include "f84_front.h"
#include "f84_front_common.h"
#include "f84_par.h"

namespace f84 {

using namespace fr;

static inline float exp_poly(float q) {
    const float ln2 = bits2f(0x3f317218);
    const float k = std::floor(q / ln2);
    const float r = q - k * ln2;
    const float r2 = r * r;
    float p1 = r2 * bits2f(0x3c5757d6);
    p1 = p1 + bits2f(0x3e2cc9e4);
    p1 = r2 * p1;
    p1 = p1 + 1.0f;
    float p2 = r2 * bits2f(0x3d1647e3);
    p2 = p2 + bits2f(0x3effd95a);
    p2 = r2 * p2;
    p2 = p2 + 1.0f;
    float e = p2 + r * p1;
    int ki = fcvtzs(k);
    ki = std::min(ki, 128);
    ki = std::max(ki, -127);
    const float sc = bits2f((uint32_t)(ki * (1 << 23) + 0x3f800000));
    return e * sc;
}

static inline int16_t log_linear_code(float s) {
    // s >= 0 here (clamped); keeps the sign handling of the shipped code for completeness
    const float lin = rne(s * 128.0f);
    const uint32_t ab = f2bits(std::fabs(s));
    int32_t e = (int32_t)((ab >> 23) & 0xff) - 127;
    int32_t code = (int32_t)(((uint32_t)(e << 8)) | ((ab >> 15) & 0xffu));
    // sli: (e << 8) inserted above the low 8 bits of (ab >> 15); computed in 32 bits then saturated to 16
    code = (int32_t)(((uint32_t)e << 8) | ((ab >> 15) & 0xffu));
    int16_t c16 = sat16(code);
    int16_t sgn = s > 0.0f ? c16 : (int16_t)-c16;
    if (c16 > 256) return sgn;
    return (int16_t)fcvtzs(lin);
}

void apply_gain_map_and_ccm(const int16_t* in, int W, int H, const float* gain_map, int gw, int gh,
                            const float ccm[9], bool highlight_recovery, bool log_linear, int16_t* out, float white,
                            float rate_x, float rate_y, float min_channel_gain, float precision_gain) {
    (void)highlight_recovery;
    const size_t n = (size_t)W * H;
    const float inv = 1.0f / white;
    const float t = a_fmin(min_channel_gain, 1.0f);
    const float scale = precision_gain * white;
    // gain map x-upsampled rows (float)
    std::vector<float> xt((size_t)3 * gh * W);
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < gh; ++j)
            for (int x = 0; x < W; ++x) {
                const float fx = rate_x * (float)x;
                const int ix = fcvtzs(std::floor(fx));
                const int i0 = std::min(std::max(ix, 0), gw - 1), i1 = std::min(std::max(ix + 1, 0), gw - 1);
                const float w = fx - (float)ix;
                const float* row = gain_map + ((size_t)c * gh + j) * gw;
                xt[((size_t)c * gh + j) * W + x] = (1.0f - w) * row[i0] + w * row[i1];
            }
    parallel_rows(H, [&](int y) {
        const float fy = rate_y * (float)y;
        const int iy = fcvtzs(std::floor(fy));
        const float wy = fy - (float)iy;
        const float wy1 = 1.0f - wy;
        const int j0 = std::min(std::max(iy, 0), gh - 1), j1 = std::min(std::max(iy + 1, 0), gh - 1);
        for (int x = 0; x < W; ++x) {
            const size_t o = (size_t)y * W + x;
            float v[3];
            for (int c = 0; c < 3; ++c) {
                float u = (float)in[c * n + o];
                if (!(29490.0f >= u)) u = ((u + -29490.0f) * 8.0f) + 29490.0f;
                v[c] = inv * (u * 0.5f);
            }
            const float A = v[0], B = v[1], C = v[2];
            const float cA = a_fmax(a_fmin(A, t), 0.0f), cB = a_fmax(a_fmin(B, t), 0.0f),
                        cC = a_fmax(a_fmin(C, t), 0.0f);
            const float mx = a_fmax(A, a_fmax(B, C)), mn = a_fmin(A, a_fmin(B, C));
            const float cmx = a_fmax(cA, a_fmax(cB, cC)), cmn = a_fmin(cA, a_fmin(cB, cC));
            const float crange = (cmx - cmn) + bits2f(0x3727c5ac);
            const float range = (mx - mn) + bits2f(0x3727c5ac);
            const float ratio = crange / range;
            float a = (0.0f - (cC - (cA + cB) * 0.5f)) / crange;
            a = a_fmax(a_fmin(a, 1.0f), 0.0f);
            const float k = (ratio * a) * bits2f(0x3f555326);
            const float mean = ((A + B) + C) * bits2f(0x3eaaaaab);
            const float mk = mean * (1.0f - k);
            const float tab = ((A + B) * 0.5f) * k + mk;
            const float tc = C * k + mk;
            const float omr = 1.0f - ratio;
            float rgb[3];
            rgb[0] = A * ratio + omr * tab;
            rgb[1] = B * ratio + omr * tab;
            rgb[2] = C * ratio + omr * tc;
            for (int c = 0; c < 3; ++c) {
                const float g = wy1 * xt[((size_t)c * gh + j0) * W + x] + wy * xt[((size_t)c * gh + j1) * W + x];
                rgb[c] = rgb[c] * g;
            }
            for (int c = 0; c < 3; ++c) {
                float m = (rgb[0] * ccm[c * 3 + 0] + rgb[1] * ccm[c * 3 + 1]) + rgb[2] * ccm[c * 3 + 2];
                m = a_fmax(m, 0.0f);
                float tone = m;
                if (!(0.45f >= m)) {
                    const float tt = (m + -0.45f) * bits2f(0x3fe8ba2e);
                    const float q = 0.0f - (tt + tt * (tt * bits2f(0x3e99999a)));
                    tone = 1.0f - exp_poly(q) * bits2f(0x3f0ccccd);
                }
                tone = a_fmax(a_fmin(tone, 1.0f), 0.0f);
                const float s = scale * tone;
                int16_t r;
                if (log_linear) {
                    r = log_linear_code(s);
                } else {
                    float f = a_fmax(a_fmin(rne(s), 32767.0f), -32768.0f);
                    r = (int16_t)fcvtzs(f);
                }
                out[c * n + o] = r;
            }
        }
    });
}

}  // namespace f84
