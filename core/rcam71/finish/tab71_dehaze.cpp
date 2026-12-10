// Dehaze of RCam 7.1.015 (0x1184ed4, googlex/rcam/finish_raw/finish_raw/dehaze.cc) and the global tone curve
// application (0x1184cc4), in place on 12-bit planar int16 RGB (3, H, W).  Our own C++17.
//
// Same algorithm as 6.3.017 (the 6.3 replica's st_dehaze.cpp), with the 7.1 constant addresses:
// 1. histogram of R+G+B clamped to [0, 511], cumulated; dark level = first bin whose cumulative count exceeds
//    fcvtzs(total * 0.001), divided by 3 (fdiv) and clamped to [0, 288] (0 if none);
// 2. haze amount a = clamp((haze - 2350) / 5500, 0, 1);
// 3. gain table over the mean (R+G+B+1)/3 in [0, 4095]: zero below x0, k(i - x0)^2 up to the knee p, then linear
//    to 4095 at 4095, divided by max(i, 1); p = s((a 0.01465) 4095 + 1.6 dark), x0 = min(0.8 s dark, p - 0.001),
//    s = 0.75 strength;
// 4. every channel multiplied by the gain of its pixel and rounded (lroundf).
#include "tab71_args.h"
#include "f71_lib.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace f71 {
namespace tab {

namespace {
float lf(const Lib& lib, uint64_t a) { return lib.at<float>(a); }
int32_t sat_i32(double v) {
    if (std::isnan(v)) return 0;
    if (v >= 2147483647.0) return INT32_MAX;
    if (v <= -2147483648.0) return INT32_MIN;
    return (int32_t)v;
}
float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
}  // namespace

void dehaze(const Lib& lib, int16_t* img, int W, int H, float strength, float haze) {
    if (!(strength > 0.0f)) return;
    const size_t n = (size_t)W * H;
    int32_t hist[512] = {0};
    for (size_t p = 0; p < n; ++p) {
        int s = (int)img[p] + img[n + p] + img[2 * n + p];
        s = std::min(s, 511);
        s = std::max(s, 0);
        hist[s]++;
    }
    for (int i = 1; i < 512; ++i) hist[i] += hist[i - 1];
    const float c_off = lf(lib, 0x2531ec), c_div = lf(lib, 0x253638), c_frac = lf(lib, 0x2537f4),
                c_dmax = lf(lib, 0x2537fc), c_k1 = lf(lib, 0x2532f4), c_k2 = lf(lib, 0x253498),
                c_k3 = lf(lib, 0x253788), c_wh = lf(lib, 0x253270), c_eps = lf(lib, 0x253160);
    float a = fminnm((haze + c_off) / c_div, 1.0f);
    if (a <= 0.0f) a = 0.0f;
    const int thr = sat_i32((double)((float)hist[511] * c_frac));
    float dark = 0.0f;
    for (int i = 0; i < 512; ++i)
        if (hist[i] > thr) {
            dark = fminnm((float)i / 3.0f, c_dmax);
            if (dark <= 0.0f) dark = 0.0f;
            break;
        }
    const float s = strength * 0.75f;
    const float base = (1.0f - s) * 0.0f;
    const float p = base + s * ((a * c_k3) * c_wh + dark * c_k2);
    const float q = base + s * (dark * c_k1);
    const float t = p + c_eps;
    const float x0 = (t < q) ? t : q;
    const float d = p - x0, r = c_wh - p;
    const float k = c_wh / (d * d + r * (d + d));
    const float kd2 = d * (d * k);
    const float m = (c_wh - kd2) / r;
    std::vector<float> gain(4096);
    for (int i = 0; i < 4096; ++i) {
        const float fi = (float)i;
        float v;
        if (fi < x0) v = 0.0f;
        else if (fi < p) v = (fi - x0) * (k * (fi - x0));
        else v = kd2 + m * (fi - p);
        gain[i] = (1.0f / (fi < 1.0f ? 1.0f : fi)) * v;
    }
    for (size_t px = 0; px < n; ++px) {
        const int32_t s3 = (int32_t)img[px] + img[n + px] + img[2 * n + px] + 1;
        int idx = s3 / 3;
        idx = std::max(std::min(idx, 4095), 0);
        const float g = gain[idx];
        for (int c = 0; c < 3; ++c) {
            const float v = g * (float)img[c * n + px];
            img[c * n + px] = (int16_t)std::lround(v);
        }
    }
}

void global_curve(int16_t* img, size_t n, const uint16_t* lut) {
    for (size_t i = 0; i < n; ++i) img[i] = (int16_t)lut[(uint16_t)img[i]];
}

}  // namespace tab
}  // namespace f71
