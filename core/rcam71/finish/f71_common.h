// Shared helpers for the front finishing stages of our RCam 7.1.015 reproduction
// (RgbRawToYuv, LumaDenoise, BoxDownsample, ChromaDenoise).
// Copied from the RCam 6.3 replica's gf_common / gf_grid and extended.  Every helper restates AArch64 scalar /
// NEON behaviour exactly.  Build with -ffp-contract=off -fno-fast-math: fused multiply-adds are spelt std::fmaf.
//
// The helpers live in the nested namespace f71::fc.  The back-end stages (another set of files in this
// directory) define helpers of the same names directly in namespace f71, and nesting keeps both sets linkable
// into one binary.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace f71 {
namespace fc {

static inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// fcvtzs: float -> int32, toward zero, saturating, NaN -> 0
static inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
// fcvtzu: float -> uint32, toward zero, saturating, NaN -> 0
static inline uint32_t fcvtzu(float f) {
    if (std::isnan(f) || f <= 0.0f) return 0;
    if (f >= 4294967296.0f) return UINT32_MAX;
    return (uint32_t)f;
}
// fmin / fmax: NaN-propagating, -0 < +0
static inline float a_fmin(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
static inline float a_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
static inline float fma_(float a, float b, float c) { return std::fmaf(a, b, c); }   // a*b + c, one rounding
static inline float frinti(float v) { return std::nearbyintf(v); }                   // round half to even

// "rint, then saturate to int32" as the reference spells it:
//   fcmp r, 2^31 ; v = fcvtzs(fmax(r, -2^31)) ; csel v, INT32_MAX, lt
// fcmp with NaN is unordered, and "lt" is true for unordered, so NaN gives fcvtzs(NaN) = 0.
static inline int32_t sat32_rounded(float r) {
    if (std::isnan(r)) return 0;
    if (!(r < 2147483648.0f)) return INT32_MAX;
    return fcvtzs(a_fmax(r, -2147483648.0f));
}
// fmin(v, 32767), fmax(-32768), fcvtzs; NaN -> 0
static inline int32_t sat16_float(float v) { return fcvtzs(a_fmax(a_fmin(v, 32767.0f), -32768.0f)); }

// Halide's fast natural log as compiled into the 7.1 library (polynomial on the reduced mantissa).
// x <= 0 uses mantissa 1.0; the result is NaN for x < 0 and -inf for x == 0.
float halide_fast_log(float x);

static inline int16_t sat16(int64_t v) { return (int16_t)std::min<int64_t>(32767, std::max<int64_t>(-32768, v)); }
static inline int32_t sat32(int64_t v) {
    return (int32_t)std::min<int64_t>(INT32_MAX, std::max<int64_t>(INT32_MIN, v));
}
static inline int16_t wrap16(int64_t v) { return (int16_t)(uint16_t)(uint64_t)v; }      // xtn / shrn truncation
static inline int32_t wrap32(int64_t v) { return (int32_t)(uint32_t)(uint64_t)v; }
static inline int16_t rhadd(int16_t a, int16_t b) { return (int16_t)(((int32_t)a + b + 1) >> 1); }  // srhadd
static inline int16_t sqadd16(int16_t a, int16_t b) { return sat16((int32_t)a + b); }
static inline int16_t sqsub16(int16_t a, int16_t b) { return sat16((int32_t)a - b); }

// An int16 image on an explicit coordinate window [x0, x0+w) x [y0, y0+h).  Only a pipeline input is clamped
// at its border.  Every intermediate is a Halide Func on an infinite domain, evaluated wherever the next stage
// needs it.
struct Grid {
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<int16_t> d;
    Grid() {}
    Grid(int x0_, int y0_, int w_, int h_) : x0(x0_), y0(y0_), w(w_), h(h_), d((size_t)w_ * h_) {}
    int16_t& ref(int x, int y) { return d[(size_t)(y - y0) * w + (x - x0)]; }
    int16_t at(int x, int y) const { return d[(size_t)(y - y0) * w + (x - x0)]; }
    const int16_t* row(int y) const { return d.data() + (size_t)(y - y0) * w - x0; }   // index with absolute x
    int16_t* row(int y) { return d.data() + (size_t)(y - y0) * w - x0; }
};

// The input plane (W x H, row stride W) with edge clamp, materialised on a window.
static inline Grid clamp_window(const int16_t* in, int W, int H, int x0, int y0, int w, int h) {
    Grid g(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y) {
        const int16_t* src = in + (size_t)std::min(std::max(y, 0), H - 1) * W;
        int16_t* dst = g.row(y);
        for (int x = x0; x < x0 + w; ++x) dst[x] = src[std::min(std::max(x, 0), W - 1)];
    }
    return g;
}

}  // namespace fc
}  // namespace f71
