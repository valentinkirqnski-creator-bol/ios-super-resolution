// Shared helpers of the low-frequency stages taken over unchanged from our RCam 6.3.017 replica (they are
// bit-identical in 7.1.015: ApplyColorMatrix, Apply3DLut, exposure fusion).
// Common helpers for our re-implementation of RCam 6.3.017's finishing pipeline.
// Arithmetic helpers reproduce AArch64 NEON / scalar FP semantics exactly (FMA where the
// shipped code fuses, saturating narrows, round-toward-zero conversions, etc.).
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

namespace f71lf {

// planar image, Halide layout: x fastest, then y, then channel
template <typename T>
struct Plane3 {
    int w = 0, h = 0, c = 0;
    std::vector<T> d;
    Plane3() {}
    Plane3(int w_, int h_, int c_) : w(w_), h(h_), c(c_), d((size_t)w_ * h_ * c_) {}
    T& at(int x, int y, int ch) { return d[((size_t)ch * h + y) * w + x]; }
    const T& at(int x, int y, int ch) const { return d[((size_t)ch * h + y) * w + x]; }
    T* plane(int ch) { return d.data() + (size_t)ch * w * h; }
    const T* plane(int ch) const { return d.data() + (size_t)ch * w * h; }
};

static inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// AArch64 fcvtzs (float -> int32, round toward zero, saturating, NaN -> 0)
static inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
// AArch64 fmin / fmax (NaN-propagating; -0 < +0)
static inline float a_fmin(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
static inline float a_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
static inline float fma_(float a, float b, float c) { return std::fmaf(a, b, c); }  // a*b+c, one rounding

// Halide's fast natural log as compiled in librcam (polynomial on the reduced mantissa), scalar version.
// x <= 0 -> the mantissa path uses 1.0; result NaN for x < 0, -inf for x == 0.
float halide_fast_log(float x);

static inline int16_t sat16(int32_t v) { return (int16_t)std::min(32767, std::max(-32768, v)); }
static inline uint16_t satu16(int64_t v) { return (uint16_t)std::min<int64_t>(65535, std::max<int64_t>(0, v)); }
static inline uint8_t satu8(int32_t v) { return (uint8_t)std::min(255, std::max(0, v)); }


}  // namespace f71lf
