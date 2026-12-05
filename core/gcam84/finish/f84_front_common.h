// GCam 8.4.167 finishing reproduction, FRONT stages: shared arithmetic helpers that reproduce AArch64 scalar / NEON
// semantics exactly (round-toward-zero conversions, NaN-propagating min/max, saturating narrows, fused multiply-add).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace f84 {
namespace fr {

static inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// fcvtzs (float -> int32, toward zero, saturating, NaN -> 0)
static inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
static inline uint32_t fcvtzu(float f) {
    if (std::isnan(f) || f <= 0.0f) return 0;
    if (f >= 4294967296.0f) return UINT32_MAX;
    return (uint32_t)f;
}
// fmin / fmax (NaN-propagating; -0 < +0)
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
static inline float fma_(float a, float b, float c) { return std::fmaf(a, b, c); }
static inline float rne(float x) { return std::nearbyint(x); }   // frintn (default rounding mode = to nearest even)

static inline int16_t sat16(int32_t v) { return (int16_t)std::min(32767, std::max(-32768, v)); }
static inline int16_t sat16l(int64_t v) { return (int16_t)std::min<int64_t>(32767, std::max<int64_t>(-32768, v)); }
static inline uint16_t satu16(int64_t v) { return (uint16_t)std::min<int64_t>(65535, std::max<int64_t>(0, v)); }

// Halide's fast natural log (polynomial on the reduced mantissa), scalar
float halide_fast_log(float x);
// Halide's fast exp (polynomial, 2^k scaling)
float halide_fast_exp(float x);

}  // namespace fr
}  // namespace f84
