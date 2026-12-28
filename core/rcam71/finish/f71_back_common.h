// AArch64 scalar / NEON floating-point semantics used by the back-end finishing stages of our RCam 7.1.015
// reproduction (ApplyGainMapAndCcm, GuidedUpsampleTo8Bit).  All helpers are exact re-statements of the
// architectural behaviour (round-toward-zero / toward-minus-infinity saturating conversions, NaN-propagating
// fmin/fmax, frecpe estimate, ...).  Build with -ffp-contract=off: every fused multiply-add is spelt std::fmaf.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>

namespace f71 {

static inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// fcvtzs (float -> int32, toward zero, saturating, NaN -> 0)
static inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
// fcvtms (float -> int32, toward -inf, saturating, NaN -> 0)
static inline int32_t fcvtms(float f) {
    if (std::isnan(f)) return 0;
    return fcvtzs(std::floor(f));
}
// fmin / fmax: NaN-propagating (default-NaN), -0 < +0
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
static inline float frinti(float v) { return std::nearbyintf(v); }                   // round to nearest even
static inline float frintm(float v) { return std::floor(v); }

// frecpe (single precision reciprocal estimate, FPCR.FZ = 0, round-to-nearest)
static inline float a_frecpe(float x) {
    uint32_t u = f2bits(x);
    uint32_t sign = u & 0x80000000u;
    int exp = (u >> 23) & 0xff;
    uint32_t frac = u & 0x7fffff;
    if (exp == 0xff) {
        if (frac) return bits2f(u | 0x400000u);
        return bits2f(sign);
    }
    if (exp == 0 && frac == 0) return bits2f(sign | 0x7f800000u);
    uint64_t f52 = (uint64_t)frac << 29;
    if (exp == 0) {
        if (!((f52 >> 51) & 1)) {
            if (!((f52 >> 50) & 1)) return bits2f(sign | 0x7f800000u);
            exp = -1;
            f52 = (f52 << 2) & ((1ull << 52) - 1);
        } else {
            f52 = (f52 << 1) & ((1ull << 52) - 1);
        }
    }
    uint32_t scaled = 256u + (uint32_t)(f52 >> 44);
    uint32_t a = scaled * 2 + 1;
    uint32_t b = (1u << 19) / a;
    uint32_t est = (b + 1) >> 1;
    int rexp = 253 - exp;
    uint64_t rf = (uint64_t)(est & 0xff) << 44;
    if (rexp == 0) {
        rf = (1ull << 51) | (rf >> 1);
    } else if (rexp == -1) {
        rf = (1ull << 50) | (rf >> 2);
        rexp = 0;
    }
    return bits2f(sign | ((uint32_t)rexp << 23) | (uint32_t)(rf >> 29));
}
static inline float a_frecps(float a, float b) { return std::fmaf(-a, b, 2.0f); }

static inline int16_t sat16(int32_t v) { return (int16_t)std::min(32767, std::max(-32768, v)); }

}  // namespace f71
