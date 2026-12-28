// AArch64 scalar / lane float semantics shared by the AWB 7.1 reproduction (internal header).
// Every float operation of the reference's code is spelled with these helpers so that the C++ compiler cannot contract or
// reorder it and NaN results follow the AArch64 rules (operand priority, quieting, default NaN 0x7fc00000).
// libm calls follow the emulator oracle's convention: computed in double, rounded once to float.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace f71 {
namespace awb {
namespace arm {

inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- AArch64 scalar float semantics (round to nearest, no flush-to-zero, default NaN 0x7fc00000, NaN operands
// propagated quieted in the architectural priority order)
inline bool isnan_b(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu); }
inline bool issnan_b(uint32_t b) { return isnan_b(b) && !(b & 0x400000u); }
const uint32_t kDefaultNaN = 0x7FC00000u;
inline bool nan2(float a, float b, float& r) {
    const uint32_t x = fb(a), y = fb(b);
    if (issnan_b(x)) r = bf(x | 0x400000u);
    else if (issnan_b(y)) r = bf(y | 0x400000u);
    else if (isnan_b(x)) r = a;
    else if (isnan_b(y)) r = b;
    else return false;
    return true;
}
inline float dnan(float r) { return std::isnan(r) ? bf(kDefaultNaN) : r; }
inline float qnan1(float a) { return bf(fb(a) | 0x400000u); }
inline float Add(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a + b); }
inline float Sub(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a - b); }
inline float Mul(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a * b); }
inline float Div(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a / b); }
inline float Neg(float a) { return bf(fb(a) ^ 0x80000000u); }
// FMIN (NaN operands propagated, -0 < +0)
inline float Min(float a, float b) {
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
// correctly rounded single-precision x * y + z
inline float fma_exact(float x, float y, float z) {
    const double p = (double)x * (double)y;
    const double s = p + (double)z;
    if (!std::isfinite(s) || !std::isfinite(p)) return (float)s;
    const double bb = s - p;
    const double e = (p - (s - bb)) + ((double)z - bb);
    const float r = (float)s;
    const double dr = (double)r;
    if (e == 0.0 || dr == s || !std::isfinite(r)) return r;
    const float o = std::nextafter(r, s > dr ? INFINITY : -INFINITY);
    if (!std::isfinite(o) || s - dr != (double)o - s) return r;
    const bool up = e > 0;
    return up ? (r > o ? r : o) : (r < o ? r : o);
}
// FPMulAdd(addend, op1, op2) = addend + op1 * op2 (FMLA / FMADD lane)
inline float Fma(float addend, float op1, float op2) {
    const uint32_t a = fb(addend), x = fb(op1), y = fb(op2);
    const bool inf_zero = (std::isinf(op1) && op2 == 0.f) || (op1 == 0.f && std::isinf(op2));
    if (isnan_b(a) && !issnan_b(a) && inf_zero) return bf(kDefaultNaN);
    if (issnan_b(a)) return bf(a | 0x400000u);
    if (issnan_b(x)) return bf(x | 0x400000u);
    if (issnan_b(y)) return bf(y | 0x400000u);
    if (isnan_b(a)) return addend;
    if (isnan_b(x)) return op1;
    if (isnan_b(y)) return op2;
    if (inf_zero) return bf(kDefaultNaN);
    // (inf * y) + (-inf) etc. -> invalid
    const float r = fma_exact(op1, op2, addend);
    return dnan(r);
}
// FMLS / FMSUB lane: addend - op1 * op2 (op1 negated first)
inline float Fms(float addend, float op1, float op2) { return Fma(addend, Neg(op1), op2); }
inline float Floor(float a) { return std::isnan(a) ? qnan1(a) : std::floor(a); }        // FRINTM
inline float RoundEven(float a) { return std::isnan(a) ? qnan1(a) : std::nearbyint(a); }   // FRINTI (RN mode)
inline int32_t Cvtzs(float x) {      // FCVTZS: toward zero, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.f) return 2147483647;
    if (x < -2147483648.f) return (-2147483647 - 1);
    return (int32_t)x;
}
inline int32_t Cvtms(float x) {      // FCVTMS: toward -inf, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    return Cvtzs(std::floor(x));
}
// libm calls as the emulator oracle evaluates them (double precision, rounded to float)
inline float libm_sinf(float x) { return std::isfinite(x) ? (float)std::sin((double)x) : bf(kDefaultNaN); }
inline float libm_cosf(float x) { return std::isfinite(x) ? (float)std::cos((double)x) : bf(kDefaultNaN); }
inline float libm_atan2f(float y, float x) {   // NaN: x's NaN first, then y's (msun: return x + y)
    if (std::isnan(x)) return qnan1(x);
    if (std::isnan(y)) return qnan1(y);
    return (float)std::atan2((double)y, (double)x);
}

// FMAX (NaN operands propagated, +0 > -0)
inline float Max(float a, float b) {
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
inline float Fmin(float a, float b) { return Min(a, b); }
inline float Fmax(float a, float b) { return Max(a, b); }
inline float Sqrt(float a) { return std::isnan(a) ? qnan1(a) : (a < 0.f ? bf(kDefaultNaN) : std::sqrt(a)); }
inline float libm_logf(float x) { return std::isnan(x) ? qnan1(x) : (float)std::log((double)x); }
inline float libm_expf(float x) { return std::isnan(x) ? qnan1(x) : (float)std::exp((double)x); }

}  // namespace arm
}  // namespace awb
}  // namespace f71
