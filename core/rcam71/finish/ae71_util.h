// RCam 7.1.015 AE reproduction (ae71_*): small helpers restating AArch64 scalar semantics, and library readers.
// Build with -ffp-contract=off -fno-fast-math: every fused multiply-add of the reference's code is spelt std::fmaf.
// libm: the reference's float libm calls (exp2f, powf, logf, log2f) are evaluated as (float)f((double)x), which is what the
// oracle emulator does (it hooks libm with Python's double functions); Apple's / bionic float libm could differ by
// 1 ULP in rare cases.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>
#include "f71_lib.h"

namespace f71 {
namespace ae71 {

inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// fcvtzs / fcvtzu / fcvtms / fcvtas (saturating, NaN -> 0)
inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
inline uint32_t fcvtzu(float f) {
    if (std::isnan(f) || f <= 0.0f) return 0;
    if (f >= 4294967296.0f) return UINT32_MAX;
    return (uint32_t)f;
}
inline int32_t fcvtms(float f) { return std::isnan(f) ? 0 : fcvtzs(std::floor(f)); }
inline int32_t fcvtas(float f) {                       // round half away from zero
    if (std::isnan(f)) return 0;
    return fcvtzs(f < 0 ? -std::floor(-f + 0.5f) : std::floor(f + 0.5f));
}
inline int64_t fcvtzs64(double d) {
    if (std::isnan(d)) return 0;
    if (d >= 9223372036854775808.0) return INT64_MAX;
    if (d <= -9223372036854775808.0) return INT64_MIN;
    return (int64_t)d;
}
// fmin / fmax: NaN-propagating, -0 < +0
inline float a_fmin(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float a_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
// fminnm / fmaxnm: IEEE minNum / maxNum (a quiet NaN operand loses)
inline float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float fmaxnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
inline double fminnm_d(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a < b ? a : b;
}
inline double fmaxnm_d(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a > b ? a : b;
}
inline float frinti(float v) { return std::nearbyintf(v); }   // round half to even (default FPCR)
// compare-select idioms (fcmp a, b; fcsel): NaN behaviour of the shipped instruction
inline float sel_lt(float a, float b) { return a < b ? a : b; }   // fcsel a, b, mi
inline float sel_gt(float a, float b) { return a > b ? a : b; }   // fcsel a, b, gt
// libm as the oracle evaluates it
inline float m_exp2f(float x) { return (float)std::exp2((double)x); }
inline float m_powf(float x, float y) { return (float)std::pow((double)x, (double)y); }
inline float m_logf(float x) { return x > 0 ? (float)std::log((double)x) : (x == 0 ? -INFINITY : NAN); }
inline float m_log2f(float x) { return x > 0 ? (float)std::log2((double)x) : (x == 0 ? -INFINITY : NAN); }
inline float m_expf(float x) { return (float)std::exp((double)x); }
inline float m_sqrtf(float x) { return std::sqrt(x); }

// ---- library readers (vaddr == file offset; Ghidra address = vaddr + 0x100000)
inline float rd_f32(const Lib& lib, uint64_t a) { return lib.at<float>(a); }
inline double rd_f64(const Lib& lib, uint64_t a) { return lib.at<double>(a); }
inline int32_t rd_i32(const Lib& lib, uint64_t a) { return lib.at<int32_t>(a); }
// value of a MOVZ/MOVK sequence (low 32 bits) as a float
inline float mov_f32(const Lib& lib, std::initializer_list<uint64_t> a) {
    return bits2f((uint32_t)lib.mov_seq(std::vector<uint64_t>(a)));
}
// FMOV (scalar or vector) single-precision immediate at a; NaN if the word is not one
inline float vfp_expand_imm8(uint32_t imm8) {
    const uint32_t a = (imm8 >> 7) & 1, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 0xf;
    const uint32_t exp = ((b ^ 1) << 7) | (b ? 0x7cu : 0u) | cd;
    return bits2f((a << 31) | (exp << 23) | (efgh << 19));
}
inline float fmov_f32(const Lib& lib, uint64_t a) {
    const uint32_t w = lib.insn(a);
    if ((w & 0x9ff8fc00u) == 0x0f00f400u) return vfp_expand_imm8((((w >> 16) & 7) << 5) | ((w >> 5) & 0x1f));
    if ((w & 0xffe01fe0u) == 0x1e201000u) return vfp_expand_imm8((w >> 13) & 0xff);
    return std::numeric_limits<float>::quiet_NaN();
}

}  // namespace ae71
}  // namespace f71
