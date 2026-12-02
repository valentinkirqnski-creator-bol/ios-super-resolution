// GCam 6.3.017 finishing port (core/gcam63/finish): scalar helpers written ONCE for three compilers:
//   * Metal (gf63_kernels.metal, compiled at run time with fast math OFF, see gf63_metal.mm),
//   * the CPU run of the same .metal source (gf63_cpu.cpp, through msl_shim/gf63_msl_shim.h, __METAL_VERSION__
//     defined there too) = the PC mirror and the app's CPU fallback,
//   * plain C++ (gf63_tables.cpp: the scalar parameter code that runs once per shot on the CPU).
// They reproduce AArch64 scalar / NEON semantics exactly (as the reference gcam63_finish_repro/src/gf_common.h):
// fcvtzs saturation, NaN-propagating fmin/fmax, frecpe, round-half-even, explicit fma only where the reference fuses.
//
// FLOATING-POINT RULES for everything that includes this file:
//   * one rounding per statement where the reference does not fuse: never write a*b+c in one expression (Metal's
//     default contraction could fuse it); use a temporary (`float p = a * b; s = s + p;`) or gf_fma when the
//     reference fuses.
//   * division and sqrt go through gf_div / gf_sqrt: correctly rounded on every backend (fixed up with exact fma
//     residuals on the GPU in case the hardware result is only faithful).
#pragma once

#if defined(__METAL_VERSION__)
// Metal, or the CPU run of the Metal source (msl_shim/gf63_msl_shim.h provides the same functions in gf63_msl::)
#ifndef GF63_SHIM
#include <metal_stdlib>
using namespace metal;
#define GF_MSL(f) f
#else
#define GF_MSL(f) gf63_msl::f
#endif
#define GF_FN inline
#define GF_DEV device
#define GF_CST constant
#define GF_THR thread
#define GF_BITS2F(u) GF_MSL(as_type)<float>((uint)(u))
#define GF_F2BITS(f) GF_MSL(as_type)<uint>((float)(f))
#define GF_FMA(a, b, c) GF_MSL(fma)((float)(a), (float)(b), (float)(c))
#define GF_RINT(x) GF_MSL(rint)((float)(x))
#define GF_FLOOR(x) GF_MSL(floor)((float)(x))
#define GF_CEIL(x) GF_MSL(ceil)((float)(x))
#define GF_ROUND_AWAY(x) GF_MSL(round)((float)(x))
#define GF_ISNAN(x) GF_MSL(isnan)((float)(x))
#define GF_FABS(x) GF_MSL(fabs)((float)(x))
#define GF_HW_SQRT(x) GF_MSL(sqrt)((float)(x))
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;
#define GF_FN static inline
#define GF_DEV
#define GF_CST static const
#define GF_THR
static inline float gf_bits2f_cpp(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t gf_f2bits_cpp(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
#define GF_BITS2F(u) gf_bits2f_cpp((uint32_t)(u))
#define GF_F2BITS(f) gf_f2bits_cpp((float)(f))
#define GF_FMA(a, b, c) std::fmaf((float)(a), (float)(b), (float)(c))
#define GF_RINT(x) std::nearbyintf((float)(x))
#define GF_FLOOR(x) std::floor((float)(x))
#define GF_CEIL(x) std::ceil((float)(x))
#define GF_ROUND_AWAY(x) std::round((float)(x))
#define GF_ISNAN(x) std::isnan((float)(x))
#define GF_FABS(x) std::fabs((float)(x))
#define GF_HW_SQRT(x) std::sqrt((float)(x))
#endif

#define GF_INT_MAX 2147483647
#define GF_INT_MIN (-2147483647 - 1)

GF_FN int gf_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
GF_FN int gf_mini(int a, int b) { return a < b ? a : b; }
GF_FN int gf_maxi(int a, int b) { return a > b ? a : b; }
GF_FN int gf_absi(int a) { return a < 0 ? -a : a; }
GF_FN short gf_sat16(int v) { return (short)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
GF_FN uchar gf_sat8(int v) { return (uchar)(v > 255 ? 255 : (v < 0 ? 0 : v)); }
GF_FN short gf_s16(int v) { return (short)(ushort)((uint)v & 0xffffu); }   // int16 wrap
GF_FN short gf_rhadd(short a, short b) { return (short)(((int)a + (int)b + 1) >> 1); }
GF_FN short gf_sqadd16(short a, short b) { return gf_sat16((int)a + (int)b); }
GF_FN short gf_sqsub16(short a, short b) { return gf_sat16((int)a - (int)b); }
// saturating int32 add without 64-bit integers
GF_FN int gf_sqadd32(int a, int b) {
    const int s = (int)((uint)a + (uint)b);
    if (a >= 0 && b >= 0 && s < 0) return GF_INT_MAX;
    if (a < 0 && b < 0 && s >= 0) return GF_INT_MIN;
    return s;
}
// floor((sum * rc + 0x4000) / 2^15) for |sum| < 2^26, 0 <= rc < 2^16, without 64-bit integers
GF_FN int gf_mul_rshr15(int sum, uint rc) {
    const int hi = sum >> 15;                 // floor
    const uint lo = (uint)sum & 0x7fffu;
    return hi * (int)rc + (int)((lo * rc + 0x4000u) >> 15);
}
GF_FN int gf_fdiv(int a, int b) {   // floor division (b > 0)
    int q = a / b;
    if ((a % b) != 0 && ((a < 0) != (b < 0))) q--;
    return q;
}

GF_FN float gf_bits2f(uint u) { return GF_BITS2F(u); }
GF_FN uint gf_f2bits(float f) { return GF_F2BITS(f); }
GF_FN float gf_fma(float a, float b, float c) { return GF_FMA(a, b, c); }
GF_FN float gf_rint(float x) { return GF_RINT(x); }   // round half to even

// AArch64 fcvtzs (float -> int32, toward zero, saturating, NaN -> 0)
GF_FN int gf_fcvtzs(float f) {
    if (GF_ISNAN(f)) return 0;
    if (f >= 2147483648.0f) return GF_INT_MAX;
    if (f <= -2147483648.0f) return GF_INT_MIN;
    return (int)f;
}
// AArch64 fmin / fmax (NaN-propagating; -0 < +0)
GF_FN float gf_fmin_a(float a, float b) {
    if (GF_ISNAN(a) || GF_ISNAN(b)) return GF_BITS2F(0x7fc00000u);
    if (a == 0.0f && b == 0.0f) return (gf_f2bits(a) >> 31) ? a : b;
    return a < b ? a : b;
}
GF_FN float gf_fmax_a(float a, float b) {
    if (GF_ISNAN(a) || GF_ISNAN(b)) return GF_BITS2F(0x7fc00000u);
    if (a == 0.0f && b == 0.0f) return (gf_f2bits(a) >> 31) ? b : a;
    return a > b ? a : b;
}
// C fminf / fmaxf (NaN-ignoring); signed zeros as glibc/UCRT (ties return the first argument's comparison result)
GF_FN float gf_fminnm(float a, float b) {
    if (GF_ISNAN(a)) return b;
    if (GF_ISNAN(b)) return a;
    if (a == 0.0f && b == 0.0f) return (gf_f2bits(a) >> 31) ? a : b;
    return a < b ? a : b;
}
GF_FN float gf_fmaxnm(float a, float b) {
    if (GF_ISNAN(a)) return b;
    if (GF_ISNAN(b)) return a;
    if (a == 0.0f && b == 0.0f) return (gf_f2bits(a) >> 31) ? b : a;
    return a > b ? a : b;
}
GF_FN short gf_f2s16(float v) { return (short)gf_fcvtzs(gf_fmax_a(gf_fmin_a(v, 32767.0f), -32768.0f)); }

// next float toward +inf / -inf (finite, non-zero x)
GF_FN float gf_next_up(float x) { const uint u = gf_f2bits(x); return gf_bits2f((u >> 31) ? u - 1u : u + 1u); }
GF_FN float gf_next_down(float x) { const uint u = gf_f2bits(x); return gf_bits2f((u >> 31) ? u + 1u : u - 1u); }
GF_FN bool gf_isfinite_bits(float x) { return (gf_f2bits(x) & 0x7f800000u) != 0x7f800000u; }

// Correctly rounded a / b. The C++ build uses the IEEE operator directly; the Metal build (and its CPU run) fixes the
// hardware quotient with exact fma residuals: r = a - q*b is exact for q within a few ulps, and of q and its
// neighbour towards the true quotient the nearer one has the smaller |r| (ties: even mantissa). Two steps: correct
// for a hardware result up to 2 ulps off (Metal's precise division is specified correctly rounded; this is insurance).
// GF63_TEST_PERTURB (PC test only) perturbs the hardware result by up to +-2 ulps to exercise the fix-up.
#ifdef GF63_TEST_PERTURB
float gf63_test_perturb(float v);
#define GF_PERTURB(v) gf63_test_perturb(v)
#else
#define GF_PERTURB(v) (v)
#endif
GF_FN float gf_div_step(float a, float b, float q) {
    const uint eq = (gf_f2bits(q) >> 23) & 0xffu;
    if (q == 0.0f || eq < 1u || eq > 253u) return q;
    const float r = gf_fma(-q, b, a);
    if (r == 0.0f) return q;
    const bool up = (r > 0.0f) == (b > 0.0f);           // true quotient above q
    const float q2 = up ? gf_next_up(q) : gf_next_down(q);
    const float r2 = gf_fma(-q2, b, a);
    const float ar = GF_FABS(r), ar2 = GF_FABS(r2);
    if (ar2 < ar) return q2;
    if (ar2 == ar) return (gf_f2bits(q2) & 1u) ? q : q2;
    return q;
}
GF_FN float gf_div(float a, float b) {
#if !defined(__METAL_VERSION__)
    return a / b;
#else
    float q = GF_PERTURB(a / b);
    // exactness range of the residuals: |a| in [2^-97, 2^123], b finite (else the hardware result)
    const uint ea = (gf_f2bits(a) >> 23) & 0xffu, eq = (gf_f2bits(q) >> 23) & 0xffu;
    if (ea < 30u || ea > 250u || eq < 2u || eq > 252u || !gf_isfinite_bits(b)) return a / b;
    q = gf_div_step(a, b, q);
    q = gf_div_step(a, b, q);
    return q;
#endif
}
// Correctly rounded sqrt. Metal build: s = hardware sqrt, e = x - s*s exact (fma); s is correct iff x lies between
// the squares of the midpoints to its neighbours; with all quantities multiples of ulp(s)^2 this reduces to the
// exact comparisons below (no ties exist for sqrt). Two steps (hardware result up to 2 ulps off).
GF_FN float gf_sqrt_step(float x, float s) {
    const uint sb = gf_f2bits(s);
    const uint ex = (sb >> 23) & 0xffu;
    if (ex < 80u || ex > 190u) return s;                // residuals normal and exact: s in [2^-47, 2^63]
    const float e = gf_fma(-s, s, x);
    const float u = gf_bits2f((ex - 23u) << 23);       // ulp(s)
    const float two_sh = s * u;                         // 2 s (u / 2), exact
    if (e > two_sh) return gf_next_up(s);
    const float ulo = (sb & 0x7fffffu) == 0u ? u * 0.5f : u;
    const float two_sl = s * ulo;
    if (e <= -two_sl) return gf_next_down(s);
    return s;
}
GF_FN float gf_sqrt(float x) {
#if !defined(__METAL_VERSION__)
    return GF_HW_SQRT(x);
#else
    float s = GF_PERTURB(GF_HW_SQRT(x));
    const uint es = (gf_f2bits(s) >> 23) & 0xffu;
    if (!(x > 0.0f) || !gf_isfinite_bits(x) || es < 81u || es > 189u) return GF_HW_SQRT(x);
    s = gf_sqrt_step(x, s);
    s = gf_sqrt_step(x, s);
    return s;
#endif
}

// AArch64 FRECPE (reciprocal estimate), integer-only port of the architecture pseudo-code (32-bit arithmetic)
GF_FN float gf_frecpe(float x) {
    const uint u = gf_f2bits(x);
    const uint sign = u & 0x80000000u;
    int ex = (int)((u >> 23) & 0xffu);
    uint frac = u & 0x7fffffu;
    if (ex == 0xff) {
        if (frac) return gf_bits2f(u | 0x400000u);
        return gf_bits2f(sign);
    }
    if (ex == 0 && frac == 0) return gf_bits2f(sign | 0x7f800000u);
    if (ex == 0) {
        if (!((frac >> 22) & 1u)) {
            if (!((frac >> 21) & 1u)) return gf_bits2f(sign | 0x7f800000u);
            ex = -1;
            frac = (frac << 2) & 0x7fffffu;
        } else {
            frac = (frac << 1) & 0x7fffffu;
        }
    }
    const uint scaled = 256u + (frac >> 15);
    const uint a = scaled * 2u + 1u;
    const uint b = (1u << 19) / a;
    const uint est = (b + 1u) >> 1;
    int rexp = 253 - ex;
    uint rf = (est & 0xffu) << 15;
    if (rexp == 0) {
        rf = (1u << 22) | ((est & 0xffu) << 14);
    } else if (rexp == -1) {
        rf = (1u << 21) | ((est & 0xffu) << 13);
        rexp = 0;
    }
    return gf_bits2f(sign | ((uint)rexp << 23) | rf);
}
GF_FN float gf_frecps(float a, float b) { return gf_fma(-a, b, 2.0f); }
GF_FN float gf_recip_nr(float w) {
    const float r0 = gf_frecpe(w);
    const float s = gf_frecps(r0, w);
    return r0 * s;
}
