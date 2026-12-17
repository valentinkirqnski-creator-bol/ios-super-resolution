// sb98_base.h - dual-language (Metal / C++) basics of the RCam 9.8 MFM GPU port (core/rcam98/mfm).
//
// The per-pixel code in sb98_gpu_model.h / sb98_passes.h is written ONCE and compiled three ways:
//   * Metal: Mfm98Kernels.metal, compiled at run time with fast math OFF (mfm98_metal.mm);
//   * C++ through the msl_shim: Mfm98Kernels.metal itself compiled as C++, the PC mirror that
//     proves bit-identity with the reference program;
//   * plain C++ (the engine's GPU self-check, make_alu_blob98's proofs against the reference's gpu.h).
// Every name carries the sb98_ / Sb98 prefix: the app links the RCam 6.3 port (sb_*) at the same time, and two
// different inline functions of one name in two TUs would be an ODR violation.
// Rules that keep the result identical on every target:
//   * only IEEE single-precision +, -, * on floats, each rounded on its own (no contraction: every a*b+c of the
//     reference is two statements through sb98_mad, and the Metal source sets fp contract off);
//   * fused multiply-add only where the reference GPU compiler fuses (sb98_fma, exact single rounding);
//   * no float division, sqrt, exp2 or texture hardware: they are the reference's measured GPU functions, computed
//     exactly in integers + deviation tables (sb98_gpu_model.h);
//   * min / max follow std::min / std::max (argument order and NaN behaviour), never metal::min / fmax;
//   * 64-bit integers (Metal long / ulong) for the exact texture-filter sums.
#pragma once

#if defined(__METAL_VERSION__)
#ifndef SB98_SHIM
#include <metal_stdlib>
using namespace metal;
typedef long sb98_i64;
typedef ulong sb98_u64;
#else
typedef long long sb98_i64;
typedef unsigned long long sb98_u64;
#endif
typedef int sb98_i32;
typedef uint sb98_u32;
typedef ushort sb98_u16;
typedef uchar sb98_u8;
#define SB98_DEV device
#define SB98_THREAD thread
// as_type is a Metal built-in operator and must be unqualified (Apple: metal::as_type -> "expected unqualified-id")
inline sb98_u32 sb98_fbits(float f) { return as_type<uint>(f); }
inline float sb98_bitsf(sb98_u32 u) { return as_type<float>(u); }
inline float sb98_floor(float x) { return metal::floor(x); }
inline float sb98_fabs(float x) { return metal::fabs(x); }
inline float sb98_sqrt_estimate(float x) { return metal::precise::sqrt(x); }
inline float sb98_fma(float a, float b, float c) { return metal::fma(a, b, c); }   // exact (single rounding)
// SB98_FAST (sb98_gpu_model.h): native operations
inline float sb98_fast_sqrt(float x) { return metal::sqrt(x); }
inline float sb98_fast_rsqrt(float x) { return metal::rsqrt(x); }
inline float sb98_fast_exp2(float x) { return metal::exp2(x); }
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int64_t sb98_i64;
typedef uint64_t sb98_u64;
typedef int32_t sb98_i32;
typedef uint32_t sb98_u32;
typedef uint16_t sb98_u16;
typedef uint8_t sb98_u8;
#define SB98_DEV
#define SB98_THREAD
inline sb98_u32 sb98_fbits(float f) { sb98_u32 u; std::memcpy(&u, &f, 4); return u; }
inline float sb98_bitsf(sb98_u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float sb98_floor(float x) { return std::floor(x); }
inline float sb98_fabs(float x) { return std::fabs(x); }
inline float sb98_sqrt_estimate(float x) { return std::sqrt(x); }
inline float sb98_fma(float a, float b, float c) { return std::fma(a, b, c); }     // exact (single rounding)
// SB98_FAST (sb98_gpu_model.h): native operations (the PC twin of the fast Metal kernels)
inline float sb98_fast_sqrt(float x) { return std::sqrt(x); }
inline float sb98_fast_rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float sb98_fast_exp2(float x) { return std::exp2(x); }
#endif

// ------------------------------------------------------------------ IEEE helpers (no contraction, no libm)
// a*b+c as the reference's mad() (GLSL a*b+c, not contracted): the product is rounded, then the sum.
inline float sb98_mad(float a, float b, float c) {
    const float p = a * b;
    return p + c;
}
// std::max / std::min (first argument returned on ties and when the comparison is false, e.g. NaN)
inline float sb98_max(float a, float b) { return (a < b) ? b : a; }
inline float sb98_min(float a, float b) { return (b < a) ? b : a; }
inline int sb98_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float sb98_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
// v * 2^k for a normal result (k may be negative); v == 0 returns v
inline float sb98_ldexp_exact(float v, int k) {
    const sb98_u32 u = sb98_fbits(v);
    if ((u & 0x7fffffffu) == 0u) return v;
    return sb98_bitsf((sb98_u32)((sb98_i32)u + k * (1 << 23)));
}
// number of significant bits of a positive 64-bit integer (0 for 0)
inline int sb98_bitlen64(sb98_u64 v) {
    int n = 0;
    if (v >> 32) { n += 32; v >>= 32; }
    if (v >> 16) { n += 16; v >>= 16; }
    if (v >> 8) { n += 8; v >>= 8; }
    if (v >> 4) { n += 4; v >>= 4; }
    if (v >> 2) { n += 2; v >>= 2; }
    if (v >> 1) { n += 1; v >>= 1; }
    return n + (int)v;
}
// 64 x 64 -> 128-bit unsigned product (hi, lo) from 32-bit limbs (no 128-bit type on Metal)
inline void sb98_mul128(sb98_u64 a, sb98_u64 b, SB98_THREAD sb98_u64 &hi, SB98_THREAD sb98_u64 &lo) {
    const sb98_u64 a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const sb98_u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const sb98_u64 mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo = (p00 & 0xffffffffull) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}
