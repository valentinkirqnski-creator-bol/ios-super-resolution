// mfm61_base.h - dual-language (Metal / C++) basics of the RCam 6.1 MFM GPU port (core/rcam61/mfm).
//
// The per-pixel code in mfm61_gpu_model.h / mfm61_passes.h is written ONCE and compiled three ways:
//   * Metal: Mfm61Kernels.metal, compiled at run time with fast math OFF (mfm61_metal.mm);
//   * C++ through the msl_shim: Mfm61Kernels.metal itself compiled as C++, the PC mirror that
//     proves bit-identity with the reference program;
//   * plain C++ (the engine's GPU self-check, the ALU blob builder's proofs against the reference's gpu.h).
// Every name carries the sb61_ / Sb61 prefix: other GPU ports use the same scheme with their own prefix, and two
// different inline functions of one name in two TUs would be an ODR violation.
// Rules that keep the result identical on every target:
//   * only IEEE single-precision +, -, * on floats, each rounded on its own (no contraction: every a*b+c of the
//     reference is two statements through sb61_mad, and the Metal source sets fp contract off);
//   * fused multiply-add only where the reference GPU compiler fuses (sb61_fma, exact single rounding);
//   * no float division, sqrt, exp2 or texture hardware: they are the reference's measured GPU functions, computed
//     exactly in integers + deviation tables (mfm61_gpu_model.h);
//   * min / max follow std::min / std::max (argument order and NaN behaviour), never metal::min / fmax;
//   * 64-bit integers (Metal long / ulong) for the exact texture-filter sums.
#pragma once

#if defined(__METAL_VERSION__)
#ifndef SB61_SHIM
#include <metal_stdlib>
using namespace metal;
typedef long sb61_i64;
typedef ulong sb61_u64;
#else
typedef long long sb61_i64;
typedef unsigned long long sb61_u64;
#endif
typedef int sb61_i32;
typedef uint sb61_u32;
typedef ushort sb61_u16;
typedef uchar sb61_u8;
#define SB61_DEV device
#define SB61_THREAD thread
// as_type is a Metal built-in operator and must be unqualified (Apple: metal::as_type -> "expected unqualified-id")
inline sb61_u32 sb61_fbits(float f) { return as_type<uint>(f); }
inline float sb61_bitsf(sb61_u32 u) { return as_type<float>(u); }
inline float sb61_floor(float x) { return metal::floor(x); }
inline float sb61_fabs(float x) { return metal::fabs(x); }
inline float sb61_sqrt_estimate(float x) { return metal::precise::sqrt(x); }
inline float sb61_native_exp2(float x) { return metal::exp2(x); }   // a first guess only
inline float sb61_fma(float a, float b, float c) { return metal::fma(a, b, c); }   // exact (single rounding)
// SB61_FAST (mfm61_gpu_model.h): native operations
inline float sb61_fast_sqrt(float x) { return metal::sqrt(x); }
inline float sb61_fast_rsqrt(float x) { return metal::rsqrt(x); }
inline float sb61_fast_exp2(float x) { return metal::exp2(x); }
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int64_t sb61_i64;
typedef uint64_t sb61_u64;
typedef int32_t sb61_i32;
typedef uint32_t sb61_u32;
typedef uint16_t sb61_u16;
typedef uint8_t sb61_u8;
#define SB61_DEV
#define SB61_THREAD
inline sb61_u32 sb61_fbits(float f) { sb61_u32 u; std::memcpy(&u, &f, 4); return u; }
inline float sb61_bitsf(sb61_u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float sb61_floor(float x) { return std::floor(x); }
inline float sb61_fabs(float x) { return std::fabs(x); }
inline float sb61_sqrt_estimate(float x) { return std::sqrt(x); }
inline float sb61_native_exp2(float x) { return std::exp2(x); }
inline float sb61_fma(float a, float b, float c) { return std::fma(a, b, c); }     // exact (single rounding)
// SB61_FAST (mfm61_gpu_model.h): native operations (the PC twin of the fast Metal kernels)
inline float sb61_fast_sqrt(float x) { return std::sqrt(x); }
inline float sb61_fast_rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float sb61_fast_exp2(float x) { return std::exp2(x); }
#endif

// ------------------------------------------------------------------ IEEE helpers (no contraction, no libm)
// a*b+c as the reference's mad() (GLSL a*b+c, not contracted): the product is rounded, then the sum.
inline float sb61_mad(float a, float b, float c) {
    const float p = a * b;
    return p + c;
}
// std::max / std::min (first argument returned on ties and when the comparison is false, e.g. NaN)
inline float sb61_max(float a, float b) { return (a < b) ? b : a; }
inline float sb61_min(float a, float b) { return (b < a) ? b : a; }
inline int sb61_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float sb61_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
// v * 2^k for a normal result (k may be negative); v == 0 returns v
inline float sb61_ldexp_exact(float v, int k) {
    const sb61_u32 u = sb61_fbits(v);
    if ((u & 0x7fffffffu) == 0u) return v;
    return sb61_bitsf((sb61_u32)((sb61_i32)u + k * (1 << 23)));
}
// number of significant bits of a positive 64-bit integer (0 for 0)
inline int sb61_bitlen64(sb61_u64 v) {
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
inline void sb61_mul128(sb61_u64 a, sb61_u64 b, SB61_THREAD sb61_u64 &hi, SB61_THREAD sb61_u64 &lo) {
    const sb61_u64 a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const sb61_u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const sb61_u64 mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo = (p00 & 0xffffffffull) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}
