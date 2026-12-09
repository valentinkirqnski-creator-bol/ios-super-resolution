// sb_base.h - dual-language (Metal / C++) basics of the GCam 6.3 SABRE GPU port (core/gcam63/sabre).
//
// The per-pixel code in sb_gpu_model.h / sb_passes.h is written ONCE and compiled three ways:
//   * Metal: Sabre63Kernels.metal, compiled at run time with fast math OFF (sabre63_metal.mm);
//   * C++ through the msl_shim (tools/gcam63_sabre): Sabre63Kernels.metal itself compiled as C++, the PC mirror
//     that proves bit-identity with the reference program scratchpad/sabre63_repro (sabre63.exe);
//   * plain C++ (unit checks of the model functions against the reference's gpu.h).
// Rules that keep the result identical on every target (see README.md):
//   * only IEEE single-precision +, -, * on floats, each rounded on its own (no contraction: every a*b+c of
//     the reference is written as two statements through sb_mad, and the Metal source sets fp contract off);
//   * fused multiply-add only where the reference GPU compiler fuses (sb_fma, exact single rounding: the guide
//     pass kernel covariance, as found by scratchpad/sabre63_fast);
//   * no float division, sqrt, exp2 or texture hardware: division / sqrt / rsqrt / exp2 are the reference's
//     measured GPU functions, computed exactly in integers + 2-bit deviation tables (sb_gpu_model.h);
//   * min / max follow std::min / std::max (argument order and NaN behaviour), never metal::min / fmax;
//   * 64-bit integers (Metal long / ulong) for the exact texture-filter sums.
#pragma once

#if defined(__METAL_VERSION__)
#ifndef SB_SHIM
#include <metal_stdlib>
using namespace metal;
typedef long sb_i64;
typedef ulong sb_u64;
#else
typedef long long sb_i64;
typedef unsigned long long sb_u64;
#endif
typedef int sb_i32;
typedef uint sb_u32;
typedef ushort sb_u16;
typedef uchar sb_u8;
#define SB_DEV device
#define SB_CONSTANT constant
#define SB_THREAD thread
// as_type is a Metal built-in operator and must be unqualified (Apple: metal::as_type -> "expected unqualified-id")
inline sb_u32 sb_fbits(float f) { return as_type<uint>(f); }
inline float sb_bitsf(sb_u32 u) { return as_type<float>(u); }
inline float sb_floor(float x) { return metal::floor(x); }
inline float sb_fabs(float x) { return metal::fabs(x); }
inline float sb_sqrt_estimate(float x) { return metal::precise::sqrt(x); }
inline float sb_fma(float a, float b, float c) { return metal::fma(a, b, c); }   // exact (single rounding)
inline float sb_fast_sqrt(float x) { return metal::sqrt(x); }
inline float sb_fast_rsqrt(float x) { return metal::rsqrt(x); }
inline float sb_fast_exp2(float x) { return metal::exp2(x); }
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int64_t sb_i64;
typedef uint64_t sb_u64;
typedef int32_t sb_i32;
typedef uint32_t sb_u32;
typedef uint16_t sb_u16;
typedef uint8_t sb_u8;
#define SB_DEV
#define SB_CONSTANT const
#define SB_THREAD
inline sb_u32 sb_fbits(float f) { sb_u32 u; std::memcpy(&u, &f, 4); return u; }
inline float sb_bitsf(sb_u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float sb_floor(float x) { return std::floor(x); }
inline float sb_fabs(float x) { return std::fabs(x); }
inline float sb_sqrt_estimate(float x) { return std::sqrt(x); }
inline float sb_fma(float a, float b, float c) { return std::fma(a, b, c); }     // exact (single rounding)
inline float sb_fast_sqrt(float x) { return std::sqrt(x); }
inline float sb_fast_rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float sb_fast_exp2(float x) { return std::exp2(x); }
#endif

// ------------------------------------------------------------------ IEEE helpers (no contraction, no libm)
// a*b+c as the reference's MAD with use_fma = 0: the product is rounded, then the sum.
inline float sb_mad(float a, float b, float c) {
    const float p = a * b;
    return p + c;
}
// std::max / std::min (first argument returned on ties and when the comparison is false, e.g. NaN)
inline float sb_max(float a, float b) { return (a < b) ? b : a; }
inline float sb_min(float a, float b) { return (b < a) ? b : a; }
inline int sb_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float sb_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
// round to nearest, ties to even, of a float to an integral float (std::nearbyint in the default mode), in integer
// arithmetic so no target's rint / fast-math behaviour is involved
inline float sb_rint(float x) {
    const sb_u32 u = sb_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (e >= 150) return x;                              // already integral (or inf / NaN)
    if (e < 126) return sb_bitsf(u & 0x80000000u);       // |x| < 0.5 -> +-0
    const int sh = 150 - e;                              // fractional bits, 1..24
    const sb_u32 m = (u & 0x7fffffu) | 0x800000u;
    sb_u32 q = m >> sh;
    const sb_u32 rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (q & 1u))) q += 1u;
    const float r = (float)q;                            // exact (q <= 2^24)
    return (u >> 31) ? -r : r;
}
// v * 2^k for a normal result (k may be negative); v == 0 returns v
inline float sb_ldexp_exact(float v, int k) {
    const sb_u32 u = sb_fbits(v);
    if ((u & 0x7fffffffu) == 0u) return v;
    return sb_bitsf((sb_u32)((sb_i32)u + k * (1 << 23)));
}
// number of significant bits of a positive 64-bit integer (0 for 0)
inline int sb_bitlen64(sb_u64 v) {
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
inline void sb_mul128(sb_u64 a, sb_u64 b, SB_THREAD sb_u64 &hi, SB_THREAD sb_u64 &lo) {
    const sb_u64 a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const sb_u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const sb_u64 mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo = (p00 & 0xffffffffull) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}
