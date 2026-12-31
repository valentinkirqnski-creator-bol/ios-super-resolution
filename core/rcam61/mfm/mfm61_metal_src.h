// GENERATED from core/rcam61/mfm/gpu/ -- do not edit.
// Mfm61Kernels.metal with mfm61_base.h, mfm61_gpu_model.h and mfm61_passes.h inlined (run-time Metal compilation).
#pragma once

static const char *const kMfm61MetalSrc[] = {
R"SB61(// Metal compute kernels of the RCam 6.1 MFM (core/rcam61/mfm). The per-pixel code is mfm61_passes.h, the same source
// the CPU device runs (exact path) and the PC compiles as C++ through an msl shim (fast path mirror). Buffers only.
//
// This file is NOT compiled by Xcode into the default library: mfm61_metal.mm compiles mfm61_metal_src.h (this file with
// its headers inlined, core/rcam61 generator) at run time with "#define SB61_FAST 1" prepended (native math, float
// filtering, hardware fp16 conversions, no ALU tables). The four passes that make the robustness mask (guide, rejection,
// dilate, accumulated weights) are compiled a second time with "#define SB61_MASKS_ONLY 1" instead and fast math off: the
// reference's exact rounding rules, with the ALU tables. In them no product shares a statement with a sum it goes into,
// so the compiler has nothing to fuse.
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob (unused by the fast kernels: any buffer),
// then the data buffers in argument order. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB61_SHIM)
#include <metal_stdlib>
using namespace metal;
#endif

#if defined(SB61_FP_CONTRACT_OFF)
#pragma METAL fp contract(off)
#endif
// mfm61_passes.h - the GPU passes of the RCam 6.1 MFM as dual-language (Metal / C++) per-pixel functions over plain
// buffers: guide (+ kernel covariance), rejection, dilate, accumulated weights, per-frame merge, base-frame merge, the two
// bilateral denoise passes and the final pass. Operation order, rounding and every texture / export rule are the
// reference's (the texture-unit rules: mfm61_gpu_model.h). Both Bayer layouts of the reference shaders (BGGR, RGGB; the
// engine maps GRBG / GBRG onto them with a one-column shift of the raw view).
//
// Exact path = this code compiled as plain C++ (CPU device, the ALU blob). Fast path (SB61_FAST) = the same code with the
// GPU-model rules replaced by native operations (mfm61_gpu_model.h), compiled for Metal (or as C++ through the msl shim
// on the PC). The few exact rules that need double precision are compiled only outside Metal: the exact path never
// runs on Metal.
//
// Buffers (row-major, no padding):
//   pk      uchar   WB x H          the frame's RAW10 mosaic, packed (4 pixels in 5 bytes: 4 high bytes + 1 byte of
//                                   2-bit low parts), as the reference's R8 bayer texture
//   lut     float   10 x 2 x 4      noise-estimates LUT (RGBA32F)
//   tcx/y   float   per column/row  the fragment texture coordinate of each column / row of a pass grid (CPU)
//   guide   ushort  GW x GH x 4     fp16 bits (RGBA16F)
//   cov     ushort  GW x GH x 3     fp16 bits of the kernel covariance (RGBA16F target, alpha 0 not stored)
//   flow    ushort  tw x th x 4     fp16 bits
//   unb     uchar   uw x uh         unblocker (R8)
//   rej, dil, accw  uchar GW x GH   rejection (1 - weight), dilated weight, accumulated weights (R8)
//   acc     ushort  6 per target pixel of a band: colour r g b + weights r g b (six R16F targets), fp16 bits
//   pl      ushort  3 per target pixel of a band: the r g b planes after the base merge / a denoise pass
//   out     ushort  3 per output pixel (the final pass: the merged u16 value)
// mfm61_gpu_model.h - the reference's GPU model (default settings; the
// same model and measured tables as the earlier RCam reproductions: the PC reference GPU) in exact integer / single-float
// arithmetic, dual-language (Metal + C++). Every function returns the same bits as the reference function named in its
// comment for every input the passes can produce; the ALU blob builder proves it (exhaustive over
// all 2^32 floats for sqrt / rsqrt / rcp / exp2 / fp16 export, over every (accumulator, fp16) pair for the accumulate
// rule, randomised for the texture filters) and the PC mirror proves the passes on whole bursts.
//
// The reference evaluates several rules in double / long double; here:
//   * texture-coordinate fixed point  ((double)u*n - 0.5)*256 rounded to even  -> exact 64-bit integer form;
//   * fp16 bilinear (exact weighted sum, truncate 20 bits below the lead, round up to 17 bits) -> 64-bit integers;
//   * fp32 bilinear of the 10 x 2 noise LUT (floor to 29 bits, ties-toward-zero to 24 bits) -> 64-bit integers;
//   * GPU sqrt / rsqrt / rcp = correctly rounded value (integer square roots / division) + the measured +-1 ulp
//     deviation (2-bit tables in the ALU blob);
//   * GPU exp2 = (float)exp2((double)x) (Q62 fixed-point exp2, proven equal on all 2^32 inputs) + the measured
//     deviations for NEGATIVE x (the shared model: none for x >= 0);
//   * the accumulate pass's double expression (a / 255 + h) * 255 -> exact integers + a 256-entry tie table.
//
// SB61_FAST (defined before including): the FAST variant for shipping (Config::rcam61_exact off). The passes'
// code is unchanged; only the GPU-rounding emulation below is replaced by native operations: sqrt / rsqrt /
// reciprocal / exp2 in hardware, fp16 and unorm stores by the native conversions (Metal), texture filtering by a
// float bilinear with the same 8-bit sub-texel weights (no fixed-point emulation, no ALU-table reads: the blob is
// not used). Same algorithm and operation order as the exact path; values differ only in the last bits.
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

#if defined(SB61_FAST) && !defined(SB61_FAST_NO_MATH)
#define SB61_FAST_MATH 1
#endif
#if defined(SB61_FAST) && !defined(SB61_FAST_NO_TEX)
#define SB61_FAST_TEX 1
#endif

// ------------------------------------------------------------------ ALU blob (Resources/rcam61/mfm61_alu.bin)
// Built by the ALU blob builder from the reference's gpu_tables; stored zlib-compressed, inflated
// once at load into the device buffer the kernels read (mfm61_alu.h). Inflated layout (byte offsets, 16-aligned):
//   header (256 bytes, int32 fields below) | page index (uint32 per 128-byte virtual page) | page data (the distinct
//   pages) | UNORM8 filter float[65281] | UNORM10 filter float[130945] | U8TOF float[256] | ACC_TIE uint8[256]
// The 2-bit deviation tables of rcp / sqrt / rsqrt / exp2 live in a VIRTUAL 41 MB bitmap space (offsets below) cut
// into 128-byte pages; identical pages are stored once (most of)SB61",
R"SB61( the exp2 binades repeat), so a bit is found through
// the page index. Only what the kernels can reach is stored (exp2: negative arguments, binades 102..126; >= 127
// by the fractional-part rule; none below 102 or in 103; nothing for x >= 0).
#define SB61_ALU_MAGIC0 0x34384253u            // "SB84" (the shared table file, Resources/rcam61/mfm61_alu.bin)
#define SB61_ALU_MAGIC1 0x31554c41u            // "ALU1"
#define SB61_ALU_VERSION 1
#define SB61_H_TOTAL 3                         // header int: inflated size in bytes
#define SB61_H_PAGE_IDX 4                      // header int: byte offset of the page index (uint32 per virtual page)
#define SB61_H_PAGE_DATA 5                     // header int: byte offset of the page data
#define SB61_H_NPAGES 6                        // header int: number of virtual pages
#define SB61_H_UNORM8 7                        // header int: byte offset of float[65281]  filtered unorm8 q -> float
#define SB61_H_UNORM10 8                       // header int: byte offset of float[130945] filtered unorm10 q -> float
#define SB61_H_U8TOF 9                         // header int: byte offset of float[256]    i / 255.0f
#define SB61_H_ACCTIE 10                       // header int: byte offset of uint8[256]    accumulate at h = 0.5
#define SB61_H_EXPUP 16                        // header ints 16..40: exp2 up-slot per binade 102..126 (-1 none)
#define SB61_PAGE_SHIFT 7u                     // 128-byte pages
#define SB61_V_RCP_DIFF 0u                     // virtual bitmap offsets (bytes): 2^23 bits each for rcp
#define SB61_V_RCP_UP 1048576u
#define SB61_V_SQRT_DIFF 2097152u              // 2^24 bits (index: odd binade [0.5, 1) | even binade [1, 2))
#define SB61_V_SQRT_UP 4194304u
#define SB61_V_RSQ_DIFF 6291456u
#define SB61_V_RSQ_UP 8388608u
#define SB61_V_EXP_DIFF 10485760u              // 25 binades (exponent field 102 .. 126) x 2^23 bits
#define SB61_V_EXP_UP 36700160u                // up slots of 2^23 bits (header ints 16..40)
#define SB61_EXP_E0 102
#define SB61_EXP_NB 25

typedef SB61_DEV const sb61_u8 *sb61_alu_t;

inline int sb61_alu_i32(sb61_alu_t alu, sb61_u32 idx) { return ((SB61_DEV const int *)alu)[idx]; }
inline float sb61_alu_f32(sb61_alu_t alu, int hdr_field, sb61_u32 idx) {
    return ((SB61_DEV const float *)(alu + (sb61_u32)sb61_alu_i32(alu, (sb61_u32)hdr_field)))[idx];
}
// bit idx of the virtual bitmap at virtual byte offset voff
inline bool sb61_vbit(sb61_alu_t alu, sb61_u32 voff, sb61_u32 idx) {
    const sb61_u32 byte = voff + (idx >> 3);
    const sb61_u32 page = ((SB61_DEV const sb61_u32 *)(alu + (sb61_u32)sb61_alu_i32(alu, SB61_H_PAGE_IDX)))[byte >> SB61_PAGE_SHIFT];
    const sb61_u32 at = (sb61_u32)sb61_alu_i32(alu, SB61_H_PAGE_DATA) + (page << SB61_PAGE_SHIFT) + (byte & ((1u << SB61_PAGE_SHIFT) - 1u));
    return ((alu[at] >> (idx & 7u)) & 1u) != 0u;
}
// +-1 ulp deviation of a 2-bit table entry: returns 0, +1 or -1
inline int sb61_dev(sb61_alu_t alu, sb61_u32 diff_off, sb61_u32 up_off, sb61_u32 idx) {
    if (!sb61_vbit(alu, diff_off, idx)) return 0;
    return sb61_vbit(alu, up_off, idx) ? 1 : -1;
}

// ------------------------------------------------------------------ fp16 (gpu::h2f / gpu::f2h)
inline float sb61_h2f(sb61_u32 h) {
#if defined(__METAL_VERSION__)
#if defined(SB61_FAST_TEX)
    return (float)as_type<half>((ushort)h);
#else
    // exact, without a branch; subnormals apart, in case the conversion flushes them
    const float n = (float)as_type<half>((ushort)h), t = (float)(int)(h & 0x3ffu) * 5.9604644775390625e-8f;   // t: m * 2^-24
    return (h & 0x7c00u) != 0u ? n : ((h & 0x8000u) != 0u ? -t : t);
#endif
#endif
    const sb61_u32 s = (h & 0x8000u) << 16;
    const sb61_u32 e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return sb61_bitsf(s);
        const float v = (float)m * sb61_bitsf(0x33800000u);   // m * 2^-24, exact
        return s ? -v : v;
    }
    if (e == 31u) return sb61_bitsf(s | 0x7f800000u | (m << 13));
    return sb61_bitsf(s | ((e + 112u) << 23) | (m << 13));
}
// float -> half bits; rtz = round toward zero (saturating to 65504), else round to nearest even
inline sb61_u32 sb61_f2h(float f, bool rtz) {
#if defined(SB61_FAST_TEX) && defined(__METAL_VERSION__)
    if (rtz)   // round toward zero: drop the 13 low mantissa bits first (exact in the fp16-normal range), saturate at 65504
        return (sb61_u32)as_type<ushort>((half)metal::clamp(sb61_bitsf(sb61_fbits(f) & 0xffffe000u), -65504.0f, 65504.0f));
    return (sb61_u32)as_type<ushort>((half)f);
#endif
    const sb61_u32 u = sb61_fbits(f);
    const sb61_u32 s = (u >> 16) & 0x8000u;
    const sb61_u32 a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u);
    if (a >= 0x477ff000u) return rtz ? (s | 0x7bffu) : (s | 0x7c00u);
    const int e = (int)(a >> 23) - 127;
    if (e < -25) return s;
    const sb61_u32 mant = (a & 0x7fffffu) | 0x800000u;
    int shift;
    sb61_u32 he;
    if (e < -14) { shift = 13 + (-14 - e); he = 0u; }
    else { shift = 13; he = (sb61_u32)(e + 15); }
    sb61_u32 q = mant >> shift;
    const sb61_u32 rem = mant & ((1u << shift) - 1u), hf = 1u << (shift - 1);
    if (!rtz && (rem > hf || (rem == hf && (q & 1u)))) q++;
    sb61_u32 r;
    if (he == 0u) r = q;
    else r = (he << 10) + (q - 0x400u);
    if (!rtz && he != 0u && r >= 0x7c00u) r = 0x7c00u;
    return s | r;
}
inline float sb61_q16(float f) { return sb61_h2f(sb61_f2h(f, true)); }   // fp16 export, round toward zero

// unorm render targets: fp16 export (round toward zero), then round to nearest even of x * max
// (gpu::to_unorm8 / to_unorm10). x * max is exact in float (11 + 10 bits).
inline sb61_u32 sb61_rne_pos_int(float t) {   // t >= 0, integral part < 2^23
    const sb61_u32 i = (sb61_u32)t;
    const float fr = t - (float)i;
    if (fr > 0.5f || (fr == 0.5f && (i & 1u))) return i + 1u;
    return i;
}
#ifdef SB61_FAST_TEX
// fast: the fp16 round toward zero of x in [0, 1] is one AND of its low 13 mantissa bits (exact for fp16-normal x; below
// 2^-14, x * max < 0.02 rounds to 0 either way), so these equal the exact conversions at a few integer ops (no table)
inline float sb61_rtz16_01(float x) { return sb61_bitsf(sb61_fbits(x) & 0xffffe000u); }
// x / d for a constant d (inv = f32(1 / d)): one correction step with exact fmas (kept under fast math) gives the
// correctly rounded quotient -- the ALU tables' values for the texture reads (U8TOF 0 differ, UNORM8 120 / 65281,
// UNORM10 280 / 130945 differ by 1 ulp; x * inv alone: 126 / 48665 / 1402)
inline float sb61_fast_divc(float x, float d, float inv) {
    const float q = x * inv;
    return sb61_fma(sb61_fma(-q, d, x), inv, q);
}
inline sb61_u32 sb61_to_unorm8(float x) { return sb61_rne_pos_int(sb61_rtz16_01(sb61_clamp01(x)) * 255.0f); }
inline sb61_u32 sb61_to_unorm10(float x) { return sb61_rne_pos_int(sb61_rtz16_01(sb61_clamp01(x)) * 1023.0f); }
#else
inline sb61_u32 sb61_to_unorm8(float x) { return sb61_rne_pos_int(sb61_h2f(sb61_f2h(sb61_clamp01(x), true)) * 255.0f); }
inline sb61_u32 sb61_to_unorm10(float x) { return sb61_rne_pos_int(sb61_h2f(sb61_f2h(sb61_clamp01(x), true)) * 1023.0f); }
#endif

// v * 2^k for a positive normal v with a possibly subnormal result (round to nearest even), as std::ldexp
inline float sb61_ldexp_rne(float v, int k) {
    const sb61_u32 u = sb61_fbits(v);
    const int e = (int)((u >> 23) & 255u) + k;
    if (e >= 1) return sb61_ldexp_exact(v, k);
    const int sh = 1 - e;   // >= 1
    if (sh > 25) return 0.0f;
    const sb61_u32 m = (u & 0x7fffffu) | 0x800000u;
    sb61_u32 q = m >> sh;
    const sb61_u32 rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (q & 1u))) q++;
    return sb61_bitsf(q);
}

// ------------------------------------------------------------------ correctly rounded mantissa functions
// Both start from the native estimate and settle the exact integer remainder, which fits in 32 bits (it is taken modulo
// 2^32): the result does not depend on the estimate (any error below some 30 ulp), so not on the GPU's own rounding.
// 1 / (1.m), m = 23-bit mantissa: bits of the float in (0.5, 1]
inline sb61_u32 sb61_cr_rcp_mant(sb61_u32 m) {
    if (m == 0u) return 0x3f800000u;
    const sb61_u32 M = m | 0x800000u;
    sb61_u32 q = (sb61_u32)(16777216.0f / sb61_bitsf(0x3f800000u | m));   // about 2^47 / M, in (2^23, 2^24)
    sb61_i32 rem = (sb61_i32)(0u - q * M);                                // 2^47 - q M
    while (rem < 0) { q--; rem += (sb61_i32)M; }
    while (rem >= (sb61_i32)M) { q++; rem -= (sb61_i32)M; }
    if (2 * rem > (sb61_i32)M) q++;
    if (q >= (1u << 24)) return 0x3f800000u;
    return (126u << 23) | (q - (1u << 23));
}
// sqrt of the table argument: idx < 2^23 -> x in [0.5, 1) = (2^23 + m) 2^-24; else x in [1, 2) = (2^23 + m) 2^-23
inline sb61_u32 sb61_cr_sqrt_tab(sb61_u32 idx) {
    const bool hi = idx >= (1u << 23);
    const sb61_u32 m = idx & 0x7fffffu, M = m | 0x800000u;
    // s = floor(sqrt(N)), N = M 2^23 (result s 2^-23) or M 2^24 (result s 2^-24)
    sb61_u32 s = (sb61_u32)(sb61_sqrt_estimate(sb61_bitsf((hi ? 0x3f800000u : 0x3f000000u) | m)) * (hi ? 8388608.0f : 16777216.0f));
    sb61_i32 rem = (sb61_i32)((M << (hi ? 23 : 24)) - s * s);              // N - s^2
    while (rem < 0) { s--; rem += (sb61_i32)(2u * s + 1u); }
    while (rem > (sb61_i32)(2u * s)) { rem -= (sb61_i32)(2u * s + 1u); s++; }
    if (rem > (sb61_i32)s) s++;
    if (!hi && s >= (1u << 24)) return 0x3f800000u;
    return ((hi ? 127u : 126u) << 23) | (s - (1u << 23));
}
// (q^2 * M) compared with 2^p, q < 2^25, M < 2^24: returns -1, 0, +1
inline int sb61_cmp_q2m_pow2(sb61_u64 q2, sb61_u64 M, int p) {
    sb61_u64 hi, lo;
    sb61_mul128(q2, M, hi, lo);
    const sb61_u64 phi = p >= 64 ? (1ull << (p - 64)) : 0ull, plo = p >= 64 ? 0ull : (1ull << p);
    if (hi != phi) return hi < phi ? -1 : 1;
    if (lo != plo) return lo < plo ? -1 : 1;
    return 0;
}
// 1 / sqrt of the table argument (same indexing as sb61_cr_sqrt_tab)
inline sb61_u32 sb61_cr_rsq_tab(sb61_u32 idx) {
    const sb61_u64 M = (sb61_u64)((idx & 0x7fffffu) | 0x800000u);
    // [1, 2): value = q 2^-24, q = RN(sqrt(2^71 / M)) in (2^23.5, 2^24]
    // [0.5, 1): value = q 2^-23, q = RN(sqrt(2^70 / M)) in [2^23, 2^23.5]
    const bool hi_half = idx >= (1u << 23);
    const int P = hi_half ? 71 : 70;
    const float xf = hi_half ? (float)M * sb61_bitsf(0x34000000u) : (float)M * sb61_bitsf(0x33800000u);   // x', exact
    sb61_u64 q = (sb61_u64)((hi_half ? 16777216.0f : 8388608.0f) / sb61_sqrt_estimate(xf));
    while (q > 0ull && sb61_cmp_q2m_pow2(q * q, M, P) > 0) q--;
    while (sb61_cmp_q2m_pow2((q + 1ull) * (q + 1ull), M, P) <= 0) q++;
    // round up iff (2q+1)^2 M < 2^(P+2)  (equality impossible)
    if (sb61_cmp_q2m_pow2((2ull * q + 1ull) * (2ull * q + 1ull), M, P + 2) < 0) q++;
    if (hi_half) {
        if (q >= (1ull << 24)) return 0x3f800000u;
        return (126u << 23) | (sb61_u32)(q - (1ull << 23));
    }
    return (127u << 23) | (sb61_u32)(q - (1ull << 23));
}

// ------------------------------------------------------------------ GPU sqrt / rsqrt / rcp (gpu::g_sqrt / g_rsq / g_rcp)
// Inputs the passes produce are >= 0 normal or zero; zero / non-finite / subnormal inputs follow the reference's
// fallbacks (std::sqrt / 1 / std::sqrt / 1 / x), correctly rounded.
inline float sb61_g_sqrt(sb61_alu_t alu, float x) {
#ifdef SB61_FAST_MATH
    (void)alu;
    return sb61_fast_sqrt(x);
#endif
    const sb61_u32 u = sb61_fbits(x);
    if (!(x > 0.0f) || (u & 0x7f800000u) == 0x7f800000u) {
        if (x == 0.0f) return x;
        if (x != x) return x;
        if (x < 0.0f) return sb61_bitsf(0xffc00000u);
        return x;   // +inf
    }
    const int e = (int)((u >> 23) & 255u);
    if (e == 0) {   // subnormal (not reached by the passes): correctly rounded via scaling by 2^24 (exact)
        const float y = x * 16777216.0f;
        const sb61_u32 uy = sb61_fbits(y);
        c)SB61",
R"SB61(onst int ey = (int)((uy >> 23) & 255u), uby = ey - 127, oddy = uby & 1;
        const sb61_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const int sh = oddy ? (uby + 1) / 2 : uby / 2;
        return sb61_ldexp_exact(sb61_bitsf(sb61_cr_sqrt_tab(idx)), sh - 12);
    }
    const int ub = e - 127, odd = ub & 1;
    const sb61_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb61_u32 t = sb61_cr_sqrt_tab(idx) + (sb61_u32)sb61_dev(alu, SB61_V_SQRT_DIFF, SB61_V_SQRT_UP, idx);
    return sb61_ldexp_exact(sb61_bitsf(t), sh);
}
inline float sb61_g_rsq(sb61_alu_t alu, float x) {
#ifdef SB61_FAST_MATH
    (void)alu;
    return sb61_fast_rsqrt(x);
#endif
    const sb61_u32 u = sb61_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 255 || e == 0) {   // fallback 1 / sqrt(x) (not reached by the passes)
        if (x == 0.0f) return (u >> 31) ? sb61_bitsf(0xff800000u) : sb61_bitsf(0x7f800000u);
        if (x != x || x < 0.0f) return sb61_bitsf(0x7fc00000u);
        if (e == 255) return 0.0f;
        // subnormal: the reference's 1.0f / std::sqrt(x), both correctly rounded
        const float y = x * 16777216.0f;
        const sb61_u32 uy = sb61_fbits(y);
        const int uby = (int)((uy >> 23) & 255u) - 127, oddy = uby & 1;
        const sb61_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const float s = sb61_ldexp_exact(sb61_bitsf(sb61_cr_sqrt_tab(idx)), (oddy ? (uby + 1) / 2 : uby / 2) - 12);
        const sb61_u32 us = sb61_fbits(s);
        return sb61_ldexp_exact(sb61_bitsf(sb61_cr_rcp_mant(us & 0x7fffffu)), 127 - (int)((us >> 23) & 255u));
    }
    const int ub = e - 127, odd = ub & 1;
    const sb61_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb61_u32 t = sb61_cr_rsq_tab(idx) + (sb61_u32)sb61_dev(alu, SB61_V_RSQ_DIFF, SB61_V_RSQ_UP, idx);
    return sb61_ldexp_exact(sb61_bitsf(t), -sh);
}
// dev: the GPU's deviation (0, +1, -1 ulp) at x's mantissa
inline float sb61_rcp_dev(float x, int dev) {
    const sb61_u32 u = sb61_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (x == 0.0f) return (u >> 31) ? sb61_bitsf(0xff800000u) : sb61_bitsf(0x7f800000u);
    if (e == 255) return (u & 0x7fffffu) ? x : sb61_bitsf(u & 0x80000000u);
    if (e == 0) {   // subnormal (not reached by the passes): the reference's 1.0f / x, correctly rounded
        const float y = x * sb61_bitsf(0x5f800000u);   // x 2^64, exact and normal
        const sb61_u32 uy = sb61_fbits(y);
        const int ey = (int)((uy >> 23) & 255u);
        const int k = 127 - ey + 64;                    // 1/x = RN(1/1.m) 2^k
        if (k > 128) return (u >> 31) ? sb61_bitsf(0xff800000u) : sb61_bitsf(0x7f800000u);
        const float r = sb61_ldexp_exact(sb61_bitsf(sb61_cr_rcp_mant(uy & 0x7fffffu)), k);
        return (u >> 31) ? -r : r;
    }
    const sb61_u32 m = u & 0x7fffffu;
    const sb61_u32 t = sb61_cr_rcp_mant(m) + (sb61_u32)dev;
    // ldexp(t, 127 - e): exact for a normal result; e >= 253 gives subnormals (rounded to nearest even)
    const float r = sb61_ldexp_rne(sb61_bitsf(t), 127 - e);
    return (u >> 31) ? -r : r;
}
inline float sb61_g_rcp(sb61_alu_t alu, float x) {
#ifdef SB61_FAST_MATH
    (void)alu;
    return 1.0f / x;
#else
    return sb61_rcp_dev(x, sb61_dev(alu, SB61_V_RCP_DIFF, SB61_V_RCP_UP, sb61_fbits(x) & 0x7fffffu));
#endif
}
#ifdef SB61_FAST_MATH
inline float sb61_g_div(sb61_alu_t alu, float a, float b) { (void)alu; return a / b; }
#else
inline float sb61_g_div(sb61_alu_t alu, float a, float b) { return a * sb61_g_rcp(alu, b); }   // gpu::g_div
#endif

// ------------------------------------------------------------------ exp2
// Q62 fixed point: 2^(j/32), ln 2, 1/k! (math constants, rounded to nearest)
inline sb61_u64 sb61_q62_mul(sb61_u64 a, sb61_u64 b) {   // (a * b) >> 62
    sb61_u64 hi, lo;
    sb61_mul128(a, b, hi, lo);
    return (hi << 2) | (lo >> 62);
}
inline sb61_u64 sb61_exp2_tab(int j) {
    switch (j) {
    case 0: return 0x4000000000000000ull; case 1: return 0x4166c34c5615d0ecull; case 2: return 0x42d561b3e6243d8aull;
    case 3: return 0x444c0740496d4294ull; case 4: return 0x45cae0f1f545eb73ull; case 5: return 0x47521cc5a2e6a9e0ull;
    case 6: return 0x48e1e9b9d588e19bull; case 7: return 0x4a7a77d47f7b84b1ull; case 8: return 0x4c1bf828c6dc54b8ull;
    case 9: return 0x4dc69cdceaa72a9cull; case 10: return 0x4f7a993048d088d7ull; case 11: return 0x513821818624b40cull;
    case 12: return 0x52ff6b54d8a89c75ull; case 13: return 0x54d0ad5a753e077cull; case 14: return 0x56ac1f752150a563ull;
    case 15: return 0x5891fac0e95612c8ull; case 16: return 0x5a827999fcef3242ull; case 17: return 0x5c7dd7a3b17dcf75ull;
    case 18: return 0x5e8451cfac061b5full; case 19: return 0x6096266533384a2bull; case 20: return 0x62b39508aa836d6full;
    case 21: return 0x64dcdec3371793d1ull; case 22: return 0x6712460a8fc24072ull; case 23: return 0x69540ec8f895722dull;
    case 24: return 0x6ba27e656b4eb57aull; case 25: return 0x6dfddbcbed791babull; case 26: return 0x70666f76154a7089ull;
    case 27: return 0x72dc8373be41a454ull; case 28: return 0x75606373ee921c97ull; case 29: return 0x77f25ccdee6d7ae6ull;
    case 30: return 0x7a92be8a92436616ull; default: return 0x7d41d96db915019dull;
    }
}
// (float)exp2((double)x): x = n + f, 2^f from the table and a degree-9 Taylor series in Q62 (error < 2^-58),
// rounded to nearest even (subnormal results included); the two listed inputs are the libm expression's exceptions.
// Equality on all 2^32 inputs: the ALU blob builder.
inline float sb61_exp2_dr(float x) {
    const sb61_u32 u = sb61_fbits(x);
    if (u == 0x3b429d37u) return sb61_bitsf(0x3f804384u);
    if (u == 0xbcf3a937u) return sb61_bitsf(0x3f7ac6b0u);
    const sb61_u32 a = u & 0x7fffffffu;
    const bool neg = (u >> 31) != 0u;
    if (a > 0x7f800000u) return sb61_bitsf(u | 0x00400000u);   // NaN (quieted)
    if (a == 0x7f800000u) return neg ? 0.0f : x;
    if (a < 0x30800000u) return 1.0f;                          // |x| < 2^-30
    if (!neg && a >= 0x43000000u) return sb61_bitsf(0x7f800000u);   // x >= 128
    if (neg && a >= 0x43200000u) return 0.0f;                  // x <= -160
    const int ex = (int)(a >> 23);
    const sb61_u64 M = (sb61_u64)((a & 0x7fffffu) | 0x800000u);
    const int E = ex - 150;   // x = +-M 2^E
    sb61_i64 I;               // integer part of |x|
    sb61_u64 F;               // fractional part of |x|, Q62
    if (E >= 0) { I = (sb61_i64)(M << E); F = 0ull; }
    else {
        const int d = -E;     // 1 .. 53
        I = d >= 24 ? 0 : (sb61_i64)(M >> d);
        const sb61_u64 fr = d >= 64 ? M : (M & ((1ull << d) - 1ull));
        F = fr << (62 - d);
    }
    sb61_i64 n;
    sb61_u64 f;
    if (!neg) { n = I; f = F; }
    else if (F == 0ull) { n = -I; f = 0ull; }
    else { n = -I - 1; f = (1ull << 62) - F; }
    const int j = (int)(f >> 57);
    const sb61_u64 r = f & ((1ull << 57) - 1ull);
    const sb61_u64 z = sb61_q62_mul(r, 0x2c5c85fdf473de6bull);
    sb61_u64 p = 0x00000b8ef1d2ab64ull;                                   // 1/9!
    p = 0x0000680680680680ull + sb61_q62_mul(z, p);                       // 1/8!
    p = 0x0003403403403403ull + sb61_q62_mul(z, p);                       // 1/7!
    p = 0x0016c16c16c16c17ull + sb61_q62_mul(z, p);                       // 1/6!
    p = 0x0088888888888889ull + sb61_q62_mul(z, p);                       // 1/5!
    p = 0x02aaaaaaaaaaaaabull + sb61_q62_mul(z, p);                       // 1/4!
    p = 0x0aaaaaaaaaaaaaabull + sb61_q62_mul(z, p);                       // 1/3!
    p = 0x2000000000000000ull + sb61_q62_mul(z, p);                       // 1/2!
    p = 0x4000000000000000ull + sb61_q62_mul(z, p);                       // 1/1!
    p = 0x4000000000000000ull + sb61_q62_mul(z, p);                       // 1/0!
    sb61_u64 y = sb61_q62_mul(sb61_exp2_tab(j), p);                       // 2^f in [1, 2), Q62
    if (y < (1ull << 62)) y = 1ull << 62;
    int nn = (int)n;
    if (nn >= -126) {
        sb61_u64 mant = y >> 39;
        const sb61_u64 rem = y & ((1ull << 39) - 1ull), hf = 1ull << 38;
        if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
        if (mant >= (1ull << 24)) { mant >>= 1; nn++; }
        if (nn > 127) return sb61_bitsf(0x7f800000u);
        return sb61_bitsf((sb61_u32)((nn + 127) << 23) | (sb61_u32)(mant & 0x7fffffull));
    }
    const int sh = 39 + (-126 - nn);   // > 39
    if (sh > 63) return 0.0f;
    sb61_u64 mant = y >> sh;
    const sb61_u64 rem = y & ((1ull << sh) - 1ull), hf = 1ull << (sh - 1);
    if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
    return sb61_bitsf((sb61_u32)mant);   // subnormal (a carry into 2^23 is the smallest normal, as it should be)
}
// gpu::g_exp2: the reference's value plus the GPU's measured +-1 ulp deviations for NEGATIVE x in the exponent range
// 87 .. 132 (|x| in [2^-40, 64)); x >= 0 (and NaN) get none in the shared model. Deviations are zero below binade 102 and in
// binade 103; above |x| = 1 the deviation equals that of the fractional part x - floor(x) - 1 (both proven exhaustively
// by the ALU blob builder against the reference's 46-binade tables).
inline float sb61_g_exp2(sb61_alu_t alu, float x) {
#ifdef SB61_FAST_MATH
    (void)alu;
    return sb61_fast_exp2(x);
#endif
    const float r = sb61_exp2_dr(x);
    if (!(x < 0.0f)) return r;
    sb61_u32 u = sb61_fbits(x);
    int e = (int)((u >> 23) & 255u);
    if (e < SB61_EXP_E0 || e > 132) return r;
    if (e >= 127) {
        const float xf = (x - sb61_floor(x)) - 1.0f;    // exact
        if (xf == -1.0f) return r;                      // integral x: no deviation
        u = sb61_fbits(xf);
        e = (int)((u >> 23) & 255u);
        if (e < SB61_EXP_E0) return r;
    }
    const int bi = e - SB61_EXP_E0;   // 0 .. 24
    const sb61_u32 idx = u & 0x7fffffu;
    if (!sb61_vbit(alu, SB61_V_EXP_DIFF + (sb61_u32)bi * 1048576u, idx)) return r;
    const int slot = sb61_alu_i32(alu, (sb61_u32)(SB61_H_EXPUP + bi));
    const bool up = slot >= 0 && sb61_vbit(alu, SB61_V_EXP_UP + (sb61_u32)slot * 1048576u, idx);
    return sb61_bitsf(sb61_fbits(r) + (up ? 1u : 0xffffffffu));
}

// ------------------------------------------------------------------ mask tables (Resources/rcam61/mfm61_mask.bin)
// What the four robustness mask passes need of the tables above, small: made from them by a PC program that also proves
// every entry against the functions above on all inputs. The kernels read them when their parameter mt is 1 (their
// buffer(1) then holds these tables, not the ALU blob); the results are the same bits.
//   EXP     float[256]    [n] = the largest x <= 0 whose exp2 gives the mask value n or more (one clean turning point each)
//   SQRT    float[1025]   [i] = the smallest y in [1, 4) with sqrt(y) >= 1 + i / 1024 (11 bits are all the guide keeps)
//   TIE     uint8[256]    the blob's ACC_TIE
//   UNORM8  float[65281]  the blob's UNORM8
//   RCP     2 bits x 2^23 the reciprocal's deviation at each mantissa
// and, behind SB61_MT_TOTAL, for the engine only: 2 bits x 2^24, the square root's deviations (sb61_mt_sqrt)
#define SB61_MT_MAGIC 0x314b534du   // "MSK1"
#define SB61_MT_EXP 16u
#define SB61_MT_SQRT 1040u
#define SB61_MT_TIE 5152u
#define SB61_MT_UNORM8 5408u
#define SB61_MT_RCP 266544u
#define SB61_MT_TOTAL 2363696u
#define SB61_MT_FILE 6558000u
// a pass's parameter mt: known when the kernels are compiled
#if defined(SB61_MASKS_ONLY)
#define SB61_MT(p) true
#elif defined(SB61_FAST)
#define SB61_MT(p) false
#else
#define SB61_MT(p) ((p) != 0)
#endif
inline float sb61_mt_f32(sb61_alu_t mt, sb61_u32 off, sb61_u32 i) { return ((SB61_DEV const float *)(mt + off))[i]; }
inline int sb61_mt_dev(sb61_alu_t mt, sb61_u32 off, sb61_u32 i) {
    const int d = (int)((sb61_u32)mt[off + (i >> 2)] >> ((i & 3u) * 2u)) & 3;
    return d == 3 ? -1 : d;
}
inline float sb61_mt_rcp(sb61_alu_t mt, float x) { r)SB61",
R"SB61(eturn sb61_rcp_dev(x, sb61_mt_dev(mt, SB61_MT_RCP, sb61_fbits(x) & 0x7fffffu)); }
// sb61_g_sqrt from the 2-bit table at `t` (x >= 0, normal or zero)
inline float sb61_mt_sqrt(sb61_alu_t t, float x) {
    const sb61_u32 u = sb61_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 0 || e == 255) return x > 0.0f ? sb61_sqrt_estimate(x) : x;
    const int ub = e - 127, odd = ub & 1;
    const sb61_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    return sb61_ldexp_exact(sb61_bitsf(sb61_cr_sqrt_tab(idx) + (sb61_u32)sb61_mt_dev(t, 0u, idx)), sh);
}
// sb61_g_sqrt(x) cut to 11 significant bits (toward zero), x >= 0: all that the fp16 export leaves of it
inline float sb61_mt_sqrt11(sb61_alu_t mt, float x) {
    const sb61_u32 u = sb61_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 0 || e == 255) return x > 0.0f ? sb61_sqrt_estimate(x) : x;
    const int ub = e - 127, odd = ub & 1;                                    // x = y 2^(ub - odd), y in [1, 4)
    const float y = sb61_bitsf(((sb61_u32)(127 + odd) << 23) | (u & 0x7fffffu));
    int i = (int)((sb61_sqrt_estimate(y) - 1.0f) * 1024.0f);
    i = sb61_clampi(i, 0, 1023);
    if (i < 1023 && y >= sb61_mt_f32(mt, SB61_MT_SQRT, (sb61_u32)i + 1u)) i++;
    else if (y < sb61_mt_f32(mt, SB61_MT_SQRT, (sb61_u32)i)) i--;
    return sb61_ldexp_exact(sb61_bitsf(0x3f800000u | ((sb61_u32)i << 13)), (ub - odd) / 2);
}
// the mask value (R8) of 1 - exp2(x), x <= 0
inline int sb61_mt_expval(sb61_alu_t mt, float x) {
    int n = sb61_clampi((int)((1.0f - sb61_native_exp2(x)) * 255.0f + 0.5f), 0, 255);
    while (n < 255 && x <= sb61_mt_f32(mt, SB61_MT_EXP, (sb61_u32)n + 1u)) n++;
    while (n > 0 && x > sb61_mt_f32(mt, SB61_MT_EXP, (sb61_u32)n)) n--;
    return n;
}

// ------------------------------------------------------------------ texture addressing
// gpu::fixcoord (sub_bits 8, round to nearest even, coord_dbl): q = RNE(((double)u * n - 0.5) * 256), evaluated
// exactly: u = +-M 2^E, so q = RNE(+-M n 2^(E+8) - 128). i0 = q >> 8 (floor), k = q & 255 (fraction k / 256).
struct Sb61Fix { int i0; int k; };
inline Sb61Fix sb61_fixcoord(float u, int n) {
#ifdef SB61_FAST_TEX
    {   // the texture unit's 8-bit sub-texel position, in float
        const int q = (int)sb61_floor(sb61_mad(u, (float)n, -0.5f) * 256.0f + 0.5f);
        Sb61Fix r;
        r.i0 = q >> 8;
        r.k = q & 255;
        return r;
    }
#endif
    // t = u n 256 as an exact pair: p 256 and the product's rounding error e 256. Its fraction is a multiple of p's last
    // place, which is more than e: e decides only a fraction of exactly one half
    const float p = u * (float)n, e = sb61_fma(u, (float)n, -p);
    const float t = p * 256.0f, fl = sb61_floor(t), d = (t - fl) - 0.5f;
    int q = (int)fl;
    if (d > 0.0f || (d == 0.0f && (e > 0.0f || (e == 0.0f && (q & 1) != 0)))) q++;
    q -= 128;
    Sb61Fix r;
    r.i0 = q >> 8;
    r.k = q & 255;
    return r;
}
// gpu::sample_nearest: floor(u * (float)w), clamped
inline int sb61_nearest_index(float u, int n) { return sb61_clampi((int)sb61_floor(u * (float)n), 0, n - 1); }

// ------------------------------------------------------------------ fp16 bilinear (gpu::sample_linear on f16, filt_q16 3)
// t[i]: the 4 texel values (x0,y0), (x1,y0), (x0,y1), (x1,y1); W[i] their 8.8-bit weight products (sum 65536)
inline float sb61_f16_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3) {
#ifdef SB61_FAST_TEX
    {
        const float k = 1.0f / 65536.0f;
        return ((t0 * (float)W0 + t1 * (float)W1) + (t2 * (float)W2 + t3 * (float)W3)) * k;
    }
#endif
    float tv[4] = {t0, t1, t2, t3};
    int Wv[4] = {W0, W1, W2, W3};
    float mx = 0.0f;
    bool fin = true;
    for (int i = 0; i < 4; ++i) {
        if ((sb61_fbits(tv[i]) & 0x7f800000u) == 0x7f800000u) fin = false;
        if (Wv[i] > 0) mx = sb61_max(mx, sb61_fabs(tv[i]));
    }
    if (!fin || mx == 0.0f) {
        // plain weighted sum (all weighted texels are +-0, or a texel is not finite): float products are exact
        // signed zeros / the same inf and NaN as the reference's double sum
        const float k = sb61_bitsf(0x37800000u);   // 2^-16
        float s = tv[0] * ((float)Wv[0] * k);
        s = sb61_mad(tv[1], (float)Wv[1] * k, s);
        s = sb61_mad(tv[2], (float)Wv[2] * k, s);
        s = sb61_mad(tv[3], (float)Wv[3] * k, s);
        return s;
    }
    const int E = (int)((sb61_fbits(mx) >> 23) & 255u) - 126;   // frexp exponent of mx (mx normal)
    sb61_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        if (Wv[i] == 0) continue;
        const sb61_u32 bt = sb61_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 0) continue;   // +-0 (texels are fp16 values: never fp32-subnormal)
        const sb61_i64 Mt = (sb61_i64)((bt & 0x7fffffu) | 0x800000u);
        const int sh = E + 127 - et;   // >= 1: trunc(t / 2^(E-23)) = Mt >> sh
        const sb61_i64 a = sh >= 31 ? 0 : (Mt >> sh);
        S += ((bt >> 31) ? -a : a) * (sb61_i64)Wv[i];
    }
    if (S == 0) return 0.0f;
    const sb61_u64 aS = (sb61_u64)(S < 0 ? -S : S);
    const int L = sb61_bitlen64(aS);
    sb61_i64 T = S;
    if (L > 21) T = (S >> (L - 21)) * ((sb61_i64)1 << (L - 21));   // floor to 21 bits below / at the lead
    sb61_i64 R = T;
    if (L > 17) R = -(((-T) >> (L - 17)) * ((sb61_i64)1 << (L - 17)));   // ceil to 2^(L-17)
    // value = R 2^(E - 39); R has <= 18 significant bits
    return sb61_ldexp_exact((float)R, E - 39);
}

// number of significant bits of a positive 32-bit integer (0 for 0)
inline int sb61_bitlen32(sb61_u32 v) {
#if defined(__METAL_VERSION__)
    return 32 - (int)metal::clz(v);
#else
    return v ? 32 - __builtin_clz(v) : 0;
#endif
}
// sb61_f16_bilerp in 32-bit integers, for finite texels: a texel of weight 0 must repeat one of weight > 0 (then the largest
// of the four is the largest weighted one). The texels in 2^-23 of the largest one's power of two, truncated toward zero
// (23 bits); their sum with the 8-bit weights of x, then of y, in two parts, hi 2^12 + lo; that floored to 21 bits, then
// raised to 17 = floor(sum / G + 15 / 16) G with G = 2^(bits of |sum| - 17). (At -2^n the bits count one too few: the
// sum is then a multiple of G either way.) ex: the largest texel's exponent field, sum in units of 2^(ex - 149) / 65536
inline float sb61_round17(int hi, int lo, int ex) {
    const int L = sb61_bitlen32((sb61_u32)(hi ^ (hi >> 31)));
    // fewer than 21 bits in hi (texels that nearly cancel): the sum's next bits are moved up from lo, zeros after them. The
    // unit G stays 2^(L - 5) / 65536 of the sum, and hi then holds all 21 bits, so one formula serves every sum
    const int z = L < 21 ? 21 - L : 0, zl = z < 12 ? z : 12, sh = L < 21 ? 0 : L - 21;
    const int h = (int)((((sb61_u32)hi << zl) | ((sb61_u32)lo >> (12 - zl))) << (z - zl));
    const int R = (h + (15 << sh)) >> (sh + 4);
    const float v = sb61_bitsf((sb61_u32)((int)sb61_fbits((float)R) + (L + ex - 170) * 8388608));   // R 2^k
    return R != 0 ? v : 0.0f;
}
// kx, ky of 256: the weights of the right and of the lower texels
inline float sb61_bilerp17(float t0, float t1, float t2, float t3, int kx, int ky) {
    const float mx = sb61_max(sb61_max(sb61_fabs(t0), sb61_fabs(t1)), sb61_max(sb61_fabs(t2), sb61_fabs(t3)));
    if (!(mx > 0.0f)) return 0.0f;
    const int ex = (int)(sb61_fbits(mx) >> 23);                          // mx in [1, 2) 2^(ex - 127)
    const float up = sb61_bitsf((sb61_u32)(276 - ex) << 23);             // 2^(149 - ex): the largest in [2^22, 2^23)
    // p (256 - k) + q k = 256 p + (q - p) k: half the products
    const int i0 = (int)(t0 * up), i1 = (int)(t1 * up), i2 = (int)(t2 * up), i3 = (int)(t3 * up);
    const int a = (int)((sb61_u32)i0 * 256u + (sb61_u32)((i1 - i0) * kx));   // |a|, |b| < 2^31
    const int b = (int)((sb61_u32)i2 * 256u + (sb61_u32)((i3 - i2) * kx));
    const int al = a & 4095, ah = a >> 12;
    const int lo = al * 256 + ((b & 4095) - al) * ky;
    return sb61_round17(ah * 256 + ((b >> 12) - ah) * ky + (lo >> 12), lo & 4095, ex);
}
// two texels
inline float sb61_lerp17(float t0, float t1, int k) {
    const float mx = sb61_max(sb61_fabs(t0), sb61_fabs(t1));
    if (!(mx > 0.0f)) return 0.0f;
    const int ex = (int)(sb61_fbits(mx) >> 23);
    const float up = sb61_bitsf((sb61_u32)(276 - ex) << 23);
    const int a = (int)(t0 * up) * (256 - k) + (int)(t1 * up) * k;       // times 256 = the sum
    return sb61_round17(a >> 4, (a & 15) << 8, ex);
}

// ------------------------------------------------------------------ fp32 bilinear (gpu::sample_linear lerp_mode 5)
// exact weighted sum, floored to 29 significant bits, then positive: round to 24 bits with ties toward zero,
// negative: truncate toward zero. Used only for the 10 x 2 noise LUT, where the sum of the (<= 2 non-zero) products
// is exact in 64 bits; *overflow is set when it is not (the engine checks every LUT beforehand: never).
inline float sb61_f32_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3, SB61_THREAD bool &overflow) {
#ifdef SB61_FAST_TEX
    {
        (void)overflow;
        const float k = 1.0f / 65536.0f;
        return ((t0 * (float)W0 + t1 * (float)W1) + (t2 * (float)W2 + t3 * (float)W3)) * k;
    }
#endif
    float tv[4] = {t0, t1, t2, t3};
    int Wv[4] = {W0, W1, W2, W3};
    int emin = 1000, emax = -1000;
    bool any = false, fin = true;
    for (int i = 0; i < 4; ++i) {
        const sb61_u32 bt = sb61_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 255) fin = false;
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        emin = e < emin ? e : emin;
        emax = e > emax ? e : emax;
        any = true;
    }
    const float k = sb61_bitsf(0x37800000u);   // 2^-16
    if (!fin || !any || emax - emin > 21) {
        if (fin && any) overflow = true;      // not exact in 64 bits: approximate (flagged)
        float s = tv[0] * ((float)Wv[0] * k);
        s = sb61_mad(tv[1], (float)Wv[1] * k, s);
        s = sb61_mad(tv[2], (float)Wv[2] * k, s);
        s = sb61_mad(tv[3], (float)Wv[3] * k, s);
        return s;
    }
    sb61_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        const sb61_u32 bt = sb61_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const sb61_i64 Mt = et == 0 ? (sb61_i64)(bt & 0x7fffffu) : (sb61_i64)((bt & 0x7fffffu) | 0x800000u);
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        const sb61_i64 v = Mt * (sb61_i64)Wv[i] * ((sb61_i64)1 << (e - emin));   // < 2^62
        S += (bt >> 31) ? -v : v;
    }
    if (S == 0) return 0.0f;
    const bool negS = S < 0;
    const sb61_u64 aS = (sb61_u64)(negS ? -S : S);
    const int L = sb61_bitlen64(aS);
    // floor (toward -inf) to 29 significant bits
    sb61_i64 Q = S;
    if (L > 29) Q = (S >> (L - 29)) * ((sb61_i64)1 << (L - 29));
    const sb61_u64 aQ = (sb61_u64)(Q < 0 ? -Q : Q);
    const int L2 = sb61_bitlen64(aQ);
    const int sh = L2 - 24;
    sb61_i64 R = Q;
    if (sh > 0) {
        if (Q > 0) {
            const sb61_i64 fr = Q & (((sb61_i64)1 << sh) - 1);
            bool up;
            if (sh >= 5) up = fr >= ((sb61_i64)17 << (sh - 5));
            else up = (fr << 5) >= ((sb61_i64)17 << sh);
            R = ((Q >> sh) + (up ? 1 : 0)) * ((sb61_i64)1 << sh);
        } else {
            R = -(((-Q) >> sh) * ((sb61_i64)1 << sh));
        }
    }
    // value = R 2^emin, R has <= 24 significant bits (25 after a carry: a power of two)
    const float fr = (float)R;   // exact
    return sb61_ldexp_exact(fr, emin);
}

// ------------------------------------------------------------------ unorm bilinear (gpu::sample_linear, unorm)
// exact integer sum with 8-bit weights, round to nearest even to 8)SB61",
R"SB61( (unorm8) / 7 (unorm10) fractional code bits, then
// the GPU's fixed -> float table
inline sb61_u32 sb61_unorm_q(int na, int nb, int nc, int nd, int kx, int ky, int fb_shift) {
    // (codes <= 1023: the sum stays below 2^26, 32 bits are enough)
    const int Sx = (na * (256 - kx) + nb * kx) * (256 - ky) + (nc * (256 - kx) + nd * kx) * ky;
    int q = Sx >> fb_shift;
    const int rem = Sx - (q << fb_shift), hf = 1 << (fb_shift - 1);
    if (rem > hf || (rem == hf && (q & 1))) q++;
    return (sb61_u32)q;
}

// ------------------------------------------------------------------ accumulate (unorm8 additive blend)
// a' = min(255, nearbyint(((double)a / 255 + (double)h) * 255)) with h = the fp16 (round toward zero) source. Exact:
// a + 255 h is a multiple of 2^-24, so the double expression (error < 2^-27) rounds like the exact value except at an
// exact tie, which needs 2 h odd: only h = 0.5 stays below the clamp (a < 128); those 256 results are the blob's
// ACC_TIE table (computed by the ALU blob builder with the reference expression; every (a, h) pair is checked there).
// Negative h (impossible: weight_scale > 0) clamps to 0.
inline sb61_u32 sb61_accum_rule(sb61_alu_t alu, bool mt, sb61_u32 a, sb61_u32 h) {
#ifndef SB61_FAST   // (the fast variant binds no tables; h = 0.5 needs an accumulation scale below 2 = a 1-frame burst)
    if (h == 0x3800u) return (sb61_u32)alu[(mt ? SB61_MT_TIE : (sb61_u32)sb61_alu_i32(alu, SB61_H_ACCTIE)) + a];
#else
    (void)alu;
    (void)mt;
#endif
    const sb61_u32 he = (h >> 10) & 0x1fu, hm = h & 0x3ffu;
    if (he == 31u) return (hm == 0u && (h & 0x8000u)) ? 0u : 255u;   // +inf / NaN: 255 (std::min(255, NaN) = 255)
    const sb61_i64 mant = he == 0u ? (sb61_i64)hm : (sb61_i64)(hm | 0x400u);
    const int ex = he == 0u ? 0 : (int)he - 1;         // value = mant 2^(ex - 24)
    sb61_i64 X = ((sb61_i64)a << 24) + ((h & 0x8000u) ? -(sb61_i64)255 * (mant << ex) : (sb61_i64)255 * (mant << ex));
    if (X <= 0) return 0u;
    sb61_i64 r = X >> 24;
    const sb61_i64 rem = X - (r << 24);
    if (rem > ((sb61_i64)1 << 23) || (rem == ((sb61_i64)1 << 23) && (r & 1))) r++;
    return (sb61_u32)(r > 255 ? 255 : r);
}


#define SB61_K_1EM6 sb61_bitsf(0x358637bdu)    // 1.0e-6f
#define SB61_K_1EM4 sb61_bitsf(0x38d1b717u)    // 0.0001f
#define SB61_K_5EM5 sb61_bitsf(0x3851b717u)    // 0.00005f
#define SB61_K_1_6 sb61_bitsf(0x3e2aaaabu)     // 1.0f / 6.0f
#define SB61_K_1_9 sb61_bitsf(0x3de38e39u)     // 1.0f / 9.0f
#define SB61_K_1_3 sb61_bitsf(0x3eaaaaabu)     // 1.0f / 3.0f
#define SB61_K_1_5 sb61_bitsf(0x3e4ccccdu)     // 1.0f / 5.0f
#define SB61_K_HLN2 sb61_bitsf(0x3f38aa3bu)    // (float)(0.5 / ln 2)
#define SB61_K_2EM32 sb61_bitsf(0x2f800000u)   // 2.0f / 8589934592.0f

// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct Sb61GuideP {
    int W, H, WB, GW, GH;
    int mode;        // 0 guide only (base frame), 1 guide + covariance, 2 covariance only
    int rggb;        // 1 = RGGB shader variant, 0 = BGGR
    int co0, co1;    // crop_offset
    float ts[4], gains[4], blt[4], fpbis[4], nsb[4], cov1[4], cov2[4];
    float gcp0;
    int qt;          // the frame's square-root table in the lut buffer (sb61_raw_sqrt), in floats; 0 = none
    int mt;          // 1: buffer(1) holds the mask tables (mfm61_gpu_model.h), 0: the ALU blob
};
struct Sb61RejectP {
    int GW, GH, tw, th, uw, uh;
    float ts[4], fso[4], unb_scale[2], nsb[4], rp[4];
    float unb_thr, boost, boost_thr, motion_thr;
    float rg[4];     // Rigid Flow (sb61_flow_at)
    int ax;          // 1: tcx / tcy hold the reference sample's axis values behind their coordinates (sb61_reject_pixel)
    int lt;          // the prepared noise-LUT samples in the lut buffer (SB61_LT_N x 4 floats), in floats; 0 = none
    int mt;          // as Sb61GuideP
};
struct Sb61DilateP {
    int GW, GH;
    float ts[4];
};
struct Sb61AccumP {
    int GW, GH;
    float aws;
    int mt;          // as Sb61GuideP
};
// per-frame merge (base = 0) and base-frame merge (base = 1) of the target rows [r0, r0 + rows_buf) held by the band
// buffers; the dispatch covers viewport rows [y0, y0 + rows) (target row VY + y), all viewport columns
struct Sb61MergeP {
    int W, H, WB, GW, GH, tw, th, rggb, base;
    int TWs, THs, VX, VY, VW, VH, y0, rows, r0, rows_buf;
    int co0, co1;
    float ts[4], fso[4], gains[4], blt[4], fbp[4], fpbis[4], kbp[4], its[2], ito[2];
    float aws;
    float rg[4];     // Rigid Flow (sb61_flow_at)
};
// denoise pass (pass 0 / 1) or final pass (final = 1, pass 2): input planes rows [ri0, ri0 + ri_n) of the target,
// output planes rows [ro0, ro0 + ro_n) (or, final, output rows of the viewport image starting at viewport row y0)
struct Sb61DenoiseP {
    int TWs, THs, VX, VY, VW, VH, GW, GH;
    int y0, rows, ri0, ri_n, ro0, ro_n, final_out;
    float ts[4], dil[4], ynm[4], its[2], ito[2], fb[4];
    float denoise, osm, lrf, grain, wts, wtb, black, white;
};

// ------------------------------------------------------------------ texel access (clamp to edge)
inline int sb61_u8_px(SB61_DEV const sb61_u8 *t, int w, int h, int x, int y) {
    return (int)t[sb61_clampi(y, 0, h - 1) * w + sb61_clampi(x, 0, w - 1)];
}
inline float sb61_hn_px(SB61_DEV const sb61_u16 *t, int w, int h, int stride, int x, int y, int c) {
    return sb61_h2f((sb61_u32)t[((sb61_i64)sb61_clampi(y, 0, h - 1) * w + sb61_clampi(x, 0, w - 1)) * stride + c]);
}
// bilinear of an fp16 texture with `stride` halfs per texel, the first n channels
// line: the caller expects positions on a texel row or column (the reference's own samples): the shorter forms
inline void sb61_sample_hn(SB61_DEV const sb61_u16 *t, int w, int h, int stride, int n, float u, float v, SB61_THREAD float *out,
                           bool line = false) {
    const Sb61Fix fx = sb61_fixcoord(u, w), fy = sb61_fixcoord(v, h);
    // (a neighbour of weight 0 is replaced by the texel beside it: sb61_bilerp17)
    const int x0 = sb61_clampi(fx.i0, 0, w - 1), x1 = fx.k != 0 ? sb61_clampi(fx.i0 + 1, 0, w - 1) : x0;
    const int y0 = sb61_clampi(fy.i0, 0, h - 1), y1 = fy.k != 0 ? sb61_clampi(fy.i0 + 1, 0, h - 1) : y0;
    SB61_DEV const sb61_u16 *a = t + ((sb61_i64)y0 * w + x0) * stride, *b = t + ((sb61_i64)y0 * w + x1) * stride;
    SB61_DEV const sb61_u16 *c0 = t + ((sb61_i64)y1 * w + x0) * stride, *d = t + ((sb61_i64)y1 * w + x1) * stride;
#ifdef SB61_FAST_TEX
    (void)line;
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < n; ++c)
        out[c] = sb61_f16_bilerp(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)b[c]), sb61_h2f((sb61_u32)c0[c]), sb61_h2f((sb61_u32)d[c]), W0, W1, W2, W3);
#else
    if (line && fx.k == 0 && fy.k == 0) {   // on a texel (11 bits: nothing to round)
        for (int c = 0; c < n; ++c) out[c] = sb61_h2f((sb61_u32)a[c]);
    } else if (line && (fx.k == 0 || fy.k == 0)) {
        SB61_DEV const sb61_u16 *e = fy.k == 0 ? b : c0;
        const int k = fx.k + fy.k;
        for (int c = 0; c < n; ++c) out[c] = sb61_lerp17(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)e[c]), k);
    } else {
        for (int c = 0; c < n; ++c)
            out[c] = sb61_bilerp17(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)b[c]), sb61_h2f((sb61_u32)c0[c]), sb61_h2f((sb61_u32)d[c]), fx.k, fy.k);
    }
#endif
}
#if !defined(SB61_FAST_TEX)
// one texel of a 4-channel fp16 texture (element i, a multiple of 4), read in one go: on a GPU four 16-bit reads cost more
// than the arithmetic that follows. Values, not arrays: those can end up in the GPU's stack memory
struct Sb61V4 { float x, y, z, w; };
inline Sb61V4 sb61_texel4(SB61_DEV const sb61_u16 *t, int i) {
    Sb61V4 o;
#if defined(__METAL_VERSION__) && !defined(SB61_SHIM)
    const uint2 q = *(device const uint2 *)(t + i);
    o.x = sb61_h2f(q.x & 0xffffu); o.y = sb61_h2f(q.x >> 16); o.z = sb61_h2f(q.y & 0xffffu); o.w = sb61_h2f(q.y >> 16);
#else
    o.x = sb61_h2f((sb61_u32)t[i]); o.y = sb61_h2f((sb61_u32)t[i + 1]); o.z = sb61_h2f((sb61_u32)t[i + 2]); o.w = sb61_h2f((sb61_u32)t[i + 3]);
#endif
    return o;
}
// bilinear between the texels a, b (above) and c, d (below); kx, ky of 256
inline Sb61V4 sb61_sample4(SB61_DEV const sb61_u16 *t, int a, int b, int c, int d, int kx, int ky) {
    const Sb61V4 p = sb61_texel4(t, a), q = sb61_texel4(t, b), r = sb61_texel4(t, c), s = sb61_texel4(t, d);
    Sb61V4 o;
    o.x = sb61_bilerp17(p.x, q.x, r.x, s.x, kx, ky);
    o.y = sb61_bilerp17(p.y, q.y, r.y, s.y, kx, ky);
    o.z = sb61_bilerp17(p.z, q.z, r.z, s.z, kx, ky);
    o.w = sb61_bilerp17(p.w, q.w, r.w, s.w, kx, ky);
    return o;
}
// between two texels; k of 256 towards b
inline Sb61V4 sb61_sample4_line(SB61_DEV const sb61_u16 *t, int a, int b, int k) {
    const Sb61V4 p = sb61_texel4(t, a), q = sb61_texel4(t, b);
    Sb61V4 o;
    o.x = sb61_lerp17(p.x, q.x, k);
    o.y = sb61_lerp17(p.y, q.y, k);
    o.z = sb61_lerp17(p.z, q.z, k);
    o.w = sb61_lerp17(p.w, q.w, k);
    return o;
}
#endif
// bilinear of an R8 unorm texture
inline float sb61_sample_u8_at(sb61_alu_t alu, SB61_DEV const sb61_u8 *t, int w, int h, Sb61Fix fx, Sb61Fix fy, bool mt) {
    const sb61_u32 q = sb61_unorm_q(sb61_u8_px(t, w, h, fx.i0, fy.i0), sb61_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                    sb61_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb61_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB61_FAST_TEX
    (void)alu;
    (void)mt;
    return sb61_fast_divc((float)q, 65280.0f, 1.0f / 65280.0f);   // q / (256 * 255)
#else
    if (mt) return sb61_mt_f32(alu, SB61_MT_UNORM8, q);
    return sb61_alu_f32(alu, SB61_H_UNORM8, q);
#endif
}
inline float sb61_sample_u8(sb61_alu_t alu, SB61_DEV const sb61_u8 *t, int w, int h, float u, float v, bool mt = false) {
    return sb61_sample_u8_at(alu, t, w, h, sb61_fixcoord(u, w), sb61_fixcoord(v, h), mt);
}
// the texel i / 255 of an R8 texture as the shader reads it (the correctly rounded quotient: 0 of 256 differ from the ALU
// table U8TOF)
inline float sb61_u8_tof(int i) {
    const float x = (float)i, inv = 1.0f / 255.0f, q = x * inv;
    return sb61_fma(sb61_fma(-q, 255.0f, x), inv, q);
}
// the 10 x 2 RGBA32F noise LUT
inline void sb61_sample_lut_at(SB61_DEV const float *lut, Sb61Fix fx, float v, SB61_THREAD float *out) {
    const Sb61Fix fy = sb61_fixcoord(v, 2);
    const int x0 = sb61_clampi(fx.i0, 0, 9), x1 = sb61_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb61_clampi(fy.i0, 0, 1), y1 = sb61_clampi(fy.i0 + 1, 0, 1);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb61_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                                 lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}
inline void sb61_sample_lut(SB61_DEV const float *lut, float u, float v, SB61_THREAD float *out) {
    sb61_sample_lut_at(lut, sb61_fixcoord(u, 10), v, out);
}
// the LUT's samples of one row at every sub-texel position: position q = i0 256 + k of [-256, 10 256) at q + 256; both
// ends are flat
#define SB61_LT_N 2816
inline int sb61_lt_index(float u) {
    const Sb61Fix fx = sb61_fixcoord(u, 10);
    return sb61_clampi(fx.i0 * 256 + fx.k + 256, 0, SB61_LT_N - 1);
}
// nearest texel of an fp16 plane texture held in band rows [r0, r0 + n) (stride halfs per texel, channel c)
inline float sb61_band_nearest(SB61_DEV const sb61_u16 *t, int w, int h, int r0, int n, int stride, int c, float u, float v) {
    const int x = sb61_nearest_index(u, w), y = sb61_nearest_index(v, h);
    const int yb = sb61_clampi(y - r0, 0, n - 1);
    return sb61_h2f((sb61_u32)t[((sb61_i64)yb * w + x) * stride + c]);
}

// ------------------------------------------------------------------ small helpers
inline float sb61_mixf(float a, )SB61",
R"SB61(float b, float t) {
    const float p = (b - a) * t;   // its own statement: never fused with the sum
    return a + p;
}
inline float sb61_clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
// fp16 export of a colour (round toward zero)
inline sb61_u32 sb61_h(float f) { return sb61_f2h(f, true); }

// ------------------------------------------------------------------ packed RAW10 texture (R8, nearest)
inline sb61_u32 sb61_pk_at(SB61_DEV const sb61_u8 *pk, int WB, int H, int x, int y) {
    return (sb61_u32)pk[(sb61_i64)sb61_clampi(y, 0, H - 1) * WB + sb61_clampi(x, 0, WB - 1)];
}
// textureGather at the texel corner (cx, cy): x=(cx-1,cy) y=(cx,cy) z=(cx,cy-1) w=(cx-1,cy-1)
inline void sb61_pk_gather(SB61_DEV const sb61_u8 *pk, int WB, int H, int cx, int cy, SB61_THREAD sb61_u32 *o) {
    o[0] = sb61_pk_at(pk, WB, H, cx - 1, cy);
    o[1] = sb61_pk_at(pk, WB, H, cx, cy);
    o[2] = sb61_pk_at(pk, WB, H, cx, cy - 1);
    o[3] = sb61_pk_at(pk, WB, H, cx - 1, cy - 1);
}
// texel corner of a gather at u: the texture unit's sub-texel position; corner gathers land on fraction 1/2
inline int sb61_gcorner(float u, int n) { return sb61_fixcoord(u, n).i0 + 1; }

// GetThreeBayerQuad (guide): the three 2x2 quads at pixel_pos - 2, pixel_pos, pixel_pos + 2; each (TL, TR, BL, BR)
inline void sb61_three_quads(SB61_DEV const sb61_u8 *pk, int WB, int H, float posx, float posy, float ts0, float ts1, int cox,
                             int coy, float rs2, float rs3, SB61_THREAD sb61_u32 *q /* [3][4] */) {
    const float ppx = sb61_mad(sb61_floor(posx * ts0 / 2.0f), 2.0f, (float)cox);
    const float ppy = sb61_mad(sb61_floor(posy * ts1 / 2.0f), 2.0f, (float)coy);
    const float spx = (sb61_floor(ppx / 4.0f) * 5.0f) * rs2, spy = (ppy + 1.0f) * rs3;
    const int type = ((int)(ppx + 1.5f)) % 4;
    sb61_u32 r1[4], r2[4], r3[4], r4[4], r5[4];
    const int cy = sb61_gcorner(spy, H);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(spx, WB), cy, r1);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(2.0f, rs2, spx), WB), cy, r2);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(4.0f, rs2, spx), WB), cy, r3);
    sb61_u32 v1[4], v2[4], v3[4];
    v1[0] = (r1[2] << 2) + (r3[2] & 3u); v1[2] = (r1[1] << 2) + (r3[1] & 3u);
    v1[1] = (r2[3] << 2) + ((r3[2] >> 2) & 3u); v1[3] = (r2[0] << 2) + ((r3[1] >> 2) & 3u);
    v2[0] = (r2[2] << 2) + ((r3[2] >> 4) & 3u); v2[2] = (r2[1] << 2) + ((r3[1] >> 4) & 3u);
    v2[1] = (r3[3] << 2) + ((r3[2] >> 6) & 3u); v2[3] = (r3[0] << 2) + ((r3[1] >> 6) & 3u);
    const float sp1x = sb61_mad(type < 2 ? -2.0f : 6.0f, rs2, spx);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sp1x, WB), cy, r4);
    if (type < 2) for (int k = 0; k < 4; ++k) r5[k] = r1[k];
    else sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(4.0f, rs2, sp1x), WB), cy, r5);
    const int sh = 6 - 2 * type;
    const sb61_u32 lx = r5[3] >> sh, ly = r5[0] >> sh;
    v3[0] = (r4[3] << 2) + (lx & 3u); v3[2] = (r4[0] << 2) + (ly & 3u);
    v3[1] = (r4[2] << 2) + ((lx >> 2) & 3u); v3[3] = (r4[1] << 2) + ((ly >> 2) & 3u);
    for (int k = 0; k < 4; ++k) {
        q[0 * 4 + k] = type < 2 ? v3[k] : v1[k];
        q[1 * 4 + k] = type < 2 ? v1[k] : v2[k];
        q[2 * 4 + k] = type < 2 ? v2[k] : v3[k];
    }
}

// bytes at .. at + 9 of a packed frame as little-endian words (the last one's upper half is not valid)
inline void sb61_pk_words(SB61_DEV const sb61_u8 *pk, int at, SB61_THREAD sb61_u32 &w0, SB61_THREAD sb61_u32 &w1, SB61_THREAD sb61_u32 &w2) {
#if defined(__METAL_VERSION__) && !defined(SB61_SHIM)
    // aligned 32-bit reads (on a GPU ten single bytes cost more); the fourth only where the bytes reach into it
    device const uint *p = (device const uint *)pk + (at >> 2);
    const uint k = ((uint)at & 3u) * 8u, a = p[0], b = p[1], c = p[2], d = k == 24u ? p[3] : 0u;
    w0 = k == 0u ? a : (a >> k) | (b << (32u - k));
    w1 = k == 0u ? b : (b >> k) | (c << (32u - k));
    w2 = k == 0u ? c : (c >> k) | (d << (32u - k));
#else
    SB61_DEV const sb61_u8 *g = pk + at;
    w0 = (sb61_u32)g[0] | ((sb61_u32)g[1] << 8) | ((sb61_u32)g[2] << 16) | ((sb61_u32)g[3] << 24);
    w1 = (sb61_u32)g[4] | ((sb61_u32)g[5] << 8) | ((sb61_u32)g[6] << 16) | ((sb61_u32)g[7] << 24);
    w2 = (sb61_u32)g[8] | ((sb61_u32)g[9] << 8);
#endif
}

// the same three quads and those of the rows above and below, q[row][quad][4], read directly: away from the frame's edges the
// shader's gathers give exactly the packed pixels (px, py): the middle quad's first pixel, px even; false: use the gathers
inline bool sb61_nine_quads(SB61_DEV const sb61_u8 *pk, int WB, int H, int px, int py, SB61_THREAD sb61_u32 *q /* [3][3][4] */) {
    const int x0 = px - 2, y0 = py - 2;
    if ((x0 & 1) != 0 || x0 < 8 || (x0 >> 2) * 5 + 20 > WB || y0 < 2 || y0 + 8 > H) return false;
    const bool o = (x0 & 3) != 0;                        // the six pixels lie in two packed groups, from pixel 0 or 2
    int at = (x0 >> 2) * 5 + (y0 - 1) * WB;              // (a packed frame has far fewer than 2^31 bytes)
#define SB61_QROW(t) \
    { \
        at += WB; \
        sb61_u32 w0, w1, w2;   /* the bytes 0 .. 3, 4 .. 7, 8 .. 11 of the two groups (10, 11: not used) */ \
        sb61_pk_words(pk, at, w0, w1, w2); \
        const sb61_u32 lo = ((w1 & 255u) | (w2 & 0xff00u)) >> (o ? 4 : 0);   /* group 2's low bits start at bit 8 */ \
        const sb61_u32 b2 = (w0 >> 16) & 255u, b3 = w0 >> 24, b5 = (w1 >> 8) & 255u, b6 = (w1 >> 16) & 255u; \
        q[t] = ((o ? b2 : w0 & 255u) << 2) | (lo & 3u); \
        q[t + 1] = ((o ? b3 : (w0 >> 8) & 255u) << 2) | ((lo >> 2) & 3u); \
        q[t + 4] = ((o ? b5 : b2) << 2) | ((lo >> 4) & 3u); \
        q[t + 5] = ((o ? b6 : b3) << 2) | ((lo >> 6) & 3u); \
        q[t + 8] = ((o ? w1 >> 24 : b5) << 2) | ((lo >> 8) & 3u); \
        q[t + 9] = ((o ? w2 & 255u : b6) << 2) | ((lo >> 10) & 3u); \
    }
    SB61_QROW(0) SB61_QROW(2) SB61_QROW(12) SB61_QROW(14) SB61_QROW(24) SB61_QROW(26)
#undef SB61_QROW
    return true;
}

// Get3x3FromPacked10 (merge): m[i * 3 + j] = raw pixel (px + i - 1, py + j - 1) as the shader reconstructs it
inline void sb61_get3x3(SB61_DEV const sb61_u8 *pk, int WB, int H, int px, int py, float fs2, float fs3, SB61_THREAD float *m) {
    const int type = px % 4;
    const int ppx = px / 4 * 5 + px % 4;
    float p1x = (float)ppx + (type == 0 ? -1.0f : 0.0f), p1y = (float)py;
    float p2x = p1x + 2.0f, p2y = p1y;
    float p3x = (float)((px + 1) / 4 * 5 + 4), p3y = (float)py;
    for (int row = 0; row < 2; ++row) {
        sb61_u32 a[4], b[4], c[4];
        sb61_pk_gather(pk, WB, H, sb61_gcorner(p1x * fs2, WB), sb61_gcorner(p1y * fs3, H), a);
        sb61_pk_gather(pk, WB, H, sb61_gcorner(p2x * fs2, WB), sb61_gcorner(p2y * fs3, H), b);
        if (type == 2) for (int k = 0; k < 4; ++k) c[k] = b[k];
        else sb61_pk_gather(pk, WB, H, sb61_gcorner(p3x * fs2, WB), sb61_gcorner(p3y * fs3, H), c);
        const int nrow = row == 0 ? 2 : 1;
        for (int rr = 0; rr < nrow; ++rr) {
            int iw, iz;
            if (row == 0) { iw = rr == 0 ? 3 : 0; iz = rr == 0 ? 2 : 1; }
            else { iw = 0; iz = 1; }
            const sb61_u32 A_w = a[iw], A_z = a[iz], B_w = b[iw], B_z = b[iz], C_z = c[iz];
            sb61_u32 m0, m1, m2;
            m0 = (A_w << 2) + (type == 0 ? (A_z >> 6) & 3u : (type == 3 ? (B_w >> 4) & 3u : (C_z >> (2 * type - 2)) & 3u));
            m1 = type == 0 ? (B_w << 2) + (C_z & 3u) : (type == 3 ? (A_z << 2) + ((B_w >> 6) & 3u) : (A_z << 2) + ((C_z >> (2 * type)) & 3u));
            m2 = type == 0 ? (B_z << 2) + ((C_z >> 2) & 3u) : (type == 3 ? (B_z << 2) + (C_z & 3u) : (B_w << 2) + ((C_z >> (2 * type + 2)) & 3u));
            const int j = row == 0 ? rr : 2;
            m[0 * 3 + j] = (float)m0; m[1 * 3 + j] = (float)m1; m[2 * 3 + j] = (float)m2;
        }
        p1y += 1.0f; p2y += 1.0f; p3y += 1.0f;
    }
}

// ------------------------------------------------------------------ guide pass
// the guide's black-corrected, white-balanced raw value and its square root, for the 1024 raw values of each of the four
// colour sites: table[(site * 1024 + raw) * 2 + {0, 1}] (filled per frame by the engine)
#define SB61_QT_FLOATS 8192
inline void sb61_raw_sqrt(sb61_alu_t alu, float raw, float gain, float blt, SB61_THREAD float &lin, SB61_THREAD float &root) {
    lin = sb61_max(0.0f, sb61_mad(raw, gain, blt));
    root = sb61_g_sqrt(alu, lin);
}
// the kernel covariance's functions: with the mask tables bound (the fast path) the hardware's, as in the fast merge
inline float sb61_c_sqrt(sb61_alu_t alu, bool mt, float x) { return mt ? sb61_sqrt_estimate(x) : sb61_g_sqrt(alu, x); }
inline float sb61_c_rsq(sb61_alu_t alu, bool mt, float x) { return mt ? 1.0f / sb61_sqrt_estimate(x) : sb61_g_rsq(alu, x); }
inline float sb61_c_div(sb61_alu_t alu, bool mt, float a, float b) { return mt ? a / b : sb61_g_div(alu, a, b); }
// one quad (v0 .. v3: TL, TR, BL, BR) of the guide's 3 x 3, weight w
inline void sb61_guide_tap(sb61_alu_t alu, SB61_THREAD const Sb61GuideP &P, SB61_DEV const float *lut, bool cov_only, sb61_u32 v0, sb61_u32 v1,
                           sb61_u32 v2, sb61_u32 v3, float w, SB61_THREAD float &sum, SB61_THREAD float *avg, SB61_THREAD float *m0,
                           SB61_THREAD float *m1, SB61_THREAD float &gd) {
    const sb61_u32 raw0 = P.rggb != 0 ? v0 : v3, raw3 = P.rggb != 0 ? v3 : v0;   // BGGR: .wyzx
    float lin0, lin3, s0, s1, s2, s3;
#if !defined(SB61_MASKS_ONLY)   // (the mask kernels always have the table)
    if (P.qt <= 0) {
        float l;
        sb61_raw_sqrt(alu, (float)raw0, P.gains[0], P.blt[0], lin0, s0);
        sb61_raw_sqrt(alu, (float)v1, P.gains[1], P.blt[1], l, s1);
        sb61_raw_sqrt(alu, (float)v2, P.gains[2], P.blt[2], l, s2);
        sb61_raw_sqrt(alu, (float)raw3, P.gains[3], P.blt[3], lin3, s3);
    } else
#endif
    {
        const sb61_u32 at = (sb61_u32)P.qt;
#if defined(SB61_MASKS_ONLY)   // (the table's linear values are these, in the same arithmetic)
        lin0 = sb61_max(0.0f, sb61_mad((float)raw0, P.gains[0], P.blt[0]));
        lin3 = sb61_max(0.0f, sb61_mad((float)raw3, P.gains[3], P.blt[3]));
#else
        lin0 = lut[at + raw0 * 2u];
        lin3 = lut[at + (3072u + raw3) * 2u];
#endif
        s0 = lut[at + raw0 * 2u + 1u];
        s1 = lut[at + (1024u + v1) * 2u + 1u];
        s2 = lut[at + (2048u + v2) * 2u + 1u];
        s3 = lut[at + (3072u + raw3) * 2u + 1u];
    }
    const float rgb0 = s0, rgb1 = s1 + s2, rgb2 = s3;
    const float t0 = rgb0 * 0.25f, t1 = rgb1 * 0.25f, t2 = rgb2 * 0.25f;
    sum = (t0 + t1) + t2;
    avg[0] = sb61_mad(rgb0, w, avg[0]);
    avg[1] = sb61_mad(rgb1, w, avg[1]);
    avg[2] = sb61_mad(rgb2, w, avg[2]);
    if (!cov_only) {
        m0[0] = m0[0] + rgb0; m0[1] = m0[1] + rgb1; m0[2] = m0[2] + rgb2;
        m1[0] = m1[0] + lin0;                  // sqrt(v) * sqrt(v) folded to v (single-site channels)
        m1[1] = sb61_mad(rgb1, rgb1, m1[1]);
        m1[2] = m1[2] + lin3;
    }
    gd = sb61_mad(sb61_fabs(s1 - s2), w, gd);
}
// o0: guide RGBA (modes 0, 1); o1: kernel covariance (modes 1, 2)
// (gx, gy): the pixel, tcx, tcy: its texture coordinate
inline void sb61_guide_pixel(sb61_alu_t alu, Sb61GuideP P, SB61_DEV const sb61_u8 *pk, SB61_DEV const float *lut, int gx, int gy, float tcx,
                             float tcy, SB61_THREAD float *o0, SB61_THREAD float *o1) {
    const bool cov_only = P.mode == 2;
    float m1[3] = {0.0f, 0.0f, 0.0f}, m0[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0.0f, 0.0f, 0.0f};
    float sums[9];
    float gd = 0.0f;
    sb61_u32 q9[36];
    const bool direct = sb61_nine_quads(pk, P.WB, P.H, 2 * gx + P.co0, 2 * gy + P.co1, q9);
    if (!direct) {
        sb61_three_quads(pk, P.WB, P.H, tcx, sb61_mad(-2.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9);
        sb61_three_quads(pk, P.WB, P.H, tcx, sb61_mad(0.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9 + 12);
        sb61_three_qu)SB61",
R"SB61(ads(pk, P.WB, P.H, tcx, sb61_mad(2.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9 + 24);
    }
    // the nine quads in raster order, written out: a loop over q9 keeps it in the GPU's stack memory (measured on a Radeon)
#define SB61_GTAP(n, w) sb61_guide_tap(alu, P, lut, cov_only, q9[4 * n], q9[4 * n + 1], q9[4 * n + 2], q9[4 * n + 3], w, sums[n], avg, m0, m1, gd);
    SB61_GTAP(0, 0.0625f) SB61_GTAP(1, 0.125f) SB61_GTAP(2, 0.0625f)
    SB61_GTAP(3, 0.125f) SB61_GTAP(4, 0.25f) SB61_GTAP(5, 0.125f)
    SB61_GTAP(6, 0.0625f) SB61_GTAP(7, 0.125f) SB61_GTAP(8, 0.0625f)
#undef SB61_GTAP
    float mean[3];
    {
        const float a0 = avg[0] * 0.25f, a1 = avg[1] * 0.25f, a2 = avg[2] * 0.25f;
        mean[0] = (a0 + a1) + a2;
        const float b0 = avg[0] * -0.25f, b2 = avg[2] * -0.25f;
        mean[1] = (b0 + a1) + b2;
        const float c0 = avg[0] * 0.5f, c2 = avg[2] * -0.5f;
        mean[2] = c0 + c2;
    }
    if (!cov_only) {
        const float n9 = SB61_K_1_9;
        float v[3];
        for (int c = 0; c < 3; ++c) {
            m0[c] = m0[c] * n9;
            m1[c] = m1[c] * n9;
            const float sq = m0[c] * m0[c];
            v[c] = m1[c] - sq;
        }
        const float dv = ((v[0] + v[1]) + v[2]) * n9;
        float sd = SB61_MT(P.mt) ? sb61_mt_sqrt11(alu, sb61_max(dv, 0.0f)) : sb61_g_sqrt(alu, sb61_max(dv, 0.0f));
        sd = sb61_max(sd, gd);
        const float impact = sb61_min(P.gcp0 * gd, 1.0f);
        const float ml0 = 0.5f * avg[1];
        o0[0] = sb61_mixf(mean[0], ml0, impact);
        o0[1] = sb61_mixf(mean[1], 0.0f, impact);
        o0[2] = sb61_mixf(mean[2], 0.0f, impact);
        o0[3] = sd;
    }
    if (P.mode == 0) return;   // the base frame's first guide pass writes the guide only
    float np[4];
    sb61_sample_lut(lut, sb61_mad(mean[0], P.nsb[0], P.nsb[2]), sb61_mad(1.0f, P.nsb[1], P.nsb[3]), np);
    gd = gd * sb61_c_div(alu, SB61_MT(P.mt), gd, gd + np[0]);
    float dxx = 0.0f, dyy = 0.0f, dxy = 0.0f;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float dx = sums[(y + 1) * 3 + (x + 1)] - sums[y * 3 + x];
            const float dy = sums[y * 3 + (x + 1)] - sums[(y + 1) * 3 + x];
            dxx = sb61_mad(dx, dx, dxx);
            dyy = sb61_mad(dy, dy, dyy);
            dxy = sb61_mad(dx, dy, dxy);
        }
    const float cv0 = dxx / 8.0f, cv1 = dyy / 8.0f, cv2 = dxy / 8.0f;
    const float c0 = 0.5f * (cv0 + cv1), c1 = 0.5f * (cv1 - cv0);
    const float sxx = c0 + cv2, syy = c0 - cv2, sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sqd = sb61_c_sqrt(alu, SB61_MT(P.mt), sb61_max(sb61_mad(diff, diff, (4.0f * sxy) * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f;
    const float e2 = (trace - sqd) * 0.5f;
    float ev10 = 1.0f, ev11 = 0.0f, ev20 = 0.0f, ev21 = 1.0f;
    const bool general = sb61_fabs(sxy) > 0.0001f;
    if (general) {
        const float a = sxy, b = e1 - sxx;
        const float inv = sb61_c_rsq(alu, SB61_MT(P.mt), sb61_mad(b, b, a * a));
        const float sg = sxy > 0.0f ? 1.0f : (sxy < 0.0f ? -1.0f : 0.0f);
        ev10 = (a * inv) * -sg;
        ev11 = (b * inv) * -sg;
        ev20 = -ev11;
        ev21 = ev10;
    } else if (sxx < syy) {
        ev10 = 0.0f; ev11 = 1.0f; ev20 = 1.0f; ev21 = 0.0f;
    }
    const float sv1 = sb61_c_sqrt(alu, SB61_MT(P.mt), e1), sv2 = sb61_c_sqrt(alu, SB61_MT(P.mt), sb61_max(e2, 0.0f));
    e1 = e1 * sb61_c_div(alu, SB61_MT(P.mt), e1, e1 + np[1]);
    const float sv1d = sb61_c_sqrt(alu, SB61_MT(P.mt), e1);
    const float coh = sb61_c_div(alu, SB61_MT(P.mt), sv1 - sv2, (sv1 + sv2) + SB61_K_1EM6);
    const float strength = sv1d;
    const float dom = sb61_max(strength, gd) - P.cov1[2];
    const float blur = sb61_clampf(sb61_mad(-dom, P.cov2[1], 1.0f), 0.0f, 1.0f);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    const float aniso = sb61_mixf(base, shr, sb61_min(coh, strength * 5.0f));
    const float s1 = sb61_mixf(aniso, bls, blur);
    const float s2 = sb61_mixf(sb61_mixf(base, str, coh), bls, blur);
    const float l1 = s1 * s1, l2 = s2 * s2;
    // transpose(R) * diag(l1, l2) * R as the reference GPU compiler evaluates it
    o1[0] = sb61_fma(ev11 * l2, ev11, (ev10 * l1) * ev10);
    o1[1] = sb61_fma(ev21 * l2, ev21, (ev20 * l1) * ev20);
    if (general) o1[2] = ev10 * sb61_fma(ev11, l2, -(ev11 * l1));
    else {
        const float a = (ev20 * l1) * ev10, b = (ev21 * l2) * ev11;
        o1[2] = a + b;
    }
}

// ------------------------------------------------------------------ rejection: 1 - weight
// SampleBicubic along one axis (coordinate u, size n, its inverse rn): the two weights and the two tap positions
inline void sb61_bicubic_axis(sb61_alu_t alu, bool mt, float u, float n, float rn, SB61_THREAD float *o) {
    const float x = sb61_mad(u, n, 0.5f);
    const float iuv = sb61_floor(x);
    const float f = x - iuv;
    const float s6 = SB61_K_1_6;
    const float w0 = s6 * sb61_mad(f, sb61_mad(f, -f + 3.0f, -3.0f), 1.0f);
    const float w1 = s6 * sb61_mad(f * f, sb61_mad(3.0f, f, -6.0f), 4.0f);
    const float w2 = s6 * sb61_mad(f, sb61_mad(f, sb61_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
    const float w3 = s6 * ((f * f) * f);
    o[0] = w0 + w1;
    o[1] = w2 + w3;
#ifndef SB61_FAST
    if (mt) {
        // the quotients only move the positions iuv + h, which keep far fewer bits: where the hardware's division, 2^-21 of
        // itself down and up (its error and the reference's together stay below that), gives one position, it is the exact
        // one; else the table
        const float q0 = w1 / o[0], q1 = w3 / o[1], dn = 1.0f - 4.76837158203125e-7f, up = 1.0f + 4.76837158203125e-7f;
        const float a0 = -1.0f + q0 * dn, b0 = -1.0f + q0 * up, a1 = 1.0f + q1 * dn, b1 = 1.0f + q1 * up;
        float s0 = iuv + a0, s1 = iuv + a1;
        const float t0 = iuv + b0, t1 = iuv + b1;
        if (!(s0 == t0 && s1 == t1)) {
            const float r0 = w1 * sb61_mt_rcp(alu, o[0]), r1 = w3 * sb61_mt_rcp(alu, o[1]);
            const float h0 = -1.0f + r0, h1 = 1.0f + r1;
            s0 = iuv + h0;
            s1 = iuv + h1;
        }
        o[2] = (s0 - 0.5f) * rn;
        o[3] = (s1 - 0.5f) * rn;
        return;
    }
#endif
    const float r0 = sb61_g_div(alu, w1, o[0]);
    const float r1 = sb61_g_div(alu, w3, o[1]);
    const float h0 = -1.0f + r0;
    const float h1 = 1.0f + r1;
    o[2] = ((iuv + h0) - 0.5f) * rn;
    o[3] = ((iuv + h1) - 0.5f) * rn;
}
// SampleBicubic of an RGBA16F guide from its two axes: 4 bilinear taps; keeps the y weights and the two row sums for the
// rejection
inline void sb61_bicubic(SB61_DEV const sb61_u16 *t, int w, int h, SB61_THREAD const float *ax, SB61_THREAD const float *ay,
                         SB61_THREAD float *out, SB61_THREAD float &gy0, SB61_THREAD float &gy1, SB61_THREAD float *top,
                         SB61_THREAD float *bot, bool line) {
    gy0 = ay[0];
    gy1 = ay[1];
#ifndef SB61_FAST_TEX
    // the columns and rows of the four samples (a neighbour of weight 0: the texel itself), as elements of t
    const Sb61Fix X0 = sb61_fixcoord(ax[2], w), X1 = sb61_fixcoord(ax[3], w), Y0 = sb61_fixcoord(ay[2], h), Y1 = sb61_fixcoord(ay[3], h);
    const int xa = sb61_clampi(X0.i0, 0, w - 1) * 4, xb = X0.k != 0 ? sb61_clampi(X0.i0 + 1, 0, w - 1) * 4 : xa;
    const int xc = sb61_clampi(X1.i0, 0, w - 1) * 4, xd = X1.k != 0 ? sb61_clampi(X1.i0 + 1, 0, w - 1) * 4 : xc;
    const int w4 = w * 4;
    const int ya = sb61_clampi(Y0.i0, 0, h - 1) * w4, yb = Y0.k != 0 ? sb61_clampi(Y0.i0 + 1, 0, h - 1) * w4 : ya;
    const int yc = sb61_clampi(Y1.i0, 0, h - 1) * w4, yd = Y1.k != 0 ? sb61_clampi(Y1.i0 + 1, 0, h - 1) * w4 : yc;
    Sb61V4 v0, v1, v2, v3;
    if (line && (X0.k == 0 || X1.k == 0) && (Y0.k == 0 || Y1.k == 0)) {
        // the reference's own samples: in each direction one of the two positions lies on a texel (tx, ty), which one depends
        // on the rounding of the coordinate; the other between two (fa, fb; ga, gb)
        const bool sx = X1.k != 0, sy = Y1.k != 0;   // the first position is the one on a texel
        const int tx = sx ? xa : xc, fa = sx ? xc : xa, fb = sx ? xd : xb, kx = sx ? X1.k : X0.k;
        const int ty = sy ? ya : yc, ga = sy ? yc : ya, gb = sy ? yd : yb, ky = sy ? Y1.k : Y0.k;
        const Sb61V4 ff = sb61_sample4(t, ga + fa, ga + fb, gb + fa, gb + fb, kx, ky);
        const Sb61V4 tf = sb61_sample4_line(t, ga + tx, gb + tx, ky), ft = sb61_sample4_line(t, ty + fa, ty + fb, kx), tt = sb61_texel4(t, ty + tx);
#define SB61_PICK(m) \
        { \
            const float f0 = sx ? tf.m : ff.m, f1 = sx ? ff.m : tf.m, t0 = sx ? tt.m : ft.m, t1 = sx ? ft.m : tt.m; \
            v0.m = sy ? t0 : f0; v1.m = sy ? t1 : f1; v2.m = sy ? f0 : t0; v3.m = sy ? f1 : t1; \
        }
        SB61_PICK(x) SB61_PICK(y) SB61_PICK(z) SB61_PICK(w)
#undef SB61_PICK
    } else {
        v0 = sb61_sample4(t, ya + xa, ya + xb, yb + xa, yb + xb, X0.k, Y0.k);
        v1 = sb61_sample4(t, ya + xc, ya + xd, yb + xc, yb + xd, X1.k, Y0.k);
        v2 = sb61_sample4(t, yc + xa, yc + xb, yd + xa, yd + xb, X0.k, Y1.k);
        v3 = sb61_sample4(t, yc + xc, yc + xd, yd + xc, yd + xd, X1.k, Y1.k);
    }
#define SB61_BC(k, m) \
    top[k] = sb61_mad(ax[0], v0.m, ax[1] * v1.m); \
    bot[k] = sb61_mad(ax[0], v2.m, ax[1] * v3.m); \
    out[k] = sb61_mad(ay[0], top[k], ay[1] * bot[k]);
    SB61_BC(0, x) SB61_BC(1, y) SB61_BC(2, z) SB61_BC(3, w)
#undef SB61_BC
#else
    const float g0[2] = {ax[0], ay[0]}, g1[2] = {ax[1], ay[1]}, p00[2] = {ax[2], ay[2]}, p11[2] = {ax[3], ay[3]};
    float s0[4], s1[4], s2[4], s3[4];
    sb61_sample_hn(t, w, h, 4, 4, p00[0], p00[1], s0, line);
    sb61_sample_hn(t, w, h, 4, 4, p11[0], p00[1], s1, line);
    sb61_sample_hn(t, w, h, 4, 4, p00[0], p11[1], s2, line);
    sb61_sample_hn(t, w, h, 4, 4, p11[0], p11[1], s3, line);
    for (int k = 0; k < 4; ++k) {
        const float tp = sb61_mad(g0[0], s0[k], g1[0] * s1[k]);
        const float bt = sb61_mad(g0[0], s2[k], g1[0] * s3[k]);
        top[k] = tp;
        bot[k] = bt;
        out[k] = sb61_mad(g0[1], tp, g1[1] * bt);
    }
#endif
}

// the frame's flow (texture units) at the normalised coordinate (tcx, tcy): the texel the flow_scale_offset lookup
// selects; lfv = its local flow variation. Rigid Flow (rg[0] = the tile stride > 0; 0 = the reference's translation): the
// texel's 4th channel is s = sin(theta) of the tile's rotation about its centre, (stride i + rg[1], stride j + rg[2]) in
// guide px. At r px from that centre the tile moves by d + (R - I) r, with
// 1 - cos(theta) = s^2 / 2 + s^4 / 8 (|theta| <= 0.42: within 0.005 px over a tile).
inline void sb61_flow_at(SB61_DEV const sb61_u16 *flow, float tcx, float tcy, SB61_THREAD const float *fso, int tw, int th,
                         int GW, int GH, SB61_THREAD const float *rg, SB61_THREAD float &f0, SB61_THREAD float &f1,
                         SB61_THREAD float &lfv) {
    const int fx = sb61_nearest_index(sb61_mad(tcx, fso[0], fso[2]), tw);
    const int fy = sb61_nearest_index(sb61_mad(tcy, fso[1], fso[3]), th);
    const int fi = (fy * tw + fx) * 4;
    f0 = sb61_h2f((sb61_u32)flow[fi]);
    f1 = sb61_h2f((sb61_u32)flow[fi + 1]);
    lfv = sb61_h2f((sb61_u32)flow[fi + 2]);
    if (rg[0] > 0.0f) {
        const float s = sb61_h2f((sb61_u32)flow[fi + 3]), e8 = 0.125f * s * s;
        const float c1 = s * s * (0.5f + e8);
        const float px = tcx * (float)GW, py = tcy * (float)GH;
        const float rx = px - sb61_mad(rg[0], (float)fx, rg[1]);
        const float ry = py - sb61_mad(rg[0], (float)fy, rg[2]);
        const float ax = c1 * rx, ay = s * ry, bx = s * rx, by = c1 * ry;
        f0 = f0 - (ax + ay) / (float)GW;
        f1 = f1 + (bx - by) / (float)GH;
    }
}

// tx, ty: the column's and the row's texture coordinate, followed (P.ax = 1) by the axis values of the reference sample
// there, axx, axy (sb61_bicubic_axis:)SB61",
R"SB61( the same for every frame)
// the R8 value the pass stores
inline sb61_u32 sb61_reject_pixel(sb61_alu_t alu, Sb61RejectP P, SB61_DEV const sb61_u16 *bg, SB61_DEV const sb61_u16 *ag,
                               SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *unb, SB61_DEV const float *lut, float tcx, float tcy,
                               SB61_DEV const float *axx, SB61_DEV const float *axy) {
    float fl0, fl1, lfv;
    sb61_flow_at(flow, tcx, tcy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, fl0, fl1, lfv);
    const float wu = tcx + fl0, wv = tcy + fl1;
    float unblocker = sb61_sample_u8(alu, unb, P.uw, P.uh, tcx * P.unb_scale[0], tcy * P.unb_scale[1], SB61_MT(P.mt));
    bool prior = false;
    if (lfv < P.unb_thr) unblocker = 0.0f;
    if (lfv > P.motion_thr) prior = true;
    float R[4], C[4], topR[4], botR[4], topC[4], botC[4], gy0R, gy1R, gy0C, gy1C;
    float ax[4], ay[4];
#if defined(SB61_MASKS_ONLY)   // (the mask kernels always have the prepared values: no other code, no stack memory for it)
    const bool prepared = true;
#else
    const bool prepared = P.ax != 0;
#endif
    if (prepared) {
        for (int i = 0; i < 4; ++i) { ax[i] = axx[i]; ay[i] = axy[i]; }
    } else {
        sb61_bicubic_axis(alu, SB61_MT(P.mt), tcx, P.ts[0], P.ts[2], ax);
        sb61_bicubic_axis(alu, SB61_MT(P.mt), tcy, P.ts[1], P.ts[3], ay);
    }
    sb61_bicubic(bg, P.GW, P.GH, ax, ay, R, gy0R, gy1R, topR, botR, true);
    sb61_bicubic_axis(alu, SB61_MT(P.mt), wu, P.ts[0], P.ts[2], ax);
    sb61_bicubic_axis(alu, SB61_MT(P.mt), wv, P.ts[1], P.ts[3], ay);
    sb61_bicubic(ag, P.GW, P.GH, ax, ay, C, gy0C, gy1C, topC, botC, false);
    float np[4];
    if (prepared) {
        const int at = P.lt + 4 * sb61_lt_index(sb61_mad(R[0], P.nsb[0], P.nsb[2]));
        for (int i = 0; i < 4; ++i) np[i] = lut[at + i];
    } else {
        sb61_sample_lut(lut, sb61_mad(R[0], P.nsb[0], P.nsb[2]), sb61_mad(0.0f, P.nsb[1], P.nsb[3]), np);
    }
    float sd = sb61_min(R[3], C[3]);
    const float min_sd = np[3];
    float boost = 1.0f;
    if (sd > P.boost_thr * min_sd && prior) boost = P.boost;
    sd = sb61_max(sd, min_sd);
    float q2[3], qn[3], d2[3];
    for (int c = 0; c < 3; ++c) {
        const float n2 = np[c] * 2.0f;
        float d;
        if (c == 0) d = C[0] - R[0];
        else {   // (C - g1y * bot_R) - g0y * top_R
            const float b = gy1R * botR[c];
            const float t = gy0R * topR[c];
            d = (C[c] - b) - t;
        }
        const float q = d * d;
        q2[c] = q;
        qn[c] = q + n2;
    }
#ifndef SB61_FAST
    if (SB61_MT(P.mt)) {
        // the unblocker's mask value; the pass stores the larger one (1 - min(1 - unblocker, w) falls as either rises)
        const sb61_u32 ub = sb61_to_unorm8(1.0f - (1.0f - unblocker));
        const float s2 = sd * sd, scale = P.rp[0] * boost;
        // with the hardware's own divisions the exponent is off by less than 2^-20 of itself: where the mask value is the
        // same at both ends of twice that range, it is the exact one
        for (int c = 0; c < 3; ++c) d2[c] = q2[c] * (q2[c] / qn[c]);
        const float a = (((d2[0] + d2[1]) + d2[2]) / s2) * scale;
        if (P.rp[1] == 0.0f && a >= 0.0f && a < 1.0e30f) {
            const float da = a * 1.9073486328125e-6f;   // 2^-19
            const int n = sb61_mt_expval(alu, -a);
            const bool lo = n == 255 || -(a + da) > sb61_mt_f32(alu, SB61_MT_EXP, (sb61_u32)n + 1u);
            const bool hi = n == 0 || -(a - da) <= sb61_mt_f32(alu, SB61_MT_EXP, (sb61_u32)n);
            if (lo && hi) return (sb61_u32)n > ub ? (sb61_u32)n : ub;
        }
        for (int c = 0; c < 3; ++c) d2[c] = q2[c] * (q2[c] * sb61_mt_rcp(alu, qn[c]));
        float dist = (d2[0] + d2[1]) + d2[2];
        dist = (dist * sb61_mt_rcp(alu, s2)) * scale;
        const float x = sb61_min(-dist + P.rp[1], 0.0f);
        const sb61_u32 n = x != x ? 0u : (sb61_u32)sb61_mt_expval(alu, x);   // (NaN: the unblocker alone)
        return n > ub ? n : ub;
    }
#endif
    for (int c = 0; c < 3; ++c) d2[c] = q2[c] * sb61_g_div(alu, q2[c], qn[c]);
    float dist = (d2[0] + d2[1]) + d2[2];
    dist = sb61_g_div(alu, dist, sd * sd);
    dist = dist * (P.rp[0] * boost);
    const float w = sb61_g_exp2(alu, sb61_min(-dist + P.rp[1], 0.0f));
    const float weight = sb61_min(1.0f - unblocker, w);
    return sb61_to_unorm8(1.0f - weight);
}

// ------------------------------------------------------------------ dilate
inline float sb61_dilate_pixel(sb61_alu_t alu, Sb61DilateP P, SB61_DEV const sb61_u8 *rej, float tcx, float tcy) {
    (void)alu;
    float r = 0.0f, g[4];
    // textureGather at -1.5, 0.5, 1.5 texels from the centre, each way: the first of its two columns / rows
    const float off[3] = {-1.5f, 0.5f, 1.5f};
    int cx[3], cy[3];
    for (int i = 0; i < 3; ++i) {
        cx[i] = sb61_fixcoord(sb61_mad(off[i], P.ts[2], tcx), P.GW).i0;
        cy[i] = sb61_fixcoord(sb61_mad(off[i], P.ts[3], tcy), P.GH).i0;
    }
// (x0, y1), (x1, y1), (x1, y0), (x0, y0)
#define SB61_G(ix, iy) \
    g[0] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix], cy[iy] + 1)); \
    g[1] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix] + 1, cy[iy] + 1)); \
    g[2] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix] + 1, cy[iy])); \
    g[3] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix], cy[iy]))
#define SB61_DOT4 (((g[0] + g[1]) + g[2]) + g[3])
    SB61_G(0, 0); r += SB61_DOT4;
    SB61_G(1, 0); r += SB61_DOT4;
    SB61_G(2, 0); r += g[2]; r += g[1];
    SB61_G(0, 1); r += SB61_DOT4;
    SB61_G(1, 1); r += SB61_DOT4;
    SB61_G(2, 1); r += g[2]; r += g[1];
    SB61_G(0, 2); r += g[0]; r += g[1];
    SB61_G(1, 2); r += g[0]; r += g[1];
    SB61_G(2, 2); r += g[1];
#undef SB61_G
#undef SB61_DOT4
    r = r * SB61_K_1_3;
    return 1.0f - r;
}

// ------------------------------------------------------------------ accumulated weights (+= dilated / weight scale)
inline sb61_u32 sb61_accum_pixel(sb61_alu_t alu, Sb61AccumP P, SB61_DEV const sb61_u8 *dil, float tcx, float tcy, sb61_u32 a) {
    const float s = sb61_sample_u8(alu, dil, P.GW, P.GH, tcx, tcy, SB61_MT(P.mt));
    const float src = s / P.aws;
    return sb61_accum_rule(alu, SB61_MT(P.mt), a, sb61_f2h(src, true));
}

// ------------------------------------------------------------------ merge
inline float sb61_kernel_weight(sb61_alu_t alu, int i, int j, float subx, float suby, float cx, float cy, float cz) {
    const float ox = subx + (float)(i - 1), oy = suby + (float)(j - 1);
    const float a = (ox * ox) * cx, b = (oy * oy) * cy;
    const float c = ((2.0f * cz) * ox) * oy;
    const float kd = (a + b) + c;
    return sb61_g_exp2(alu, -0.5f * kd) + SB61_K_5EM5;
}
inline float sb61_zoom_tc(float t) { return (t - 0.5f) + 0.5f; }

// one frame's contribution at viewport coordinate (tcx, tcy): colour + weights (frame weight applied).
// base: the base-frame variant (zero flow, no rejection, kernel blurring by the accumulated weights)
inline void sb61_merge_contrib(sb61_alu_t alu, Sb61MergeP P, SB61_DEV const sb61_u8 *pk, SB61_DEV const sb61_u16 *cov,
                               SB61_DEV const sb61_u8 *dil, SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *accw,
                               float tcx, float tcy, SB61_THREAD float *col, SB61_THREAD float *wts) {
    const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
    float fw = 1.0f;
    float su = zx, sv = zy;
    if (!P.base) {
        fw = sb61_sample_u8(alu, dil, P.GW, P.GH, zx, zy);
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, f0, f1, lfv);
        su = zx + f0;
        sv = zy + f1;
        const bool outside = sb61_fabs(su - 0.5f) > 0.5f || sb61_fabs(sv - 0.5f) > 0.5f;
        fw *= outside ? 0.0f : 1.0f;
#ifdef SB61_FAST
        if (fw == 0.0f) {   // rejected / outside: no contribution (the exact path adds the same zeros through the blend)
            col[0] = col[1] = col[2] = 0.0f;
            wts[0] = wts[1] = wts[2] = 0.0f;
            return;
        }
#endif
    } else {
        su = zx + 0.0f;
        sv = zy + 0.0f;
    }
    su = sb61_max(su, P.fbp[0]);
    sv = sb61_max(sv, P.fbp[1]);
    su = sb61_min(su, P.fbp[2]);
    sv = sb61_min(sv, P.fbp[3]);
    float cv[3];
    sb61_sample_hn(cov, P.GW, P.GH, 3, 3, su, sv, cv);
    if (P.base) {
        const float a = sb61_sample_u8(alu, accw, P.GW, P.GH, zx, zy);
        const float wsf = a * P.aws;
        if (wsf < P.kbp[0]) { cv[0] *= P.kbp[1]; cv[1] *= P.kbp[1]; cv[2] *= P.kbp[1]; }
    }
    const float csx = su * P.ts[0], csy = sv * P.ts[1];
    const int px = (int)csx + P.co0, py = (int)csy + P.co1;
    const float subx = (sb61_floor(csx) + 0.5f) - csx, suby = (sb61_floor(csy) + 0.5f) - csy;
    float m[9];
    sb61_get3x3(pk, P.WB, P.H, px, py, P.fpbis[2], P.fpbis[3], m);
    float w[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[i * 3 + j] = sb61_kernel_weight(alu, i, j, subx, suby, cv[0], cv[1], cv[2]);
    int type = 2 * (py & 1) + (px & 1);
    if (P.rggb) type = 3 - type;
    // gains_reorder: type 0 rbga, 1 brag, 2 garb, 3 agbr; intensities_rggb: type 0 rbga, 1 garb, 2 brag, 3 agbr
    int gro[4], iro[4];
    if (type == 0) { gro[0] = 0; gro[1] = 2; gro[2] = 1; gro[3] = 3; iro[0] = 0; iro[1] = 2; iro[2] = 1; iro[3] = 3; }
    else if (type == 1) { gro[0] = 2; gro[1] = 0; gro[2] = 3; gro[3] = 1; iro[0] = 1; iro[1] = 3; iro[2] = 0; iro[3] = 2; }
    else if (type == 2) { gro[0] = 1; gro[1] = 3; gro[2] = 0; gro[3] = 2; iro[0] = 2; iro[1] = 0; iro[2] = 3; iro[3] = 1; }
    else { gro[0] = 3; gro[1] = 1; gro[2] = 2; gro[3] = 0; iro[0] = 3; iro[1] = 1; iro[2] = 2; iro[3] = 0; }
    const float gr0 = P.gains[gro[0]], gr1 = P.gains[gro[1]], gr2 = P.gains[gro[2]], gr3 = P.gains[gro[3]];
    const float br0 = P.blt[gro[0]], br1 = P.blt[gro[1]], br2 = P.blt[gro[2]], br3 = P.blt[gro[3]];
    const float wc0 = w[0 * 3 + 0], wc1 = w[0 * 3 + 2], wc2 = w[2 * 3 + 0], wc3 = w[2 * 3 + 2];
    const float wud0 = w[1 * 3 + 0], wud1 = w[1 * 3 + 2];
    const float wlr0 = w[0 * 3 + 1], wlr1 = w[2 * 3 + 1];
    float I[4], Wr[4];
    {
        const float a0 = sb61_mad(m[0 * 3 + 0], gr0, br0), a1 = sb61_mad(m[0 * 3 + 2], gr0, br0);
        const float a2 = sb61_mad(m[2 * 3 + 0], gr0, br0), a3 = sb61_mad(m[2 * 3 + 2], gr0, br0);
        I[0] = sb61_fma(a3, wc3, sb61_fma(a2, wc2, sb61_fma(a1, wc1, a0 * wc0)));
        const float b0 = sb61_mad(m[1 * 3 + 0], gr1, br1), b1 = sb61_mad(m[1 * 3 + 2], gr1, br1);
        { const float p = b0 * wud0, q = b1 * wud1; I[1] = p + q; }
        const float c0 = sb61_mad(m[0 * 3 + 1], gr2, br2), c1 = sb61_mad(m[2 * 3 + 1], gr2, br2);
        { const float p = c0 * wlr0, q = c1 * wlr1; I[2] = p + q; }
        I[3] = sb61_mad(m[1 * 3 + 1], gr3, br3) * w[1 * 3 + 1];
        Wr[0] = ((wc0 + wc1) + wc2) + wc3;
        Wr[1] = wud0 + wud1;
        Wr[2] = wlr0 + wlr1;
        Wr[3] = w[1 * 3 + 1];
    }
    const float Is0 = I[iro[0]], Is1 = I[iro[1]], Is2 = I[iro[2]], Is3 = I[iro[3]];
    const float Ws0 = Wr[iro[0]], Ws1 = Wr[iro[1]], Ws2 = Wr[iro[2]], Ws3 = Wr[iro[3]];
    col[0] = Is0 * fw;
    col[1] = (Is1 + Is2) * fw;
    col[2] = Is3 * fw;
    wts[0] = Ws0 * fw;
    wts[1] = (Ws1 + Ws2) * fw;
    wts[2] = Ws3 * fw;
}

// fp16 additive blend (ONE, ONE): source and result toward zero
inline sb61_u32 sb61_blend_add16(sb61_u32 dst, float src) {
    const float s = sb61_h2f(sb61_f2h(src, true));
    return sb61_f2h(sb61_h2f(dst) + s, true);
}
// fp16 blend (SRC_ALPHA, SRC_COLOR) of the base merge: src.r * src.a + dst * src.r with an fp16 (toward zero) source.
// Exact (reference GPU, measured): exact products, the smaller one truncated toward zero at the larger one's fp32 ulp,
// exact sum, fp32 toward zero, fp16 toward zero. Double precision: CPU (exact path) only.
inline sb61_u32 sb61_blend_alpha_color16(float sr, float sa, sb61_u32 dst_bits) {
    const float dst = sb61_h2f(dst_bits);
#if defined(__METAL_VERSION__) )SB61",
R"SB61(|| defined(SB61_FAST)
    return sb61_f2h(sr * sa + dst * sr, true);
#else
    const double p = (double)sr * sa, q = (double)dst * sr;
    const double big = std::fabs(p) >= std::fabs(q) ? p : q, sm = std::fabs(p) >= std::fabs(q) ? q : p;
    double r = big;
    if (big != 0.0) {
        const double u = std::ldexp(1.0, std::ilogb(big) - 23);
        r = big + std::trunc(sm / u) * u;
    }
    float f = (float)r;   // toward zero
    if (std::fabs((double)f) > std::fabs(r)) f = std::nextafter(f, 0.0f);
    return sb61_f2h(f, true);
#endif
}

// ------------------------------------------------------------------ bilateral denoise / final
inline void sb61_to_yuv(SB61_THREAD float *c) {
    const float r = c[0], g = c[1], b = c[2];
    c[0] = sb61_fma(0.0721923f, b, sb61_fma(0.7151688f, g, 0.2126390f * r));
    c[1] = sb61_fma(0.0721923f, b, sb61_fma(0.7151688f, g, -0.7873610f * r));
    c[2] = sb61_fma(-0.9278077f, b, sb61_fma(0.7151688f, g, 0.2126390f * r));
}
inline void sb61_from_yuv(SB61_THREAD float *c) {
    const float y = c[0], u = c[1], v = c[2];
    c[0] = sb61_fma(0.0f, v, sb61_fma(-1.0f, u, 1.0f * y));
    c[1] = sb61_fma(0.100944f, v, sb61_fma(0.297327f, u, 1.0f * y));
    c[2] = sb61_fma(-1.0f, v, sb61_fma(0.0f, u, 1.0f * y));
}
inline float sb61_smoothstep_q(float x) {   // smoothstep(0.25, 0.5, x): (x - 0.25) / 0.25 is exact as * 4
    const float t = sb61_clampf((x - 0.25f) * 4.0f, 0.0f, 1.0f);
    return (t * t) * (3.0f - 2.0f * t);
}
inline float sb61_weyl_hash(int cx, int cy) {
    const sb61_i32 x = (sb61_i32)((sb61_u32)0x3504f333u * (sb61_u32)cx * (sb61_u32)cx + (sb61_u32)cy);
    const sb61_i32 y = (sb61_i32)((sb61_u32)0xf1bbcdcbu * (sb61_u32)cy * (sb61_u32)cy + (sb61_u32)cx);
    const sb61_i32 p = (sb61_i32)((sb61_u32)x * (sb61_u32)y);
    return (float)p * SB61_K_2EM32;
}
// in: the three planes (3 halfs per texel) of target rows [ri0, ri0 + ri_n); out: 3 floats (pre export), or for the
// final pass the three merged u16 values in outv
inline void sb61_denoise_pixel(sb61_alu_t alu, Sb61DenoiseP P, SB61_DEV const sb61_u16 *in, SB61_DEV const sb61_u8 *accw, float tcx,
                               float tcy, SB61_THREAD float *out, SB61_THREAD sb61_u32 *outv) {
    const float tx = sb61_mad(tcx, P.its[0], P.ito[0]), ty = sb61_mad(tcy, P.its[1], P.ito[1]);
    const float minx = sb61_max(tx + -1.0f * P.dil[0], P.fb[0]), miny = sb61_max(ty + -1.0f * P.dil[1], P.fb[1]);
    const float maxx = sb61_min(tx + 1.0f * P.dil[0], P.fb[2]), maxy = sb61_min(ty + 1.0f * P.dil[1], P.fb[3]);
    const float X[3] = {minx, tx, maxx}, Y[3] = {miny, ty, maxy};
    float s[27];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < 3; ++c)
                s[(j * 3 + i) * 3 + c] = sb61_band_nearest(in, P.TWs, P.THs, P.ri0, P.ri_n, 3, c, X[i], Y[j]);
    if (P.dil[2] == 0.0f)
        for (int k = 0; k < 9; ++k) sb61_to_yuv(&s[k * 3]);
    const float col0 = s[4 * 3 + 0], col1 = s[4 * 3 + 1], col2 = s[4 * 3 + 2];
    float key = col0;
    float nmv;
    {
        const float a = P.ynm[0] * sb61_fabs(col0), b = P.ynm[1] * sb61_fabs(col1), c = P.ynm[2] * sb61_fabs(col2);
        nmv = ((a + b) + c) + P.ynm[3];
    }
    float bsig = nmv;
    const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
    const float a = sb61_sample_u8(alu, accw, P.GW, P.GH, zx, zy);
    const float nmf = sb61_mad(a, P.wts, P.wtb);
    const float blurry = sb61_clampf(1.25f - nmf * 0.25f, 0.0f, 1.0f);
    bsig = bsig * P.denoise;
    const float pw = blurry * (P.dil[2] == 0.0f ? 1.0f : 0.0f);
    const float pk = ((((s[0 * 3] + s[2 * 3]) + s[4 * 3]) + s[6 * 3]) + s[8 * 3]) * SB61_K_1_5;
    key = sb61_mixf(key, pk, pw);
    float inv = sb61_g_rcp(alu, bsig);
    inv = inv * nmf;
    inv = inv * SB61_K_HLN2;
    const float invo = P.osm * inv;
    float ac[4] = {col0 * 0.25f, col1 * 0.25f, col2 * 0.25f, 0.25f};
    float aw[4] = {ac[0], ac[1], ac[2], ac[3]};
    const int XY[8] = {-1, -1, 0, -1, 1, -1, 1, 0};
    const float WT[3] = {0.25f, 0.5f, 0.25f};
    for (int t = 0; t < 4; ++t) {
        const int x = XY[2 * t], y = XY[2 * t + 1];
        const int ip = ((y + 1) * 3 + x + 1) * 3, io = ((-y + 1) * 3 - x + 1) * 3;
        const float diff = (s[ip] + s[io]) * 0.5f - key;
        const float dsq = diff * diff;
        const float ww = WT[x + 1] * WT[y + 1];
        const float w1 = ww * sb61_g_exp2(alu, -dsq * inv);
        const float w2 = ww * sb61_g_exp2(alu, -dsq * invo);
        for (int c = 0; c < 3; ++c) {
            const float sum = s[ip + c] + s[io + c];
            ac[c] = ac[c] + sum * w1;
            aw[c] = aw[c] + sum * w2;
        }
        ac[3] = ac[3] + 2.0f * w1;
        aw[3] = aw[3] + 2.0f * w2;
    }
    float dn[3], dw[3];
    for (int c = 0; c < 3; ++c) {
        dn[c] = sb61_g_div(alu, ac[c], ac[3]);
        dw[c] = sb61_g_div(alu, aw[c], aw[3]);
    }
    const float ow = (1.0f - sb61_smoothstep_q(ac[3])) * blurry;
    for (int c = 0; c < 3; ++c) dn[c] = sb61_mixf(dn[c], dw[c], ow);
    {
        const float p = dn[0] * (1.0f - P.lrf), q = col0 * P.lrf;
        dn[0] = p + q;
    }
    if (P.dil[2] == 2.0f) {
        const float nm = (sb61_g_sqrt(alu, sb61_g_div(alu, nmv, nmf)) * P.grain) * blurry;
        const float un = sb61_weyl_hash((int)(tcx * P.ts[0]), (int)(tcy * P.ts[1]));
        dn[0] = dn[0] + un * nm;
        sb61_from_yuv(dn);
    }
    if (!P.final_out) {
        out[0] = dn[0]; out[1] = dn[1]; out[2] = dn[2];
        return;
    }
    const float wsc = P.white - P.black;
    float den[3] = {0.0f, 0.0f, 0.0f};
    if (!(dn[0] != dn[0] || dn[1] != dn[1] || dn[2] != dn[2]))
        for (int c = 0; c < 3; ++c) den[c] = sb61_min(sb61_max(sb61_mad(dn[c], wsc, P.black), 1.0f), P.white);
    for (int c = 0; c < 3; ++c) outv[c] = (sb61_u32)(den[c] + 0.5f);   // UintBitsToHalfFloat(v): the stored bits are v
}


// guide (mode 0 / 1) and / or kernel covariance (mode 1 / 2) of one frame: GW x GH
kernel void sb61_k_guide(constant Sb61GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *pk [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device ushort *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    float o0[4], o1[3];
    sb61_guide_pixel(alu, p, pk, lut, (int)gid.x, (int)gid.y, tcx[gid.x], tcy[gid.y], o0, o1);
    const sb61_i64 i = (sb61_i64)gid.y * p.GW + gid.x;
    if (p.mode != 2)
        for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)sb61_h(o0[c]);
    if (p.mode != 0)
        for (int c = 0; c < 3; ++c) cov[i * 3 + c] = (ushort)sb61_h(o1[c]);
}

// rejection of one comparison frame: GW x GH (R8 = 1 - weight)
kernel void sb61_k_reject(constant Sb61RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *bg [[buffer(2)]], device const ushort *ag [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb61_i64)gid.y * p.GW + gid.x] = (uchar)sb61_reject_pixel(alu, p, bg, ag, flow, unb, lut, tcx[gid.x], tcy[gid.y],
                                                                                          tcx + p.GW + 4 * (int)gid.x, tcy + p.GH + 4 * (int)gid.y);
}

// dilate: GW x GH
kernel void sb61_k_dilate(constant Sb61DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                          device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb61_i64)gid.y * p.GW + gid.x] = (uchar)sb61_to_unorm8(sb61_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]));
}

// accumulated weights += dilated / weight scale: GW x GH
kernel void sb61_k_accum(constant Sb61AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device uchar *accw [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    const sb61_i64 i = (sb61_i64)gid.y * p.GW + gid.x;
    accw[i] = (uchar)sb61_accum_pixel(alu, p, dil, tcx[gid.x], tcy[gid.y], (uint)accw[i]);
}

#if !defined(SB61_MASKS_ONLY)   // the exact mask library (mfm61_metal.mm) ends here
// one comparison frame into the six fp16 accumulators of a band: viewport columns x rows [y0, y0 + rows)
kernel void sb61_k_merge(constant Sb61MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *pk [[buffer(2)]], device const ushort *cov [[buffer(3)]],
                         device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                         device const float *tox [[buffer(6)]], device const float *toy [[buffer(7)]],
                         device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    float col[3], wts[3];
    sb61_merge_contrib(alu, p, pk, cov, dil, flow, dil, tox[gid.x], toy[vy], col, wts);
#ifdef SB61_FAST
    if (wts[0] == 0.0f && wts[1] == 0.0f && wts[2] == 0.0f) return;   // nothing to add (rejected or outside the frame)
#endif
    const sb61_i64 i = ((sb61_i64)(p.VY + vy - p.r0) * p.TWs + p.VX + (int)gid.x) * 6;
    for (int c = 0; c < 3; ++c) {
        acc[i + c] = (ushort)sb61_blend_add16((uint)acc[i + c], col[c]);
        acc[i + 3 + c] = (ushort)sb61_blend_add16((uint)acc[i + 3 + c], wts[c]);
    }
}

// the base frame into a band: (base colour + accumulated colour) / (base weight + accumulated weight) -> planes
kernel void sb61_k_basemerge(constant Sb61MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                             device const uchar *pk [[buffer(2)]], device const ushort *cov0 [[buffer(3)]],
                             device const uchar *accw [[buffer(4)]], device const float *tox [[buffer(5)]],
                             device const float *toy [[buffer(6)]], device const ushort *acc [[buffer(7)]],
                             device ushort *pl [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    const float tcx = tox[gid.x], tcy = toy[vy];
    float col[3], wts[3];
    sb61_merge_contrib(alu, p, pk, cov0, accw, (device const ushort *)acc, accw, tcx, tcy, col, wts);
    const sb61_i64 o = (sb61_i64)(p.VY + vy - p.r0) * p.TWs + p.VX + (int)gid.x;
    const float wcx = sb61_mad(tcx, p.its[0], p.ito[0]), wcy = sb61_mad(tcy, p.its[1], p.ito[1]);
    for (int c = 0; c < 3; ++c) {
        const float s = sb61_band_nearest(acc, p.TWs, p.THs, p.r0, p.rows_buf, 6, 3 + c, wcx, wcy);
        const float tw = s + wts[c];
        const float sr = sb61_q16(sb61_g_rcp(alu, tw)), sa = sb61_q16(col[c]);
        pl[o * 3 + c] = (ushort)sb61_blend_alpha_color16(sr, sa, (uint)acc[o * 6 + c]);
    }
}

// bilateral denoise pass (planes -> planes) or the final pass (planes -> merged u16 rows of the viewport image)
kernel void sb61_k_denoise(constant Sb61Den)SB61",
R"SB61(oiseP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *in [[buffer(2)]], device const uchar *accw [[buffer(3)]],
                           device const float *tox [[buffer(4)]], device const float *toy [[buffer(5)]],
                           device ushort *out [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    float o[3];
    uint v[3];
    sb61_denoise_pixel(alu, p, in, accw, tox[gid.x], toy[vy], o, v);
    if (p.final_out) {
        const sb61_i64 i = ((sb61_i64)gid.y * p.VW + gid.x) * 3;
        for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
    } else {
        const sb61_i64 i = ((sb61_i64)(p.VY + vy - p.ro0) * p.TWs + p.VX + (int)gid.x) * 3;
        for (int c = 0; c < 3; ++c) out[i + c] = (ushort)sb61_h(o[c]);
    }
}

#if !defined(SB61_NO_WRONSKI)
// ------------------------------------------------------------------ Wronski merge (EngineOptions::wronski_merge)
// mfm61_wronski.h: per band the kernel covariance of every frame's quad-row window, then all frames merged and encoded in
// one pass. The Metal device compiles these only when the merge is on
// (SB61_NO_WRONSKI defined otherwise: the source is then the 6.1 kernels alone).
// mfm61_wronski.h - the Wronski merge inside the RCam 6.1 MFM engine (EngineOptions::wronski_merge, Settings "Wronski
// Merge"): the kernel merge of Wronski et al. 2019 as this app's earlier burst pipeline ran it (its port of
// handheld_super_resolution 1.4, merge.py accumulate / accumulate_ref and kernels.py; MIT, see
// core/rcam61/mfm/LICENSE-handheld-mfsr), with that pipeline's fixed settings:
//   * kernel covariance per raw quad of the frame: the 16-gradient structure tensor of the GAT-domain greens (generalised
//     Anscombe transform with the DNG noise profile), its eigen decomposition, the linear anisotropy ramp and the
//     detail / denoise blend: k_detail 0.17, k_denoise 1.0, k_stretch 3, k_shrink 1, D_th 0.76, D_tr 1.12 (no SNR
//     tuning);
//   * comparison frame: the covariance interpolated at the aligned position (bilinear, truncating fractions as merge.py
//     does) and inverted (1 / det, identity when |det| <= 1e-10), every precision entry capped at 32; weight
//     exp(-0.5 d^T P d) over the 3 x 3 raw pixels around round(position) (half away from zero), x the frame's robustness;
//     samples whose aligned position leaves the frame are skipped;
//   * base frame: the same at the undisplaced position (floor fractions, the same inversion), no robustness, no
//     reference boost or accumulated-robustness enlargement (unless wr_ref_kernel: the 6.1 base merge's enlargement);
//   * per channel sum(w v) / sum(w), 0 where no weight.
// Alignment and robustness are the 6.1 engine's:
//   * flow: the frame's 6.1 flow texture, looked up exactly like the 6.1 per-frame merge does (flow_scale_offset, with
//     the Tile Grid Offset when on, nearest texel at the 6.1 fragment coordinate), in raw pixels f x (W, H);
//   * per-frame robustness r: the 6.1 merge's frame weight at the output pixel (the dilated mask sampled at the
//     undisplaced position, 0 where the displaced position leaves the frame).
// The 6.1 base merge and denoise passes are not run, and nothing follows the merge: per channel num / den goes straight
// to that pipeline's DNG encoding (below), no resolve, sharpening, denoise or demosaic.
//
// Domain: the view as is (RGGB or BGGR), the frames' values normalised and white balanced relative to green:
// max(0, (v + 1e-4 - black) / (white - black) x wb[c] / wb[G]) (x the frame's 6.1 exposure gain X_base / X_k when not 1).
// Encoding (that pipeline's LinearRaw DNG rows, highlight headroom on: stored un-white-balanced): per channel
// u16(clamp(num / den x sg[c], 0, 1) x 65535 + 0.5), sg = wb[G] / wb[c] (G: 1); black 0, white 65535. Output pixel (x, y) of scale S reads raw position
// ((x + 0.5) / S - 0.5, (y + 0.5) / S - 0.5) (pixel centres; raw pixel j at j).
//
// Arithmetic: the exact path (CPU) is that pipeline's CPU code, operation for operation (IEEE float, no contraction,
// std::sqrt / std::exp / division); SB61_FAST (Metal, native CPU test build) uses the native functions.
//
// Buffers:
//   dn     ushort  W x H            the frame's view (sensor values)
//   dnl    float   4 x 65536        per view site (y & 1) * 2 + (x & 1) and sensor value: the domain value above
//   cov    float   gw x prows x 3   kernel covariance (xx, xy, yy) of quad rows [py0, py0 + prows)
//   flow   ushort  tw x th x 4      the frame's 6.1 flow texture (fp16); mask uchar GW x GH: its 6.1 dilated weight
//   out    ushort 3 per pixel of a band (viewport columns x band rows): the final encoding
// All frames are merged by one kernel, pixel by pixel: the per-channel sums never leave the registers. The frames' arrays
// lie in one buffer each (Sb61WrF: where a frame's part starts).


struct Sb61WrP {
    int W, H, gw, gh, ow, oh;   // view raw size, quad grid (W / 2 x H / 2), output size (S W x S H)
    int is_ref;                 // the base frame (no flow, no robustness)
    int py0, prows;             // covariance window: quad rows [py0, py0 + prows)
    int y0, rows;               // band: viewport rows [y0, y0 + rows)
    int GW, GH, tw, th;         // the 6.1 guide grid and flow texture
    int ry, rx, by, bx;         // view CFA: R at (ry, rx), B at (by, bx)
    int blue_top, diag;         // 16-gradient tensor: B on the top row (BGGR / GBRG), green at (0, 0) (GRBG / GBRG)
    int cfa[4];                 // channel (0 R, 1 G, 2 B) of view site (y & 1) * 2 + (x & 1); host side (shaders: sb61_wr_channel)
    float fso[4];               // the frame's 6.1 flow_scale_offset
    float rg[4];                // Rigid Flow (sb61_flow_at)
    float alpha, beta;          // GAT noise model: the mean of the DNG NoiseProfile's (S, O) over R, G, B
    float k_detail, k_denoise, D_th, D_tr, k_stretch, k_shrink;
    float scale;                // S
    float sg[3];                // encoding: per channel x this (wb[G] / wb[c]: the stored rows un-white-balanced)
    float rk_min, rk_mul;       // reference kernel (EngineOptions::wr_ref_kernel): see sb61_wr_fusion_pixel; rk_mul 0 = off
    int pad0;
};
// one frame of the band's merge: its values of the fields above, and where its arrays start (elements)
struct Sb61WrF {
    float fso[4], rg[4];
    int py0, prows;
    int dn_o, dnl_o, flow_o, mask_o, cov_o;
    int pad0;
};

// ------------------------------------------------------------------ maths
#if defined(__METAL_VERSION__)
inline float sb61_wr_sqrt(float x) { return metal::sqrt(x); }
inline float sb61_wr_exp(float x) { return metal::exp(x); }
inline float sb61_wr_trunc(float x) { return metal::trunc(x); }
inline float sb61_wr_copysign(float a, float b) { return metal::copysign(a, b); }
#else
inline float sb61_wr_sqrt(float x) { return std::sqrt(x); }
inline float sb61_wr_exp(float x) { return std::exp(x); }
inline float sb61_wr_trunc(float x) { return std::trunc(x); }
inline float sb61_wr_copysign(float a, float b) { return std::copysign(a, b); }
#endif
inline bool sb61_wr_finite(float x) { return ((sb61_fbits(x) >> 23) & 255u) != 255u; }
// std::lround for |x| < 2^23 (round half away from zero)
inline int sb61_wr_lround(float x) {
    const float t = sb61_wr_trunc(x);
    const float d = x - t;
    int i = (int)t;
    if (d >= 0.5f) ++i;
    else if (d <= -0.5f) --i;
    return i;
}

// the frame's domain value at view raw pixel (x, y)
inline float sb61_wr_raw(SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int W, int x, int y) {
    return dnl[(((y & 1) << 1) | (x & 1)) * 65536 + (int)dn[y * W + x]];   // (a frame has far fewer than 2^31 samples)
}
// channel (0 R, 1 G, 2 B) of view site (y & 1) * 2 + (x & 1). By comparison, not from P.cfa: an array indexed by a variable
// keeps the whole parameter struct in the GPU's stack memory (measured on a Radeon: the merge 30 times slower)
inline int sb61_wr_channel(Sb61WrP P, int site) {
    return site == ((P.ry << 1) | P.rx) ? 0 : (site == ((P.by << 1) | P.bx) ? 2 : 1);
}
// generalised Anscombe transform (kernels.cpp apply_gat)
inline float sb61_wr_gat(float v, float alpha, float beta) {
    const float c = 0.375f * alpha * alpha + beta;
    const float t = alpha * v + c;
    return (2.0f / alpha) * sb61_wr_sqrt(t > 0.0f ? t : 0.0f);
}

// ------------------------------------------------------------------ kernel covariance (quad (ox, py0 + ly))
// 16-gradient structure tensor (tensor16_shared.h t16_structure), linalg.h eigen_elmts_2x2, kernels.cpp compute_k
// (linear selection) and the covariance construction
inline void sb61_wr_cov_pixel(Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int ox, int ly,
                              SB61_DEV float *out) {
    const int y = ly + P.py0, x = ox;
    const int gh = P.gh, gw = P.gw;
    float g0[9], g1[9];
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = y + dy;
        qy = qy < 0 ? 0 : (qy > gh - 1 ? gh - 1 : qy);
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = x + dx;
            qx = qx < 0 ? 0 : (qx > gw - 1 ? gw - 1 : qx);
            const float vGr = sb61_wr_raw(dn, dnl, P.W, 2 * qx + (1 - P.rx), 2 * qy + P.ry);   // green on R's row
            const float vGb = sb61_wr_raw(dn, dnl, P.W, 2 * qx + (1 - P.bx), 2 * qy + P.by);   // green on B's row
            const float Gr = sb61_wr_gat(vGr, P.alpha, P.beta);
            const float Gb = sb61_wr_gat(vGb, P.alpha, P.beta);
            const int idx = (dy + 1) * 3 + (dx + 1);
            g0[idx] = P.blue_top != 0 ? Gb : Gr;
            g1[idx] = P.blue_top != 0 ? Gr : Gb;
        }
    }
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int sy = 0; sy < 2; ++sy) {
        for (int sx = 0; sx < 2; ++sx) {
            const float G00 = g0[sy * 3 + sx], G01 = g0[sy * 3 + sx + 1];
            const float G10 = g1[sy * 3 + sx], G11 = g1[sy * 3 + sx + 1];
            const float G20 = g0[(sy + 1) * 3 + sx], G21 = g0[(sy + 1) * 3 + sx + 1];
            const float G30 = g1[(sy + 1) * 3 + sx], G31 = g1[(sy + 1) * 3 + sx + 1];
            float b_dx, b_dy, r_dx, r_dy;
            if (P.diag != 0) {
                b_dx = 0.5f * ((G11 - G01) + (G21 - G10)); b_dy = 0.5f * ((G01 - G10) + (G11 - G21));
                r_dx = 0.5f * ((G21 - G10) + (G30 - G20)); r_dy = 0.5f * ((G21 - G30) + (G10 - G20));
            } else {
                b_dx = 0.5f * ((G11 - G00) + (G20 - G10)); b_dy = 0.5f * ((G00 - G10) + (G11 - G20));
                r_dx = 0.5f * ((G21 - G11) + (G31 - G20)); r_dy = 0.5f * ((G21 - G31) + (G11 - G20));
            }
            const float g1_dx = 0.5f * (G21 - G00), g1_dy = 0.5f * (G01 - G20);
            const float g2_dx = 0.5f * (G31 - G10), g2_dy = 0.5f * (G11 - G30);
            sxx += b_dx * b_dx + r_dx * r_dx + g1_dx * g1_dx + g2_dx * g2_dx;
            syy += b_dy * b_dy + r_dy * r_dy + g1_dy * g1_dy + g2_dy * g2_dy;
            sxy += b_dx * b_dy + r_dx * r_dy + g1_dx * g1_dy + g2_dx * g2_dy;
        }
    }
    sxx /= 16.0f; syy /= 16.0f; sxy /= 16.0f;
    // 45-degree rotation, the standard estimator's units and axes
    const float c0 = 0.5f * (sxx + syy), c1 = 0.5f * (syy - sxx);
    const float nx = c0 + sxy, ny = c0 - sxy, nz = c1;
    const float m00 = 2.0f * nx, m01 = -2.0f * nz, m11 = 2.0f * ny;
    const float m10 = m01;
    // eigen values: roots of l^2 + b l + c, l[0] the larger magnitude
    float l0, l1;
    {
        const float b = -(m00 + m11);
        const float c = m00 * m11 - m01 * m10;
        const float a = 1.0f;
        const float delta = b * b - 4.0f * a * c;
        const float r1 = (-b + sb61_wr_sqrt(delta)) / (2.0f * a);
        const float r2 = (-b - sb61_wr_sqrt(delta)) / (2.0f * a);
        if (sb61_fabs(r1) >= sb61_fabs(r2)) { l0 = r1; l1 = r2; }
        else { l0 = r2; l1 = r1; }
    }
    //)SB61",
R"SB61( eigen vectors
    float e1x, e1y, e2x, e2y;
    if (m01 == 0.0f && m00 == m11) {
        e1x = 1.0f; e1y = 0.0f;
        e2x = 0.0f; e2y = 1.0f;
    } else {
        e1x = m00 + m01 - l1;
        e1y = m10 + m11 - l1;
        if (e1x == 0.0f) {
            e1y = 1.0f;
            e2x = 1.0f;
            e2y = 0.0f;
        } else if (e1y == 0.0f) {
            e1x = 1.0f;
            e2x = 0.0f;
            e2y = 1.0f;
        } else {
            const float norm_ = sb61_wr_sqrt(e1x * e1x + e1y * e1y);
            e1x /= norm_;
            e1y /= norm_;
            const float sign = sb61_wr_copysign(1.0f, e1x);
            e2y = sb61_fabs(e1x);
            e2x = -e1y * sign;
        }
    }
    // compute_k (linear selection law)
    float k1, k2;
    {
        const float A = 1.0f + sb61_wr_sqrt((l0 - l1) / (l0 + l1));
        const float D = sb61_min(1.0f, sb61_max(0.0f, 1.0f - sb61_wr_sqrt(l0) / P.D_tr + P.D_th));
        float kk1, kk2;
        if (l0 + l1 > 0.0f && sb61_wr_finite(A)) {
            kk1 = (2.0f - A) + (A - 1.0f) / P.k_shrink;
            kk2 = (2.0f - A) + (A - 1.0f) * P.k_stretch;
        } else {
            kk1 = 1.0f;
            kk2 = 1.0f;
        }
        k1 = P.k_detail * ((1.0f - D) * kk1 + D * P.k_denoise);
        k2 = P.k_detail * ((1.0f - D) * kk2 + D * P.k_denoise);
    }
    const float k1s = k1 * k1, k2s = k2 * k2;
    const int o = (ly * gw + ox) * 3;
    out[o] = k1s * e1x * e1x + k2s * e2x * e2x;
    out[o + 1] = k1s * e1x * e1y + k2s * e2x * e2y;
    out[o + 2] = k1s * e1y * e1y + k2s * e2y * e2y;
}

// ------------------------------------------------------------------ covariance -> precision at a quad position
// merge.cpp interp_inv_cov (the plain kernel) + soften_inv_cov. raw_det: the comparison-frame rule (int() indices, 1 / det,
// identity when |det| <= 1e-10); otherwise the base-frame rule (floor indices, linalg.h invert_2x2: the same inverse)
inline void sb61_wr_precision(Sb61WrP P, SB61_DEV const float *cov, float kmap_i, float kmap_j, bool raw_det,
                              SB61_THREAD float *ixx, SB61_THREAD float *ixy, SB61_THREAD float *iyy) {
    const float frac_x = kmap_j - sb61_wr_trunc(kmap_j);
    const float frac_y = kmap_i - sb61_wr_trunc(kmap_i);
    int fx, fy;
    if (raw_det) {
        fx = (int)kmap_j; fx = fx < 0 ? 0 : fx;
        fy = (int)kmap_i; fy = fy < 0 ? 0 : fy;
    } else {
        fx = (int)sb61_floor(kmap_j); fx = fx < 0 ? 0 : fx;
        fy = (int)sb61_floor(kmap_i); fy = fy < 0 ? 0 : fy;
    }
    const int cx = P.gw - 1 < fx + 1 ? P.gw - 1 : fx + 1;   // std::min(fx + 1, w - 1)
    const int cy = P.gh - 1 < fy + 1 ? P.gh - 1 : fy + 1;
    // window rows (the engine sizes the window to cover every row a band reads)
    const int wy0 = sb61_clampi(fy - P.py0, 0, P.prows - 1), wy1 = sb61_clampi(cy - P.py0, 0, P.prows - 1);
    SB61_DEV const float *tl = cov + (wy0 * P.gw + fx) * 3;
    SB61_DEV const float *tr = cov + (wy0 * P.gw + cx) * 3;
    SB61_DEV const float *bl = cov + (wy1 * P.gw + fx) * 3;
    SB61_DEV const float *br = cov + (wy1 * P.gw + cx) * 3;
    float v[3];
    for (int q = 0; q < 3; ++q) {
        const float top = tl[q] + frac_x * (tr[q] - tl[q]);
        const float bot = bl[q] + frac_x * (br[q] - bl[q]);
        v[q] = top + frac_y * (bot - top);
    }
    const float xx = v[0], xy = v[1], yy = v[2];
    float a, b, c;
    if (raw_det) {
        const float det = xx * yy - xy * xy;
        if (sb61_fabs(det) > 1e-10f) {
            const float inv_det = 1.0f / det;
            a = inv_det * yy;
            b = -inv_det * xy;
            c = inv_det * xx;
        } else {
            a = 1.0f; b = 0.0f; c = 1.0f;
        }
    } else {
        const float det = xx * yy - xy * xy;
        if (sb61_fabs(det) > 1e-10f) {
            const float det_i = 1.0f / det;
            a = yy * det_i;
            b = -xy * det_i;
            c = xx * det_i;
        } else {
            a = 1.0f; b = 0.0f; c = 1.0f;
        }
    }
    // soften: every entry's magnitude capped at 32 (one common scale); non-finite -> (2, 0, 2)
    const float m = sb61_max(sb61_fabs(a), sb61_max(sb61_fabs(c), sb61_fabs(b)));
    if (!(m > 32.0f) || !sb61_wr_finite(m)) {
        if (!sb61_wr_finite(a) || !sb61_wr_finite(b) || !sb61_wr_finite(c)) {
            a = 2.0f; b = 0.0f; c = 2.0f;
        }
    } else {
        const float s = 32.0f / m;
        a *= s;
        b *= s;
        c *= s;
    }
    *ixx = a; *ixy = b; *iyy = c;
}

// ------------------------------------------------------------------ the 3 x 3 samples around (cj, ci), all inside the frame
// The border loop below for a window inside the frame, without its per-sample branches and channel-indexed arrays (slow on
// a GPU). In a Bayer layout the nine samples fall into four classes, each of one channel:
//     D V D        C: the centre, D: the diagonals, H / V: left and right / above and below
//     H C H        green centre: G = C + D, the other two channels are H and V
//     D V D        red / blue centre: G = H + V, its own channel C, the opposite one D
// Every channel adds its samples in the loop's order (row by row).
inline float sb61_wr_weight(float ixx, float ixy, float iyy, float dist_x, float dist_y) {
    float z = ixx * dist_x * dist_x + 2.0f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
    z = sb61_max(0.0f, z);
    return sb61_wr_exp(-0.5f * z);
}
inline void sb61_wr_window(Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, float px, float py, int cj, int ci,
                           float ixx, float ixy, float iyy, float r, SB61_THREAD float *nd) {
    const float x0 = (float)(cj - 1) - px, x1 = (float)cj - px, x2 = (float)(cj + 1) - px;
    const float y0 = (float)(ci - 1) - py, y1 = (float)ci - py, y2 = (float)(ci + 1) - py;
    const int sx = cj & 1, sy = (ci & 1) << 1;                 // the centre's view site: sy | sx
    const int tc = (sy | sx) * 65536, th = (sy | (sx ^ 1)) * 65536, tv = ((sy ^ 2) | sx) * 65536, td = ((sy ^ 2) | (sx ^ 1)) * 65536;
    const int o0 = (ci - 1) * P.W + cj, o1 = o0 + P.W, o2 = o1 + P.W;
    float w0 = sb61_wr_weight(ixx, ixy, iyy, x0, y0), w1 = sb61_wr_weight(ixx, ixy, iyy, x1, y0), w2 = sb61_wr_weight(ixx, ixy, iyy, x2, y0);
    float w3 = sb61_wr_weight(ixx, ixy, iyy, x0, y1), w4 = sb61_wr_weight(ixx, ixy, iyy, x1, y1), w5 = sb61_wr_weight(ixx, ixy, iyy, x2, y1);
    float w6 = sb61_wr_weight(ixx, ixy, iyy, x0, y2), w7 = sb61_wr_weight(ixx, ixy, iyy, x1, y2), w8 = sb61_wr_weight(ixx, ixy, iyy, x2, y2);
    if (P.is_ref == 0) {
        w0 = w0 * r; w1 = w1 * r; w2 = w2 * r;
        w3 = w3 * r; w4 = w4 * r; w5 = w5 * r;
        w6 = w6 * r; w7 = w7 * r; w8 = w8 * r;
    }
    const float c0 = dnl[td + (int)dn[o0 - 1]], c1 = dnl[tv + (int)dn[o0]], c2 = dnl[td + (int)dn[o0 + 1]];
    const float c3 = dnl[th + (int)dn[o1 - 1]], c4 = dnl[tc + (int)dn[o1]], c5 = dnl[th + (int)dn[o1 + 1]];
    const float c6 = dnl[td + (int)dn[o2 - 1]], c7 = dnl[tv + (int)dn[o2]], c8 = dnl[td + (int)dn[o2 + 1]];
    const int chc = sb61_wr_channel(P, sy | sx), chh = sb61_wr_channel(P, sy | (sx ^ 1));
    const bool g = chc == 1;
    // green: C + D (0 2 4 6 8) or H + V (1 3 5 7); a: V (1 7) or C (4); b: H (3 5) or D (0 2 6 8)
    float gv, gw, av, aw, bv, bw;
    if (g) {
        gv = c0 * w0; gv = gv + c2 * w2; gv = gv + c4 * w4; gv = gv + c6 * w6; gv = gv + c8 * w8;
        gw = w0 + w2; gw = gw + w4; gw = gw + w6; gw = gw + w8;
        av = c1 * w1; av = av + c7 * w7;
        aw = w1 + w7;
        bv = c3 * w3; bv = bv + c5 * w5;
        bw = w3 + w5;
    } else {
        gv = c1 * w1; gv = gv + c3 * w3; gv = gv + c5 * w5; gv = gv + c7 * w7;
        gw = w1 + w3; gw = gw + w5; gw = gw + w7;
        av = c4 * w4;
        aw = w4;
        bv = c0 * w0; bv = bv + c2 * w2; bv = bv + c6 * w6; bv = bv + c8 * w8;
        bw = w0 + w2; bw = bw + w6; bw = bw + w8;
    }
    // a is red: green centre with red not beside it in the row, or a red centre
    const bool ar = g ? chh != 0 : chc == 0;
    nd[0] = ar ? av : bv; nd[1] = gv; nd[2] = ar ? bv : av;
    nd[3] = ar ? aw : bw; nd[4] = gw; nd[5] = ar ? bw : aw;
}

// ------------------------------------------------------------------ fusion: one frame at viewport pixel (x, y0 + y)
// nd: the frame's contributions n0 n1 n2 (sum of w x r x value per channel) and d0 d1 d2 (sum of w x r). tcx / tcy: the
// 6.1 fragment coordinates of the pixel (the engine's tox / toy), for the 6.1 lookups. Returns false when the frame adds
// nothing here (outside the frame; FAST also: rejected).
// mx, my: the pixel's place in the masks (sb61_wr_mask_at), the same for every frame
// accw: the 6.1 accumulated frame weights (sum of the comparison frames' weights / 25), read for the base frame with
// rk_mul > 0 only: below rk_min frames its precision is multiplied by rk_mul, as in sb61_merge_contrib
inline Sb61Fix sb61_wr_mask_at(float tc, int n) { return sb61_fixcoord(sb61_zoom_tc(tc), n); }
inline bool sb61_wr_fusion_pixel(sb61_alu_t alu, Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl,
                                 SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *mask, SB61_DEV const float *cov,
                                 SB61_DEV const sb61_u8 *accw, float tcx, float tcy, Sb61Fix mx, Sb61Fix my, int x, int vy, SB61_THREAD float *nd) {
    float r = 1.0f, flowx = 0.0f, flowy = 0.0f;
    if (P.is_ref == 0) {   // the 6.1 per-frame merge's weight and flow lookup
        const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
        r = sb61_sample_u8_at(alu, mask, P.GW, P.GH, mx, my, false);
#ifdef SB61_FAST
        if (r == 0.0f) return false;   // rejected: nothing else to read
#endif
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, f0, f1, lfv);
        const float su = zx + f0, sv = zy + f1;
        const bool outside = sb61_fabs(su - 0.5f) > 0.5f || sb61_fabs(sv - 0.5f) > 0.5f;
        r *= outside ? 0.0f : 1.0f;
#ifdef SB61_FAST
        if (r == 0.0f) return false;
#endif
        flowx = f0 * (float)P.W;   // texture units -> raw pixels
        flowy = f1 * (float)P.H;
    }
    // output pixel -> raw position (pixel centres)
    const float lr_x = ((float)x + 0.5f) / P.scale - 0.5f;
    const float lr_y = ((float)vy + 0.5f) / P.scale - 0.5f;
    float px = lr_x, py = lr_y;
    float ixx, ixy, iyy;
    if (P.is_ref == 0) {
        px = lr_x + flowx;
        py = lr_y + flowy;
        if (!(px >= -0.5f && px < (float)P.W - 0.5f && py >= -0.5f && py < (float)P.H - 0.5f)) return false;
        sb61_wr_precision(P, cov, (py - 0.5f) / 2.0f, (px - 0.5f) / 2.0f, true, &ixx, &ixy, &iyy);
    } else {
        sb61_wr_precision(P, cov, (py - 0.5f) / 2.0f, (px - 0.5f) / 2.0f, false, &ixx, &ixy, &iyy);
        if (P.rk_mul > 0.0f && sb61_sample_u8_at(alu, accw, P.GW, P.GH, mx, my, false) * 25.0f < P.rk_min) {
            ixx *= P.rk_mul;
            ixy *= P.rk_mul;
            iyy *= P.rk_mul;
        }
    }
    const int cj = sb61_wr_lround(px), ci = sb61_wr_lround(py);
    if (cj >= 1 && cj < P.W - 1 && ci >= 1 && ci < P.H - 1) {
        sb61_wr_window(P, dn, dnl, px, py, cj, ci, ixx, ixy, iyy, r, nd);
        return true;
    }
    // at the frame's border: sample by sample
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;   // (no array: indexed by the channel it would live in stack memory)
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            const int j = cj + dj, i = ci + di;
            if (!(j >= 0 && j < P.W && i >= 0 && i < P.H)) continue;
            const int ch = sb61_wr_channel(P, ((i & 1) << 1) | (j & 1));
            const float c = sb61_wr_raw(dn, dnl, P.W, j, i);
            const float dist_x = (float)j - px;
            const float dist_y = (float)i - py;
            float z = ixx * dist_x * dist_x + 2.0f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
            z = sb61_max(0.0f, z);
 )SB61",
R"SB61(           const float w = sb61_wr_exp(-0.5f * z);
            const float wr = P.is_ref == 0 ? w * r : w, wv = P.is_ref == 0 ? w * r * c : c * w;
            if (ch == 0) { v0 += wv; a0 += wr; }
            else if (ch == 1) { v1 += wv; a1 += wr; }
            else { v2 += wv; a2 += wr; }
        }
    }
    nd[0] = v0; nd[1] = v1; nd[2] = v2;
    nd[3] = a0; nd[4] = a1; nd[5] = a2;
    return true;
}

// ------------------------------------------------------------------ num / den -> the DNG rows
// pipeline_paths.cpp encode_band_rows_ptr (linear, not baked): cn = den > 0 ? num / den : 0; clampf(cn x sg, 0, 1);
// u16(v x 65535 + 0.5). A NaN (never from finite sums) is stored as 0.
inline void sb61_wr_resolve_pixel(Sb61WrP P, SB61_THREAD const float *num, SB61_THREAD const float *den,
                                  SB61_THREAD sb61_u32 *outv) {
    for (int c = 0; c < 3; ++c) {
        const float d = den[c];
        const float cn = d > 0.0f ? num[c] / d : 0.0f;
        float v = cn * P.sg[c];
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        if (v != v) v = 0.0f;
        outv[c] = (sb61_u32)(v * 65535.0f + 0.5f);
    }
}

// the band parameters with frame f's own fields in place
inline Sb61WrP sb61_wr_frame(Sb61WrP P, Sb61WrF f) {
    for (int i = 0; i < 4; ++i) {
        P.fso[i] = f.fso[i];
        P.rg[i] = f.rg[i];
    }
    P.py0 = f.py0;
    P.prows = f.prows;
    return P;
}


// kernel covariance of one frame: quad rows [py0, py0 + prows) x gw
kernel void sb61_k_wr_cov(constant Sb61WrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                          device float *cov [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.prows) return;
    sb61_wr_cov_pixel(p, dn, dnl, (int)gid.x, (int)gid.y, cov);
}

// all frames of a band -> merged u16 rows: fr[0 .. n - 2] the comparison frames in order, fr[n - 1] the base frame
kernel void sb61_k_wr_merge(constant Sb61WrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                            device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                            device const ushort *flow [[buffer(4)]], device const uchar *mask [[buffer(5)]],
                            device const float *cov [[buffer(6)]], device const float *tox [[buffer(7)]],
                            device const float *toy [[buffer(8)]], device ushort *out [[buffer(9)]],
                            constant Sb61WrF *fr [[buffer(10)]], constant int &n [[buffer(11)]],
                            device const uchar *accw [[buffer(12)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.rows) return;
    const int x = (int)gid.x, vy = p.y0 + (int)gid.y;
    const float tcx = tox[gid.x], tcy = toy[vy];
    const Sb61Fix mx = sb61_wr_mask_at(tcx, p.GW), my = sb61_wr_mask_at(tcy, p.GH);
    float num[3] = {0.0f, 0.0f, 0.0f}, den[3] = {0.0f, 0.0f, 0.0f}, nd[6];
    for (int k = 0; k + 1 < n; ++k) {
        const Sb61WrF f = fr[k];
        Sb61WrP q = sb61_wr_frame(p, f);
        q.is_ref = 0;
        if (!sb61_wr_fusion_pixel(alu, q, dn + f.dn_o, dnl + f.dnl_o, flow + f.flow_o, mask + f.mask_o, cov + f.cov_o, accw, tcx, tcy,
                                  mx, my, x, vy, nd))
            continue;
        for (int c = 0; c < 3; ++c) {
            num[c] = num[c] + nd[c];
            den[c] = den[c] + nd[3 + c];
        }
    }
    {
        const Sb61WrF f = fr[n - 1];
        Sb61WrP q = sb61_wr_frame(p, f);
        q.is_ref = 1;
        if (sb61_wr_fusion_pixel(alu, q, dn + f.dn_o, dnl + f.dnl_o, flow, mask, cov + f.cov_o, accw, tcx, tcy, mx, my, x, vy, nd))
            for (int c = 0; c < 3; ++c) {
                num[c] = num[c] + nd[c];
                den[c] = den[c] + nd[3 + c];
            }
    }
    uint v[3];
    sb61_wr_resolve_pixel(p, num, den, v);
    const int i = ((int)gid.y * p.ow + x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
// mfm61_srmerge.h: the SR merge's passes over a window of output rows
// mfm61_srmerge.h - "SR Merge" inside the RCam 6.1 MFM engine (EngineOptions::sr_merge): a multi-frame raw merge by weighted
// least squares on the 2x grid (own code, no trained numbers). Alignment and robustness stay the 6.1 engine's.
//
// It starts from the base frame alone, demosaiced along its edges and enlarged 2x (y), and corrects it so that, moved and
// sampled like each raw frame, it reproduces that frame:
//     E(y) = sum over frames k, raw samples p of  w_k(p) x (y(place of p, colour of p) - raw_k(p))^2
//     g = A^T W (A y - raw)     s = T g     y = y - a s,  a = <g, s> / <s, A^T W A s>      (two steps)
//   A: bilinear read of the 2x picture at the place the 6.1 flow gives the sample; W: the 6.1 frame weight; T: a tent of
//   +- 2 output pixels. A raw sample reaches 4 of the 2x picture's pixels only: without T the sensor's colour pattern would
//   be painted into areas where few frames were merged.
// Where every other frame is rejected the picture stays the (nearly unchanged) demosaiced base frame.
//
// Gathered, not scattered: output pixel u takes from frame k the raw sample nearest to u's place in it (at 2x the only one
// whose bilinear spot can cover u), with u's own flow and weight -- the lookups of the Wronski merge.
// The step lengths a are the whole image's: measured beforehand on strips of rows (the engine: 64 of every 512).
//
// Domain, values, encoding: mfm61_wronski.h's. Buffers of a window of output rows [w.y0, w.y0 + w.rows): float ow x rows x 3
// (y, g, s ..); of raw rows [ra, ra + nr): green float W x nr, colour float W x nr x 3. Rows near a window's rim that is not
// the image's are wrong and must not be used: 6 output rows after both steps (the engine keeps 16), 2 raw rows.


struct Sb61SrP {
    Sb61WrP w;       // y0, rows: the window; scale 2
    int ra, nr;      // raw rows of the starting picture's window
    int raw;         // sb61_sr_gradient: 1 = A^T W (A y - raw), 0 = A^T W A y
    int out0, outn;  // encoding / sums: the window's rows used
    float a;         // step length
    int pad0, pad1;
};

inline int sb61_sr_reflect(int a, int n) { return a < 0 ? -a : (a >= n ? 2 * n - 2 - a : a); }
// base-frame value at raw (x, y), mirrored at the borders
inline float sb61_sr_raw(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int x, int y) {
    return sb61_wr_raw(dn, dnl, p.w.W, sb61_sr_reflect(x, p.w.W), sb61_sr_reflect(y, p.w.H));
}

// ------------------------------------------------------------------ starting picture 1: green at every raw pixel
// red / blue sites: the four directions' estimates (neighbour + half the site colour's change) weighted by 1 / gradient^2,
// limited to a little beyond the four green neighbours
inline float sb61_sr_green(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int x, int ly) {
    const int y = p.ra + ly;
    const float C = sb61_sr_raw(p, dn, dnl, x, y);
    if (sb61_wr_channel(p.w, ((y & 1) << 1) | (x & 1)) == 1) return C;
    float nu = 0.0f, de = 0.0f, lo = 1e9f, hi = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int dx = i == 0 ? -1 : (i == 1 ? 1 : 0), dy = i == 2 ? -1 : (i == 3 ? 1 : 0);
        const float g1 = sb61_sr_raw(p, dn, dnl, x + dx, y + dy), c2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx, y + 2 * dy);
        const float g3 = sb61_sr_raw(p, dn, dnl, x + 3 * dx, y + 3 * dy), gm = sb61_sr_raw(p, dn, dnl, x - dx, y - dy);
        const float n0 = sb61_sr_raw(p, dn, dnl, x + dy, y + dx), n2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx + dy, y + 2 * dy + dx);
        const float m0 = sb61_sr_raw(p, dn, dnl, x - dy, y - dx), m2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx - dy, y + 2 * dy - dx);
        const float gr = sb61_fabs(C - c2) + sb61_fabs(gm - g1) + 0.5f * sb61_fabs(g1 - g3) +
                         0.5f * (sb61_fabs(n0 - n2) + sb61_fabs(m0 - m2));
        const float w = 1.0f / (1e-4f + gr * gr);
        nu += w * (g1 + 0.5f * (C - c2));
        de += w;
        lo = sb61_min(lo, g1);
        hi = sb61_max(hi, g1);
    }
    return sb61_min(hi * 1.25f + 0.002f, sb61_max(lo * 0.8f - 0.002f, nu / de));
}

// ------------------------------------------------------------------ starting picture 2: red and blue from colour differences
inline float sb61_sr_diff(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, SB61_DEV const float *gr, int x, int y) {
    const int rx = sb61_sr_reflect(x, p.w.W), ry = sb61_sr_reflect(y, p.w.H);
    const int l = sb61_clampi(ry - p.ra, 0, p.nr - 1);
    return sb61_wr_raw(dn, dnl, p.w.W, rx, ry) - gr[l * p.w.W + rx];
}
inline void sb61_sr_colour(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, SB61_DEV const float *gr, int x, int ly,
                           SB61_DEV float *out) {
    const int y = p.ra + ly;
    const float g = gr[ly * p.w.W + x];
    const int c = sb61_wr_channel(p.w, ((y & 1) << 1) | (x & 1));
    float r, b;
    if (c == 1) {
        const float h = g + 0.5f * (sb61_sr_diff(p, dn, dnl, gr, x - 1, y) + sb61_sr_diff(p, dn, dnl, gr, x + 1, y));
        const float v = g + 0.5f * (sb61_sr_diff(p, dn, dnl, gr, x, y - 1) + sb61_sr_diff(p, dn, dnl, gr, x, y + 1));
        const bool hr = sb61_wr_channel(p.w, ((y & 1) << 1) | ((x + 1) & 1)) == 0;   // red beside it in the row
        r = hr ? h : v;
        b = hr ? v : h;
    } else {
        const float own = sb61_wr_raw(dn, dnl, p.w.W, x, y);
        const float a1 = sb61_sr_diff(p, dn, dnl, gr, x - 1, y - 1), b1 = sb61_sr_diff(p, dn, dnl, gr, x + 1, y + 1);
        const float a2 = sb61_sr_diff(p, dn, dnl, gr, x + 1, y - 1), b2 = sb61_sr_diff(p, dn, dnl, gr, x - 1, y + 1);
        const float w1 = 1.0f / (1e-3f + sb61_fabs(a1 - b1)), w2 = 1.0f / (1e-3f + sb61_fabs(a2 - b2));
        const float o = g + 0.5f * (w1 * (a1 + b1) + w2 * (a2 + b2)) / (w1 + w2);
        r = c == 0 ? own : o;
        b = c == 0 ? o : own;
    }
    const int i = (ly * p.w.W + x) * 3;
    out[i] = sb61_max(0.0f, r);
    out[i + 1] = sb61_max(0.0f, g);
    out[i + 2] = sb61_max(0.0f, b);
}

// ------------------------------------------------------------------ starting picture 3: 2x (cubic, pixel centres)
inline void sb61_sr_enlarge(Sb61SrP p, SB61_DEV const float *rgb, int x, int ly, SB61_DEV float *out) {
    const float X = ((float)x + 0.5f) * 0.5f - 0.5f, Y = ((float)(p.w.y0 + ly) + 0.5f) * 0.5f - 0.5f;
    const float fx = sb61_floor(X), fy = sb61_floor(Y);
    const float t = X - fx, u = Y - fy;
    const int ix = (int)fx, iy = (int)fy;
    const float a0 = 0.5f * (-t + 2.0f * t * t - t * t * t), a1 = 0.5f * (2.0f - 5.0f * t * t + 3.0f * t * t * t);
    const float a2 = 0.5f * (t + 4.0f * t * t - 3.0f * t * t * t), a3 = 0.5f * (-t * t + t * t * t);
    const float b0 = 0.5f * (-u + 2.0f * u * u - u * u * u), b1 = 0.5f * (2.0f - 5.0f * u * u + 3.0f * u * u * u);
    const float b2 = 0.5f * (u + 4.0f * u * u - 3.0f * u * u * u), b3 = 0.5f * (-u * u + u * u * u);
    const int x0 = sb61_sr_reflect(ix - 1, p.w.W) * 3, x1 = sb61_sr_reflect(ix, p.w.W) * 3;
    const int x2 = sb61_sr_reflect(ix + 1, p.w.W) * 3, x3 = sb61_sr_reflect(ix + 2, p.w.W) * 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float b = j == 0 ? b0 : (j == 1 ? b1 : (j == 2 ? b2 : b3));
        const int l = sb61_clampi(sb61_sr_reflect(iy + j - 1, p.w.H) - p.ra, 0, p.nr - 1);
        SB61_DEV const float *q = rgb + l * p.w.W * 3;
        s0 += b * (a0 * q[x0] + a1 * q[x1] + a2 * q[x2] + a3 * q[x3]);
        s1 += b * (a0 * q[x0 + 1] + a1 * q[x1 + 1] + a2 * q[x2 + 1] + a3 * q[x3 + 1]);
        s2 += b * (a0 * q[x0 + 2] + a1 * q[x1 + 2] + a2 * q[x2 + 2] + a3 * q[x3 + 2]);
    }
    const int i = (ly * p.w.ow + x) * 3;
    out[i] = sb61_max(0.0f, s0);
    out[i + 1] = sb61_max(0.0f, s1);
    out[i + 2] = sb61_max()SB61",
R"SB61(0.0f, s2);
}

// ------------------------------------------------------------------ gradient: one frame's share at window pixel (x, ly)
// w: the frame's band parameters (sb61_wr_frame, is_ref set). e: the share, c: its channel; false: none
inline bool sb61_sr_gradient(sb61_alu_t alu, Sb61SrP p, Sb61WrP w, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl,
                             SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *mask, SB61_DEV const float *y, float tcx,
                             float tcy, int x, int ly, SB61_THREAD float *e, SB61_THREAD int *c) {
    float r = 1.0f;
    float px = ((float)x + 0.5f) * 0.5f - 0.5f, py = ((float)(w.y0 + ly) + 0.5f) * 0.5f - 0.5f;
    if (w.is_ref == 0) {
        const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
        r = sb61_sample_u8(alu, mask, w.GW, w.GH, zx, zy);
        if (r == 0.0f) return false;
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, w.fso, w.tw, w.th, w.GW, w.GH, w.rg, f0, f1, lfv);
        if (sb61_fabs(zx + f0 - 0.5f) > 0.5f || sb61_fabs(zy + f1 - 0.5f) > 0.5f) return false;
        px += f0 * (float)w.W;
        py += f1 * (float)w.H;
    }
    if (!(px >= -0.5f && px < (float)w.W - 0.5f && py >= -0.5f && py < (float)w.H - 0.5f)) return false;
    const int j = sb61_clampi(sb61_wr_lround(px), 0, w.W - 1), i = sb61_clampi(sb61_wr_lround(py), 0, w.H - 1);
    const float dx = 2.0f * ((float)j - px), dy = 2.0f * ((float)i - py);   // the sample's place from here, output pixels
    const float ax = sb61_fabs(dx), ay = sb61_fabs(dy);
    const float t = (1.0f - ax) * (1.0f - ay) * r;
    if (!(t > 0.0f)) return false;
    const int ch = sb61_wr_channel(w, ((i & 1) << 1) | (j & 1));
    const int x1 = sb61_clampi(dx < 0.0f ? x - 1 : x + 1, 0, w.ow - 1), y1 = sb61_clampi(dy < 0.0f ? ly - 1 : ly + 1, 0, w.rows - 1);
    const int o0 = ly * w.ow, o1 = y1 * w.ow;
    float v = (1.0f - ay) * ((1.0f - ax) * y[(o0 + x) * 3 + ch] + ax * y[(o0 + x1) * 3 + ch]) +
              ay * ((1.0f - ax) * y[(o1 + x) * 3 + ch] + ax * y[(o1 + x1) * 3 + ch]);
    if (p.raw != 0) v -= sb61_wr_raw(dn, dnl, w.W, j, i);
    *e = t * v;
    *c = ch;
    return true;
}

// ------------------------------------------------------------------ the tent, one direction (step: 3 along the row, ow x 3 down)
inline void sb61_sr_tent(Sb61SrP p, SB61_DEV const float *in, int x, int ly, bool down, SB61_DEV float *out) {
    const int n = down ? p.w.rows : p.w.ow, a = down ? ly : x;
    const int step = down ? p.w.ow * 3 : 3, base = down ? x * 3 : ly * p.w.ow * 3;
    const int m2 = base + sb61_clampi(a - 2, 0, n - 1) * step, m1 = base + sb61_clampi(a - 1, 0, n - 1) * step;
    const int o = base + a * step;
    const int p1 = base + sb61_clampi(a + 1, 0, n - 1) * step, p2 = base + sb61_clampi(a + 2, 0, n - 1) * step;
    const int i = (ly * p.w.ow + x) * 3;
    for (int c = 0; c < 3; ++c)
        out[i + c] = (in[m2 + c] + in[p2 + c] + 2.0f * (in[m1 + c] + in[p1 + c]) + 3.0f * in[o + c]) * (1.0f / 9.0f);
}

// ------------------------------------------------------------------ encoding: window row out0 + ly -> out row ly
inline void sb61_sr_encode(Sb61SrP p, SB61_DEV const float *y, int x, int ly, SB61_THREAD sb61_u32 *v) {
    const int i = ((p.out0 + ly) * p.w.ow + x) * 3;
    const float num[3] = {y[i], y[i + 1], y[i + 2]}, den[3] = {1.0f, 1.0f, 1.0f};
    sb61_wr_resolve_pixel(p.w, num, den, v);
}


kernel void sb61_k_sr_green(constant Sb61SrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],
                            device const float *dnl [[buffer(2)]], device float *g [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.W || (int)gid.y >= p.nr) return;
    g[(int)gid.y * p.w.W + (int)gid.x] = sb61_sr_green(p, dn, dnl, (int)gid.x, (int)gid.y);
}
kernel void sb61_k_sr_colour(constant Sb61SrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],
                             device const float *dnl [[buffer(2)]], device const float *g [[buffer(3)]],
                             device float *rgb [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.W || (int)gid.y >= p.nr) return;
    sb61_sr_colour(p, dn, dnl, g, (int)gid.x, (int)gid.y, rgb);
}
kernel void sb61_k_sr_enlarge(constant Sb61SrP &p [[buffer(0)]], device const float *rgb [[buffer(1)]],
                              device float *y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_enlarge(p, rgb, (int)gid.x, (int)gid.y, y);
}
// fr, n: as for sb61_k_wr_merge
kernel void sb61_k_sr_gradient(constant Sb61SrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                               device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                               device const ushort *flow [[buffer(4)]], device const uchar *mask [[buffer(5)]],
                               device const float *tox [[buffer(6)]], device const float *toy [[buffer(7)]],
                               device const float *y [[buffer(8)]], device float *g [[buffer(9)]],
                               constant Sb61WrF *fr [[buffer(10)]], constant int &n [[buffer(11)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    const int x = (int)gid.x, ly = (int)gid.y;
    const float tcx = tox[x], tcy = toy[p.w.y0 + ly];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int k = 0; k < n; ++k) {
        const Sb61WrF f = fr[k];
        Sb61WrP q = sb61_wr_frame(p.w, f);
        q.is_ref = k + 1 == n ? 1 : 0;
        float e = 0.0f;
        int c = 0;
        if (!sb61_sr_gradient(alu, p, q, dn + f.dn_o, dnl + f.dnl_o, flow + f.flow_o, mask + f.mask_o, y, tcx, tcy, x, ly, &e, &c))
            continue;
        s0 += c == 0 ? e : 0.0f;
        s1 += c == 1 ? e : 0.0f;
        s2 += c == 2 ? e : 0.0f;
    }
    const int i = (ly * p.w.ow + x) * 3;
    g[i] = s0;
    g[i + 1] = s1;
    g[i + 2] = s2;
}
kernel void sb61_k_sr_tent_x(constant Sb61SrP &p [[buffer(0)]], device const float *in [[buffer(1)]],
                             device float *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_tent(p, in, (int)gid.x, (int)gid.y, false, out);
}
kernel void sb61_k_sr_tent_y(constant Sb61SrP &p [[buffer(0)]], device const float *in [[buffer(1)]],
                             device float *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_tent(p, in, (int)gid.x, (int)gid.y, true, out);
}
kernel void sb61_k_sr_step(constant Sb61SrP &p [[buffer(0)]], device const float *s [[buffer(1)]],
                           device float *y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    const int i = ((int)gid.y * p.w.ow + (int)gid.x) * 3;
    for (int c = 0; c < 3; ++c) y[i + c] = y[i + c] - p.a * s[i + c];
}
// one thread per row out0 + gid.y: <a, b> and <b, c> of the row
kernel void sb61_k_sr_sums(constant Sb61SrP &p [[buffer(0)]], device const float *a [[buffer(1)]],
                           device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
                           device float *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x != 0 || (int)gid.y >= p.outn) return;
    const int o = (p.out0 + (int)gid.y) * p.w.ow * 3;
    float s = 0.0f, t = 0.0f;
    for (int x = 0; x < p.w.ow * 3; ++x) {
        s += a[o + x] * b[o + x];
        t += b[o + x] * c[o + x];
    }
    out[(int)gid.y * 2] = s;
    out[(int)gid.y * 2 + 1] = t;
}
kernel void sb61_k_sr_encode(constant Sb61SrP &p [[buffer(0)]], device const float *y [[buffer(1)]],
                             device ushort *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.outn) return;
    uint v[3];
    sb61_sr_encode(p, y, (int)gid.x, (int)gid.y, v);
    const int i = ((int)gid.y * p.w.ow + (int)gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
#endif

#if defined(SB61_LEARNED)
// ------------------------------------------------------------------ Learned Robustness (EngineOptions::learned_rob)
// mfm61_learned.h: the network's inputs for one window. Compiled only for a device made for it
// mfm61_learned.h - the inputs of the Learned Robustness network (learnedrob61.h) as dual-language (Metal / C++) per-pixel
// functions: 68 numbers per guide pixel (one per Bayer quad) of a comparison frame, in units of the expected noise.
//
// They are made for a window of w x h guide pixels: an output part of ow x oh pixels plus a margin of m on every side
// (kSb61LrMargin: how far the largest neighbourhoods reach). Outside the image the nearest quad counts. The passes, each over
// the whole window, in this order (work = the window's scratch, float groups below; rc = its colours, half floats):
//   load   the reference's quad colours and the comparison frame's, fetched along the flow (Catmull-Rom)
//   sh sv  the comparison frame's brightness matched to the reference's over 9 x 9 quads (at most 7 %)
//   base   gradients, weights and differences: of the mean of the four colours (L, S) and of each colour (P)
//   lh lv  least-squares shift between the frames over 5, 9, 17 and 25 quads -> inputs 11 .. 26 without the leftovers
//   rh rv  what these shifts leave unexplained
//   ph pv qh qv  the same per colour, for one neighbourhood p.k (5, then 17): inputs 27 .. 42
//   point  everything that needs at most 5 x 5 neighbours: inputs 0 .. 10 and 43 .. 67


struct Sb61LrP {
    int W, GW, GH;      // columns of the frames' u16 view; guide size
    int x0, y0;         // guide position of the window's first pixel (may lie outside the image)
    int w, h, m;        // window size, margin
    int ow, oh;         // output part: window pixels [m, m + ow) x [m, m + oh)
    int oy0, on;        // it goes to the rows oy0 .. of a tile of on x on
    int tw, th;         // flow texture
    int k;              // ph .. qv: the neighbourhood
    int site[4];        // R, G beside R, G beside B, B: place in the quad (row * 2 + column)
    float fso[4], rg[4];
    float br[4], sr[4];  // white-balanced value of the reference = (sample - br) * sr,
    float bc[4], sc[4];  // of the comparison frame = (sample - bc) * sc
    float wb[4];
    float na, nb;       // variance of a raw sample v in [0, 1]: na v + nb
};

#define SB61_LR_CHANNELS 68
#define SB61_LR_MARGIN 32
// scratch groups: first float per window pixel, size
#define SB61_LR_C 0     // 4: the comparison colours after sv
#define SB61_LR_L 4     // 4: gx, gy, weight, difference
#define SB61_LR_S 8     // 4: mean squared difference in noise units, reference mean, comparison mean, noise of a mean
#define SB61_LR_P 12    // 16: gx x4, gy x4, weight x4, difference x4
#define SB61_LR_H 28    // 20: sums along the row
#define SB61_LR_U 48    // 8: shifts
#define SB61_LR_R 56    // 4: squared leftovers along the row
#define SB61_LR_WORK 60

#if defined(__METAL_VERSION__)
inline float sb61_lr_log(float x) { return metal::log(x); }
inline float sb61_lr_sin(float x) { return metal::sin(x); }
inline float sb61_lr_cos(float x) { return metal::cos(x); }
#else
inline float sb61_lr_log(float x) { return std::log(x); }
inline float sb61_lr_sin(float x) { return std::sin(x); }
inline float sb61_lr_cos(float x) { return std::cos(x); }
#endif
#define SB61_LR_CP SB61_THREAD const Sb61LrP &

inline float sb61_lr_sqrt(float x) { return sb61_fast_sqrt(x); }
inline float sb61_lr_l1p(float x) { return sb61_lr_log(1.0f + x); }
inline float sb61_lr_asinh(float x) {
    const float a = sb61_fabs(x), v = sb61_lr_log(a + sb61_lr_sqrt(a * a + 1.0f));
    return x < 0.0f ?)SB61",
R"SB61( -v : v;
}
inline float sb61_lr_clamp(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
inline int sb61_lr_at(SB61_LR_CP p, int x, int y) { return sb61_clampi(y, 0, p.h - 1) * p.w + sb61_clampi(x, 0, p.w - 1); }
inline int sb61_lr_g(SB61_LR_CP p, int group) { return group * p.w * p.h; }
// input `ch` of the output pixel at window pixel (x, y); nothing in the margin
inline void sb61_lr_put(SB61_LR_CP p, SB61_DEV sb61_u16 *out, int ch, int x, int y, float v) {
    const int ox = x - p.m, oy = y - p.m;
    if (ox < 0 || oy < 0 || ox >= p.ow || oy >= p.oh) return;
    out[(ch * p.on + p.oy0 + oy) * p.on + ox] = (sb61_u16)sb61_h(sb61_lr_clamp(v, -12.0f, 12.0f));
}
inline float sb61_lr_var(SB61_LR_CP p, int c, float v) {
    return (p.na * sb61_max(v / p.wb[c], 0.0f) + p.nb) * p.wb[c] * p.wb[c];
}

// ------------------------------------------------------------------ colours
// a colour of quad (qx, qy) as a half float, as the network learned with
inline float sb61_lr_raw(SB61_LR_CP p, SB61_DEV const sb61_u16 *dn, int c, int qx, int qy, float black, float scale) {
    const int s = p.site[c];
    return sb61_h2f(sb61_h(((float)dn[(2 * qy + (s >> 1)) * p.W + 2 * qx + (s & 1)] - black) * scale));
}
inline float sb61_lr_cubic(float a, float b, float c, float d, float t) {
    return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d + t * (3.0f * (b - c) + d - a)));
}
inline void sb61_lr_load(SB61_LR_CP p, SB61_DEV const sb61_u16 *dr, SB61_DEV const sb61_u16 *dc, SB61_DEV const sb61_u16 *flow,
                         SB61_DEV const float *tcx, SB61_DEV const float *tcy, int x, int y, SB61_DEV sb61_u16 *rc) {
    const int gx = sb61_clampi(p.x0 + x, 0, p.GW - 1), gy = sb61_clampi(p.y0 + y, 0, p.GH - 1);
    float f0, f1, lfv;
    sb61_flow_at(flow, tcx[gx], tcy[gy], p.fso, p.tw, p.th, p.GW, p.GH, p.rg, f0, f1, lfv);
    const float u = (float)gx + f0 * (float)p.GW, v = (float)gy + f1 * (float)p.GH;
    const float fu = sb61_floor(u), fv = sb61_floor(v), tu = u - fu, tv = v - fv;
    const int ix = (int)fu, iy = (int)fv, i = (y * p.w + x) * 8;
    int qx[4], qy[4];
    for (int j = 0; j < 4; ++j) {
        qx[j] = sb61_clampi(ix - 1 + j, 0, p.GW - 1);
        qy[j] = sb61_clampi(iy - 1 + j, 0, p.GH - 1);
    }
    for (int c = 0; c < 4; ++c) {
        rc[i + c] = (sb61_u16)sb61_h(sb61_lr_raw(p, dr, c, gx, gy, p.br[c], p.sr[c]));
        float r[4];
        for (int j = 0; j < 4; ++j)
            r[j] = sb61_lr_cubic(sb61_lr_raw(p, dc, c, qx[0], qy[j], p.bc[c], p.sc[c]), sb61_lr_raw(p, dc, c, qx[1], qy[j], p.bc[c], p.sc[c]),
                                 sb61_lr_raw(p, dc, c, qx[2], qy[j], p.bc[c], p.sc[c]), sb61_lr_raw(p, dc, c, qx[3], qy[j], p.bc[c], p.sc[c]), tu);
        rc[i + 4 + c] = (sb61_u16)sb61_h(sb61_lr_cubic(r[0], r[1], r[2], r[3], tv));
    }
}
inline void sb61_lr_sh(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int d = -4; d <= 4; ++d) {
        const int i = sb61_lr_at(p, x + d, y) * 8;
        for (int c = 0; c < 8; ++c) s[c] += sb61_h2f((sb61_u32)rc[i + c]);
    }
    const int o = sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20;
    for (int c = 0; c < 8; ++c) work[o + c] = s[c];
}
inline void sb61_lr_sv(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int d = -4; d <= 4; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_H) + sb61_lr_at(p, x, y + d) * 20;
        for (int c = 0; c < 8; ++c) s[c] += work[i + c];
    }
    const int i = y * p.w + x;
    for (int c = 0; c < 4; ++c) {
        const float g = sb61_lr_clamp(s[c] / sb61_max(s[4 + c], 81.0f * 1e-4f), 0.93f, 1.07f);
        work[sb61_lr_g(p, SB61_LR_C) + i * 4 + c] = sb61_h2f((sb61_u32)rc[i * 8 + 4 + c]) * g;
    }
}
inline float sb61_lr_r(SB61_DEV const sb61_u16 *rc, int i, int c) { return sb61_h2f((sb61_u32)rc[i * 8 + c]); }

// ------------------------------------------------------------------ gradients, weights, differences
inline void sb61_lr_base(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    const int i = y * p.w + x, C = sb61_lr_g(p, SB61_LR_C);
    const int l = sb61_lr_at(p, x - 1, y), r = sb61_lr_at(p, x + 1, y), t = sb61_lr_at(p, x, y - 1), b = sb61_lr_at(p, x, y + 1);
    float mr = 0.0f, mc = 0.0f, nl = 0.0f, md = 0.0f, gx = 0.0f, gy = 0.0f;
    const int P = sb61_lr_g(p, SB61_LR_P) + i * 16;
    for (int c = 0; c < 4; ++c) {
        const float vr = sb61_lr_r(rc, i, c), vc = work[C + i * 4 + c], vv = sb61_lr_var(p, c, vr) + sb61_lr_var(p, c, vc);
        const float A = (vr + vc) * 0.5f, D = vr - vc;
        const float hx = (sb61_lr_r(rc, r, c) + work[C + r * 4 + c] - sb61_lr_r(rc, l, c) - work[C + l * 4 + c]) * 0.25f;
        const float hy = (sb61_lr_r(rc, b, c) + work[C + b * 4 + c] - sb61_lr_r(rc, t, c) - work[C + t * 4 + c]) * 0.25f;
        work[P + c] = hx;
        work[P + 4 + c] = hy;
        work[P + 8 + c] = 1.0f / (vv + 4e-4f * A * A);
        work[P + 12 + c] = D;
        mr += vr * 0.25f;
        mc += vc * 0.25f;
        nl += vv * (1.0f / 16.0f);
        md += D * D / vv * 0.25f;
        gx += hx * 0.25f;
        gy += hy * 0.25f;
    }
    const float a = (mr + mc) * 0.5f;
    const int L = sb61_lr_g(p, SB61_LR_L) + i * 4, S = sb61_lr_g(p, SB61_LR_S) + i * 4;
    work[L] = gx;
    work[L + 1] = gy;
    work[L + 2] = 1.0f / (nl + 4e-4f * a * a);
    work[L + 3] = mr - mc;
    work[S] = md;
    work[S + 1] = mr;
    work[S + 2] = mc;
    work[S + 3] = nl;
}

// the shift (u, v) in quads from the weighted sums xx, yy, xy, xd, yd over n x n; e: what keeps it still where there is noise only
inline void sb61_lr_solve(SB61_THREAD const float *s, float n, float e, SB61_THREAD float &u, SB61_THREAD float &v) {
    const float q = 1.0f / (n * n), xx = s[0] * q + e, yy = s[1] * q + e, xy = s[2] * q, xd = s[3] * q, yd = s[4] * q;
    const float t = xx * yy - xy * xy;
    u = sb61_lr_clamp((yy * xd - xy * yd) / t, -2.0f, 2.0f);
    v = sb61_lr_clamp((xx * yd - xy * xd) / t, -2.0f, 2.0f);
}
inline int sb61_lr_radius(int z) { return z == 0 ? 2 : (z == 1 ? 4 : (z == 2 ? 8 : 12)); }

inline void sb61_lr_lh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    const int L = sb61_lr_g(p, SB61_LR_L), o = sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20;
    float s[5] = {0, 0, 0, 0, 0};
    int from = 0;
    for (int z = 0; z < 4; ++z) {   // each neighbourhood contains the one before
        const int to = sb61_lr_radius(z);
        for (int a = from; a <= to; ++a)
            for (int side = a == 0 ? 1 : 0; side < 2; ++side) {
                const int i = L + sb61_lr_at(p, side ? x + a : x - a, y) * 4;
                const float gx = work[i], gy = work[i + 1], w = work[i + 2], d = work[i + 3];
                s[0] += gx * gx * w;
                s[1] += gy * gy * w;
                s[2] += gx * gy * w;
                s[3] += gx * d * w;
                s[4] += gy * d * w;
            }
        from = to + 1;
        for (int c = 0; c < 5; ++c) work[o + z * 5 + c] = s[c];
    }
}
inline void sb61_lr_lv(SB61_LR_CP p, int x, int y, SB61_DEV float *work, SB61_DEV sb61_u16 *out) {
    const int i = y * p.w + x, L = sb61_lr_g(p, SB61_LR_L) + i * 4, U = sb61_lr_g(p, SB61_LR_U) + i * 8, H = sb61_lr_g(p, SB61_LR_H);
    const float gx = work[L], gy = work[L + 1], e = 0.3f * work[sb61_lr_g(p, SB61_LR_S) + i * 4 + 3] * work[L + 2];
    const float gn = sb61_lr_sqrt(gx * gx + gy * gy + 1e-12f);
    for (int z = 0; z < 4; ++z) {
        const int r = sb61_lr_radius(z);
        float s[5] = {0, 0, 0, 0, 0}, u, v;
        for (int d = -r; d <= r; ++d) {
            const int j = H + sb61_lr_at(p, x, y + d) * 20 + z * 5;
            for (int c = 0; c < 5; ++c) s[c] += work[j + c];
        }
        sb61_lr_solve(s, (float)(2 * r + 1), e, u, v);
        work[U + z * 2] = u;
        work[U + z * 2 + 1] = v;
        const float across = 2.0f * (u * gx + v * gy) / gn;
        sb61_lr_put(p, out, 11 + z * 4, x, y, across * 4.0f);
        sb61_lr_put(p, out, 12 + z * 4, x, y, sb61_fabs(across) * 4.0f);
        sb61_lr_put(p, out, 13 + z * 4, x, y, 4.0f * sb61_lr_sqrt(u * u + v * v + 1e-12f));
    }
}
inline void sb61_lr_rh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    const int L = sb61_lr_g(p, SB61_LR_L), U = sb61_lr_g(p, SB61_LR_U);
    float s[4] = {0, 0, 0, 0};
    for (int d = -12; d <= 12; ++d) {
        const int a = d < 0 ? -d : d, j = sb61_lr_at(p, x + d, y), i = L + j * 4;
        for (int z = a <= 2 ? 0 : (a <= 4 ? 1 : (a <= 8 ? 2 : 3)); z < 4; ++z) {
            const float q = work[i + 3] - work[U + j * 8 + z * 2] * work[i] - work[U + j * 8 + z * 2 + 1] * work[i + 1];
            s[z] += q * q * work[i + 2];
        }
    }
    for (int z = 0; z < 4; ++z) work[sb61_lr_g(p, SB61_LR_R) + (y * p.w + x) * 4 + z] = s[z];
}
inline void sb61_lr_rv(SB61_LR_CP p, int x, int y, SB61_DEV const float *work, SB61_DEV sb61_u16 *out) {
    float s[4] = {0, 0, 0, 0};
    for (int d = -12; d <= 12; ++d) {
        const int a = d < 0 ? -d : d, i = sb61_lr_g(p, SB61_LR_R) + sb61_lr_at(p, x, y + d) * 4;
        for (int z = a <= 2 ? 0 : (a <= 4 ? 1 : (a <= 8 ? 2 : 3)); z < 4; ++z) s[z] += work[i + z];
    }
    for (int z = 0; z < 4; ++z) {
        const float n = (float)(2 * sb61_lr_radius(z) + 1);
        sb61_lr_put(p, out, 14 + z * 4, x, y, sb61_lr_l1p(sb61_lr_sqrt(s[z]) / n));
    }
}

// ------------------------------------------------------------------ the same per colour
inline void sb61_lr_ph(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    float s[20];
    for (int c = 0; c < 20; ++c) s[c] = 0.0f;
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_P) + sb61_lr_at(p, x + d, y) * 16;
        for (int c = 0; c < 4; ++c) {
            const float gx = work[i + c], gy = work[i + 4 + c], w = work[i + 8 + c], q = work[i + 12 + c];
            s[c * 5] += gx * gx * w;
            s[c * 5 + 1] += gy * gy * w;
            s[c * 5 + 2] += gx * gy * w;
            s[c * 5 + 3] += gx * q * w;
            s[c * 5 + 4] += gy * q * w;
        }
    }
    for (int c = 0; c < 20; ++c) work[sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20 + c] = s[c];
}
inline void sb61_lr_pv(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work, SB61_DEV sb61_u16 *out) {
    float s[20];
    for (int c = 0; c < 20; ++c) s[c] = 0.0f;
    const int r = p.k / 2, i = y * p.w + x, P = sb61_lr_g(p, SB61_LR_P) + i * 16;
    for (int d = -r; d <= r; ++d) {
        const int j = sb61_lr_g(p, SB61_LR_H) + sb61_lr_at(p, x, y + d) * 20;
        for (int c = 0; c < 20; ++c) s[c] += work[j + c];
    }
    for (int c = 0; c < 4; ++c) {
        const float vv = sb61_lr_var(p, c, sb61_lr_r(rc, i, c)) + sb61_lr_var(p, c, work[sb61_lr_g(p, SB61_LR_C) + i * 4 + c]);
        const float gx = work[P + c], gy = work[P + 4 + c];
        float q[5], u, v;
        for (int a = 0; a < 5; ++a) q[a] = s[c * 5 + a];
        sb61_lr_solve(q, (float)p.k, 0.3f * vv * work[P + 8 + c], u, v);
        work[sb61_lr_g(p, SB61_LR_U) + i * 8 + c * 2] = u;
        work[sb61_lr_g(p, SB61_LR_U) + i * 8 + c * 2 + 1] = v;
        sb61_lr_put(p, out, (p.k == 5 ? 27 : 35) + c, x, y, 6.0f * (u * gx + v * gy) / sb61_lr_sqrt(gx * gx + gy * gy + 1e-12f));
    }
}
inline void sb61_lr_qh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    float s[4] = {0, 0, 0, 0};
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int j = sb61_lr_at(p, x + d, y), i = sb61_lr_g(p, SB61_LR_P) + j * 16, U = sb61_lr_g(p, SB61_LR_U) + j * 8;
        for (int c = 0; c < 4; ++c) {
            const float q = work[i + 12 + c] - work[U + c * 2] * work[i + c] - work[U + c * 2 + 1] * work[i + 4 + c];
            s[c] += q * q * work[i + 8 + c];
        }
    }
    for (int c = 0; c < 4; ++c) work[sb61_lr_g(p, SB61_LR_R) + (y * p.w + x) * 4 + c] = s[c];
}
inline voi)SB61",
R"SB61(d sb61_lr_qv(SB61_LR_CP p, int x, int y, SB61_DEV const float *work, SB61_DEV sb61_u16 *out) {
    float s[4] = {0, 0, 0, 0};
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_R) + sb61_lr_at(p, x, y + d) * 4;
        for (int c = 0; c < 4; ++c) s[c] += work[i + c];
    }
    for (int c = 0; c < 4; ++c) sb61_lr_put(p, out, (p.k == 5 ? 31 : 39) + c, x, y, sb61_lr_l1p(sb61_lr_sqrt(s[c]) / (float)p.k));
}

// ------------------------------------------------------------------ small neighbourhoods
// tv: per flow tile how far the motion of the 3 x 3 tiles around it spreads, raw px
inline void sb61_lr_point(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, SB61_DEV const float *work, SB61_DEV const sb61_u16 *flow,
                          SB61_DEV const float *tv, SB61_DEV const float *tcx, SB61_DEV const float *tcy, int x, int y,
                          SB61_DEV sb61_u16 *out) {
    if (x < p.m || y < p.m || x >= p.m + p.ow || y >= p.m + p.oh) return;
    const int i = y * p.w + x, C = sb61_lr_g(p, SB61_LR_C), S = sb61_lr_g(p, SB61_LR_S);
    const float mr = work[S + i * 4 + 1], mc = work[S + i * 4 + 2], nl = work[S + i * 4 + 3], sn = sb61_lr_sqrt(nl);
    float r[4], c[4], vr[4], vc[4];
    for (int q = 0; q < 4; ++q) {
        r[q] = sb61_lr_r(rc, i, q);
        c[q] = work[C + i * 4 + q];
        vr[q] = sb61_lr_var(p, q, r[q]);
        vc[q] = sb61_lr_var(p, q, c[q]);
        sb61_lr_put(p, out, q, x, y, sb61_lr_asinh((r[q] - c[q]) / sb61_lr_sqrt(vr[q] + vc[q])));
        sb61_lr_put(p, out, 52 + q, x, y, (sb61_lr_sqrt(sb61_max(r[q], 0.0f) + 1e-4f) - sb61_lr_sqrt(sb61_max(c[q], 0.0f) + 1e-4f)) * 20.0f);
    }
    sb61_lr_put(p, out, 4, x, y, sb61_lr_asinh((mr - mc) / sn));
    // means and squares over 3 x 3 and 5 x 5; per colour (R, G, B) over 3 x 3
    float d[2] = {0, 0}, a[2] = {0, 0}, a2[2] = {0, 0}, b[2] = {0, 0}, b2[2] = {0, 0};
    float cr[3] = {0, 0, 0}, cr2[3] = {0, 0, 0}, cc[3] = {0, 0, 0}, cc2[3] = {0, 0, 0}, cd[3] = {0, 0, 0}, cd2[3] = {0, 0, 0};
    float t[2] = {0, 0}, t2[2] = {0, 0};
    const float r0 = mr, c0 = mc;   // deviations around the pixel's own value: the same variance, without cancellation
    const float R0[3] = {r[0], (r[1] + r[2]) * 0.5f, r[3]}, C0[3] = {c[0], (c[1] + c[2]) * 0.5f, c[3]};
    const float T0[2] = {R0[0] - R0[1] - C0[0] + C0[1], R0[2] - R0[1] - C0[2] + C0[1]};
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const int j = sb61_lr_at(p, x + dx, y + dy);
            const bool in3 = dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1;
            const float e = work[S + j * 4], u = work[S + j * 4 + 1] - r0, v = work[S + j * 4 + 2] - c0;
            for (int z = in3 ? 0 : 1; z < 2; ++z) {
                d[z] += e;
                a[z] += u;
                a2[z] += u * u;
                b[z] += v;
                b2[z] += v * v;
            }
            if (!in3) continue;
            const float R[3] = {sb61_lr_r(rc, j, 0), (sb61_lr_r(rc, j, 1) + sb61_lr_r(rc, j, 2)) * 0.5f, sb61_lr_r(rc, j, 3)};
            const float K[3] = {work[C + j * 4], (work[C + j * 4 + 1] + work[C + j * 4 + 2]) * 0.5f, work[C + j * 4 + 3]};
            for (int q = 0; q < 3; ++q) {
                const float ur = R[q] - R0[q], uc = K[q] - C0[q], ud = ur - uc;
                cr[q] += ur;
                cr2[q] += ur * ur;
                cc[q] += uc;
                cc2[q] += uc * uc;
                cd[q] += ud;
                cd2[q] += ud * ud;
            }
            const float w0 = R[0] - R[1] - K[0] + K[1] - T0[0], w1 = R[2] - R[1] - K[2] + K[1] - T0[1];
            t[0] += w0;
            t2[0] += w0 * w0;
            t[1] += w1;
            t2[1] += w1 * w1;
        }
    for (int z = 0; z < 2; ++z) {
        const float q = z == 0 ? 1.0f / 9.0f : 1.0f / 25.0f, keep = nl * 0.5f * (1.0f - q);
        sb61_lr_put(p, out, 5 + z, x, y, sb61_lr_asinh(d[z] * q - 1.0f));
        sb61_lr_put(p, out, 7 + z * 2, x, y, sb61_lr_l1p(sb61_lr_sqrt(sb61_max(a2[z] * q - a[z] * q * a[z] * q - keep, 0.0f)) / sn));
        sb61_lr_put(p, out, 8 + z * 2, x, y, sb61_lr_l1p(sb61_lr_sqrt(sb61_max(b2[z] * q - b[z] * q * b[z] * q - keep, 0.0f)) / sn));
    }
    const float q9 = 1.0f / 9.0f, k9 = 8.0f / 9.0f;
    const float V1[3] = {vr[0], (vr[1] + vr[2]) * 0.25f, vr[3]}, V2[3] = {vc[0], (vc[1] + vc[2]) * 0.25f, vc[3]};
    for (int q = 0; q < 3; ++q) {
        const float V = V1[q] + V2[q];
        const float sr = sb61_max(cr2[q] * q9 - cr[q] * q9 * cr[q] * q9 - V1[q] * k9, 0.0f);
        const float sc = sb61_max(cc2[q] * q9 - cc[q] * q9 * cc[q] * q9 - V2[q] * k9, 0.0f);
        const float sd = sb61_max(cd2[q] * q9 - cd[q] * q9 * cd[q] * q9 - V * k9, 0.0f);
        sb61_lr_put(p, out, 58 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(sc / V + 1e-6f) - sb61_lr_sqrt(sr / V + 1e-6f)));
        sb61_lr_put(p, out, 61 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(sd / V + 1e-6f)));
    }
    for (int q = 0; q < 2; ++q) {
        const float V = V1[q * 2] + V2[q * 2] + V1[1] + V2[1];
        const float st = sb61_max(t2[q] * q9 - t[q] * q9 * t[q] * q9 - V * k9, 0.0f);
        sb61_lr_put(p, out, 64 + q, x, y, sb61_lr_asinh((t[q] * q9 + T0[q]) * 3.0f / sb61_lr_sqrt(V)));
        sb61_lr_put(p, out, 66 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(st / V + 1e-6f)));
    }
    // the two greens, edge strength, where between the pixels the flow points, how uneven it is, brightness
    const float gg = (r[1] - r[2]) - (c[1] - c[2]);
    sb61_lr_put(p, out, 43, x, y, sb61_lr_asinh(gg / sb61_lr_sqrt(vr[1] + vc[1] + vr[2] + vc[2])));
    sb61_lr_put(p, out, 44, x, y, sb61_lr_l1p(sb61_fabs(r[1] - r[2]) / sb61_lr_sqrt(vr[1] + vr[2])));
    const float gx = work[sb61_lr_g(p, SB61_LR_L) + i * 4], gy = work[sb61_lr_g(p, SB61_LR_L) + i * 4 + 1];
    sb61_lr_put(p, out, 45, x, y, sb61_lr_l1p(sb61_lr_sqrt(gx * gx + gy * gy) / sn));
    const int ax = sb61_clampi(p.x0 + x, 0, p.GW - 1), ay = sb61_clampi(p.y0 + y, 0, p.GH - 1);
    float f0, f1, lfv;
    sb61_flow_at(flow, tcx[ax], tcy[ay], p.fso, p.tw, p.th, p.GW, p.GH, p.rg, f0, f1, lfv);
    // the phase repeats every whole quad: only the fraction, for full precision
    const float h0 = f0 * (float)p.GW, h1 = f1 * (float)p.GH, w0 = (h0 - sb61_floor(h0)) * 6.2831853f, w1 = (h1 - sb61_floor(h1)) * 6.2831853f;
    sb61_lr_put(p, out, 46, x, y, sb61_lr_sin(w0));
    sb61_lr_put(p, out, 47, x, y, sb61_lr_sin(w1));
    sb61_lr_put(p, out, 48, x, y, sb61_lr_cos(w0));
    sb61_lr_put(p, out, 49, x, y, sb61_lr_cos(w1));
    const int fx = sb61_nearest_index(sb61_mad(tcx[ax], p.fso[0], p.fso[2]), p.tw), fy = sb61_nearest_index(sb61_mad(tcy[ay], p.fso[1], p.fso[3]), p.th);
    const float uneven = tv[fy * p.tw + fx];
    sb61_lr_put(p, out, 50, x, y, sb61_lr_clamp(uneven, 0.0f, 6.0f) / 3.0f);
    sb61_lr_put(p, out, 51, x, y, sb61_lr_clamp(uneven - 0.8f, 0.0f, 5.0f) * 0.5f);
    sb61_lr_put(p, out, 56, x, y, sb61_lr_sqrt(sb61_max(mr, 0.0f)));
    sb61_lr_put(p, out, 57, x, y, sb61_lr_log(sn / (sb61_max(mr, 0.0f) + 0.01f)) / 3.0f);
}

kernel void sb61_k_lr_load(constant Sb61LrP &p [[buffer(0)]], device const ushort *dr [[buffer(1)]],
                         device const ushort *dc [[buffer(2)]],
                         device const ushort *flow [[buffer(3)]],
                         device const float *tcx [[buffer(4)]],
                         device const float *tcy [[buffer(5)]],
                         device ushort *rc [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_load(q, dr, dc, flow, tcx, tcy, x, y, rc);
}
kernel void sb61_k_lr_sh(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_sh(q, rc, x, y, work);
}
kernel void sb61_k_lr_sv(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_sv(q, rc, x, y, work);
}
kernel void sb61_k_lr_base(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_base(q, rc, x, y, work);
}
kernel void sb61_k_lr_lh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_lh(q, x, y, work);
}
kernel void sb61_k_lr_lv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_lv(q, x, y, work, out);
}
kernel void sb61_k_lr_rh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_rh(q, x, y, work);
}
kernel void sb61_k_lr_rv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_rv(q, x, y, work, out);
}
kernel void sb61_k_lr_ph(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_ph(q, x, y, work);
}
kernel void sb61_k_lr_pv(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         device ushort *out [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_pv(q, rc, x, y, work, out);
}
kernel void sb61_k_lr_qh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_qh(q, x, y, work);
}
kernel void sb61_k_lr_qv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_qv(q, x, y, work, out);
}
kernel void sb61_k_lr_point(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device const float *work [[buffer(2)]],
                         device const ushort *flow [[buffer(3)]],
                         device const float *tv [[buffer(4)]],
                         device const float *tcx [[buffer(5)]],
                         device const float *tcy [[buffer(6)]],
                         device ushort *out [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x)SB61",
R"SB61(, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_point(q, rc, work, flow, tv, tcx, tcy, x, y, out);
}
#endif
#endif   // !SB61_MASKS_ONLY
)SB61",
nullptr};
