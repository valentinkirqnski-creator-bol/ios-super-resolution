// GENERATED from core/rcam71/mfm/gpu/ -- do not edit. Mfm71Kernels.metal with its headers inlined, for run-time Metal
// compilation (mfm71_metal.mm).
#pragma once

static const char *const kMfm71MetalSrc[] = {
R"SB71(// Metal compute kernels of the RCam 7.1.015 MFM merge (core/rcam71/mfm). The per-pixel code is sb71_passes.h and
// sb71_resolve.h. Buffers only: no textures, samplers or render targets.
//
// NOT compiled by Xcode: mfm71_metal.mm compiles mfm71_metal_src.h (this file with its headers inlined,
// tools/rcam71_mfm/gen_metal_src71.py) at run time with SB84_FAST (native math).
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob, then the data buffers in the order of
// the arguments. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB84_SHIM)
#include <metal_stdlib>
using namespace metal;
#endif

// sb71_passes.h - the GPU passes of RCam 7.1.015's MFM as dual-language (Metal / C++) per-pixel functions over plain
// buffers. Operation order, rounding and every texture / export rule are the reference's. Two builds of the same code:
// SB84_FAST (the app: native GPU math) and the exact one (PC tests: the reference PC's measured GPU arithmetic, bit for
// bit the reference's masks and merge); see sb84_gpu_model.h.
//
// Buffers (row-major, no padding):
//   raw     ushort  W x H          the raw view (RCam binds it as an R16UI texture: integer texel values)
//   lut     float   10 x 1 x 4     the reference frame's noise LUT (RGBA32F)
//   tcx/y   float   per column/row the GPU's fragment texture coordinate (gpu::frag_tc), computed on the CPU
//   guide   ushort  GW x GH x 4    fp16 bits (RGBA16F)        baseref: same
//   cov     uint    GW x GH        RGB10_A2 codes c0 | c1 << 10 | c2 << 20
//   flow    ushort  tw x th x 4    fp16 bits (the reference frame: a 4 x 4 zero texture)
//   unb     uchar   uw x uh        unblocker (R8)
//   rej / dil / accum uchar GW x GH  rejection (1 - weight) / dilated weight / accumulated mask (R8, half res in 7.1)
//   acc     ushort  6 per raw pixel: colour rgb + weights rgb as fp16 bits (the RGBA16F + RG16F targets)
//   norm    ushort  4 per raw pixel: the normalised RGBA16F texture
// sb84_passes.h - the texture reads shared by the 8.4 and 7.1 merge passes, as dual-language (Metal / C++) functions over
// plain buffers: clamp to edge, gather, bilinear fp16 / unorm8 / unorm10 textures, B-spline bicubic of |texel|. The rules
// (or, with SB84_FAST, their native versions) are sb84_gpu_model.h's.
// sb84_gpu_model.h - the reference's GPU model (C:/Users/valen/rcam84_repro/mfm/src/gpu.h, default settings; the
// same model and measured tables as RCam 6.3's reproduction: this PC's AMD Vega 7) in exact integer / single-float
// arithmetic, dual-language (Metal + C++). Every function returns the same bits as the reference function named in its
// comment for every input the passes can produce; tools/rcam84_mfm/make_alu_blob84.cpp proves it (exhaustive over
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
//     deviations for NEGATIVE x (8.4's model: none for x >= 0);
//   * the accumulate pass's double expression (a / 255 + h) * 255 -> exact integers + a 256-entry tie table.
//
// SB84_FAST (defined before including): the variant the app runs. Square roots, reciprocals and exp2 in hardware, fp16
// stores by the native conversion, unorm reads without tables; the texture filter keeps its exact rounding (in 32-bit
// integers), because the robustness is sensitive to it. Differences to the exact build stay in the last bits.
// sb84_base.h - dual-language (Metal / C++) basics of the RCam 8.4.167 MFM GPU port (core/rcam84/mfm).
//
// The per-pixel code in sb84_gpu_model.h / sb84_passes.h is written ONCE and compiled three ways:
//   * Metal: Mfm84Kernels.metal, compiled at run time with fast math OFF (mfm84_metal.mm);
//   * C++ through the msl_shim (tools/rcam84_mfm): Mfm84Kernels.metal itself compiled as C++, the PC mirror that
//     proves bit-identity with the reference program C:/Users/valen/rcam84_repro/mfm (mfm84.exe);
//   * plain C++ (the engine's GPU self-check, make_alu_blob84's proofs against the reference's gpu.h).
// Every name carries the sb84_ / Sb84 prefix: the app links the RCam 6.3 port (sb_*) at the same time, and two
// different inline functions of one name in two TUs would be an ODR violation.
// Rules that keep the result identical on every target (see README.md):
//   * only IEEE single-precision +, -, * on floats, each rounded on its own (no contraction: every a*b+c of the
//     reference is two statements through sb84_mad, and the Metal source sets fp contract off);
//   * fused multiply-add only where the reference GPU compiler fuses (sb84_fma, exact single rounding);
//   * no float division, sqrt, exp2 or texture hardware: they are the reference's measured GPU functions, computed
//     exactly in integers + deviation tables (sb84_gpu_model.h);
//   * min / max follow std::min / std::max (argument order and NaN behaviour), never metal::min / fmax;
//   * 64-bit integers (Metal long / ulong) for the exact texture-filter sums.

#if defined(__METAL_VERSION__)
#ifndef SB84_SHIM
#include <metal_stdlib>
using namespace metal;
typedef long sb84_i64;
typedef ulong sb84_u64;
#else
typedef long long sb84_i64;
typedef unsigned long long sb84_u64;
#endif
typedef int sb84_i32;
typedef uint sb84_u32;
typedef ushort sb84_u16;
typedef uchar sb84_u8;
#define SB84_DEV device
#define SB84_THREAD thread
// as_type is a Metal built-in operator and must be unqualified (Apple: metal::as_type -> "expected unqualified-id")
inline sb84_u32 sb84_fbits(float f) { return as_type<uint>(f); }
inline float sb84_bitsf(sb84_u32 u) { return as_type<float>(u); }
inline float sb84_floor(float x) { return metal::floor(x); }
inline float sb84_fabs(float x) { return metal::fabs(x); }
inline float sb84_sqrt_estimate(float x) { return metal::precise::sqrt(x); }
inline float sb84_fma(float a, float b, float c) { return metal::fma(a, b, c); }   // exact (single rounding)
// SB84_FAST (sb84_gpu_model.h): native operations
inline float sb84_fast_sqrt(float x) { return metal::fast::sqrt(x); }
inline float sb84_fast_rsqrt(float x) { return metal::fast::rsqrt(x); }
inline float sb84_fast_exp2(float x) { return metal::fast::exp2(x); }
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef int64_t sb84_i64;
typedef uint64_t sb84_u64;
typedef int32_t sb84_i32;
typedef uint32_t sb84_u32;
typedef uint16_t sb84_u16;
typedef uint8_t sb84_u8;
#define SB84_DEV
#define SB84_THREAD
inline sb84_u32 sb84_fbits(float f) { sb84_u32 u; std::memcpy(&u, &f, 4); return u; }
inline float sb84_bitsf(sb84_u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float sb84_floor(float x) { return std::floor(x); }
inline float sb84_fabs(float x) { return std::fabs(x); }
inline float sb84_sqrt_estimate(float x) { return std::sqrt(x); }
inline float sb84_fma(float a, float b, float c) { return std::fma(a, b, c); }     // exact (single rounding)
// SB84_FAST (sb84_gpu_model.h): native operations (the PC twin of the fast Metal kernels)
inline float sb84_fast_sqrt(float x) { return std::sqrt(x); }
inline float sb84_fast_rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float sb84_fast_exp2(float x) { return std::exp2(x); }
#endif

// ------------------------------------------------------------------ IEEE helpers (no contraction, no libm)
// a*b+c as the reference's mad() (GLSL a*b+c, not contracted): the product is rounded, then the sum.
inline float sb84_mad(float a, float b, float c) {
    const float p = a * b;
    return p + c;
}
// std::max / std::min (first argument returned on ties and when the comparison is false, e.g. NaN)
inline float sb84_max(float a, float b) { return (a < b) ? b : a; }
inline float sb84_min(float a, float b) { return (b < a) ? b : a; }
inline int sb84_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float sb84_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
// v * 2^k for a normal result (k may be negative); v == 0 returns v
inline float sb84_ldexp_exact(float v, int k) {
    const sb84_u32 u = sb84_fbits(v);
    if ((u & 0x7fffffffu) == 0u) return v;
    return sb84_bitsf((sb84_u32)((sb84_i32)u + k * (1 << 23)));
}
// number of significant bits of a positive 64-bit integer (0 for 0)
inline int sb84_bitlen64(sb84_u64 v) {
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
inline void sb84_mul128(sb84_u64 a, sb84_u64 b, SB84_THREAD sb84_u64 &hi, SB84_THREAD sb84_u64 &lo) {
    const sb84_u64 a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const sb84_u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const sb84_u64 mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    lo = (p00 & 0xffffffffull) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

#if defined(SB84_FAST) && !defined(SB84_FAST_NO_MATH)
#define SB84_FAST_MATH 1
#endif
#if defined(SB84_FAST) && !defined(SB84_FAST_NO_TEX)
#define SB84_FAST_TEX 1
#endif

// ------------------------------------------------------------------ ALU blob (Resources/rcam84/mfm84_alu.bin)
// Built by tools/rcam84_mfm/make_alu_blob84.cpp from the reference's gpu_tables; stored zlib-compressed, inflated
// once at load into the device buffer the kernels read (mfm84_alu.h). Inflated layout (byte offsets, 16-aligned):
//   header (256 bytes, int32 fields below) | page index (uint32 per 128-byte virtual page) | page data (the distinct
//   pages) | UNORM8 filter float[65281] | UNORM10 filter float[130945] | U8TOF float[256] | ACC_TIE uint8[256]
// The 2-bit deviation tables of rcp / sqrt / rsqrt / exp2 live in a VIRTUAL 41 MB bitmap space (offsets below) cut
// into 128-byte pages; identical pages are stored once (most of the exp2 binades repeat), so a bit is found through
// the page index. Only what the 8.4 kernels can reach is stored (exp2: negative arguments, binades 102..126; >= 127
// by the fractional-part rule; none below 102 or in 103; nothing for x >= 0).
#define SB84_ALU_MAGIC0 0x34384253u            // "SB84"
#define SB84_ALU_MAGIC1 0x31554c41u            // "ALU1"
#define SB84_ALU_VERSION 1
#define SB84_H_TOTAL 3                         // header int: inflated size in bytes
#define SB84_H_PAGE_IDX 4                      // header int: byte offset of the page index (uint32 per virtual page)
#define SB84_H_PAGE_DATA 5                     // header int: byte offset of the page data
#define SB84_H_NPAGES 6                        // header int: number of virtual pages
#define SB84_H_UNORM8 7                        // header int: byte offset of float[65281]  filtered unorm8 q -> float
#define SB84_H_UNORM10 8                       // header int: byte offset of float[130945] filtered unorm10 q -> float
#define SB84_H_U8TOF 9                         // header int: byte offset of float[256]    i / 255.0f
#define SB84_H_ACCTIE 10                       // header int: byte)SB71",
R"SB71( offset of uint8[256]    accumulate at h = 0.5
#define SB84_H_EXPUP 16                        // header ints 16..40: exp2 up-slot per binade 102..126 (-1 none)
#define SB84_PAGE_SHIFT 7u                     // 128-byte pages
#define SB84_V_RCP_DIFF 0u                     // virtual bitmap offsets (bytes): 2^23 bits each for rcp
#define SB84_V_RCP_UP 1048576u
#define SB84_V_SQRT_DIFF 2097152u              // 2^24 bits (index: odd binade [0.5, 1) | even binade [1, 2))
#define SB84_V_SQRT_UP 4194304u
#define SB84_V_RSQ_DIFF 6291456u
#define SB84_V_RSQ_UP 8388608u
#define SB84_V_EXP_DIFF 10485760u              // 25 binades (exponent field 102 .. 126) x 2^23 bits
#define SB84_V_EXP_UP 36700160u                // up slots of 2^23 bits (header ints 16..40)
#define SB84_EXP_E0 102
#define SB84_EXP_NB 25

typedef SB84_DEV const sb84_u8 *sb84_alu_t;

inline int sb84_alu_i32(sb84_alu_t alu, sb84_u32 idx) { return ((SB84_DEV const int *)alu)[idx]; }
inline float sb84_alu_f32(sb84_alu_t alu, int hdr_field, sb84_u32 idx) {
    return ((SB84_DEV const float *)(alu + (sb84_u32)sb84_alu_i32(alu, (sb84_u32)hdr_field)))[idx];
}
// bit idx of the virtual bitmap at virtual byte offset voff
inline bool sb84_vbit(sb84_alu_t alu, sb84_u32 voff, sb84_u32 idx) {
    const sb84_u32 byte = voff + (idx >> 3);
    const sb84_u32 page = ((SB84_DEV const sb84_u32 *)(alu + (sb84_u32)sb84_alu_i32(alu, SB84_H_PAGE_IDX)))[byte >> SB84_PAGE_SHIFT];
    const sb84_u32 at = (sb84_u32)sb84_alu_i32(alu, SB84_H_PAGE_DATA) + (page << SB84_PAGE_SHIFT) + (byte & ((1u << SB84_PAGE_SHIFT) - 1u));
    return ((alu[at] >> (idx & 7u)) & 1u) != 0u;
}
// +-1 ulp deviation of a 2-bit table entry: returns 0, +1 or -1
inline int sb84_dev(sb84_alu_t alu, sb84_u32 diff_off, sb84_u32 up_off, sb84_u32 idx) {
    if (!sb84_vbit(alu, diff_off, idx)) return 0;
    return sb84_vbit(alu, up_off, idx) ? 1 : -1;
}

// ------------------------------------------------------------------ fp16 (gpu::h2f / gpu::f2h)
inline float sb84_h2f(sb84_u32 h) {
#if defined(SB84_FAST_TEX) && defined(__METAL_VERSION__)
    return (float)as_type<half>((ushort)h);
#endif
    const sb84_u32 s = (h & 0x8000u) << 16;
    const sb84_u32 e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return sb84_bitsf(s);
        const float v = (float)m * sb84_bitsf(0x33800000u);   // m * 2^-24, exact
        return s ? -v : v;
    }
    if (e == 31u) return sb84_bitsf(s | 0x7f800000u | (m << 13));
    return sb84_bitsf(s | ((e + 112u) << 23) | (m << 13));
}
// float -> half bits; rtz = round toward zero (saturating to 65504), else round to nearest even
inline sb84_u32 sb84_f2h(float f, bool rtz) {
#if defined(SB84_FAST_TEX) && defined(__METAL_VERSION__)
    if (rtz) {   // toward zero: below the fp16-normal range in units of 2^-24, else the 13 low mantissa bits dropped; saturate
        const float af = sb84_fabs(f);
        if (af < 6.103515625e-5f) return ((sb84_fbits(f) >> 16) & 0x8000u) | (sb84_u32)(int)(af * 16777216.0f);
        return (sb84_u32)as_type<ushort>((half)metal::clamp(sb84_bitsf(sb84_fbits(f) & 0xffffe000u), -65504.0f, 65504.0f));
    }
    return (sb84_u32)as_type<ushort>((half)f);
#endif
    const sb84_u32 u = sb84_fbits(f);
    const sb84_u32 s = (u >> 16) & 0x8000u;
    const sb84_u32 a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u);
    if (a >= 0x477ff000u) return rtz ? (s | 0x7bffu) : (s | 0x7c00u);
    const int e = (int)(a >> 23) - 127;
    if (e < -25) return s;
    const sb84_u32 mant = (a & 0x7fffffu) | 0x800000u;
    int shift;
    sb84_u32 he;
    if (e < -14) { shift = 13 + (-14 - e); he = 0u; }
    else { shift = 13; he = (sb84_u32)(e + 15); }
    sb84_u32 q = mant >> shift;
    const sb84_u32 rem = mant & ((1u << shift) - 1u), hf = 1u << (shift - 1);
    if (!rtz && (rem > hf || (rem == hf && (q & 1u)))) q++;
    sb84_u32 r;
    if (he == 0u) r = q;
    else r = (he << 10) + (q - 0x400u);
    if (!rtz && he != 0u && r >= 0x7c00u) r = 0x7c00u;
    return s | r;
}
inline float sb84_q16(float f) { return sb84_h2f(sb84_f2h(f, true)); }   // fp16 export, round toward zero

// unorm render targets: fp16 export (round toward zero), then round to nearest even of x * max
// (gpu::to_unorm8 / to_unorm10). x * max is exact in float (11 + 10 bits).
inline sb84_u32 sb84_rne_pos_int(float t) {   // t >= 0, integral part < 2^23
    const sb84_u32 i = (sb84_u32)t;
    const float fr = t - (float)i;
    if (fr > 0.5f || (fr == 0.5f && (i & 1u))) return i + 1u;
    return i;
}
#ifdef SB84_FAST_TEX
// fast: the fp16 round toward zero of x in [0, 1] is one AND of its low 13 mantissa bits (exact for fp16-normal x; below
// 2^-14, x * max < 0.02 rounds to 0 either way), so these equal the exact conversions at a few integer ops (no table)
inline float sb84_rtz16_01(float x) { return sb84_bitsf(sb84_fbits(x) & 0xffffe000u); }
// x / d for a constant d (inv = f32(1 / d)): one correction step with exact fmas (kept under fast math) gives the
// correctly rounded quotient -- the ALU tables' values for the texture reads (U8TOF 0 differ, UNORM8 120 / 65281,
// UNORM10 280 / 130945 differ by 1 ulp; x * inv alone: 126 / 48665 / 1402)
inline float sb84_fast_divc(float x, float d, float inv) {
    const float q = x * inv;
    return sb84_fma(sb84_fma(-q, d, x), inv, q);
}
inline sb84_u32 sb84_to_unorm8(float x) { return sb84_rne_pos_int(sb84_rtz16_01(sb84_clamp01(x)) * 255.0f); }
inline sb84_u32 sb84_to_unorm10(float x) { return sb84_rne_pos_int(sb84_rtz16_01(sb84_clamp01(x)) * 1023.0f); }
#else
inline sb84_u32 sb84_to_unorm8(float x) { return sb84_rne_pos_int(sb84_h2f(sb84_f2h(sb84_clamp01(x), true)) * 255.0f); }
inline sb84_u32 sb84_to_unorm10(float x) { return sb84_rne_pos_int(sb84_h2f(sb84_f2h(sb84_clamp01(x), true)) * 1023.0f); }
#endif

// v * 2^k for a positive normal v with a possibly subnormal result (round to nearest even), as std::ldexp
inline float sb84_ldexp_rne(float v, int k) {
    const sb84_u32 u = sb84_fbits(v);
    const int e = (int)((u >> 23) & 255u) + k;
    if (e >= 1) return sb84_ldexp_exact(v, k);
    const int sh = 1 - e;   // >= 1
    if (sh > 25) return 0.0f;
    const sb84_u32 m = (u & 0x7fffffu) | 0x800000u;
    sb84_u32 q = m >> sh;
    const sb84_u32 rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (q & 1u))) q++;
    return sb84_bitsf(q);
}

// ------------------------------------------------------------------ correctly rounded mantissa functions
// 1 / (1.m), m = 23-bit mantissa: bits of the float in (0.5, 1]
inline sb84_u32 sb84_cr_rcp_mant(sb84_u32 m) {
    if (m == 0u) return 0x3f800000u;
    const sb84_u64 M = (sb84_u64)(m | 0x800000u);
    const sb84_u64 num = 1ull << 47;
    sb84_u64 q = num / M;
    const sb84_u64 rem = num - q * M;
    if (2ull * rem > M) q++;
    if (q >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb84_u32)(q - (1ull << 23));
}
// floor(sqrt(N)) for N < 2^50, from a float estimate fixed up in integers (result independent of the estimate)
inline sb84_u64 sb84_isqrt(sb84_u64 N) {
    sb84_u64 s = (sb84_u64)sb84_sqrt_estimate((float)N);
    while (s * s > N) s--;
    while ((s + 1ull) * (s + 1ull) <= N) s++;
    return s;
}
// sqrt of the table argument: idx < 2^23 -> x in [0.5, 1) = (2^23 + m) 2^-24; else x in [1, 2) = (2^23 + m) 2^-23
inline sb84_u32 sb84_cr_sqrt_tab(sb84_u32 idx) {
    const sb84_u64 M = (sb84_u64)((idx & 0x7fffffu) | 0x800000u);
    if (idx >= (1u << 23)) {   // [1, 2): sqrt(M 2^23) 2^-23
        const sb84_u64 N = M << 23;
        sb84_u64 s = sb84_isqrt(N);
        if (N - s * s > s) s++;
        return (127u << 23) | (sb84_u32)(s - (1ull << 23));
    }
    const sb84_u64 N = M << 24;   // [0.5, 1): sqrt(M 2^24) 2^-24
    sb84_u64 s = sb84_isqrt(N);
    if (N - s * s > s) s++;
    if (s >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb84_u32)(s - (1ull << 23));
}
// (q^2 * M) compared with 2^p, q < 2^25, M < 2^24: returns -1, 0, +1
inline int sb84_cmp_q2m_pow2(sb84_u64 q2, sb84_u64 M, int p) {
    sb84_u64 hi, lo;
    sb84_mul128(q2, M, hi, lo);
    const sb84_u64 phi = p >= 64 ? (1ull << (p - 64)) : 0ull, plo = p >= 64 ? 0ull : (1ull << p);
    if (hi != phi) return hi < phi ? -1 : 1;
    if (lo != plo) return lo < plo ? -1 : 1;
    return 0;
}
// 1 / sqrt of the table argument (same indexing as sb84_cr_sqrt_tab)
inline sb84_u32 sb84_cr_rsq_tab(sb84_u32 idx) {
    const sb84_u64 M = (sb84_u64)((idx & 0x7fffffu) | 0x800000u);
    // [1, 2): value = q 2^-24, q = RN(sqrt(2^71 / M)) in (2^23.5, 2^24]
    // [0.5, 1): value = q 2^-23, q = RN(sqrt(2^70 / M)) in [2^23, 2^23.5]
    const bool hi_half = idx >= (1u << 23);
    const int P = hi_half ? 71 : 70;
    const float xf = hi_half ? (float)M * sb84_bitsf(0x34000000u) : (float)M * sb84_bitsf(0x33800000u);   // x', exact
    sb84_u64 q = (sb84_u64)((hi_half ? 16777216.0f : 8388608.0f) / sb84_sqrt_estimate(xf));
    while (q > 0ull && sb84_cmp_q2m_pow2(q * q, M, P) > 0) q--;
    while (sb84_cmp_q2m_pow2((q + 1ull) * (q + 1ull), M, P) <= 0) q++;
    // round up iff (2q+1)^2 M < 2^(P+2)  (equality impossible)
    if (sb84_cmp_q2m_pow2((2ull * q + 1ull) * (2ull * q + 1ull), M, P + 2) < 0) q++;
    if (hi_half) {
        if (q >= (1ull << 24)) return 0x3f800000u;
        return (126u << 23) | (sb84_u32)(q - (1ull << 23));
    }
    return (127u << 23) | (sb84_u32)(q - (1ull << 23));
}

// ------------------------------------------------------------------ GPU sqrt / rsqrt / rcp (gpu::g_sqrt / g_rsq / g_rcp)
// Inputs the passes produce are >= 0 normal or zero; zero / non-finite / subnormal inputs follow the reference's
// fallbacks (std::sqrt / 1 / std::sqrt / 1 / x), correctly rounded.
inline float sb84_g_sqrt(sb84_alu_t alu, float x) {
#ifdef SB84_FAST_MATH
    (void)alu;
    return sb84_fast_sqrt(x);
#endif
    const sb84_u32 u = sb84_fbits(x);
    if (!(x > 0.0f) || (u & 0x7f800000u) == 0x7f800000u) {
        if (x == 0.0f) return x;
        if (x != x) return x;
        if (x < 0.0f) return sb84_bitsf(0xffc00000u);
        return x;   // +inf
    }
    const int e = (int)((u >> 23) & 255u);
    if (e == 0) {   // subnormal (not reached by the passes): correctly rounded via scaling by 2^24 (exact)
        const float y = x * 16777216.0f;
        const sb84_u32 uy = sb84_fbits(y);
        const int ey = (int)((uy >> 23) & 255u), uby = ey - 127, oddy = uby & 1;
        const sb84_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const int sh = oddy ? (uby + 1) / 2 : uby / 2;
        return sb84_ldexp_exact(sb84_bitsf(sb84_cr_sqrt_tab(idx)), sh - 12);
    }
    const int ub = e - 127, odd = ub & 1;
    const sb84_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb84_u32 t = sb84_cr_sqrt_tab(idx) + (sb84_u32)sb84_dev(alu, SB84_V_SQRT_DIFF, SB84_V_SQRT_UP, idx);
    return sb84_ldexp_exact(sb84_bitsf(t), sh);
}
inline float sb84_g_rsq(sb84_alu_t alu, float x) {
#ifdef SB84_FAST_MATH
    (void)alu;
    return sb84_fast_rsqrt(x);
#endif
    const sb84_u32 u = sb84_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 255 || e == 0) {   // fallback 1 / sqrt(x) (not reached by the passes)
        if (x == 0.0f) return (u >> 31) ? sb84_bitsf(0xff800000u) : sb84_bitsf(0x7f800000u);
        if (x != x || x < 0.0f) return sb84_bitsf(0x7fc00000u);
        if (e == 255) return 0.0f;
        // subnormal: the reference's 1.0f / std::sqrt(x), both correctly rounded
        const float y = x * 16777216.0f;
        const sb84_u32 uy = sb84_fbits(y);
        const int uby = (int)((uy >> 23) & 255u) - 127, oddy = uby & 1;
        const sb84_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const float s = sb84_ldexp_exact(sb84_bitsf(sb84_cr_sqrt_tab(idx)), (oddy ? (uby + 1) / 2 : uby / 2) - 12);
        const sb84_u32 us = sb84_fbits(s);
        return sb84_ldexp_exact(sb84_bitsf(sb84_cr_rcp_mant(us & 0x7ff)SB71",
R"SB71(fffu)), 127 - (int)((us >> 23) & 255u));
    }
    const int ub = e - 127, odd = ub & 1;
    const sb84_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb84_u32 t = sb84_cr_rsq_tab(idx) + (sb84_u32)sb84_dev(alu, SB84_V_RSQ_DIFF, SB84_V_RSQ_UP, idx);
    return sb84_ldexp_exact(sb84_bitsf(t), -sh);
}
inline float sb84_g_rcp(sb84_alu_t alu, float x) {
#ifdef SB84_FAST_MATH
    (void)alu;
    return 1.0f / x;
#endif
    const sb84_u32 u = sb84_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (x == 0.0f) return (u >> 31) ? sb84_bitsf(0xff800000u) : sb84_bitsf(0x7f800000u);
    if (e == 255) return (u & 0x7fffffu) ? x : sb84_bitsf(u & 0x80000000u);
    if (e == 0) {   // subnormal (not reached by the passes): the reference's 1.0f / x, correctly rounded
        const float y = x * sb84_bitsf(0x5f800000u);   // x 2^64, exact and normal
        const sb84_u32 uy = sb84_fbits(y);
        const int ey = (int)((uy >> 23) & 255u);
        const int k = 127 - ey + 64;                    // 1/x = RN(1/1.m) 2^k
        if (k > 128) return (u >> 31) ? sb84_bitsf(0xff800000u) : sb84_bitsf(0x7f800000u);
        const float r = sb84_ldexp_exact(sb84_bitsf(sb84_cr_rcp_mant(uy & 0x7fffffu)), k);
        return (u >> 31) ? -r : r;
    }
    const sb84_u32 m = u & 0x7fffffu;
    const sb84_u32 t = sb84_cr_rcp_mant(m) + (sb84_u32)sb84_dev(alu, SB84_V_RCP_DIFF, SB84_V_RCP_UP, m);
    // ldexp(t, 127 - e): exact for a normal result; e >= 253 gives subnormals (rounded to nearest even)
    const float r = sb84_ldexp_rne(sb84_bitsf(t), 127 - e);
    return (u >> 31) ? -r : r;
}
#ifdef SB84_FAST_MATH
inline float sb84_g_div(sb84_alu_t alu, float a, float b) { (void)alu; return a / b; }
#else
inline float sb84_g_div(sb84_alu_t alu, float a, float b) { return a * sb84_g_rcp(alu, b); }   // gpu::g_div
#endif

// ------------------------------------------------------------------ exp2
// Q62 fixed point: 2^(j/32), ln 2, 1/k! (math constants, rounded to nearest)
inline sb84_u64 sb84_q62_mul(sb84_u64 a, sb84_u64 b) {   // (a * b) >> 62
    sb84_u64 hi, lo;
    sb84_mul128(a, b, hi, lo);
    return (hi << 2) | (lo >> 62);
}
inline sb84_u64 sb84_exp2_tab(int j) {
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
// Equality on all 2^32 inputs: make_alu_blob84.
inline float sb84_exp2_dr(float x) {
    const sb84_u32 u = sb84_fbits(x);
    if (u == 0x3b429d37u) return sb84_bitsf(0x3f804384u);
    if (u == 0xbcf3a937u) return sb84_bitsf(0x3f7ac6b0u);
    const sb84_u32 a = u & 0x7fffffffu;
    const bool neg = (u >> 31) != 0u;
    if (a > 0x7f800000u) return sb84_bitsf(u | 0x00400000u);   // NaN (quieted)
    if (a == 0x7f800000u) return neg ? 0.0f : x;
    if (a < 0x30800000u) return 1.0f;                          // |x| < 2^-30
    if (!neg && a >= 0x43000000u) return sb84_bitsf(0x7f800000u);   // x >= 128
    if (neg && a >= 0x43200000u) return 0.0f;                  // x <= -160
    const int ex = (int)(a >> 23);
    const sb84_u64 M = (sb84_u64)((a & 0x7fffffu) | 0x800000u);
    const int E = ex - 150;   // x = +-M 2^E
    sb84_i64 I;               // integer part of |x|
    sb84_u64 F;               // fractional part of |x|, Q62
    if (E >= 0) { I = (sb84_i64)(M << E); F = 0ull; }
    else {
        const int d = -E;     // 1 .. 53
        I = d >= 24 ? 0 : (sb84_i64)(M >> d);
        const sb84_u64 fr = d >= 64 ? M : (M & ((1ull << d) - 1ull));
        F = fr << (62 - d);
    }
    sb84_i64 n;
    sb84_u64 f;
    if (!neg) { n = I; f = F; }
    else if (F == 0ull) { n = -I; f = 0ull; }
    else { n = -I - 1; f = (1ull << 62) - F; }
    const int j = (int)(f >> 57);
    const sb84_u64 r = f & ((1ull << 57) - 1ull);
    const sb84_u64 z = sb84_q62_mul(r, 0x2c5c85fdf473de6bull);
    sb84_u64 p = 0x00000b8ef1d2ab64ull;                                   // 1/9!
    p = 0x0000680680680680ull + sb84_q62_mul(z, p);                       // 1/8!
    p = 0x0003403403403403ull + sb84_q62_mul(z, p);                       // 1/7!
    p = 0x0016c16c16c16c17ull + sb84_q62_mul(z, p);                       // 1/6!
    p = 0x0088888888888889ull + sb84_q62_mul(z, p);                       // 1/5!
    p = 0x02aaaaaaaaaaaaabull + sb84_q62_mul(z, p);                       // 1/4!
    p = 0x0aaaaaaaaaaaaaabull + sb84_q62_mul(z, p);                       // 1/3!
    p = 0x2000000000000000ull + sb84_q62_mul(z, p);                       // 1/2!
    p = 0x4000000000000000ull + sb84_q62_mul(z, p);                       // 1/1!
    p = 0x4000000000000000ull + sb84_q62_mul(z, p);                       // 1/0!
    sb84_u64 y = sb84_q62_mul(sb84_exp2_tab(j), p);                       // 2^f in [1, 2), Q62
    if (y < (1ull << 62)) y = 1ull << 62;
    int nn = (int)n;
    if (nn >= -126) {
        sb84_u64 mant = y >> 39;
        const sb84_u64 rem = y & ((1ull << 39) - 1ull), hf = 1ull << 38;
        if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
        if (mant >= (1ull << 24)) { mant >>= 1; nn++; }
        if (nn > 127) return sb84_bitsf(0x7f800000u);
        return sb84_bitsf((sb84_u32)((nn + 127) << 23) | (sb84_u32)(mant & 0x7fffffull));
    }
    const int sh = 39 + (-126 - nn);   // > 39
    if (sh > 63) return 0.0f;
    sb84_u64 mant = y >> sh;
    const sb84_u64 rem = y & ((1ull << sh) - 1ull), hf = 1ull << (sh - 1);
    if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
    return sb84_bitsf((sb84_u32)mant);   // subnormal (a carry into 2^23 is the smallest normal, as it should be)
}
// gpu::g_exp2: the reference's value plus the GPU's measured +-1 ulp deviations for NEGATIVE x in the exponent range
// 87 .. 132 (|x| in [2^-40, 64)); x >= 0 (and NaN) get none in 8.4's model. Deviations are zero below binade 102 and in
// binade 103; above |x| = 1 the deviation equals that of the fractional part x - floor(x) - 1 (both proven exhaustively
// by make_alu_blob84 against the reference's 46-binade tables).
inline float sb84_g_exp2(sb84_alu_t alu, float x) {
#ifdef SB84_FAST_MATH
    (void)alu;
    return sb84_fast_exp2(x);
#endif
    const float r = sb84_exp2_dr(x);
    if (!(x < 0.0f)) return r;
    sb84_u32 u = sb84_fbits(x);
    int e = (int)((u >> 23) & 255u);
    if (e < SB84_EXP_E0 || e > 132) return r;
    if (e >= 127) {
        const float xf = (x - sb84_floor(x)) - 1.0f;    // exact
        if (xf == -1.0f) return r;                      // integral x: no deviation
        u = sb84_fbits(xf);
        e = (int)((u >> 23) & 255u);
        if (e < SB84_EXP_E0) return r;
    }
    const int bi = e - SB84_EXP_E0;   // 0 .. 24
    const sb84_u32 idx = u & 0x7fffffu;
    if (!sb84_vbit(alu, SB84_V_EXP_DIFF + (sb84_u32)bi * 1048576u, idx)) return r;
    const int slot = sb84_alu_i32(alu, (sb84_u32)(SB84_H_EXPUP + bi));
    const bool up = slot >= 0 && sb84_vbit(alu, SB84_V_EXP_UP + (sb84_u32)slot * 1048576u, idx);
    return sb84_bitsf(sb84_fbits(r) + (up ? 1u : 0xffffffffu));
}

// x stored to fp16 (toward zero) and read back: h2f(f2h(x, true)) for |x| < 65504
inline float sb84_trunc16(float x) {
    const float ax = sb84_fabs(x);
    const float t = sb84_floor(ax * 16777216.0f) * 5.9604644775390625e-8f;   // below the fp16-normal range: whole 2^-24
    return ax < 6.103515625e-5f ? (x < 0.0f ? -t : t) : sb84_bitsf(sb84_fbits(x) & 0xffffe000u);
}

// ------------------------------------------------------------------ texture addressing
// gpu::fixcoord (sub_bits 8, round to nearest even, coord_dbl): q = RNE(((double)u * n - 0.5) * 256), evaluated
// exactly: u = +-M 2^E, so q = RNE(+-M n 2^(E+8) - 128). i0 = q >> 8 (floor), k = q & 255 (fraction k / 256).
struct Sb84Fix { int i0; int k; };
inline Sb84Fix sb84_fixcoord(float u, int n) {
#ifdef SB84_FAST_TEX
    {   // the same value without 64-bit integers: u n 256 as an exact pair, p 256 and the product's rounding error; the
        // error only decides a fraction of exactly one half
        const float p = u * (float)n, e = sb84_fma(u, (float)n, -p);
        const float t = p * 256.0f, fl = sb84_floor(t), d = (t - fl) - 0.5f;
        int q = (int)fl;
        if (d > 0.0f || (d == 0.0f && (e > 0.0f || (e == 0.0f && (q & 1) != 0)))) q++;
        q -= 128;
        Sb84Fix r;
        r.i0 = q >> 8;
        r.k = q & 255;
        return r;
    }
#endif
    const sb84_u32 b = sb84_fbits(u);
    const int ex = (int)((b >> 23) & 255u);
    const sb84_u32 m = b & 0x7fffffu;
    const bool neg = (b >> 31) != 0u;
    sb84_i64 q;
    if (ex == 0 && m == 0u) q = -128;
    else {
        const sb84_i64 M = ex == 0 ? (sb84_i64)m : (sb84_i64)(m | 0x800000u);
        const int E = ex == 0 ? -149 : ex - 150;
        const sb84_i64 P = M * (sb84_i64)n;   // < 2^39
        const int s = E + 8;
        if (s >= 0) {
            const sb84_i64 v = P * ((sb84_i64)1 << (s > 22 ? 22 : s));
            q = (neg ? -v : v) - 128;
        } else {
            const int d = -s;
            if (d > 45) q = -128;
            else {
                const sb84_i64 num = (neg ? -P : P) - ((sb84_i64)128 << d);
                sb84_i64 fl = num >> d;                                   // floor
                const sb84_i64 rem = num - fl * ((sb84_i64)1 << d);       // [0, 2^d)
                const sb84_i64 hf = (sb84_i64)1 << (d - 1);
                if (rem > hf || (rem == hf && (fl & 1))) fl++;
                q = fl;
            }
        }
    }
    Sb84Fix r;
    r.i0 = (int)(q >> 8);
    r.k = (int)(q & 255);
    return r;
}
// gpu::sample_nearest: floor(u * (float)w), clamped
inline int sb84_nearest_index(float u, int n) { return sb84_clampi((int)sb84_floor(u * (float)n), 0, n - 1); }

// ------------------------------------------------------------------ fp16 bilinear (gpu::sample_linear on f16, filt_q16 3)
// t[i]: the 4 texel values (x0,y0), (x1,y0), (x0,y1), (x1,y1); W[i] their 8.8-bit weight products (sum 65536)
inline float sb84_f16_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3) {
    float tv[4] = {t0, t1, t2, t3};
    int Wv[4] = {W0, W1, W2, W3};
    float mx = 0.0f;
    bool fin = true;
    for (int i = 0; i < 4; ++i) {
        if ((sb84_fbits(tv[i]) & 0x7f800000u) == 0x7f800000u) fin = false;
        if (Wv[i] > 0) mx = sb84_max(mx, sb84_fabs(tv[i]));
    }
    if (!fin || mx == 0.0f) {
        // plain weighted sum (all weighted texels are +-0, or a texel is not finite): float products are exact
        // signed zeros / the same inf and NaN as the reference's double sum
        const float k = sb84_bitsf(0x37800000u);   // )SB71",
R"SB71(2^-16
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    const int E = (int)((sb84_fbits(mx) >> 23) & 255u) - 126;   // frexp exponent of mx (mx normal)
    sb84_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        if (Wv[i] == 0) continue;
        const sb84_u32 bt = sb84_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 0) continue;   // +-0 (texels are fp16 values: never fp32-subnormal)
        const sb84_i64 Mt = (sb84_i64)((bt & 0x7fffffu) | 0x800000u);
        const int sh = E + 127 - et;   // >= 1: trunc(t / 2^(E-23)) = Mt >> sh
        const sb84_i64 a = sh >= 31 ? 0 : (Mt >> sh);
        S += ((bt >> 31) ? -a : a) * (sb84_i64)Wv[i];
    }
    if (S == 0) return 0.0f;
    const sb84_u64 aS = (sb84_u64)(S < 0 ? -S : S);
    const int L = sb84_bitlen64(aS);
    sb84_i64 T = S;
    if (L > 21) T = (S >> (L - 21)) * ((sb84_i64)1 << (L - 21));   // floor to 21 bits below / at the lead
    sb84_i64 R = T;
    if (L > 17) R = -(((-T) >> (L - 17)) * ((sb84_i64)1 << (L - 17)));   // ceil to 2^(L-17)
    // value = R 2^(E - 39); R has <= 18 significant bits
    return sb84_ldexp_exact((float)R, E - 39);
}

// number of significant bits of a positive 32-bit integer (0 for 0)
inline int sb84_bitlen32(sb84_u32 v) {
#if defined(__METAL_VERSION__)
    return 32 - (int)metal::clz(v);
#else
    return v ? 32 - __builtin_clz(v) : 0;
#endif
}
// sb84_f16_bilerp in 32-bit integers, for finite texels: a texel of weight 0 must repeat one of weight > 0 (then the largest
// of the four is the largest weighted one). The texels in 2^-23 of the largest one's power of two, truncated toward zero
// (23 bits); their sum with the 8-bit weights of x, then of y, in two parts, hi 2^12 + lo; that floored to 21 bits, then
// raised to 17 = floor(sum / G + 15 / 16) G with G = 2^(bits of |sum| - 17). (At -2^n the bits count one too few: the
// sum is then a multiple of G either way.) ex: the largest texel's exponent field, sum in units of 2^(ex - 149) / 65536
inline float sb84_round17(int hi, int lo, int ex) {
    const int L = sb84_bitlen32((sb84_u32)(hi ^ (hi >> 31)));
    // fewer than 21 bits in hi (texels that nearly cancel): the sum's next bits are moved up from lo, zeros after them. The
    // unit G stays 2^(L - 5) / 65536 of the sum, and hi then holds all 21 bits, so one formula serves every sum
    const int z = L < 21 ? 21 - L : 0, zl = z < 12 ? z : 12, sh = L < 21 ? 0 : L - 21;
    const int h = (int)((((sb84_u32)hi << zl) | ((sb84_u32)lo >> (12 - zl))) << (z - zl));
    const int R = (h + (15 << sh)) >> (sh + 4);
    const float v = sb84_bitsf((sb84_u32)((int)sb84_fbits((float)R) + (L + ex - 170) * 8388608));   // R 2^k
    return R != 0 ? v : 0.0f;
}
// kx, ky of 256: the weights of the right and of the lower texels
inline float sb84_bilerp17(float t0, float t1, float t2, float t3, int kx, int ky) {
    const float mx = sb84_max(sb84_max(sb84_fabs(t0), sb84_fabs(t1)), sb84_max(sb84_fabs(t2), sb84_fabs(t3)));
    if (!(mx > 0.0f)) return 0.0f;
    const int ex = (int)(sb84_fbits(mx) >> 23);                          // mx in [1, 2) 2^(ex - 127)
    const float up = sb84_bitsf((sb84_u32)(276 - ex) << 23);             // 2^(149 - ex): the largest in [2^22, 2^23)
    // p (256 - k) + q k = 256 p + (q - p) k: half the products
    const int i0 = (int)(t0 * up), i1 = (int)(t1 * up), i2 = (int)(t2 * up), i3 = (int)(t3 * up);
    const int a = (int)((sb84_u32)i0 * 256u + (sb84_u32)((i1 - i0) * kx));   // |a|, |b| < 2^31
    const int b = (int)((sb84_u32)i2 * 256u + (sb84_u32)((i3 - i2) * kx));
    const int al = a & 4095, ah = a >> 12;
    const int lo = al * 256 + ((b & 4095) - al) * ky;
    return sb84_round17(ah * 256 + ((b >> 12) - ah) * ky + (lo >> 12), lo & 4095, ex);
}

// ------------------------------------------------------------------ fp32 bilinear (gpu::sample_linear lerp_mode 5)
// exact weighted sum, floored to 29 significant bits, then positive: round to 24 bits with ties toward zero,
// negative: truncate toward zero. Used only for the 10 x 2 noise LUT, where the sum of the (<= 2 non-zero) products
// is exact in 64 bits; *overflow is set when it is not (the engine checks every LUT beforehand: never).
inline float sb84_f32_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3, SB84_THREAD bool &overflow) {
#ifdef SB84_FAST_TEX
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
        const sb84_u32 bt = sb84_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 255) fin = false;
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        emin = e < emin ? e : emin;
        emax = e > emax ? e : emax;
        any = true;
    }
    const float k = sb84_bitsf(0x37800000u);   // 2^-16
    if (!fin || !any || emax - emin > 21) {
        if (fin && any) overflow = true;      // not exact in 64 bits: approximate (flagged)
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    sb84_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        const sb84_u32 bt = sb84_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const sb84_i64 Mt = et == 0 ? (sb84_i64)(bt & 0x7fffffu) : (sb84_i64)((bt & 0x7fffffu) | 0x800000u);
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        const sb84_i64 v = Mt * (sb84_i64)Wv[i] * ((sb84_i64)1 << (e - emin));   // < 2^62
        S += (bt >> 31) ? -v : v;
    }
    if (S == 0) return 0.0f;
    const bool negS = S < 0;
    const sb84_u64 aS = (sb84_u64)(negS ? -S : S);
    const int L = sb84_bitlen64(aS);
    // floor (toward -inf) to 29 significant bits
    sb84_i64 Q = S;
    if (L > 29) Q = (S >> (L - 29)) * ((sb84_i64)1 << (L - 29));
    const sb84_u64 aQ = (sb84_u64)(Q < 0 ? -Q : Q);
    const int L2 = sb84_bitlen64(aQ);
    const int sh = L2 - 24;
    sb84_i64 R = Q;
    if (sh > 0) {
        if (Q > 0) {
            const sb84_i64 fr = Q & (((sb84_i64)1 << sh) - 1);
            bool up;
            if (sh >= 5) up = fr >= ((sb84_i64)17 << (sh - 5));
            else up = (fr << 5) >= ((sb84_i64)17 << sh);
            R = ((Q >> sh) + (up ? 1 : 0)) * ((sb84_i64)1 << sh);
        } else {
            R = -(((-Q) >> sh) * ((sb84_i64)1 << sh));
        }
    }
    // value = R 2^emin, R has <= 24 significant bits (25 after a carry: a power of two)
    const float fr = (float)R;   // exact
    return sb84_ldexp_exact(fr, emin);
}

// ------------------------------------------------------------------ unorm bilinear (gpu::sample_linear, unorm)
// exact integer sum with 8-bit weights, round to nearest even to 8 (unorm8) / 7 (unorm10) fractional code bits, then
// the GPU's fixed -> float table
inline sb84_u32 sb84_unorm_q(int na, int nb, int nc, int nd, int kx, int ky, int fb_shift) {
    // (codes <= 1023: the sum stays below 2^26, 32 bits are enough)
    const int Sx = (na * (256 - kx) + nb * kx) * (256 - ky) + (nc * (256 - kx) + nd * kx) * ky;
    int q = Sx >> fb_shift;
    const int rem = Sx - (q << fb_shift), hf = 1 << (fb_shift - 1);
    if (rem > hf || (rem == hf && (q & 1))) q++;
    return (sb84_u32)q;
}

// ------------------------------------------------------------------ accumulate (mfm84.cpp: unorm8 additive blend)
// a' = min(255, nearbyint(((double)a / 255 + (double)h) * 255)) with h = the fp16 (round toward zero) source. Exact:
// a + 255 h is a multiple of 2^-24, so the double expression (error < 2^-27) rounds like the exact value except at an
// exact tie, which needs 2 h odd: only h = 0.5 stays below the clamp (a < 128); those 256 results are the blob's
// ACC_TIE table (computed by make_alu_blob84 with the reference expression; every (a, h) pair is checked there).
// Negative h (impossible: weight_scale > 0) clamps to 0.
inline sb84_u32 sb84_accum_rule(sb84_alu_t alu, sb84_u32 a, sb84_u32 h) {
#ifndef SB84_FAST   // (the fast variant binds no tables; h = 0.5 needs an accumulation scale below 2 = a 1-frame burst)
    if (h == 0x3800u) return (sb84_u32)alu[(sb84_u32)sb84_alu_i32(alu, SB84_H_ACCTIE) + a];
#else
    (void)alu;
#endif
    const sb84_u32 he = (h >> 10) & 0x1fu, hm = h & 0x3ffu;
    if (he == 31u) return (hm == 0u && (h & 0x8000u)) ? 0u : 255u;   // +inf / NaN: 255 (std::min(255, NaN) = 255)
    const sb84_i64 mant = he == 0u ? (sb84_i64)hm : (sb84_i64)(hm | 0x400u);
    const int ex = he == 0u ? 0 : (int)he - 1;         // value = mant 2^(ex - 24)
    sb84_i64 X = ((sb84_i64)a << 24) + ((h & 0x8000u) ? -(sb84_i64)255 * (mant << ex) : (sb84_i64)255 * (mant << ex));
    if (X <= 0) return 0u;
    sb84_i64 r = X >> 24;
    const sb84_i64 rem = X - (r << 24);
    if (rem > ((sb84_i64)1 << 23) || (rem == ((sb84_i64)1 << 23) && (r & 1))) r++;
    return (sb84_u32)(r > 255 ? 255 : r);
}


// float constants of the reference's expressions (checked by make_alu_blob84 against the C++ literals)
#define SB84_K_1_9 sb84_bitsf(0x3de38e39u)
#define SB84_K_1_18 sb84_bitsf(0x3d638e39u)
#define SB84_K_1_3 sb84_bitsf(0x3eaaaaabu)
#define SB84_K_1_6 sb84_bitsf(0x3e2aaaabu)
#define SB84_K_1EM4 sb84_bitsf(0x38d1b717u)   // 0.0001f
#define SB84_K_1EM6 sb84_bitsf(0x358637bdu)   // 1.0e-6f
#define SB84_K_5EM5 sb84_bitsf(0x3851b717u)   // 0.00005f
#define SB84_K_1EM7 sb84_bitsf(0x33d6bf95u)   // 0.0000001f

// ------------------------------------------------------------------ texel access (clamp to edge)
// extracted Bayer texture value of a raw sample (s84::extract_texel): fp16 (toward zero) of v + 1e-4
inline float sb84_ext(sb84_u32 v) { return sb84_h2f(sb84_f2h((float)v + SB84_K_1EM4, true)); }
// component comp (0 TL, 1 TR, 2 BL, 3 BR) of extracted texel (tx, ty), clamped to the texture
inline float sb84_ext_px(SB84_DEV const sb84_u16 *raw, int W, int GW, int GH, int tx, int ty, int comp) {
    tx = sb84_clampi(tx, 0, GW - 1);
    ty = sb84_clampi(ty, 0, GH - 1);
    return sb84_ext((sb84_u32)raw[(sb84_i64)(2 * ty + (comp >> 1)) * W + 2 * tx + (comp & 1)]);
}
inline float sb84_h4_px(SB84_DEV const sb84_u16 *t, int w, int h, int x, int y, int c) {
    return sb84_h2f((sb84_u32)t[(sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)) * 4 + c]);
}
inline int sb84_u8_px(SB84_DEV const sb84_u8 *t, int w, int h, int x, int y) {
    return (int)t[sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)];
}
inline sb84_u32 sb84_cov_px(SB84_DEV const sb84_u32 *t, int w, int h, int x, int y) {
    return t[sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)];
}
// gpu::gather (component 0) of an R8 texture, values as the reference stores them (code / 255.0f):
// (x0,y1), (x1,y1), (x1,y0), (x0,y0)
inline void sb84_gather_u8(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
#ifdef SB84_FAST_TEX
    (void)alu;
    out[0] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[1] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[2] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0), 255.0f, 1.0f / 255.0f);
    out[3] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0, fy.i0), 255.0f, 1.0f / 255.0f);
    return;
#endif
    out[0] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1));
    out[1] = sb84_)SB71",
R"SB71(alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1));
    out[2] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0));
    out[3] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0, fy.i0));
}
#if defined(SB84_FAST_TEX)
// one texel of a 4-channel fp16 texture (element i, a multiple of 4), read in one go: on a GPU four 16-bit reads cost more
// than the arithmetic that follows. Values, not arrays: those can end up in the GPU's stack memory
struct Sb84V4 { float x, y, z, w; };
inline Sb84V4 sb84_texel4(SB84_DEV const sb84_u16 *t, int i) {
    Sb84V4 o;
#if defined(__METAL_VERSION__) && !defined(SB84_SHIM)
    const uint2 q = *(device const uint2 *)(t + i);
    o.x = sb84_h2f(q.x & 0xffffu); o.y = sb84_h2f(q.x >> 16); o.z = sb84_h2f(q.y & 0xffffu); o.w = sb84_h2f(q.y >> 16);
#else
    o.x = sb84_h2f((sb84_u32)t[i]); o.y = sb84_h2f((sb84_u32)t[i + 1]); o.z = sb84_h2f((sb84_u32)t[i + 2]); o.w = sb84_h2f((sb84_u32)t[i + 3]);
#endif
    return o;
}
// bilinear between the texels a, b (above) and c, d (below); kx, ky of 256
inline Sb84V4 sb84_sample4(SB84_DEV const sb84_u16 *t, int a, int b, int c, int d, int kx, int ky) {
    const Sb84V4 p = sb84_texel4(t, a), q = sb84_texel4(t, b), r = sb84_texel4(t, c), s = sb84_texel4(t, d);
    Sb84V4 o;
    o.x = sb84_bilerp17(p.x, q.x, r.x, s.x, kx, ky);
    o.y = sb84_bilerp17(p.y, q.y, r.y, s.y, kx, ky);
    o.z = sb84_bilerp17(p.z, q.z, r.z, s.z, kx, ky);
    o.w = sb84_bilerp17(p.w, q.w, r.w, s.w, kx, ky);
    return o;
}
#endif
// bilinear of an RGBA16F texture (4 channels)
inline void sb84_sample_h4(SB84_DEV const sb84_u16 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
#ifdef SB84_FAST_TEX
    const int xa = sb84_clampi(fx.i0, 0, w - 1) * 4, xb = fx.k != 0 ? sb84_clampi(fx.i0 + 1, 0, w - 1) * 4 : xa;   // (a texel of weight 0: its neighbour)
    const int ya = sb84_clampi(fy.i0, 0, h - 1) * w * 4, yb = fy.k != 0 ? sb84_clampi(fy.i0 + 1, 0, h - 1) * w * 4 : ya;
    const Sb84V4 r = sb84_sample4(t, ya + xa, ya + xb, yb + xa, yb + xb, fx.k, fy.k);
    out[0] = r.x; out[1] = r.y; out[2] = r.z; out[3] = r.w;
    return;
#endif
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < 4; ++c)
        out[c] = sb84_f16_bilerp(sb84_h4_px(t, w, h, fx.i0, fy.i0, c), sb84_h4_px(t, w, h, fx.i0 + 1, fy.i0, c),
                                 sb84_h4_px(t, w, h, fx.i0, fy.i0 + 1, c), sb84_h4_px(t, w, h, fx.i0 + 1, fy.i0 + 1, c), W0, W1, W2, W3);
}
// bilinear of an R8 unorm texture
inline float sb84_sample_u8_at(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, Sb84Fix fx, Sb84Fix fy) {
    const sb84_u32 q = sb84_unorm_q(sb84_u8_px(t, w, h, fx.i0, fy.i0), sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                    sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB84_FAST_TEX
    (void)alu;
    return sb84_fast_divc((float)q, 65280.0f, 1.0f / 65280.0f);   // q / (256 * 255)
#else
    return sb84_alu_f32(alu, SB84_H_UNORM8, q);
#endif
}
inline float sb84_sample_u8(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, float u, float v) {
    return sb84_sample_u8_at(alu, t, w, h, sb84_fixcoord(u, w), sb84_fixcoord(v, h));
}
// bilinear of the RGB10_A2 covariance texture (3 channels)
inline void sb84_sample_cov(sb84_alu_t alu, SB84_DEV const sb84_u32 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
    const sb84_u32 a = sb84_cov_px(t, w, h, fx.i0, fy.i0), b = sb84_cov_px(t, w, h, fx.i0 + 1, fy.i0);
    const sb84_u32 c = sb84_cov_px(t, w, h, fx.i0, fy.i0 + 1), d = sb84_cov_px(t, w, h, fx.i0 + 1, fy.i0 + 1);
    for (int ch = 0; ch < 3; ++ch) {
        const int s = 10 * ch;
        const sb84_u32 q = sb84_unorm_q((int)((a >> s) & 1023u), (int)((b >> s) & 1023u), (int)((c >> s) & 1023u),
                                        (int)((d >> s) & 1023u), fx.k, fy.k, 9);
#ifdef SB84_FAST_TEX
        out[ch] = sb84_fast_divc((float)q, 130944.0f, 1.0f / 130944.0f);   // q / (128 * 1023)
#else
        out[ch] = sb84_alu_f32(alu, SB84_H_UNORM10, q);
#endif
    }
}
// the 10 x 2 RGBA32F noise LUT (lerp_mode 5)
inline void sb84_sample_lut(SB84_DEV const float *lut, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, 10), fy = sb84_fixcoord(v, 2);
    const int x0 = sb84_clampi(fx.i0, 0, 9), x1 = sb84_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb84_clampi(fy.i0, 0, 1), y1 = sb84_clampi(fy.i0 + 1, 0, 1);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb84_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                                 lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}

// ------------------------------------------------------------------ shared pieces of the passes
inline void sb84_mirror(SB84_THREAD float &u, SB84_THREAD float &v, float b0, float b1, float b2, float b3) {
    if (u <= b0) u = 2.0f * b0 - u;
    if (v <= b1) v = 2.0f * b1 - v;
    if (u > b2) u = 2.0f * b2 - u;
    if (v > b3) v = 2.0f * b3 - v;
}
inline float sb84_dot13(float x, float y, float z) { return ((x + y) + z) * SB84_K_1_3; }
// B-spline bicubic of |texel| through four bilinear taps (passes84.h bicubic_abs) on an RGBA16F texture
inline void sb84_bicubic_abs(sb84_alu_t alu, SB84_DEV const sb84_u16 *t, int w, int h, float u, float v, float ts0, float ts1,
                             float ts2, float ts3, SB84_THREAD float *out) {
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u, v};
    const float tsz[2] = {ts0, ts1}, tsi[2] = {ts2, ts3};
    for (int a = 0; a < 2; ++a) {
        const float x = sb84_mad(uv[a], tsz[a], 0.5f);
        const float iuv = sb84_floor(x);
        const float f = x - iuv;
        const float s6 = SB84_K_1_6;
        const float w0 = s6 * sb84_mad(f, sb84_mad(f, -f + 3.0f, -3.0f), 1.0f);
        const float w1 = s6 * sb84_mad(f * f, sb84_mad(3.0f, f, -6.0f), 4.0f);
        const float w2 = s6 * sb84_mad(f, sb84_mad(f, sb84_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
        const float ff = f * f;
        const float w3 = s6 * (ff * f);
        g0[a] = w0 + w1;
        g1[a] = w2 + w3;
        const float h0 = -1.0f + sb84_g_div(alu, w1, g0[a]);
        const float h1 = 1.0f + sb84_g_div(alu, w3, g1[a]);
        const float a0 = iuv + h0, a1 = iuv + h1;
        p00[a] = (a0 - 0.5f) * tsi[a];
        p11[a] = (a1 - 0.5f) * tsi[a];
    }
    float s0[4], s1[4], s2[4], s3[4];
    sb84_sample_h4(t, w, h, p00[0], p00[1], s0);
    sb84_sample_h4(t, w, h, p11[0], p00[1], s1);
    sb84_sample_h4(t, w, h, p00[0], p11[1], s2);
    sb84_sample_h4(t, w, h, p11[0], p11[1], s3);
    for (int k = 0; k < 4; ++k) {
        const float top = sb84_mad(g0[0], sb84_fabs(s0[k]), g1[0] * sb84_fabs(s1[k]));
        const float bot = sb84_mad(g0[0], sb84_fabs(s2[k]), g1[0] * sb84_fabs(s3[k]));
        out[k] = sb84_mad(g0[1], top, g1[1] * bot);
    }
}


// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct Sb71GuideP {
    float ts[4];              // the raw view W, H, 1/W, 1/H
    float gains[4], blt[4];   // R, G (R row), G (B row), B
    float border[4];          // frame_border_padded (2.5 raw px)
    float nsb[4];             // noise_texture_scale_bias
    float cov1[4], cov2[4];
    float cov_rg_f[4];
    float cov_b_f[2];
    float force_rgb;
    int W, H, GW, GH;
    int rggb;                 // 1 RGGB, 0 BGGR
    int frame;                // which frame of the raw / cov buffers
};
struct Sb71BaseRefP {
    float ts[4];              // guide W, H, 1/W, 1/H
    int GW, GH;
};
struct Sb71RejectP {
    float ts[4];              // guide W, H, 1/W, 1/H
    float fso[4];             // flow_scale_offset
    float unb_scale[2];
    float unb_thresh;
    float nsb[4];
    float border[4];          // 1.5 raw px
    float boost, boost_var, motion_thresh;
    float cdm[2];
    int GW, GH, tw, th, uw, uh;
    int frame;                // which frame of the flow buffer
    float rg[4];              // Rigid Flow (sb71_flow_at)
};
struct Sb71DilateP {
    float ts[4];              // guide W, H, 1/W, 1/H
    int GW, GH, frame;
};
struct Sb71AccumP {
    float scale;              // accumulated_weight_scale
    int GW, GH, frame;
};
struct Sb71MergeP {
    float ts[4];              // the raw view W, H, 1/W, 1/H
    float fso[4];
    float gains[4], blt[4];
    float border[4];          // 1.5 raw px
    float cov_rg[4], cov_b[2];
    float frame_w;            // 0 for the reference frame
    int W, H, GW, GH, tw, th;
    int rggb;
    int y0, rows;             // band of output rows
    int OW;                   // output grid width (mfm71 Options::grid_scale x W; = W otherwise)
    float rg[4];              // Rigid Flow (sb71_flow_at)
};
struct Sb71BandP {            // one strip of output rows: all frames merged and normalised in one go
    float a_scale, a_bias;    // alpha = accumulated mask x a_scale + a_bias
    int n;                    // frames
    int OW, y0, rows;         // output columns; rows [y0, y0 + rows)
    int GW, GH;
    int raw_n, half_n, flow_n;   // per frame: raw samples, half-res pixels, flow values
};
struct Sb71NormP {
    float a_scale, a_bias;
    int W, GW, GH;
    int y0, rows;
};

// ------------------------------------------------------------------ texel access
// the raw view as the R16UI texture: integer texel value (as float), clamp to edge
inline float sb71_raw(SB84_DEV const sb84_u16 *raw, int W, int H, int x, int y) {
    return (float)raw[sb84_clampi(y, 0, H - 1) * W + sb84_clampi(x, 0, W - 1)];
}
// textureGather of the raw view: (x0,y1), (x1,y1), (x1,y0), (x0,y0)
inline void sb71_raw_gather(SB84_DEV const sb84_u16 *raw, int W, int H, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, W), fy = sb84_fixcoord(v, H);
    out[0] = sb71_raw(raw, W, H, fx.i0, fy.i0 + 1);
    out[1] = sb71_raw(raw, W, H, fx.i0 + 1, fy.i0 + 1);
    out[2] = sb71_raw(raw, W, H, fx.i0 + 1, fy.i0);
    out[3] = sb71_raw(raw, W, H, fx.i0, fy.i0);
}
// the 10 x 1 RGBA32F noise LUT (lerp_mode 5)
inline void sb71_sample_lut(SB84_DEV const float *lut, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, 10), fy = sb84_fixcoord(v, 1);
    const int x0 = sb84_clampi(fx.i0, 0, 9), x1 = sb84_clampi(fx.i0 + 1, 0, 9);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb84_f32_bilerp(lut[x0 * 4 + c], lut[x1 * 4 + c], lut[x0 * 4 + c], lut[x1 * 4 + c], W0, W1, W2, W3, ovf);
}
// std::nearbyint (round half to even) of |x| < 2^22
inline float sb71_rne(float x) {
    const float f = sb84_floor(x);
    const float d = x - f;   // exact
    if (d > 0.5f) return f + 1.0f;
    if (d < 0.5f) return f;
    const float h = f * 0.5f;
    return (sb84_floor(h) == h) ? f : f + 1.0f;
}
inline float sb71_mix(float a, float b, float t) { return a + (b - a) * t; }

// ------------------------------------------------------------------ guide (passes71.h guide_pixel)
inline void sb71_guide_pixel(sb84_alu_t alu, Sb71GuideP P, SB84_DEV const sb84_u16 *raw, SB84_DEV const float *lut, float tcx,
                             float tcy, SB84_THREAD sb84_u32 *guide_h4, SB84_THREAD sb84_u32 &cov_code) {
    float u = tcx, v = tcy;
    sb84_mirror(u, v, P.border[0], P.border[1], P.border[2], P.border[3]);
    float m0[3] = {0.0f, 0.0f, 0.0f}, m1[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0)SB71",
R"SB71(.0f, 0.0f, 0.0f};
    float m0g = 0.0f, m1g = 0.0f, center_green = 0.0f;
    float g0v[9], g1v[9];
    const float Wt[3] = {0.25f, 0.5f, 0.25f};
    for (int y = -1; y <= 1; ++y) {
        const float py = v + (2.0f * (float)y) * P.ts[3];
        float vals[3][4];
        for (int q = 0; q < 3; ++q) {
            const float px = u + (q == 0 ? -2.0f * P.ts[2] : (q == 2 ? 2.0f * P.ts[2] : 0.0f));
            float g[4], s[4];
            sb71_raw_gather(raw, P.W, P.H, px, py, g);
            const float t4[4] = {g[3], g[2], g[0], g[1]};   // .wzxy = TL TR BL BR
            if (P.rggb != 0) { for (int k = 0; k < 4; ++k) s[k] = t4[k]; }
            else { s[0] = t4[3]; s[1] = t4[1]; s[2] = t4[2]; s[3] = t4[0]; }   // .wyzx
            for (int k = 0; k < 4; ++k) vals[q][k] = sb84_mad(s[k], P.gains[k], P.blt[k]);
        }
        for (int x = -1; x <= 1; ++x) {
            float q4[4], lin[4];
            for (int k = 0; k < 4; ++k) { lin[k] = sb84_max(0.0f, vals[x + 1][k]); q4[k] = sb84_g_sqrt(alu, lin[k]); }
            const float rgb[3] = {q4[0], 0.5f * (q4[1] + q4[2]), q4[3]};
            const int idx = (y + 1) * 3 + x + 1;
            g0v[idx] = q4[1];
            g1v[idx] = q4[2];
            const float w = Wt[x + 1] * Wt[y + 1];
            for (int c = 0; c < 3; ++c) avg[c] = sb84_mad(rgb[c], w, avg[c]);
            if (x == 0 && y == 0) center_green = rgb[1];
            for (int c = 0; c < 3; ++c) m0[c] = m0[c] + rgb[c];
            m1[0] = m1[0] + lin[0];
            m1[1] = sb84_mad(rgb[1], rgb[1], m1[1]);
            m1[2] = m1[2] + lin[3];
            m0g = m0g + (q4[1] + q4[2]);
            m1g = m1g + (lin[1] + lin[2]);
        }
    }
    float rgbvar[3];
    for (int c = 0; c < 3; ++c) {
        m0[c] = m0[c] * SB84_K_1_9;
        m1[c] = m1[c] * SB84_K_1_9;
        rgbvar[c] = sb84_max(0.0f, m1[c] - m0[c] * m0[c]);
    }
    m0g = m0g * SB84_K_1_18;
    m1g = m1g * SB84_K_1_18;
    const float gvar = sb84_max(0.0f, m1g - m0g * m0g);
    const float luma = sb84_mad(avg[2], 0.25f, sb84_mad(avg[1], 0.5f, avg[0] * 0.25f));
    const float nu = sb84_mad(luma, P.nsb[0], P.nsb[2]);
    const float nv = sb84_mad(0.0f, P.nsb[1], P.nsb[3]);
    float ln[4];
    sb71_sample_lut(lut, nu, nv, ln);
    const float gvn = 2.0f * ln[1];
    float rc[3], rvar;
    if (gvar > 3.0f * gvn && P.force_rgb == 0.0f) {
        rc[0] = avg[0]; rc[1] = center_green; rc[2] = avg[2];
        rvar = -sb84_max(rgbvar[1], gvar);
    } else {
        rc[0] = avg[0]; rc[1] = avg[1]; rc[2] = avg[2];
        rvar = 0.140625f * sb84_dot13(rgbvar[0], rgbvar[1], rgbvar[2]);   // (9 / 64) * dot(v, 1/3)
    }
    guide_h4[0] = sb84_f2h(rc[0], true);
    guide_h4[1] = sb84_f2h(rc[1], true);
    guide_h4[2] = sb84_f2h(rc[2], true);
    guide_h4[3] = sb84_f2h(rvar, true);
    // structure tensor from the two green planes (16 derivative sites)
    float st[3] = {0.0f, 0.0f, 0.0f};
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float g00 = g0v[y * 3 + x], g01 = g0v[y * 3 + x + 1];
            const float g10 = g1v[y * 3 + x], g11 = g1v[y * 3 + x + 1];
            const float g20 = g0v[(y + 1) * 3 + x], g21 = g0v[(y + 1) * 3 + x + 1];
            const float g30 = g1v[(y + 1) * 3 + x], g31 = g1v[(y + 1) * 3 + x + 1];
            float dx[4], dy[4];
            dx[0] = 0.5f * ((g11 - g00) + (g20 - g10)); dy[0] = 0.5f * ((g00 - g10) + (g11 - g20));
            dx[1] = 0.5f * ((g21 - g11) + (g31 - g20)); dy[1] = 0.5f * ((g21 - g31) + (g11 - g20));
            dx[2] = 0.5f * (g21 - g00);                 dy[2] = 0.5f * (g01 - g20);
            dx[3] = 0.5f * (g31 - g10);                 dy[3] = 0.5f * (g11 - g30);
            for (int i = 0; i < 4; ++i) {
                st[0] = sb84_mad(dx[i], dx[i], st[0]);
                st[1] = sb84_mad(dy[i], dy[i], st[1]);
                st[2] = sb84_mad(dx[i], dy[i], st[2]);
            }
        }
    for (int k = 0; k < 3; ++k) st[k] = st[k] * 0.0625f;   // / 16 (exact)
    const float nterm = 0.75f;
    const float c0 = 0.5f * (st[0] + st[1]), c1 = 0.5f * (st[1] - st[0]);
    const float sxx = c0 + st[2], syy = c0 - st[2], sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sqd = sb84_g_sqrt(alu, sb84_max(sb84_mad(diff, diff, (4.0f * sxy) * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f;
    const float e2 = (trace - sqd) * 0.5f;
    float ev1[2] = {1.0f, 0.0f}, ev2[2] = {0.0f, 1.0f};
    if (sb84_fabs(sxy) > SB84_K_1EM4) {
        const float a = sxy, b = e1 - sxx;
        const float inv = sb84_g_rsq(alu, sb84_mad(b, b, a * a));
        const float sg = sxy > 0.0f ? 1.0f : (sxy < 0.0f ? -1.0f : 0.0f);
        ev1[0] = (a * inv) * -sg;
        ev1[1] = (b * inv) * -sg;
        ev2[0] = -ev1[1];
        ev2[1] = ev1[0];
    } else if (sxx < syy) {
        ev1[0] = 0.0f; ev1[1] = 1.0f; ev2[0] = 1.0f; ev2[1] = 0.0f;
    }
    const float sv1 = sb84_g_sqrt(alu, e1), sv2 = sb84_g_sqrt(alu, sb84_max(e2, 0.0f));
    e1 = e1 * sb84_g_div(alu, e1, e1 + nterm * gvn);
    const float sv1d = sb84_g_sqrt(alu, e1);
    const float coherence = sb84_g_div(alu, sv1 - sv2, (sv1 + sv2) + SB84_K_1EM6);
    const float strength = sv1d;
    const float gstd = sb84_g_sqrt(alu, sb84_g_div(alu, gvar * gvar, gvar + gvn));
    const float dom = sb84_max(strength, gstd) - P.cov1[2];
    const float blur = sb84_clamp01(1.0f - dom * P.cov2[1]);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    const float aniso = sb71_mix(base, shr, sb84_min(coherence, strength * 5.0f));
    const float s1 = sb71_mix(aniso, bls, blur);
    const float s2 = sb71_mix(sb71_mix(base, str, coherence), bls, blur);
    const float l1 = s1 * s1, l2 = s2 * s2;
    const float rr00 = sb84_fma(ev1[1] * l2, ev1[1], (ev1[0] * l1) * ev1[0]);
    const float rr11 = sb84_fma(ev2[1] * l2, ev2[1], (ev2[0] * l1) * ev2[0]);
    const float rr01 = ev1[0] * sb84_fma(ev1[1], l2, -(ev1[1] * l1));
    const sb84_u32 k0 = sb84_to_unorm10(sb84_mad(rr00, P.cov_rg_f[1], P.cov_rg_f[0]));
    const sb84_u32 k1 = sb84_to_unorm10(sb84_mad(rr11, P.cov_rg_f[3], P.cov_rg_f[2]));
    const sb84_u32 k2 = sb84_to_unorm10(sb84_mad(rr01, P.cov_b_f[1], P.cov_b_f[0]));
    cov_code = k0 | (k1 << 10) | (k2 << 20);
}

// ------------------------------------------------------------------ base reference filter (passes71.h base_ref_pixel)
inline void sb71_baseref_pixel(sb84_alu_t alu, Sb71BaseRefP P, SB84_DEV const sb84_u16 *guide, float tcx, float tcy,
                               SB84_THREAD sb84_u32 *out_h4) {
    float o[4], c[4];
    sb84_bicubic_abs(alu, guide, P.GW, P.GH, tcx, tcy, P.ts[0], P.ts[1], P.ts[2], P.ts[3], o);
    sb84_sample_h4(guide, P.GW, P.GH, tcx, tcy, c);
    if (c[3] < 0.0f) o[3] = -o[3];
    for (int i = 0; i < 4; ++i) out_h4[i] = sb84_f2h(o[i], true);
}

// ------------------------------------------------------------------ rejection (passes71.h rejection_pixel) -> R8 code

// nearest texel of u for the flow texture (gpu71.h floor_exact_mul): floor of the EXACT product u * n, clamped
inline int sb71_nearest_index(float u, int n) {
    const float k = sb84_floor(u * (float)n);
    const int i = (int)k - (sb84_fma(u, (float)n, -k) < 0.0f ? 1 : 0);
    return sb84_clampi(i, 0, n - 1);
}

// the frame's flow (texture units) at the normalised coordinate (tcx, tcy); lfv = its local variation. rg[0] = 0: the
// reference's translation. Rigid Flow: rg = {tile stride, centre of tile 0 x, y} in guide px, the texel's 4th value is
// s = sin(theta) of the tile's rotation about its centre: at r px from there the tile moves by d + (R - I) r, with
// 1 - cos(theta) = s^2 / 2 + s^4 / 8.
inline void sb71_flow_at(SB84_DEV const sb84_u16 *flow, float tcx, float tcy, SB84_THREAD const float *fso, int tw, int th,
                         int GW, int GH, SB84_THREAD const float *rg, SB84_THREAD float &f0, SB84_THREAD float &f1,
                         SB84_THREAD float &lfv) {
    const int fxi = sb71_nearest_index(sb84_mad(tcx, fso[0], fso[2]), tw);
    const int fyi = sb71_nearest_index(sb84_mad(tcy, fso[1], fso[3]), th);
    const int fo = (fyi * tw + fxi) * 4;
    f0 = sb84_h2f(flow[fo]);
    f1 = sb84_h2f(flow[fo + 1]);
    lfv = sb84_h2f(flow[fo + 2]);
    if (rg[0] > 0.0f) {
        const float s = sb84_h2f(flow[fo + 3]), e8 = 0.125f * s * s;
        const float c1 = s * s * (0.5f + e8);
        const float rx = tcx * (float)GW - (rg[0] * (float)fxi + rg[1]);
        const float ry = tcy * (float)GH - (rg[0] * (float)fyi + rg[2]);
        f0 = f0 - (c1 * rx + s * ry) / (float)GW;
        f1 = f1 + (s * rx - c1 * ry) / (float)GH;
    }
}

inline sb84_u32 sb71_reject_pixel(sb84_alu_t alu, Sb71RejectP P, SB84_DEV const sb84_u16 *baseref, SB84_DEV const sb84_u16 *alt,
                                  SB84_DEV const sb84_u16 *flow, SB84_DEV const sb84_u8 *unb, SB84_DEV const float *lut,
                                  float tcx, float tcy) {
    float fl0, fl1, fl2;
    sb71_flow_at(flow, tcx, tcy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, fl0, fl1, fl2);
    float wu = tcx + fl0, wv = tcy + fl1;
    sb84_mirror(wu, wv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float unblocker = sb84_sample_u8(alu, unb, P.uw, P.uh, tcx * P.unb_scale[0], tcy * P.unb_scale[1]);
    bool prior = false;
    if (fl2 < P.unb_thresh) unblocker = 0.0f;
    if (fl2 > P.motion_thresh) prior = true;
    float R[4];
    sb84_sample_h4(baseref, P.GW, P.GH, tcx, tcy, R);
    const bool green_only = R[3] < 0.0f;
    R[3] = sb84_fabs(R[3]);
    float C[4];
    sb84_bicubic_abs(alu, alt, P.GW, P.GH, wu, wv, P.ts[0], P.ts[1], P.ts[2], P.ts[3], C);
    const float luma = green_only ? R[1] : sb84_dot13(R[0], R[1], R[2]);
    float n0[4];
    sb71_sample_lut(lut, sb84_mad(luma, P.nsb[0], P.nsb[2]), sb84_mad(0.0f, P.nsb[1], P.nsb[3]), n0);
    float nv[3] = {n0[0], n0[1], n0[2]};
    if (!green_only) for (int c = 0; c < 3; ++c) nv[c] = nv[c] * 0.140625f;
    float pv = sb84_min(R[3], C[3]);
    const float minv = green_only ? nv[1] : sb84_dot13(nv[0], nv[1], nv[2]);
    float boost = 1.0f;
    if (R[3] > P.boost_var * minv && prior) boost = P.boost;
    for (int c = 0; c < 3; ++c) nv[c] = nv[c] * 2.0f;
    pv = pv * 2.0f;
    float d2[3];
    for (int c = 0; c < 3; ++c) {
        const float d = C[c] - R[c];
        const float dd = d * d;
        d2[c] = sb84_max(0.0f, dd - nv[c]);
        d2[c] = sb84_g_div(alu, d2[c], sb84_max(pv, nv[c]));
    }
    float dist = green_only ? P.cdm[1] * d2[1] : P.cdm[0] * sb84_dot13(d2[0], d2[1], d2[2]);
    dist = dist * boost;
    const float w = sb84_g_exp2(alu, sb84_min(-dist, 0.0f));
    const float weight = sb84_min(1.0f - unblocker, w);
    return sb84_to_unorm8(1.0f - weight);
}

// ------------------------------------------------------------------ dilate (passes71.h dilate_pixel) -> R8 code
inline sb84_u32 sb71_dilate_pixel(sb84_alu_t alu, Sb71DilateP P, SB84_DEV const sb84_u8 *rej, float tcx, float tcy) {
    float r = 0.0f, g[4];
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(-1.5f, P.ts[2], tcx), sb84_mad(-1.5f, P.ts[3], tcy), g);
    r = r + (((g[0] + g[1]) + g[2]) + g[3]);
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(0.5f, P.ts[2], tcx), sb84_mad(-1.5f, P.ts[3], tcy), g);
    r = r + (((g[0] + g[1]) + g[2]) + g[3]);
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(1.5f, P.ts[2], tcx), sb84_mad(-1.5f, P.ts[3], tcy), g);
    r = r + g[2]; r = r + g[1];
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(-1.5f, P.ts[2], tcx), sb84_mad(0.5f, P.ts[3], tcy), g);
    r = r + (((g[0] + g[1]) + g[2]) + g[3]);
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(0.5f, P.ts[2], tcx), sb84_mad(0.5f, P.ts[3], tcy), g);
    r = r + (((g[0] + g[1]) + g[2]) + g[3]);
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(1.5f, P.ts[2], tcx), sb84_mad(0.5f, P.ts[3], tcy), g);
    r = r + g[2]; r = r + g[1];
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(-1.5f, P.ts[2], tcx), sb84_mad(1.5f, P.ts[3], tcy), g);
    r = r + g[0];)SB71",
R"SB71( r = r + g[1];
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(0.5f, P.ts[2], tcx), sb84_mad(1.5f, P.ts[3], tcy), g);
    r = r + g[0]; r = r + g[1];
    sb84_gather_u8(alu, rej, P.GW, P.GH, sb84_mad(1.5f, P.ts[2], tcx), sb84_mad(1.5f, P.ts[3], tcy), g);
    r = r + g[1];
    r = r * SB84_K_1_3;
    return sb84_to_unorm8(1.0f - r);
}

// ------------------------------------------------------------------ accumulated mask (mfm71.cpp: unorm8 additive blend)
inline sb84_u32 sb71_accum_pixel(sb84_alu_t alu, Sb71AccumP P, SB84_DEV const sb84_u8 *dil, float tcx, float tcy, sb84_u32 accum) {
    const float d = sb84_sample_u8(alu, dil, P.GW, P.GH, tcx, tcy);
    return sb84_accum_rule(alu, accum, sb84_f2h(sb84_g_div(alu, d, P.scale), true));
}

// ------------------------------------------------------------------ merge (passes71.h merge_pixel + blend_add16)
// kernel weight of tap (ox, oy) in row y (-1, 0, +1): the cross term is ox * (oy * cz) in row -1, (ox * oy) * cz else
inline float sb71_kernel_weight(sb84_alu_t alu, float ox, float oy, float cx, float cy, float cz, int row) {
    const float cross = row < 0 ? ox * (oy * cz) : (ox * oy) * cz;
    const float t1 = (ox * ox) * cx;
    const float t2 = (oy * oy) * cy;
    const float kd = (t1 + t2) + cross * 2.0f;
    return sb84_g_exp2(alu, -0.5f * kd) + SB84_K_5EM5;
}
// P.gains / P.blt of one CFA site. By comparison, not by a variable index: that keeps the whole parameter struct in the
// GPU's stack memory (measured on a Radeon: the merge several times slower)
inline float sb71_site(SB84_THREAD const float *a, int g) { return g == 0 ? a[0] : (g == 1 ? a[1] : (g == 2 ? a[2] : a[3])); }
// one frame into the six sums (colour rgb, weights rgb; fp16 values held as floats). The 3 x 3 taps fall into four classes
// by their place relative to the centre pixel -- centre, left / right, above / below, corners -- and a class has one
// colour and gain; every channel adds its taps in raster order, as the reference does.
inline void sb71_merge_pixel(sb84_alu_t alu, Sb71MergeP P, SB84_DEV const sb84_u16 *raw, SB84_DEV const sb84_u32 *cov,
                             SB84_DEV const sb84_u8 *dil, SB84_DEV const sb84_u16 *flow, float tcx, float tcy, Sb84Fix mx,
                             Sb84Fix my, SB84_THREAD float *acc) {
    float fw = 1.0f;
    if (P.frame_w != 0.0f) fw = sb84_sample_u8_at(alu, dil, P.GW, P.GH, mx, my);
    if (fw == 0.0f) return;   // rejected here: every term would be 0
    float fl0, fl1, fl2;
    sb71_flow_at(flow, tcx, tcy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, fl0, fl1, fl2);
    float su = tcx + fl0, sv = tcy + fl1;
    sb84_mirror(su, sv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float cvs[3];
    sb84_sample_cov(alu, cov, P.GW, P.GH, su, sv, cvs);
    const float cx = sb84_mad(cvs[0], P.cov_rg[1], P.cov_rg[0]);
    const float cy = sb84_mad(cvs[1], P.cov_rg[3], P.cov_rg[2]);
    const float cz = sb84_mad(cvs[2], P.cov_b[1], P.cov_b[0]);
    const float csx = su * P.ts[0] - 0.5f, csy = sv * P.ts[1] - 0.5f;
    const float rx = sb71_rne(csx), ry = sb71_rne(csy);
    const float sx = rx - csx, sy = ry - csy;
    const int ix = (int)rx, iy = (int)ry;
    // CFA site of the centre: 0 red (blue), 1 / 2 the greens, 3 blue (red); the classes' sites follow
    const int c0 = ((iy & 1) << 1) + (ix & 1);
    const bool on_green = c0 == 1 || c0 == 2;
#define SB71_GI(s) (P.rggb != 0 ? (s) : 3 - (s) == 0 ? 0 : 3 - (s) == 3 ? 3 : (s))
    const int gc = SB71_GI(c0), gh = SB71_GI(c0 ^ 1), gv = SB71_GI(c0 ^ 2), gd = SB71_GI(c0 ^ 3);
#undef SB71_GI
    const float gnc = sb71_site(P.gains, gc), gnh = sb71_site(P.gains, gh), gnv = sb71_site(P.gains, gv), gnd = sb71_site(P.gains, gd);
    const float blc = sb71_site(P.blt, gc), blh = sb71_site(P.blt, gh), blv = sb71_site(P.blt, gv), bld = sb71_site(P.blt, gd);
    // the 3 x 3 texels' columns and rows, clamped to the edge (a view has far fewer than 2^31 samples)
    const int xm = sb84_clampi(ix - 1, 0, P.W - 1), xc = sb84_clampi(ix, 0, P.W - 1), xp = sb84_clampi(ix + 1, 0, P.W - 1);
    const int ym = sb84_clampi(iy - 1, 0, P.H - 1) * P.W, yc = sb84_clampi(iy, 0, P.H - 1) * P.W, yp = sb84_clampi(iy + 1, 0, P.H - 1) * P.W;
#define SB71_TAP(n, x, y, at, g) \
    const float w##n = sb71_kernel_weight(alu, sx + (float)(x), sy + (float)(y), cx, cy, cz, y); \
    const float f##n = sb84_mad((float)raw[at], gn##g, bl##g) * w##n;
    SB71_TAP(0, -1, -1, ym + xm, d) SB71_TAP(1, 0, -1, ym + xc, v) SB71_TAP(2, 1, -1, ym + xp, d)
    SB71_TAP(3, -1, 0, yc + xm, h) SB71_TAP(4, 0, 0, yc + xc, c) SB71_TAP(5, 1, 0, yc + xp, h)
    SB71_TAP(6, -1, 1, yp + xm, d) SB71_TAP(7, 0, 1, yp + xc, v) SB71_TAP(8, 1, 1, yp + xp, d)
#undef SB71_TAP
    float ai[3], aw[3];
    if (on_green) {
        const float hf = f3 + f5, hw = w3 + w5, vf = f1 + f7, vw = w1 + w7;
        const bool hr = gh == 0;   // red beside, blue above and below; or the other way round
        ai[0] = hr ? hf : vf; aw[0] = hr ? hw : vw;
        ai[1] = (((f0 + f2) + f4) + f6) + f8; aw[1] = (((w0 + w2) + w4) + w6) + w8;
        ai[2] = hr ? vf : hf; aw[2] = hr ? vw : hw;
    } else {
        const float xf = ((f0 + f2) + f6) + f8, xw = ((w0 + w2) + w6) + w8;
        const bool cr = gc == 0;
        ai[0] = cr ? f4 : xf; aw[0] = cr ? w4 : xw;
        ai[1] = ((f1 + f3) + f5) + f7; aw[1] = ((w1 + w3) + w5) + w7;
        ai[2] = cr ? xf : f4; aw[2] = cr ? xw : w4;
    }
    for (int c = 0; c < 3; ++c) {
        acc[c] = sb84_trunc16(acc[c] + sb84_trunc16(ai[c] * fw));
        acc[3 + c] = sb84_trunc16(acc[3 + c] + sb84_trunc16(aw[c] * fw));
    }
}

// ------------------------------------------------------------------ normalise (mfm71.cpp) -> RGBA16F bits
inline void sb71_norm_pixel(sb84_alu_t alu, Sb71NormP P, SB84_DEV const sb84_u8 *accum, float tcx, float tcy,
                            SB84_THREAD const float *acc, SB84_THREAD sb84_u32 *out4) {
    const float al = sb84_sample_u8(alu, accum, P.GW, P.GH, tcx, tcy);
    const float alpha = al * P.a_scale + P.a_bias;
    for (int c = 0; c < 3; ++c) {
        const float inv = sb84_q16(sb84_g_rcp(alu, sb84_max(acc[3 + c], SB84_K_1EM7)));
        out4[c] = sb84_f2h(acc[c] * inv, true);
    }
    out4[3] = sb84_f2h(alpha, true);
}

// sb71_resolve.h - RCam 7.1's resolve (its CPU demosaic of the merged picture's own mosaic, blended in where few frames
// were merged) as dual-language (Metal / C++) per-pixel functions, strip by strip. Value for value cpu/resolve71.cpp:
// integers throughout, floats only for the mosaic values and the output blend.
//
// Coordinates: output pixels (x, y); the mosaic takes the normalised pixel (x + ox, y + oy) clamped to the picture and is
// RGGB in output coordinates. The planes m, g, gx (short) cover columns [-RH, OW + RH) and rows [y0 - RH, y0 + rows + RH):
// 1 row for the greens, 2 for the crosses, 1 for red and blue.


#define SB71_RH 4

struct Sb71ResP {
    int OW, OH;               // the picture
    int y0, rows;             // output rows of this strip
    int PW;                   // OW + 2 RH
    int ny0;                  // picture row of the normalised buffer's first row
    int oy, ox;               // mosaic offset
    float scale, inv;         // demosaic units per normalised 1.0; 1 / scale
    sb84_u32 keep;            // weight of the own green (16 bit)
    int shot_i[2], read_i[2]; // noise of the greens on red rows / on blue rows
    float blend_scale, blend_bias;
    float gains[3];
    float black, range;
};

#if defined(__METAL_VERSION__) && !defined(SB84_SHIM)
inline int sb71_clz32(sb84_u32 v) { return (int)clz(v); }
inline float sb71_round(float x) { return metal::rint(x); }
typedef device const short *Sb71Plane;
#else
inline int sb71_clz32(sb84_u32 v) { return v ? __builtin_clz(v) : 32; }
inline float sb71_round(float x) { return std::nearbyint(x); }
typedef const short *Sb71Plane;
#endif

inline int sb71_wrap16(int v) { return (int)((sb84_u32)v << 16) >> 16; }
inline int sb71_sat16(int v) { return sb84_clampi(v, -32768, 32767); }
inline int sb71_avg(int a, int b) { return (a + b + 1) >> 1; }
inline sb84_u32 sb71_ad(int a, int b) { return (sb84_u32)(a > b ? a - b : b - a) & 0xffffu; }
inline int sb71_clz16(sb84_u32 v) { return sb71_clz32(v & 0xffffu) - 16; }
inline int sb71_maxi(int a, int b) { return a > b ? a : b; }
inline int sb71_mini(int a, int b) { return a < b ? a : b; }
// 16-bit shift by the signed low byte of s: left if positive, arithmetic right if negative
inline int sb71_shift16(int x, int s) {
    x = sb71_wrap16(x);
    s = (int)((sb84_u32)s << 24) >> 24;
    if (s >= 0) return s >= 16 ? 0 : sb71_wrap16((int)((sb84_u32)x << s));
    s = -s;
    return s >= 16 ? (x < 0 ? -1 : 0) : (x >> s);
}
// fp16 bits -> float without special cases (0 -> 2^-15, as the reference moves the bits)
inline float sb71_half(sb84_u32 h) {
    return sb84_bitsf((((h << 16) & 0x80000000u) | ((h << 13) & 0x0fffe000u)) + 0x38000000u);
}
inline int sb71_residual(int est, int ref_est, int ref) {
    const int top = sb71_maxi(sb71_maxi(sb71_maxi(ref_est, ref), est), 0), e = sb71_maxi(est, 0);
    const int lt = 31 - sb71_clz32((sb84_u32)(top * top)), le = 31 - sb71_clz32((sb84_u32)(e * e));   // -1 for 0
    const int k = (lt - le) >> 1;
    return sb71_sat16(est + sb71_shift16(sb71_sat16(ref - ref_est), -k));
}
inline int sb71_side(sb84_u32 d1, sb84_u32 d2) { return sb71_clz16(d1 + d2) - sb71_clz16(d1 < d2 ? d1 : d2); }
inline int sb71_toward(int n, int f, int s) { return sb71_wrap16(n + sb71_shift16(sb71_wrap16(f - n), s)); }
inline int sb71_pair(int ref, int c1, int c2, int g1, int g2) {
    const sb84_u32 d1 = sb71_ad(ref, g1) >> 1, d2 = sb71_ad(ref, g2) >> 1;
    const bool two = d1 > d2;
    const int s = sb71_side(d1, d2);
    return sb71_residual(two ? sb71_toward(c2, c1, s) : sb71_toward(c1, c2, s), two ? sb71_toward(g2, g1, s) : sb71_toward(g1, g2, s), ref);
}
inline int sb71_gmix(int e1, sb84_u32 g1, int e2, sb84_u32 g2) {
    const sb84_u32 q1 = (g1 * g1) >> 1, q2 = (g2 * g2) >> 1;
    const bool two = q2 > q1;
    const int base = two ? e1 : e2, other = two ? e2 : e1;
    const int s = sb84_clampi(sb71_clz32(q1 + q2) - sb71_clz32(q1 < q2 ? q1 : q2), -15, 15);
    return sb71_wrap16(base + sb71_shift16(sb71_wrap16(other - base), s));
}
inline int sb71_sat_add(int a, int b) {   // a, b >= 0
    const sb84_u32 s = (sb84_u32)a + (sb84_u32)b;
    return s > 0x7fffffffu ? 0x7fffffff : (int)s;
}
inline int sb71_halflog(int v) {
    if (v <= 0) return -1;
    const int p = 31 - sb71_clz32((sb84_u32)v);
    return 2 * p + (p >= 1 ? (int)(((sb84_u32)v >> (p - 1)) & 1u) : 0);
}

// index of (x, y) in a plane; the reads around the outermost planned pixels are clamped (never part of the output)
inline int sb71_ri(SB84_THREAD const Sb71ResP &p, int x, int y) {
    return sb84_clampi(y - p.y0 + SB71_RH, 0, p.rows + 2 * SB71_RH - 1) * p.PW + sb84_clampi(x + SB71_RH, 0, p.PW - 1);
}
#define SB71_AT(t, xx, yy) ((int)t[sb71_ri(p, xx, yy)])

// 1. the pixel's own colour (red / green / blue site of an RGGB grid)
inline int sb71_res_mosaic(Sb71ResP p, SB84_DEV const sb84_u16 *norm, int x, int y) {
    const int c = (y & 1) + (x & 1);
    const int yi = sb84_clampi(y + p.oy, 0, p.OH - 1), xi = sb84_clampi(x + p.ox, 0, p.OW - 1);
    const float v = sb71_round(sb71_half((sb84_u32)norm[((yi - p.ny0) * p.OW + xi) * 4 + c]) * p.scale);
    return v >= 32767.0f ? 32767 : (v <= -32768.0f ? -32768 : (int)v);
}
// 2. greens at the green sites: smoothed with their diagonal neighbours, pulled back where that changes more than noise
inline int sb71_res_green(Sb71ResP p, Sb71Plane m, int x, int y) {
    const int c = SB71_AT(m, x, y);
    if (((x ^ y) & 1) == 0) return c;
    const int sum = 4 * c + SB71_AT(m, x - 1, y - 1) + SB71_AT(m, x + 1, y - 1) + SB71_AT(m, x - 1, y + 1) + SB71_AT(m, x + 1, y + 1);
    const sb84_u32 avg_u = ((sb84_u32)((sum + 4) >> 3) & 0xffffu) ^ 0x8000u, own_u = ((sb84_u32)c & 0xffffu) ^ 0x8000u;
    const sb84_u32 t = p.k)SB71",
R"SB71(eep * own_u + (65535u - p.keep) * avg_u + 32768u;
    const int L = sb71_wrap16((int)(((t + (t >> 16)) >> 16) ^ 0x8000u));
    const bool ph = (y & 1) != 0;
    const int diff = sb71_wrap16(c - L), d2 = diff * diff;
    const int tot = sb71_sat_add(d2, sb71_sat_add((sb71_maxi(L, 0) * (ph ? p.shot_i[1] : p.shot_i[0])) >> 8, (ph ? p.read_i[1] : p.read_i[0])));
    const int sh = sb71_mini((sb71_halflog(tot) - sb71_halflog(d2)) >> 1, 15);
    return sb71_wrap16(L + sb71_shift16(diff, -sh));
}
// 3. green at the red and blue sites, along the smoother direction
inline int sb71_res_cross(Sb71ResP p, Sb71Plane m, Sb71Plane g, int x, int y) {
    if (((x ^ y) & 1) != 0) return SB71_AT(g, x, y);
    const int C = SB71_AT(m, x, y), Cw = SB71_AT(m, x - 2, y), Ce = SB71_AT(m, x + 2, y), Cn = SB71_AT(m, x, y - 2), Cs = SB71_AT(m, x, y + 2);
    const int Wg = SB71_AT(g, x - 1, y), Eg = SB71_AT(g, x + 1, y), Ng = SB71_AT(g, x, y - 1), Sg = SB71_AT(g, x, y + 1);
    const int Xnw = SB71_AT(m, x - 1, y - 1), Xne = SB71_AT(m, x + 1, y - 1), Xsw = SB71_AT(m, x - 1, y + 1), Xse = SB71_AT(m, x + 1, y + 1);
    const int cen_h = sb71_avg(sb71_avg(Wg, Eg), C), cen_v = sb71_avg(sb71_avg(Ng, Sg), C);
    const int east = sb71_avg(sb71_avg(C, Ce), Eg), west = sb71_avg(sb71_avg(Cw, C), Wg);
    const sb84_u32 dE = sb71_ad(cen_h, east) >> 1, dW = sb71_ad(cen_h, west) >> 1;
    const int sh = sb71_side(dW, dE);
    const int g_h = dW > dE ? sb71_toward(Eg, Wg, sh) : sb71_toward(Wg, Eg, sh), r_h = dW > dE ? sb71_toward(east, west, sh) : sb71_toward(west, east, sh);
    const int south = sb71_avg(sb71_avg(C, Cs), Sg), north = sb71_avg(sb71_avg(Cn, C), Ng);
    const sb84_u32 dS = sb71_ad(cen_v, south) >> 1, dN = sb71_ad(cen_v, north) >> 1;
    const int sv = sb71_side(dN, dS);
    const int g_v = dN > dS ? sb71_toward(Sg, Ng, sv) : sb71_toward(Ng, Sg, sv), r_v = dN > dS ? sb71_toward(south, north, sv) : sb71_toward(north, south, sv);
    const int H = sb71_residual(g_h, r_h, cen_h), V = sb71_residual(g_v, r_v, cen_v);
    const int top = sb71_avg(sb71_avg(Xnw, Xne), Ng), bot = sb71_avg(sb71_avg(Xsw, Xse), Sg);
    const int top2 = sb71_avg(sb71_avg(SB71_AT(g, x - 1, y - 2), SB71_AT(g, x + 1, y - 2)), Cn), bot2 = sb71_avg(sb71_avg(SB71_AT(g, x - 1, y + 2), SB71_AT(g, x + 1, y + 2)), Cs);
    const int left = sb71_avg(sb71_avg(Xnw, Xsw), Wg), right = sb71_avg(sb71_avg(Xne, Xse), Eg);
    const int left2 = sb71_avg(sb71_avg(SB71_AT(g, x - 2, y - 1), SB71_AT(g, x - 2, y + 1)), Cw), right2 = sb71_avg(sb71_avg(SB71_AT(g, x + 2, y - 1), SB71_AT(g, x + 2, y + 1)), Ce);
    const int up = sb71_avg(sb71_avg(sb71_avg(top2, cen_h), top), sb71_avg(sb71_avg(cen_h, bot2), bot));
    const int across = sb71_avg(sb71_avg(sb71_avg(left2, cen_v), left), sb71_avg(sb71_avg(cen_v, right2), right));
    const int tb = sb71_avg(top, bot), lr = sb71_avg(left, right);
    sb84_u32 gtb = ((sb71_ad(top, bot) >> 1) + (sb71_ad(cen_h, sb71_avg(top2, bot2)) >> 2)) & 0xffffu;
    sb84_u32 glr = ((sb71_ad(left, right) >> 1) + (sb71_ad(cen_v, sb71_avg(left2, right2)) >> 2)) & 0xffffu;
    gtb = (gtb + (((sb71_ad(sb71_avg(tb, cen_h), up) + sb71_ad(cen_h, tb)) & 0xffffu) >> 3)) & 0xffffu;
    glr = (glr + (((sb71_ad(sb71_avg(lr, cen_v), across) + sb71_ad(cen_v, lr)) & 0xffffu) >> 3)) & 0xffffu;
    return sb71_gmix(V, gtb, H, glr);
}
// red (own = 0) or blue (own = 1) at (x, y); g: green everywhere
inline int sb71_res_rb(SB84_THREAD const Sb71ResP &p, Sb71Plane m, Sb71Plane g, int x, int y, int own) {
    const int gc = SB71_AT(g, x, y);
    if (((x ^ y) & 1) != 0) {
        if ((y & 1) == own) return sb71_pair(gc, SB71_AT(m, x - 1, y), SB71_AT(m, x + 1, y), SB71_AT(g, x - 1, y), SB71_AT(g, x + 1, y));
        return sb71_pair(gc, SB71_AT(m, x, y - 1), SB71_AT(m, x, y + 1), SB71_AT(g, x, y - 1), SB71_AT(g, x, y + 1));
    }
    const int c0 = SB71_AT(m, x, y);
    if ((y & 1) == own) return c0;
    const int nw = SB71_AT(m, x - 1, y - 1), se = SB71_AT(m, x + 1, y + 1), sw = SB71_AT(m, x - 1, y + 1), ne = SB71_AT(m, x + 1, y - 1);
    const int e1 = sb71_pair(gc, nw, se, SB71_AT(g, x - 1, y - 1), SB71_AT(g, x + 1, y + 1));
    const int e2 = sb71_pair(gc, sw, ne, SB71_AT(g, x - 1, y + 1), SB71_AT(g, x + 1, y - 1));
    return sb71_gmix(e1, (sb71_ad(c0, nw) + sb71_ad(c0, se) + 1u) >> 1, e2, (sb71_ad(c0, sw) + sb71_ad(c0, ne) + 1u) >> 1);
}
// 4. red and blue, the blend with the merge, camera RGB at the output levels
inline void sb71_res_out(Sb71ResP p, SB84_DEV const sb84_u16 *norm, Sb71Plane m, Sb71Plane g, int x, int y, SB84_THREAD int *out) {
    const int yi = sb84_clampi(y + p.oy, 0, p.OH - 1), xi = sb84_clampi(x + p.ox, 0, p.OW - 1);
    const int i = ((yi - p.ny0) * p.OW + xi) * 4;
    const float b = sb84_clamp01(sb84_fma(p.blend_scale, sb71_half((sb84_u32)norm[i + 3]), p.blend_bias));
    float d[3] = {0.0f, 0.0f, 0.0f};
    if (b > 0.0f) {   // enough frames merged: the demosaic does not count
        d[0] = (float)sb71_res_rb(p, m, g, x, y, 0);
        d[1] = (float)SB71_AT(g, x, y);
        d[2] = (float)sb71_res_rb(p, m, g, x, y, 1);
    }
    for (int c = 0; c < 3; ++c) {
        const float v0 = sb71_half((sb84_u32)norm[i + c]);
        float v = b > 0.0f ? sb84_fma(b, sb84_fma(p.inv, d[c], -v0), v0) : v0;
        v = v * p.gains[c];
        v = sb71_round(sb84_fma(v, p.range, p.black));
        out[c] = v >= 65535.0f ? 65535 : (v <= 0.0f ? 0 : (int)v);
    }
}
#undef SB71_AT


// guide + kernel covariance of one frame: GW x GH
kernel void sb71_k_guide(constant Sb71GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb71_guide_pixel(alu, p, raw + (sb84_i64)p.frame * ((sb84_i64)p.W * p.H), lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const int i = (int)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[(sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH) + i] = cc;
}

// base reference filter of the reference frame's guide: GW x GH
kernel void sb71_k_baseref(constant Sb71BaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                           device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb71_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const int i = (int)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = (ushort)o4[c];
}

// rejection of one alternate frame: GW x GH
kernel void sb71_k_reject(constant Sb71RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *baseref [[buffer(2)]], device const ushort *alt [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(int)gid.y * p.GW + gid.x] = (uchar)sb71_reject_pixel(alu, p, baseref, alt, flow + (sb84_i64)p.frame * ((sb84_i64)p.tw * p.th * 4), unb, lut, tcx[gid.x], tcy[gid.y]);
}

// dilate (7.1: half resolution): GW x GH
kernel void sb71_k_dilate(constant Sb71DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                          device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH) + (int)gid.y * p.GW + gid.x] = (uchar)sb71_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]);
}

// accumulated mask += texture(dilated) / weight_scale: GW x GH
kernel void sb71_k_accum(constant Sb71AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device uchar *accum [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    const int i = (int)gid.y * p.GW + gid.x;
    accum[i] = (uchar)sb71_accum_pixel(alu, p, dil + (sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH), tcx[gid.x], tcy[gid.y], (uint)accum[i]);
}

// output rows [y0, y0 + rows): every frame into the six accumulators (reference first, then merge order), normalised to
// RGBA16F. The same sums, in the same order and rounding, as one pass per frame over the whole picture, without the
// picture-sized accumulators. raw / cov / dil / flow hold all frames, one after the other.
kernel void sb71_k_band(constant Sb71BandP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const Sb71MergeP *fr [[buffer(2)]], device const ushort *raw [[buffer(3)]],
                        device const uint *cov [[buffer(4)]], device const uchar *dil [[buffer(5)]],
                        device const ushort *flow [[buffer(6)]], device const float *mzx [[buffer(7)]],
                        device const float *mzy [[buffer(8)]], device const uchar *accum [[buffer(9)]],
                        device const float *tcx [[buffer(10)]], device const float *tcy [[buffer(11)]],
                        device ushort *norm [[buffer(12)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const int y = p.y0 + (int)gid.y;
    float a6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const Sb84Fix mx = sb84_fixcoord(mzx[gid.x], p.GW), my = sb84_fixcoord(mzy[y], p.GH);   // in every frame's mask
    for (int k = 0; k < p.n; ++k) {
        const Sb71MergeP f = fr[k];
        sb71_merge_pixel(alu, f, raw + (sb84_i64)k * p.raw_n, cov + (sb84_i64)k * p.half_n, dil + (sb84_i64)k * p.half_n,
                         flow + (sb84_i64)k * p.flow_n, mzx[gid.x], mzy[y], mx, my, a6);
    }
    Sb71NormP np;
    np.a_scale = p.a_scale; np.a_bias = p.a_bias; np.W = p.OW; np.GW = p.GW; np.GH = p.GH; np.y0 = p.y0; np.rows = p.rows;
    uint o4[4];
    sb71_norm_pixel(alu, np, accum, tcx[gid.x], tcy[y], a6, o4);
    const int i = ((int)gid.y * p.OW + gid.x) * 4;
    for (int c = 0; c < 4; ++c) norm[i + c] = (ushort)o4[c];
}

// ---- resolve of the strip (sb71_resolve.h): own-colour mosaic, greens at green sites, greens everywhere, output rows
kernel void sb71_k_res_mosaic(constant Sb71ResP &p [[buffer(0)]], device const ushort *norm [[buffer(1)]],
                              device short *m [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    m[(int)gid.y * p.PW + gid.x] = (short)sb71_res_mosaic(p, norm, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_green(constant Sb71ResP &p [[buffer(0)]], device const short *m [[buffer(1)]],
                             device short *g [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    g[(int)gid.y * p.PW + gid.x] = (short)sb71_res_green(p, m, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_cross(constant Sb71ResP &p [[buffer(0)]], device const s)SB71",
R"SB71(hort *m [[buffer(1)]],
                             device const short *g [[buffer(2)]], device short *gx [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    gx[(int)gid.y * p.PW + gid.x] = (short)sb71_res_cross(p, m, g, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_out(constant Sb71ResP &p [[buffer(0)]], device const ushort *norm [[buffer(1)]],
                           device const short *m [[buffer(2)]], device const short *gx [[buffer(3)]],
                           device ushort *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    int v[3];
    sb71_res_out(p, norm, m, gx, (int)gid.x, p.y0 + (int)gid.y, v);
    const int i = ((int)gid.y * p.OW + gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
)SB71",
nullptr};
