// GENERATED from core/rcam98/mfm/gpu/ -- do not edit.
// Mfm98Kernels.metal with sb98_base.h, sb98_gpu_model.h and sb98_passes.h inlined, and Mfm98Resolve.metal with
// sb98_base.h and sb98_resolve.h inlined (run-time Metal compilation).
#pragma once

static const char *const kMfm98MetalSrc[] = {
R"SB98(// Metal compute kernels of the RCam 9.8 MFM port (core/rcam98/mfm). The per-pixel code is sb98_passes.h /
// sb98_gpu_model.h, the same source the PC mirror runs (the PC compiles THIS file as C++ through an
// msl_shim and proves bit-identity with the reference). Buffers only: no textures, samplers,
// render targets or hardware fp16 conversions -- every texture-unit / export rule is done in software, exactly.
//
// This file is NOT compiled by Xcode into the default library (fast math would change the results): mfm98_metal.mm
// compiles mfm98_metal_src.h (this file with its headers inlined) at run time
// with fast math OFF -- or, for the fast variant (SB98_FAST, sb98_gpu_model.h: native math, float filtering, hardware
// fp16 conversions, no ALU tables), with "#define SB98_FAST 1" prepended and fast math ON.
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob, then the data buffers in the order of
// the arguments. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB98_SHIM)
#include <metal_stdlib>
using namespace metal;
#if !defined(SB98_FAST)   // the exact GPU model: no fast math, no contraction (the fast variant leaves both to the compiler)
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif
#endif

// sb98_passes.h - the GPU passes of RCam 9.8's MFM as the reference reproduces them
// (default settings) as
// dual-language per-pixel functions over plain buffers. Operation order, rounding and every texture / export rule are
// the reference's; the texture-unit rules come from sb98_gpu_model.h. All four CFA variants of the reference
// (swizzle / CFA type offset); like the reference, the guide's structure-tensor stencil is the one of BGGR / RGGB.
//
// Buffers (all row-major, no padding):
//   raw     ushort  W x H           the frame's mosaic (DN) on the raw view. RCam's extracted Bayer texture (GW x GH
//                                   RGBA16F quads (TL, TR, BL, BR) + 1e-4, fp16 toward zero) is a pure function of
//                                   it and is evaluated where it is read (sb98_ext): no extract pass, no buffer
//   lut     float   10 x 2 x 4      noise-estimates LUT (RGBA32F; row 0 reference model, row 1 current model)
//   tcx/y   float   per column/row  the GPU's fragment texture coordinate (gpu::frag_tc), computed on the CPU
//   guide   ushort  GW x GH x 4     fp16 bits (RGBA16F)            baseref: same
//   cov     uint    GW x GH         RGB10_A2 codes c0 | c1 << 10 | c2 << 20
//   flow    ushort  tw x th x 4     fp16 bits
//   unb     uchar   uw x uh         unblocker (R8)
//   rej     uchar   GW x GH         rejection R8 (1 - weight)
//   dil / accum  uchar QW x QH      dilated weight / accumulated mask R8 (quarter resolution)
//   acc     ushort  6 per output pixel: colour rgb + weights rgb as fp16 bits (the RGBA16F + RG16F targets)
//   norm    ushort  4 per output pixel: the normalised RGBA16F texture
// sb98_gpu_model.h - the reference's GPU model (default settings; the
// same model and measured tables as RCam 6.3's reproduction: this PC's AMD Vega 7) in exact integer / single-float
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
//     deviations for NEGATIVE x (8.4's model: none for x >= 0);
//   * the accumulate pass's double expression (a / 255 + h) * 255 -> exact integers + a 256-entry tie table.
//
// SB98_FAST (defined before including): the FAST variant for shipping (Config::rcam63_rob_exact off). The passes'
// code is unchanged; only the GPU-rounding emulation below is replaced by native operations: sqrt / rsqrt /
// reciprocal / exp2 in hardware, fp16 and unorm stores by the native conversions (Metal), texture filtering by a
// float bilinear with the same 8-bit sub-texel weights (no fixed-point emulation, no ALU-table reads: the blob is
// not used). Same algorithm and operation order as the exact path; values differ only in the last bits.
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

#if defined(SB98_FAST) && !defined(SB98_FAST_NO_MATH)
#define SB98_FAST_MATH 1
#endif
#if defined(SB98_FAST) && !defined(SB98_FAST_NO_TEX)
#define SB98_FAST_TEX 1
#endif

// ------------------------------------------------------------------ ALU blob (Resources/rcam98/mfm98_alu.bin)
// Built by the ALU blob builder from the reference's gpu_tables; stored zlib-compressed, inflated
// once at load into the device buffer the kernels read (mfm98_alu.h). Inflated layout (byte offsets, 16-aligned):
//   header (256 bytes, int32 fields below) | page index (uint32 per 128-byte virtual page) | page data (the distinct
//   pages) | UNORM8 filter float[65281] | UNORM10 filter float[130945] | U8TOF float[256] | ACC_TIE uint8[256]
// The 2-bit deviation tables of rcp / sqrt / rsqrt / exp2 live in a VIRTUAL 41 MB bitmap space (offsets below) cut
// into 128-byte pages; identical pages are stored once (most of the exp2 binades repeat), so a bit is found through
// the page index. Only what the 8.4 kernels can reach is stored (exp2: negative arguments, binades 102..126; >= 127
// by the fractional-part rule; none below 102 or in 103; nothing for x >= 0).
#define SB98_ALU_MAGIC0 0x34384253u            // "SB84" (the shared 8.4 table file)
#define SB98_ALU_MAGIC1 0x31554c41u            // "ALU1"
#define S)SB98",
R"SB98(B98_ALU_VERSION 1
#define SB98_H_TOTAL 3                         // header int: inflated size in bytes
#define SB98_H_PAGE_IDX 4                      // header int: byte offset of the page index (uint32 per virtual page)
#define SB98_H_PAGE_DATA 5                     // header int: byte offset of the page data
#define SB98_H_NPAGES 6                        // header int: number of virtual pages
#define SB98_H_UNORM8 7                        // header int: byte offset of float[65281]  filtered unorm8 q -> float
#define SB98_H_UNORM10 8                       // header int: byte offset of float[130945] filtered unorm10 q -> float
#define SB98_H_U8TOF 9                         // header int: byte offset of float[256]    i / 255.0f
#define SB98_H_ACCTIE 10                       // header int: byte offset of uint8[256]    accumulate at h = 0.5
#define SB98_H_EXPUP 16                        // header ints 16..40: exp2 up-slot per binade 102..126 (-1 none)
#define SB98_PAGE_SHIFT 7u                     // 128-byte pages
#define SB98_V_RCP_DIFF 0u                     // virtual bitmap offsets (bytes): 2^23 bits each for rcp
#define SB98_V_RCP_UP 1048576u
#define SB98_V_SQRT_DIFF 2097152u              // 2^24 bits (index: odd binade [0.5, 1) | even binade [1, 2))
#define SB98_V_SQRT_UP 4194304u
#define SB98_V_RSQ_DIFF 6291456u
#define SB98_V_RSQ_UP 8388608u
#define SB98_V_EXP_DIFF 10485760u              // 25 binades (exponent field 102 .. 126) x 2^23 bits
#define SB98_V_EXP_UP 36700160u                // up slots of 2^23 bits (header ints 16..40)
#define SB98_EXP_E0 102
#define SB98_EXP_NB 25

typedef SB98_DEV const sb98_u8 *sb98_alu_t;

inline int sb98_alu_i32(sb98_alu_t alu, sb98_u32 idx) { return ((SB98_DEV const int *)alu)[idx]; }
inline float sb98_alu_f32(sb98_alu_t alu, int hdr_field, sb98_u32 idx) {
    return ((SB98_DEV const float *)(alu + (sb98_u32)sb98_alu_i32(alu, (sb98_u32)hdr_field)))[idx];
}
// bit idx of the virtual bitmap at virtual byte offset voff
inline bool sb98_vbit(sb98_alu_t alu, sb98_u32 voff, sb98_u32 idx) {
    const sb98_u32 byte = voff + (idx >> 3);
    const sb98_u32 page = ((SB98_DEV const sb98_u32 *)(alu + (sb98_u32)sb98_alu_i32(alu, SB98_H_PAGE_IDX)))[byte >> SB98_PAGE_SHIFT];
    const sb98_u32 at = (sb98_u32)sb98_alu_i32(alu, SB98_H_PAGE_DATA) + (page << SB98_PAGE_SHIFT) + (byte & ((1u << SB98_PAGE_SHIFT) - 1u));
    return ((alu[at] >> (idx & 7u)) & 1u) != 0u;
}
// +-1 ulp deviation of a 2-bit table entry: returns 0, +1 or -1
inline int sb98_dev(sb98_alu_t alu, sb98_u32 diff_off, sb98_u32 up_off, sb98_u32 idx) {
    if (!sb98_vbit(alu, diff_off, idx)) return 0;
    return sb98_vbit(alu, up_off, idx) ? 1 : -1;
}

// ------------------------------------------------------------------ fp16 (gpu::h2f / gpu::f2h)
inline float sb98_h2f(sb98_u32 h) {
#if defined(SB98_FAST_TEX) && defined(__METAL_VERSION__)
    return (float)as_type<half>((ushort)h);
#endif
    const sb98_u32 s = (h & 0x8000u) << 16;
    const sb98_u32 e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return sb98_bitsf(s);
        const float v = (float)m * sb98_bitsf(0x33800000u);   // m * 2^-24, exact
        return s ? -v : v;
    }
    if (e == 31u) return sb98_bitsf(s | 0x7f800000u | (m << 13));
    return sb98_bitsf(s | ((e + 112u) << 23) | (m << 13));
}
// float -> half bits; rtz = round toward zero (saturating to 65504), else round to nearest even
inline sb98_u32 sb98_f2h(float f, bool rtz) {
#if defined(SB98_FAST_TEX) && defined(__METAL_VERSION__)
    if (rtz)   // round toward zero: drop the 13 low mantissa bits first (exact in the fp16-normal range), saturate at 65504
        return (sb98_u32)as_type<ushort>((half)metal::clamp(sb98_bitsf(sb98_fbits(f) & 0xffffe000u), -65504.0f, 65504.0f));
    return (sb98_u32)as_type<ushort>((half)f);
#endif
    const sb98_u32 u = sb98_fbits(f);
    const sb98_u32 s = (u >> 16) & 0x8000u;
    const sb98_u32 a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u);
    if (a >= 0x477ff000u) return rtz ? (s | 0x7bffu) : (s | 0x7c00u);
    const int e = (int)(a >> 23) - 127;
    if (e < -25) return s;
    const sb98_u32 mant = (a & 0x7fffffu) | 0x800000u;
    int shift;
    sb98_u32 he;
    if (e < -14) { shift = 13 + (-14 - e); he = 0u; }
    else { shift = 13; he = (sb98_u32)(e + 15); }
    sb98_u32 q = mant >> shift;
    const sb98_u32 rem = mant & ((1u << shift) - 1u), hf = 1u << (shift - 1);
    if (!rtz && (rem > hf || (rem == hf && (q & 1u)))) q++;
    sb98_u32 r;
    if (he == 0u) r = q;
    else r = (he << 10) + (q - 0x400u);
    if (!rtz && he != 0u && r >= 0x7c00u) r = 0x7c00u;
    return s | r;
}
inline float sb98_q16(float f) { return sb98_h2f(sb98_f2h(f, true)); }   // fp16 export, round toward zero

// unorm render targets: fp16 export (round toward zero), then round to nearest even of x * max
// (gpu::to_unorm8 / to_unorm10). x * max is exact in float (11 + 10 bits).
inline sb98_u32 sb98_rne_pos_int(float t) {   // t >= 0, integral part < 2^23
    const sb98_u32 i = (sb98_u32)t;
    const float fr = t - (float)i;
    if (fr > 0.5f || (fr == 0.5f && (i & 1u))) return i + 1u;
    return i;
}
#ifdef SB98_FAST_TEX
// fast: the fp16 round toward zero of x in [0, 1] is one AND of its low 13 mantissa bits (exact for fp16-normal x; below
// 2^-14, x * max < 0.02 rounds to 0 either way), so these equal the exact conversions at a few integer ops (no table)
inline float sb98_rtz16_01(float x) { return sb98_bitsf(sb98_fbits(x) & 0xffffe000u); }
// x / d for a constant d (inv = f32(1 / d)): one correction step with exact fmas (kept under fast math) gives the
// correctly rounded quotient -- the ALU tables' values for the texture reads (U8TOF 0 differ, UNORM8 120 / 65281,
// UNORM10 280 / 130945 differ by 1 ulp; x * inv alone: 126 / 48665 / 1402)
inline float sb98_fast_divc(float x, float d, float inv) {
    const float q = x * inv;
    return sb98_fma(sb98_fma(-q, d, x), inv, q);
}
inline sb98_u32 sb98_to_unorm8(float x) { return sb98_rne_pos_int(sb98_rtz16_01(sb98_clamp01(x)) * 255.0f); }
inline sb98_u32 sb98_to_unorm10(float x) { return sb98_rne_pos_int(sb98_rtz16_01(sb98_clamp01(x)) * 1023.0f); }
#else
inline sb98_u32 sb98_to_unorm8(float x) { return sb98_rne_pos_int(sb98_h2f(sb98_f2h(sb98_clamp01(x), true)) * 255.0f); }
inline sb98_u32 sb98_to_unorm10(float x) { return sb98_rne_pos_int(sb98_h2f(sb98_f2h(sb98_clamp01(x), true)) * 1023.0f); }
#endif

// v * 2^k for a positive normal v with a possibly subnormal result (round to nearest even), as std::ldexp
inline float sb98_ldexp_rne(float v, int k) {
    const sb98_u32 u = sb98_fbits(v);
    const int e = (int)((u >> 23) & 255u) + k;
    if (e >= 1) return sb98_ldexp_exact(v, k);
    const int sh = 1 - e;   // >= 1
    if (sh > 25) return 0.0f;
    const sb98_u32 m = (u & 0x7fffffu) | 0x800000u;
    sb98_u32 q = m >> sh;
    const sb98_u32 rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (q & 1u))) q++;
    return sb98_bitsf(q);
}

// ------------------------------------------------------------------ correctly rounded mantissa functions
// 1 / (1.m), m = 23-bit mantissa: bits of the float in (0.5, 1]
inline sb98_u32 sb98_cr_rcp_mant(sb98_u32 m) {
    if (m == 0u) return 0x3f800000u;
    const sb98_u64 M = (sb98_u64)(m | 0x800000u);
    const sb98_u64 num = 1ull << 47;
    sb98_u64 q = num / M;
    const sb98_u64 rem = num - q * M;
    if (2ull * rem > M) q++;
    if (q >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb98_u32)(q - (1ull << 23));
}
// floor(sqrt(N)) for N < 2^50, from a float estimate fixed up in integers (result independent of the estimate)
inline sb98_u64 sb98_isqrt(sb98_u64 N) {
    sb98_u64 s = (sb98_u64)sb98_sqrt_estimate((float)N);
    while (s * s > N) s--;
    while ((s + 1ull) * (s + 1ull) <= N) s++;
    return s;
}
// sqrt of the table argument: idx < 2^23 -> x in [0.5, 1) = (2^23 + m) 2^-24; else x in [1, 2) = (2^23 + m) 2^-23
inline sb98_u32 sb98_cr_sqrt_tab(sb98_u32 idx) {
    const sb98_u64 M = (sb98_u64)((idx & 0x7fffffu) | 0x800000u);
    if (idx >= (1u << 23)) {   // [1, 2): sqrt(M 2^23) 2^-23
        const sb98_u64 N = M << 23;
        sb98_u64 s = sb98_isqrt(N);
        if (N - s * s > s) s++;
        return (127u << 23) | (sb98_u32)(s - (1ull << 23));
    }
    const sb98_u64 N = M << 24;   // [0.5, 1): sqrt(M 2^24) 2^-24
    sb98_u64 s = sb98_isqrt(N);
    if (N - s * s > s) s++;
    if (s >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb98_u32)(s - (1ull << 23));
}
// (q^2 * M) compared with 2^p, q < 2^25, M < 2^24: returns -1, 0, +1
inline int sb98_cmp_q2m_pow2(sb98_u64 q2, sb98_u64 M, int p) {
    sb98_u64 hi, lo;
    sb98_mul128(q2, M, hi, lo);
    const sb98_u64 phi = p >= 64 ? (1ull << (p - 64)) : 0ull, plo = p >= 64 ? 0ull : (1ull << p);
    if (hi != phi) return hi < phi ? -1 : 1;
    if (lo != plo) return lo < plo ? -1 : 1;
    return 0;
}
// 1 / sqrt of the table argument (same indexing as sb98_cr_sqrt_tab)
inline sb98_u32 sb98_cr_rsq_tab(sb98_u32 idx) {
    const sb98_u64 M = (sb98_u64)((idx & 0x7fffffu) | 0x800000u);
    // [1, 2): value = q 2^-24, q = RN(sqrt(2^71 / M)) in (2^23.5, 2^24]
    // [0.5, 1): value = q 2^-23, q = RN(sqrt(2^70 / M)) in [2^23, 2^23.5]
    const bool hi_half = idx >= (1u << 23);
    const int P = hi_half ? 71 : 70;
    const float xf = hi_half ? (float)M * sb98_bitsf(0x34000000u) : (float)M * sb98_bitsf(0x33800000u);   // x', exact
    sb98_u64 q = (sb98_u64)((hi_half ? 16777216.0f : 8388608.0f) / sb98_sqrt_estimate(xf));
    while (q > 0ull && sb98_cmp_q2m_pow2(q * q, M, P) > 0) q--;
    while (sb98_cmp_q2m_pow2((q + 1ull) * (q + 1ull), M, P) <= 0) q++;
    // round up iff (2q+1)^2 M < 2^(P+2)  (equality impossible)
    if (sb98_cmp_q2m_pow2((2ull * q + 1ull) * (2ull * q + 1ull), M, P + 2) < 0) q++;
    if (hi_half) {
        if (q >= (1ull << 24)) return 0x3f800000u;
        return (126u << 23) | (sb98_u32)(q - (1ull << 23));
    }
    return (127u << 23) | (sb98_u32)(q - (1ull << 23));
}

// ------------------------------------------------------------------ GPU sqrt / rsqrt / rcp (gpu::g_sqrt / g_rsq / g_rcp)
// Inputs the passes produce are >= 0 normal or zero; zero / non-finite / subnormal inputs follow the reference's
// fallbacks (std::sqrt / 1 / std::sqrt / 1 / x), correctly rounded.
inline float sb98_g_sqrt(sb98_alu_t alu, float x) {
#ifdef SB98_FAST_MATH
    (void)alu;
    return sb98_fast_sqrt(x);
#endif
    const sb98_u32 u = sb98_fbits(x);
    if (!(x > 0.0f) || (u & 0x7f800000u) == 0x7f800000u) {
        if (x == 0.0f) return x;
        if (x != x) return x;
        if (x < 0.0f) return sb98_bitsf(0xffc00000u);
        return x;   // +inf
    }
    const int e = (int)((u >> 23) & 255u);
    if (e == 0) {   // subnormal (not reached by the passes): correctly rounded via scaling by 2^24 (exact)
        const float y = x * 16777216.0f;
        const sb98_u32 uy = sb98_fbits(y);
        const int ey = (int)((uy >> 23) & 255u), uby = ey - 127, oddy = uby & 1;
        const sb98_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const int sh = oddy ? (uby + 1) / 2 : uby / 2;
        return sb98_ldexp_exact(sb98_bitsf(sb98_cr_sqrt_tab(idx)), sh - 12);
    }
    const int ub = e - 127, odd = ub & 1;
    const sb98_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb98_u32 t = sb98_cr_sqrt_tab(idx) + (sb98_u32)sb98_dev(alu, SB98_V_SQRT_DIFF, SB98_V_SQRT_UP, idx);
    return sb98_ldexp_exact(sb98_bitsf(t), sh);
}
inline float sb98_g_rsq(sb98_alu_t alu, float x) {
#ifdef SB98_FAST_MATH
    (void)alu;
    return sb98_fast_rsqrt(x);
#endif
    const sb98_u32 u = sb98_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 255 || e == 0) {   // fallback 1 / sqrt(x) (not reached by the passes)
        if (x == 0.0f) return (u >> 31) ? sb98_bitsf(0xff800000u) : sb98_bitsf(0x7f800000u)SB98",
R"SB98();
        if (x != x || x < 0.0f) return sb98_bitsf(0x7fc00000u);
        if (e == 255) return 0.0f;
        // subnormal: the reference's 1.0f / std::sqrt(x), both correctly rounded
        const float y = x * 16777216.0f;
        const sb98_u32 uy = sb98_fbits(y);
        const int uby = (int)((uy >> 23) & 255u) - 127, oddy = uby & 1;
        const sb98_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const float s = sb98_ldexp_exact(sb98_bitsf(sb98_cr_sqrt_tab(idx)), (oddy ? (uby + 1) / 2 : uby / 2) - 12);
        const sb98_u32 us = sb98_fbits(s);
        return sb98_ldexp_exact(sb98_bitsf(sb98_cr_rcp_mant(us & 0x7fffffu)), 127 - (int)((us >> 23) & 255u));
    }
    const int ub = e - 127, odd = ub & 1;
    const sb98_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb98_u32 t = sb98_cr_rsq_tab(idx) + (sb98_u32)sb98_dev(alu, SB98_V_RSQ_DIFF, SB98_V_RSQ_UP, idx);
    return sb98_ldexp_exact(sb98_bitsf(t), -sh);
}
inline float sb98_g_rcp(sb98_alu_t alu, float x) {
#ifdef SB98_FAST_MATH
    (void)alu;
    return 1.0f / x;
#endif
    const sb98_u32 u = sb98_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (x == 0.0f) return (u >> 31) ? sb98_bitsf(0xff800000u) : sb98_bitsf(0x7f800000u);
    if (e == 255) return (u & 0x7fffffu) ? x : sb98_bitsf(u & 0x80000000u);
    if (e == 0) {   // subnormal (not reached by the passes): the reference's 1.0f / x, correctly rounded
        const float y = x * sb98_bitsf(0x5f800000u);   // x 2^64, exact and normal
        const sb98_u32 uy = sb98_fbits(y);
        const int ey = (int)((uy >> 23) & 255u);
        const int k = 127 - ey + 64;                    // 1/x = RN(1/1.m) 2^k
        if (k > 128) return (u >> 31) ? sb98_bitsf(0xff800000u) : sb98_bitsf(0x7f800000u);
        const float r = sb98_ldexp_exact(sb98_bitsf(sb98_cr_rcp_mant(uy & 0x7fffffu)), k);
        return (u >> 31) ? -r : r;
    }
    const sb98_u32 m = u & 0x7fffffu;
    const sb98_u32 t = sb98_cr_rcp_mant(m) + (sb98_u32)sb98_dev(alu, SB98_V_RCP_DIFF, SB98_V_RCP_UP, m);
    // ldexp(t, 127 - e): exact for a normal result; e >= 253 gives subnormals (rounded to nearest even)
    const float r = sb98_ldexp_rne(sb98_bitsf(t), 127 - e);
    return (u >> 31) ? -r : r;
}
#ifdef SB98_FAST_MATH
inline float sb98_g_div(sb98_alu_t alu, float a, float b) { (void)alu; return a / b; }
#else
inline float sb98_g_div(sb98_alu_t alu, float a, float b) { return a * sb98_g_rcp(alu, b); }   // gpu::g_div
#endif

// ------------------------------------------------------------------ exp2
// Q62 fixed point: 2^(j/32), ln 2, 1/k! (math constants, rounded to nearest)
inline sb98_u64 sb98_q62_mul(sb98_u64 a, sb98_u64 b) {   // (a * b) >> 62
    sb98_u64 hi, lo;
    sb98_mul128(a, b, hi, lo);
    return (hi << 2) | (lo >> 62);
}
inline sb98_u64 sb98_exp2_tab(int j) {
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
// Equality on all 2^32 inputs: make_alu_blob98.
inline float sb98_exp2_dr(float x) {
    const sb98_u32 u = sb98_fbits(x);
    if (u == 0x3b429d37u) return sb98_bitsf(0x3f804384u);
    if (u == 0xbcf3a937u) return sb98_bitsf(0x3f7ac6b0u);
    const sb98_u32 a = u & 0x7fffffffu;
    const bool neg = (u >> 31) != 0u;
    if (a > 0x7f800000u) return sb98_bitsf(u | 0x00400000u);   // NaN (quieted)
    if (a == 0x7f800000u) return neg ? 0.0f : x;
    if (a < 0x30800000u) return 1.0f;                          // |x| < 2^-30
    if (!neg && a >= 0x43000000u) return sb98_bitsf(0x7f800000u);   // x >= 128
    if (neg && a >= 0x43200000u) return 0.0f;                  // x <= -160
    const int ex = (int)(a >> 23);
    const sb98_u64 M = (sb98_u64)((a & 0x7fffffu) | 0x800000u);
    const int E = ex - 150;   // x = +-M 2^E
    sb98_i64 I;               // integer part of |x|
    sb98_u64 F;               // fractional part of |x|, Q62
    if (E >= 0) { I = (sb98_i64)(M << E); F = 0ull; }
    else {
        const int d = -E;     // 1 .. 53
        I = d >= 24 ? 0 : (sb98_i64)(M >> d);
        const sb98_u64 fr = d >= 64 ? M : (M & ((1ull << d) - 1ull));
        F = fr << (62 - d);
    }
    sb98_i64 n;
    sb98_u64 f;
    if (!neg) { n = I; f = F; }
    else if (F == 0ull) { n = -I; f = 0ull; }
    else { n = -I - 1; f = (1ull << 62) - F; }
    const int j = (int)(f >> 57);
    const sb98_u64 r = f & ((1ull << 57) - 1ull);
    const sb98_u64 z = sb98_q62_mul(r, 0x2c5c85fdf473de6bull);
    sb98_u64 p = 0x00000b8ef1d2ab64ull;                                   // 1/9!
    p = 0x0000680680680680ull + sb98_q62_mul(z, p);                       // 1/8!
    p = 0x0003403403403403ull + sb98_q62_mul(z, p);                       // 1/7!
    p = 0x0016c16c16c16c17ull + sb98_q62_mul(z, p);                       // 1/6!
    p = 0x0088888888888889ull + sb98_q62_mul(z, p);                       // 1/5!
    p = 0x02aaaaaaaaaaaaabull + sb98_q62_mul(z, p);                       // 1/4!
    p = 0x0aaaaaaaaaaaaaabull + sb98_q62_mul(z, p);                       // 1/3!
    p = 0x2000000000000000ull + sb98_q62_mul(z, p);                       // 1/2!
    p = 0x4000000000000000ull + sb98_q62_mul(z, p);                       // 1/1!
    p = 0x4000000000000000ull + sb98_q62_mul(z, p);                       // 1/0!
    sb98_u64 y = sb98_q62_mul(sb98_exp2_tab(j), p);                       // 2^f in [1, 2), Q62
    if (y < (1ull << 62)) y = 1ull << 62;
    int nn = (int)n;
    if (nn >= -126) {
        sb98_u64 mant = y >> 39;
        const sb98_u64 rem = y & ((1ull << 39) - 1ull), hf = 1ull << 38;
        if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
        if (mant >= (1ull << 24)) { mant >>= 1; nn++; }
        if (nn > 127) return sb98_bitsf(0x7f800000u);
        return sb98_bitsf((sb98_u32)((nn + 127) << 23) | (sb98_u32)(mant & 0x7fffffull));
    }
    const int sh = 39 + (-126 - nn);   // > 39
    if (sh > 63) return 0.0f;
    sb98_u64 mant = y >> sh;
    const sb98_u64 rem = y & ((1ull << sh) - 1ull), hf = 1ull << (sh - 1);
    if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
    return sb98_bitsf((sb98_u32)mant);   // subnormal (a carry into 2^23 is the smallest normal, as it should be)
}
// gpu::g_exp2: the reference's value plus the GPU's measured +-1 ulp deviations for NEGATIVE x in the exponent range
// 87 .. 132 (|x| in [2^-40, 64)); x >= 0 (and NaN) get none in 8.4's model. Deviations are zero below binade 102 and in
// binade 103; above |x| = 1 the deviation equals that of the fractional part x - floor(x) - 1 (both proven exhaustively
// by make_alu_blob98 against the reference's 46-binade tables).
inline float sb98_g_exp2(sb98_alu_t alu, float x) {
#ifdef SB98_FAST_MATH
    (void)alu;
    return sb98_fast_exp2(x);
#endif
    const float r = sb98_exp2_dr(x);
    if (!(x < 0.0f)) return r;
    sb98_u32 u = sb98_fbits(x);
    int e = (int)((u >> 23) & 255u);
    if (e < SB98_EXP_E0 || e > 132) return r;
    if (e >= 127) {
        const float xf = (x - sb98_floor(x)) - 1.0f;    // exact
        if (xf == -1.0f) return r;                      // integral x: no deviation
        u = sb98_fbits(xf);
        e = (int)((u >> 23) & 255u);
        if (e < SB98_EXP_E0) return r;
    }
    const int bi = e - SB98_EXP_E0;   // 0 .. 24
    const sb98_u32 idx = u & 0x7fffffu;
    if (!sb98_vbit(alu, SB98_V_EXP_DIFF + (sb98_u32)bi * 1048576u, idx)) return r;
    const int slot = sb98_alu_i32(alu, (sb98_u32)(SB98_H_EXPUP + bi));
    const bool up = slot >= 0 && sb98_vbit(alu, SB98_V_EXP_UP + (sb98_u32)slot * 1048576u, idx);
    return sb98_bitsf(sb98_fbits(r) + (up ? 1u : 0xffffffffu));
}

// ------------------------------------------------------------------ texture addressing
// gpu::fixcoord (sub_bits 8, round to nearest even, coord_dbl): q = RNE(((double)u * n - 0.5) * 256), evaluated
// exactly: u = +-M 2^E, so q = RNE(+-M n 2^(E+8) - 128). i0 = q >> 8 (floor), k = q & 255 (fraction k / 256).
struct Sb98Fix { int i0; int k; };
inline Sb98Fix sb98_fixcoord(float u, int n) {
#ifdef SB98_FAST_TEX
    {   // the texture unit's 8-bit sub-texel position, in float
        const int q = (int)sb98_floor(sb98_mad(u, (float)n, -0.5f) * 256.0f + 0.5f);
        Sb98Fix r;
        r.i0 = q >> 8;
        r.k = q & 255;
        return r;
    }
#endif
    const sb98_u32 b = sb98_fbits(u);
    const int ex = (int)((b >> 23) & 255u);
    const sb98_u32 m = b & 0x7fffffu;
    const bool neg = (b >> 31) != 0u;
    sb98_i64 q;
    if (ex == 0 && m == 0u) q = -128;
    else {
        const sb98_i64 M = ex == 0 ? (sb98_i64)m : (sb98_i64)(m | 0x800000u);
        const int E = ex == 0 ? -149 : ex - 150;
        const sb98_i64 P = M * (sb98_i64)n;   // < 2^39
        const int s = E + 8;
        if (s >= 0) {
            const sb98_i64 v = P * ((sb98_i64)1 << (s > 22 ? 22 : s));
            q = (neg ? -v : v) - 128;
        } else {
            const int d = -s;
            if (d > 45) q = -128;
            else {
                const sb98_i64 num = (neg ? -P : P) - ((sb98_i64)128 << d);
                sb98_i64 fl = num >> d;                                   // floor
                const sb98_i64 rem = num - fl * ((sb98_i64)1 << d);       // [0, 2^d)
                const sb98_i64 hf = (sb98_i64)1 << (d - 1);
                if (rem > hf || (rem == hf && (fl & 1))) fl++;
                q = fl;
            }
        }
    }
    Sb98Fix r;
    r.i0 = (int)(q >> 8);
    r.k = (int)(q & 255);
    return r;
}
// gpu::sample_nearest: floor(u * (float)w), clamped
inline int sb98_nearest_index(float u, int n) { return sb98_clampi((int)sb98_floor(u * (float)n), 0, n - 1); }

// ------------------------------------------------------------------ fp16 bilinear (gpu::sample_linear on f16, filt_q16 3)
// t[i]: the 4 texel values (x0,y0), (x1,y0), (x0,y1), (x1,y1); W[i] their 8.8-bit weight products (sum 65536)
inline float sb98_f16_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3) {
#ifdef SB98_FAST_TEX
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
        if ((sb98_fbits(tv[i]) & 0x7f800000u) == 0x7f800000u) fin = false;
        if (Wv[i] > 0) mx = sb98_max(mx, sb98_fabs(tv[i]));
    }
    if (!fin || mx == 0.0f) {
        // plain weighted sum (all weighted texels are +-0, or a texel is not finite): float products are exact)SB98",
R"SB98(
        // signed zeros / the same inf and NaN as the reference's double sum
        const float k = sb98_bitsf(0x37800000u);   // 2^-16
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    const int E = (int)((sb98_fbits(mx) >> 23) & 255u) - 126;   // frexp exponent of mx (mx normal)
    sb98_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        if (Wv[i] == 0) continue;
        const sb98_u32 bt = sb98_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 0) continue;   // +-0 (texels are fp16 values: never fp32-subnormal)
        const sb98_i64 Mt = (sb98_i64)((bt & 0x7fffffu) | 0x800000u);
        const int sh = E + 127 - et;   // >= 1: trunc(t / 2^(E-23)) = Mt >> sh
        const sb98_i64 a = sh >= 31 ? 0 : (Mt >> sh);
        S += ((bt >> 31) ? -a : a) * (sb98_i64)Wv[i];
    }
    if (S == 0) return 0.0f;
    const sb98_u64 aS = (sb98_u64)(S < 0 ? -S : S);
    const int L = sb98_bitlen64(aS);
    sb98_i64 T = S;
    if (L > 21) T = (S >> (L - 21)) * ((sb98_i64)1 << (L - 21));   // floor to 21 bits below / at the lead
    sb98_i64 R = T;
    if (L > 17) R = -(((-T) >> (L - 17)) * ((sb98_i64)1 << (L - 17)));   // ceil to 2^(L-17)
    // value = R 2^(E - 39); R has <= 18 significant bits
    return sb98_ldexp_exact((float)R, E - 39);
}

// ------------------------------------------------------------------ fp32 bilinear (gpu::sample_linear lerp_mode 5)
// exact weighted sum, floored to 29 significant bits, then positive: round to 24 bits with ties toward zero,
// negative: truncate toward zero. Used only for the 10 x 2 noise LUT, where the sum of the (<= 2 non-zero) products
// is exact in 64 bits; *overflow is set when it is not (the engine checks every LUT beforehand: never).
inline float sb98_f32_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3, SB98_THREAD bool &overflow) {
#ifdef SB98_FAST_TEX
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
        const sb98_u32 bt = sb98_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 255) fin = false;
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        emin = e < emin ? e : emin;
        emax = e > emax ? e : emax;
        any = true;
    }
    const float k = sb98_bitsf(0x37800000u);   // 2^-16
    if (!fin || !any || emax - emin > 21) {
        if (fin && any) overflow = true;      // not exact in 64 bits: approximate (flagged)
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    sb98_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        const sb98_u32 bt = sb98_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const sb98_i64 Mt = et == 0 ? (sb98_i64)(bt & 0x7fffffu) : (sb98_i64)((bt & 0x7fffffu) | 0x800000u);
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        const sb98_i64 v = Mt * (sb98_i64)Wv[i] * ((sb98_i64)1 << (e - emin));   // < 2^62
        S += (bt >> 31) ? -v : v;
    }
    if (S == 0) return 0.0f;
    const bool negS = S < 0;
    const sb98_u64 aS = (sb98_u64)(negS ? -S : S);
    const int L = sb98_bitlen64(aS);
    // floor (toward -inf) to 29 significant bits
    sb98_i64 Q = S;
    if (L > 29) Q = (S >> (L - 29)) * ((sb98_i64)1 << (L - 29));
    const sb98_u64 aQ = (sb98_u64)(Q < 0 ? -Q : Q);
    const int L2 = sb98_bitlen64(aQ);
    const int sh = L2 - 24;
    sb98_i64 R = Q;
    if (sh > 0) {
        if (Q > 0) {
            const sb98_i64 fr = Q & (((sb98_i64)1 << sh) - 1);
            bool up;
            if (sh >= 5) up = fr >= ((sb98_i64)17 << (sh - 5));
            else up = (fr << 5) >= ((sb98_i64)17 << sh);
            R = ((Q >> sh) + (up ? 1 : 0)) * ((sb98_i64)1 << sh);
        } else {
            R = -(((-Q) >> sh) * ((sb98_i64)1 << sh));
        }
    }
    // value = R 2^emin, R has <= 24 significant bits (25 after a carry: a power of two)
    const float fr = (float)R;   // exact
    return sb98_ldexp_exact(fr, emin);
}

// ------------------------------------------------------------------ unorm bilinear (gpu::sample_linear, unorm)
// exact integer sum with 8-bit weights, round to nearest even to 8 (unorm8) / 7 (unorm10) fractional code bits, then
// the GPU's fixed -> float table
inline sb98_u32 sb98_unorm_q(int na, int nb, int nc, int nd, int kx, int ky, int fb_shift) {
    const sb98_i64 Sx = ((sb98_i64)na * (256 - kx) + (sb98_i64)nb * kx) * (256 - ky) + ((sb98_i64)nc * (256 - kx) + (sb98_i64)nd * kx) * ky;
    sb98_i64 q = Sx >> fb_shift;
    const sb98_i64 rem = Sx - (q << fb_shift), hf = (sb98_i64)1 << (fb_shift - 1);
    if (rem > hf || (rem == hf && (q & 1))) q++;
    return (sb98_u32)q;
}

// ------------------------------------------------------------------ accumulate (mfm98.cpp: unorm8 additive blend)
// a' = min(255, nearbyint(((double)a / 255 + (double)h) * 255)) with h = the fp16 (round toward zero) source. Exact:
// a + 255 h is a multiple of 2^-24, so the double expression (error < 2^-27) rounds like the exact value except at an
// exact tie, which needs 2 h odd: only h = 0.5 stays below the clamp (a < 128); those 256 results are the blob's
// ACC_TIE table (computed by make_alu_blob98 with the reference expression; every (a, h) pair is checked there).
// Negative h (impossible: weight_scale > 0) clamps to 0.
inline sb98_u32 sb98_accum_rule(sb98_alu_t alu, sb98_u32 a, sb98_u32 h) {
#ifndef SB98_FAST   // (the fast variant binds no tables; h = 0.5 needs an accumulation scale below 2 = a 1-frame burst)
    if (h == 0x3800u) return (sb98_u32)alu[(sb98_u32)sb98_alu_i32(alu, SB98_H_ACCTIE) + a];
#else
    (void)alu;
#endif
    const sb98_u32 he = (h >> 10) & 0x1fu, hm = h & 0x3ffu;
    if (he == 31u) return (hm == 0u && (h & 0x8000u)) ? 0u : 255u;   // +inf / NaN: 255 (std::min(255, NaN) = 255)
    const sb98_i64 mant = he == 0u ? (sb98_i64)hm : (sb98_i64)(hm | 0x400u);
    const int ex = he == 0u ? 0 : (int)he - 1;         // value = mant 2^(ex - 24)
    sb98_i64 X = ((sb98_i64)a << 24) + ((h & 0x8000u) ? -(sb98_i64)255 * (mant << ex) : (sb98_i64)255 * (mant << ex));
    if (X <= 0) return 0u;
    sb98_i64 r = X >> 24;
    const sb98_i64 rem = X - (r << 24);
    if (rem > ((sb98_i64)1 << 23) || (rem == ((sb98_i64)1 << 23) && (r & 1))) r++;
    return (sb98_u32)(r > 255 ? 255 : r);
}


// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct Sb98GuideP {
    float ts[4];              // guide W, H, 1/W, 1/H
    float gains[4], blt[4];   // uniform order R, G (R row), G (B row), B
    float border[4];          // frame_border_padded (2.5 raw px)
    float nsb[4];             // noise_texture_scale_bias
    float cov1[4], cov2[4];   // covariance_parameters1 / 2
    float cov_rg_f[4];
    float cov_b_f[2];
    float clip;               // green_clipping_point
    float force_rgb;
    float green_ratio;        // green-only trigger: gvar > green_ratio * gvn (shader constant 3; tunable)
    int W, H, GW, GH;
    int swz;                  // extracted-texel swizzle (0 RGGB .xyzw, 1 BGGR .wzyx, 2 GRBG .yxwz, 3 GBRG .zwxy)
    int g01swap;              // BGGR / GBRG: green_0 = .z, green_1 = .y
};
struct Sb98BaseRefP {
    float ts[4];   // guide W, H, 1/W, 1/H
    int GW, GH;
    int biquad;    // 1: biquadratic |texel| sampling (sb98_biquad_abs) instead of the B-spline bicubic
};
struct Sb98RejectP {
    float ts[4];              // guide W, H, 1/W, 1/H
    float fso[4];             // flow_scale_offset
    float unb_scale[2];
    float unb_thresh;         // unblocker_reduction_threshold
    float nsb[4];
    float border[4];          // frame_border_padded (1.5 raw px)
    float boost, boost_var, motion_thresh;
    float cdm[2];             // color_difference_multiplier (rgb, green-only)
    float k_green, k_rgb;     // kFilterVarianceScale (green-only, rgb)
    float pre[6];             // global pre-alignment (NOT RCam's): flow += (pre0 u + pre1 v + pre2, pre3 u + pre4 v + pre5)
    int pre_on;               //   in texture units, added to the residual tile flow; 0 = RCam's exact path
    int W, H, GW, GH, tw, th, uw, uh;
    int biquad;               // 1: biquadratic sampling of the alternate frame (sb98_biquad_abs)
};
struct Sb98DilateP {
    float ts[4];              // guide W, H, 1/W, 1/H (the rejection texture)
    float bias;               // (sum - bias) * inv_div: RCam 0.2, 1 / 2 (tunable)
    float inv_div;
    int GW, GH, QW, QH;
};
struct Sb98AccumP {
    float scale;              // accumulated_weight_scale
    int QW, QH;               // the accumulated mask (the output grid of this pass)
    int MW, MH;               // APP: the dilated mask it reads (RCam: QW x QH; the 6.3 robustness: the guide size)
};
struct Sb98MergeP {
    float ts[4];              // guide W, H, 1/W, 1/H
    float fso[4];
    float gains[4], blt[4];
    float border[4];          // 1.5 raw px
    float cov_rg[4], cov_b[2];
    float frame_w;            // frame_info.w (0 for the base frame)
    float pre[6];             // global pre-alignment (as Sb98RejectP); pre_on 0 = RCam's exact path
    int pre_on;
    int W, H, GW, GH, QW, QH, tw, th;
    int type_off_x, type_off_y;   // CFA type offset (RGGB (1,1), GRBG (0,1), GBRG (1,0), BGGR (0,0))
    int OW, y0, rows;         // output grid width, band start row, band rows
    int is_base;              // the base frame: zero flow, no frame weight
};
struct Sb98NormP {
    float a_scale, a_bias;
    int OW, y0, rows, QW, QH;
};

// float constants of the reference's expressions (checked by make_alu_blob98 against the C++ literals)
#define SB98_K_1_9 sb98_bitsf(0x3de38e39u)
#define SB98_K_1_18 sb98_bitsf(0x3d638e39u)
#define SB98_K_1_3 sb98_bitsf(0x3eaaaaabu)
#define SB98_K_1_6 sb98_bitsf(0x3e2aaaabu)
#define SB98_K_1EM4 sb98_bitsf(0x38d1b717u)   // 0.0001f
#define SB98_K_1EM6 sb98_bitsf(0x358637bdu)   // 1.0e-6f
#define SB98_K_5EM5 sb98_bitsf(0x3851b717u)   // 0.00005f
#define SB98_K_1EM7 sb98_bitsf(0x33d6bf95u)   // 0.0000001f

// ------------------------------------------------------------------ texel access (clamp to edge)
// extracted Bayer texture value of a raw sample (s98::extract_texel): fp16 (toward zero) of v + 1e-4
inline float sb98_ext(sb98_u32 v) { return sb98_h2f(sb98_f2h((float)v + SB98_K_1EM4, true)); }
// component comp (0 TL, 1 TR, 2 BL, 3 BR) of extracted texel (tx, ty), clamped to the texture
inline float sb98_ext_px(SB98_DEV const sb98_u16 *raw, int W, int GW, int GH, int tx, int ty, int comp) {
    tx = sb98_clampi(tx, 0, GW - 1);
    ty = sb98_clampi(ty, 0, GH - 1);
    return sb98_ext((sb98_u32)raw[(sb98_i64)(2 * ty + (comp >> 1)) * W + 2 * tx + (comp & 1)]);
}
inline float sb98_h4_px(SB98_DEV const sb98_u16 *t, int w, int h, int x, int y, int c) {
    return sb98_h2f((sb98_u32)t[((sb98_i64)sb98_clampi(y, 0, h - 1) * w + sb98_clampi(x, 0, w - 1)) * 4 + c]);
}
inline int sb98_u8_px(SB98_DEV const sb98_u8 *t, int w, int h, int x, int y) {
    return (int)t[(sb98_i64)sb98_clampi(y, 0, h - 1) * w + sb98_clampi(x, 0, w - 1)];
}
inline sb98_u32 sb98_cov_px(SB98_DEV const sb98_u32 *t, int w, int h, int x, int y) {
    return t[(sb98_i64)sb98_clampi(y, 0, h - 1) * w + sb98_clampi(x, 0, w - 1)];
}
// gpu::gather (component 0) of an R8 texture, values as the reference stores them (code / 255.0f):
// (x0,y1), (x1,y1), )SB98",
R"SB98((x1,y0), (x0,y0)
inline void sb98_gather_u8(sb98_alu_t alu, SB98_DEV const sb98_u8 *t, int w, int h, float u, float v, SB98_THREAD float *out) {
    const Sb98Fix fx = sb98_fixcoord(u, w), fy = sb98_fixcoord(v, h);
#ifdef SB98_FAST_TEX
    (void)alu;
    out[0] = sb98_fast_divc((float)sb98_u8_px(t, w, h, fx.i0, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[1] = sb98_fast_divc((float)sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[2] = sb98_fast_divc((float)sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0), 255.0f, 1.0f / 255.0f);
    out[3] = sb98_fast_divc((float)sb98_u8_px(t, w, h, fx.i0, fy.i0), 255.0f, 1.0f / 255.0f);
    return;
#endif
    out[0] = sb98_alu_f32(alu, SB98_H_U8TOF, (sb98_u32)sb98_u8_px(t, w, h, fx.i0, fy.i0 + 1));
    out[1] = sb98_alu_f32(alu, SB98_H_U8TOF, (sb98_u32)sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1));
    out[2] = sb98_alu_f32(alu, SB98_H_U8TOF, (sb98_u32)sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0));
    out[3] = sb98_alu_f32(alu, SB98_H_U8TOF, (sb98_u32)sb98_u8_px(t, w, h, fx.i0, fy.i0));
}
// bilinear of an RGBA16F texture (4 channels)
inline void sb98_sample_h4(SB98_DEV const sb98_u16 *t, int w, int h, float u, float v, SB98_THREAD float *out) {
    const Sb98Fix fx = sb98_fixcoord(u, w), fy = sb98_fixcoord(v, h);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < 4; ++c)
        out[c] = sb98_f16_bilerp(sb98_h4_px(t, w, h, fx.i0, fy.i0, c), sb98_h4_px(t, w, h, fx.i0 + 1, fy.i0, c),
                                 sb98_h4_px(t, w, h, fx.i0, fy.i0 + 1, c), sb98_h4_px(t, w, h, fx.i0 + 1, fy.i0 + 1, c), W0, W1, W2, W3);
}
// bilinear of an R8 unorm texture
inline float sb98_sample_u8(sb98_alu_t alu, SB98_DEV const sb98_u8 *t, int w, int h, float u, float v) {
    const Sb98Fix fx = sb98_fixcoord(u, w), fy = sb98_fixcoord(v, h);
    const sb98_u32 q = sb98_unorm_q(sb98_u8_px(t, w, h, fx.i0, fy.i0), sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                    sb98_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb98_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB98_FAST_TEX
    (void)alu;
    return sb98_fast_divc((float)q, 65280.0f, 1.0f / 65280.0f);   // q / (256 * 255)
#else
    return sb98_alu_f32(alu, SB98_H_UNORM8, q);
#endif
}
// bilinear of the RGB10_A2 covariance texture (3 channels)
inline void sb98_sample_cov(sb98_alu_t alu, SB98_DEV const sb98_u32 *t, int w, int h, float u, float v, SB98_THREAD float *out) {
    const Sb98Fix fx = sb98_fixcoord(u, w), fy = sb98_fixcoord(v, h);
    const sb98_u32 a = sb98_cov_px(t, w, h, fx.i0, fy.i0), b = sb98_cov_px(t, w, h, fx.i0 + 1, fy.i0);
    const sb98_u32 c = sb98_cov_px(t, w, h, fx.i0, fy.i0 + 1), d = sb98_cov_px(t, w, h, fx.i0 + 1, fy.i0 + 1);
    for (int ch = 0; ch < 3; ++ch) {
        const int s = 10 * ch;
        const sb98_u32 q = sb98_unorm_q((int)((a >> s) & 1023u), (int)((b >> s) & 1023u), (int)((c >> s) & 1023u),
                                        (int)((d >> s) & 1023u), fx.k, fy.k, 9);
#ifdef SB98_FAST_TEX
        out[ch] = sb98_fast_divc((float)q, 130944.0f, 1.0f / 130944.0f);   // q / (128 * 1023)
#else
        out[ch] = sb98_alu_f32(alu, SB98_H_UNORM10, q);
#endif
    }
}
// the 10 x 2 RGBA32F noise LUT (lerp_mode 5)
inline void sb98_sample_lut(SB98_DEV const float *lut, float u, float v, SB98_THREAD float *out) {
    const Sb98Fix fx = sb98_fixcoord(u, 10), fy = sb98_fixcoord(v, 2);
    const int x0 = sb98_clampi(fx.i0, 0, 9), x1 = sb98_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb98_clampi(fy.i0, 0, 1), y1 = sb98_clampi(fy.i0 + 1, 0, 1);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb98_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                                 lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}

// ------------------------------------------------------------------ shared pieces of the passes
inline void sb98_mirror(SB98_THREAD float &u, SB98_THREAD float &v, float b0, float b1, float b2, float b3) {
    if (u <= b0) u = 2.0f * b0 - u;
    if (v <= b1) v = 2.0f * b1 - v;
    if (u > b2) u = 2.0f * b2 - u;
    if (v > b3) v = 2.0f * b3 - v;
}
inline float sb98_dot13(float x, float y, float z) { return ((x + y) + z) * SB98_K_1_3; }
// B-spline bicubic of |texel| through four bilinear taps (passes98.h bicubic_abs) on an RGBA16F texture
#define SB98_INV1024 0.0009765625f   // x / 1024.0 (exact power of two)
inline void sb98_bicubic_abs(sb98_alu_t alu, SB98_DEV const sb98_u16 *t, int w, int h, float u, float v, float ts0, float ts1,
                             float ts2, float ts3, SB98_THREAD float *out) {
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u, v};
    const float tsz[2] = {ts0, ts1}, tsi[2] = {ts2, ts3};
    for (int a = 0; a < 2; ++a) {
        const float x = sb98_mad(uv[a], tsz[a], 0.5f);
        const float iuv = sb98_floor(x);
        const float f = x - iuv;
        const float s6 = SB98_K_1_6;
        const float w0 = s6 * sb98_mad(f, sb98_mad(f, -f + 3.0f, -3.0f), 1.0f);
        const float w1 = s6 * sb98_mad(f * f, sb98_mad(3.0f, f, -6.0f), 4.0f);
        const float w2 = s6 * sb98_mad(f, sb98_mad(f, sb98_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
        const float ff = f * f;
        const float w3 = s6 * (ff * f);
        g0[a] = w0 + w1;
        g1[a] = w2 + w3;
        const float h0 = -1.0f + sb98_g_div(alu, w1, g0[a]);
        const float h1 = 1.0f + sb98_g_div(alu, w3, g1[a]);
        const float a0 = iuv + h0, a1 = iuv + h1;
        p00[a] = (a0 - 0.5f) * tsi[a];
        p11[a] = (a1 - 0.5f) * tsi[a];
    }
    float s0[4], s1[4], s2[4], s3[4];
    sb98_sample_h4(t, w, h, p00[0], p00[1], s0);
    sb98_sample_h4(t, w, h, p11[0], p00[1], s1);
    sb98_sample_h4(t, w, h, p00[0], p11[1], s2);
    sb98_sample_h4(t, w, h, p11[0], p11[1], s3);
    for (int k = 0; k < 4; ++k) {
        const float top = sb98_mad(g0[0], sb98_fabs(s0[k]), g1[0] * sb98_fabs(s1[k]));
        const float bot = sb98_mad(g0[0], sb98_fabs(s2[k]), g1[0] * sb98_fabs(s3[k]));
        out[k] = sb98_mad(g0[1], top, g1[1] * bot);
    }
}

// Dodgson approximating quadratic of |texel| through four bilinear taps (RCam 8.4 SampleBiquadraticAbsolute, the
// sampler of its REJECTION_ONLY build): per axis c = f^2 - f + 1/2, f = fract(uv * size); taps at uv -/+ c texels;
// the mean of the four |taps|. A 3 x 3 footprint (weights 1/8, 3/4, 1/8 on a texel centre) vs the bicubic's 4 x 4.
inline void sb98_biquad_abs(SB98_DEV const sb98_u16 *t, int w, int h, float u, float v, float ts0, float ts1, float ts2,
                          float ts3, SB98_THREAD float *out) {
    const float xu = u * ts0, xv = v * ts1;
    const float fu = xu - sb98_floor(xu), fv = xv - sb98_floor(xv);
    const float cu = sb98_mad(fu, fu, -fu) + 0.5f, cv = sb98_mad(fv, fv, -fv) + 0.5f;
    const float u0 = sb98_mad(-cu, ts2, u), u1 = sb98_mad(cu, ts2, u);
    const float v0 = sb98_mad(-cv, ts3, v), v1 = sb98_mad(cv, ts3, v);
    float s0[4], s1[4], s2[4], s3[4];
    sb98_sample_h4(t, w, h, u0, v0, s0);
    sb98_sample_h4(t, w, h, u0, v1, s1);
    sb98_sample_h4(t, w, h, u1, v1, s2);
    sb98_sample_h4(t, w, h, u1, v0, s3);
    for (int k = 0; k < 4; ++k)
        out[k] = (((sb98_fabs(s0[k]) + sb98_fabs(s1[k])) + sb98_fabs(s2[k])) + sb98_fabs(s3[k])) * 0.25f;
}

// ------------------------------------------------------------------ guide pass (passes98.h guide_pixel)
// writes the RGBA16F guide (toward zero) and the RGB10_A2 covariance codes of one guide pixel
inline void sb98_guide_pixel(sb98_alu_t alu, Sb98GuideP P, SB98_DEV const sb98_u16 *raw, SB98_DEV const float *lut, float tcx,
                             float tcy, SB98_THREAD sb98_u32 *guide_h4, SB98_THREAD sb98_u32 &cov_code) {
    float u = tcx, v = tcy;
    sb98_mirror(u, v, P.border[0], P.border[1], P.border[2], P.border[3]);
    float m0[3] = {0.0f, 0.0f, 0.0f}, m1[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0.0f, 0.0f, 0.0f};
    float m0g = 0.0f, m1g = 0.0f, center_green = 0.0f;
    float g0v[9], g1v[9];
    const float Wt[3] = {0.25f, 0.5f, 0.25f};
    for (int y = -1; y <= 1; ++y) {
        const float py = v + P.ts[3] * (float)y;
        const int ty = sb98_nearest_index(py, P.GH);
        float vals[3][4];
        for (int q = 0; q < 3; ++q) {
            const float px = u + (q == 0 ? -P.ts[2] : (q == 2 ? P.ts[2] : 0.0f));
            const int tx = sb98_nearest_index(px, P.GW);
            float t[4];
            for (int k = 0; k < 4; ++k) t[k] = (float)(sb98_u32)sb98_ext_px(raw, P.W, P.GW, P.GH, tx, ty, k);   // uvec4(texture())
            // swizzle of the Bayer variant
            float s[4];
            if (P.swz == 1) { s[0] = t[3]; s[1] = t[2]; s[2] = t[1]; s[3] = t[0]; }
            else if (P.swz == 2) { s[0] = t[1]; s[1] = t[0]; s[2] = t[3]; s[3] = t[2]; }
            else if (P.swz == 3) { s[0] = t[2]; s[1] = t[3]; s[2] = t[0]; s[3] = t[1]; }
            else { s[0] = t[0]; s[1] = t[1]; s[2] = t[2]; s[3] = t[3]; }
            for (int k = 0; k < 4; ++k) vals[q][k] = sb98_mad(s[k], P.gains[k], P.blt[k]);
        }
        for (int x = -1; x <= 1; ++x) {
            float q4[4], lin[4];
            for (int k = 0; k < 4; ++k) {
                lin[k] = sb98_max(0.0f, vals[x + 1][k]);
                q4[k] = sb98_g_sqrt(alu, lin[k]);
            }
            const float rgb[3] = {q4[0], 0.5f * (q4[1] + q4[2]), q4[3]};
            const int idx = (y + 1) * 3 + x + 1;
            g0v[idx] = P.g01swap ? q4[2] : q4[1];
            g1v[idx] = P.g01swap ? q4[1] : q4[2];
            const float w = Wt[x + 1] * Wt[y + 1];
            for (int c = 0; c < 3; ++c) avg[c] = sb98_mad(rgb[c], w, avg[c]);
            if (x == 0 && y == 0) center_green = rgb[1];
            for (int c = 0; c < 3; ++c) m0[c] += rgb[c];
            // the compiler folds sqrt(v) * sqrt(v) -> v: R / B second moments and the individual greens use the
            // linear values, the averaged green is squared
            m1[0] += lin[0];
            m1[1] = sb98_mad(rgb[1], rgb[1], m1[1]);
            m1[2] += lin[3];
            m0g += q4[1] + q4[2];
            m1g += lin[1] + lin[2];
        }
    }
    float rgbvar[3];
    for (int c = 0; c < 3; ++c) {
        m0[c] = m0[c] * SB98_K_1_9;
        m1[c] = m1[c] * SB98_K_1_9;
        const float sq = m0[c] * m0[c];
        rgbvar[c] = sb98_max(0.0f, m1[c] - sq);
    }
    m0g = m0g * SB98_K_1_18;
    m1g = m1g * SB98_K_1_18;
    const float sqg = m0g * m0g;
    const float gvar = sb98_max(0.0f, m1g - sqg);
    const float luma = sb98_mad(avg[2], 0.25f, sb98_mad(avg[1], 0.5f, avg[0] * 0.25f));
    const float nu = sb98_mad(luma, P.nsb[0], P.nsb[2]);
    const float nv = sb98_mad(1.0f, P.nsb[1], P.nsb[3]);
    float ln[4];
    sb98_sample_lut(lut, nu, nv, ln);
    const float gvn = 2.0f * ln[1];
    float rc[3], rvar;
    if (gvar > P.green_ratio * gvn && P.force_rgb == 0.0f) {
        rc[0] = avg[0]; rc[1] = center_green; rc[2] = avg[2];
        rvar = -sb98_max(rgbvar[1], gvar);
    } else {
        rc[0] = avg[0]; rc[1] = avg[1]; rc[2] = avg[2];
        rvar = sb98_dot13(rgbvar[0], rgbvar[1], rgbvar[2]);
    }
    if (center_green >= P.clip) { rc[0] = 10000.0f; rc[1] = 10000.0f; rc[2] = 10000.0f; }
    // structure tensor from the two green planes (16 derivative sites)
    float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float g00 = g0v[y * 3 + x], g01 = g0v[y * 3 + x + 1];
            const float g10 = g1v[y * 3 + x], g11 = g1v[y * 3 + x + 1];
            const float g20 = g0v[(y + 1) * 3 + x], g21 = g0v[(y + 1) * 3 + x + 1];
            const float g30 = g1v[(y + 1) * 3 + x], g31 = g1v[(y + 1) * 3 + x + 1];
            float dx[4], dy[4];
            dx[0] = 0.5f * ((g11 - g00) + (g20 - g10)); dy[0] = 0.5f)SB98",
R"SB98( * ((g00 - g10) + (g11 - g20));
            dx[1] = 0.5f * ((g21 - g11) + (g31 - g20)); dy[1] = 0.5f * ((g21 - g31) + (g11 - g20));
            dx[2] = 0.5f * (g21 - g00); dy[2] = 0.5f * (g01 - g20);
            dx[3] = 0.5f * (g31 - g10); dy[3] = 0.5f * (g11 - g30);
            for (int i = 0; i < 4; ++i) {
                st0 = sb98_mad(dx[i], dx[i], st0);
                st1 = sb98_mad(dy[i], dy[i], st1);
                st2 = sb98_mad(dx[i], dy[i], st2);
            }
        }
    st0 = st0 * 0.0625f; st1 = st1 * 0.0625f; st2 = st2 * 0.0625f;   // / 16.0f (exact)
    const float nterm = 0.75f;
    const float c0 = 0.5f * (st0 + st1), c1 = 0.5f * (st1 - st0);
    const float sxx = c0 + st2, syy = c0 - st2, sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sxy4 = 4.0f * sxy;
    const float sqd = sb98_g_sqrt(alu, sb98_max(sb98_mad(diff, diff, sxy4 * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f;
    const float e2 = (trace - sqd) * 0.5f;
    float ev1[2] = {1.0f, 0.0f}, ev2[2] = {0.0f, 1.0f};
    if (sb98_fabs(sxy) > SB98_K_1EM4) {
        const float a = sxy, b = e1 - sxx;
        const float inv = sb98_g_rsq(alu, sb98_mad(b, b, a * a));
        const float sg = sxy > 0.0f ? 1.0f : (sxy < 0.0f ? -1.0f : 0.0f);
        ev1[0] = (a * inv) * -sg;
        ev1[1] = (b * inv) * -sg;
        ev2[0] = -ev1[1];
        ev2[1] = ev1[0];
    } else if (sxx < syy) {
        ev1[0] = 0.0f; ev1[1] = 1.0f; ev2[0] = 1.0f; ev2[1] = 0.0f;
    }
    const float sv1 = sb98_g_sqrt(alu, e1), sv2 = sb98_g_sqrt(alu, sb98_max(e2, 0.0f));
    const float ncorr = nterm * gvn;
    e1 = e1 * sb98_g_div(alu, e1, e1 + ncorr);
    const float sv1d = sb98_g_sqrt(alu, e1);
    const float coherence = sb98_g_div(alu, sv1 - sv2, (sv1 + sv2) + SB98_K_1EM6);
    const float strength = sv1d;
    const float gstd = sb98_g_sqrt(alu, sb98_g_div(alu, gvar * gvar, gvar + gvn));
    const float dom = sb98_max(strength, gstd) - P.cov1[2];
    const float blur = sb98_clamp01(1.0f - dom * P.cov2[1]);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    const float tmix = sb98_min(coherence, strength * 5.0f);
    const float aniso = base + (shr - base) * tmix;
    const float s1 = aniso + (bls - aniso) * blur;
    const float m2 = base + (str - base) * coherence;
    const float s2 = m2 + (bls - m2) * blur;
    const float l1 = s1 * s1, l2 = s2 * s2;
    // transpose(R) * diag(l1, l2) * R as the reference GPU's compiler evaluates it (fused where shown)
    const float p00a = ev1[0] * l1, p00b = ev1[1] * l2;
    const float rr00 = sb98_fma(p00b, ev1[1], p00a * ev1[0]);
    const float p11a = ev2[0] * l1, p11b = ev2[1] * l2;
    const float rr11 = sb98_fma(p11b, ev2[1], p11a * ev2[0]);
    const float p01 = ev1[1] * l1;
    const float rr01 = ev1[0] * sb98_fma(ev1[1], l2, -p01);
    const sb98_u32 c0q = sb98_to_unorm10(sb98_clamp01(sb98_mad(rr00, P.cov_rg_f[1], P.cov_rg_f[0])));
    const sb98_u32 c1q = sb98_to_unorm10(sb98_clamp01(sb98_mad(rr11, P.cov_rg_f[3], P.cov_rg_f[2])));
    const sb98_u32 c2q = sb98_to_unorm10(sb98_clamp01(sb98_mad(rr01, P.cov_b_f[1], P.cov_b_f[0])));
    cov_code = c0q | (c1q << 10) | (c2q << 20);
    guide_h4[0] = sb98_f2h(rc[0], true);
    guide_h4[1] = sb98_f2h(rc[1], true);
    guide_h4[2] = sb98_f2h(rc[2], true);
    guide_h4[3] = sb98_f2h(rvar * 1024.0f, true);   // 9.8: the variance is stored x 1024 (fp16 headroom)
}

// ------------------------------------------------------------------ base reference filter (passes98.h base_ref_pixel)
inline void sb98_baseref_pixel(sb98_alu_t alu, Sb98BaseRefP P, SB98_DEV const sb98_u16 *guide0, float tcx, float tcy,
                               SB98_THREAD sb98_u32 *out_h4) {
    float out[4], c[4];
    if (P.biquad != 0) sb98_biquad_abs(guide0, P.GW, P.GH, tcx, tcy, P.ts[0], P.ts[1], P.ts[2], P.ts[3], out);
    else sb98_bicubic_abs(alu, guide0, P.GW, P.GH, tcx, tcy, P.ts[0], P.ts[1], P.ts[2], P.ts[3], out);
    sb98_sample_h4(guide0, P.GW, P.GH, tcx, tcy, c);
    if (c[3] < 0.0f) out[3] = -out[3];
    for (int i = 0; i < 4; ++i) out_h4[i] = sb98_f2h(out[i], true);
}

// ------------------------------------------------------------------ rejection (passes98.h rejection_pixel) -> R8 code of 1 - w
inline sb98_u32 sb98_reject_pixel(sb98_alu_t alu, Sb98RejectP P, SB98_DEV const sb98_u16 *baseref, SB98_DEV const sb98_u16 *alt,
                                  SB98_DEV const sb98_u16 *flow, SB98_DEV const sb98_u8 *unb, SB98_DEV const float *lut,
                                  float tcx, float tcy) {
    const int fxi = sb98_nearest_index(sb98_mad(tcx, P.fso[0], P.fso[2]), P.tw);
    const int fyi = sb98_nearest_index(sb98_mad(tcy, P.fso[1], P.fso[3]), P.th);
    const sb98_i64 fo = ((sb98_i64)fyi * P.tw + fxi) * 4;
    float fl0 = sb98_h2f(flow[fo]), fl1 = sb98_h2f(flow[fo + 1]);
    const float fl2 = sb98_h2f(flow[fo + 2]);
    if (P.pre_on != 0) {   // global pre-alignment (not RCam's): the model's per-pixel displacement + the residual tile flow
        fl0 = fl0 + sb98_mad(tcx, P.pre[0], sb98_mad(tcy, P.pre[1], P.pre[2]));
        fl1 = fl1 + sb98_mad(tcx, P.pre[3], sb98_mad(tcy, P.pre[4], P.pre[5]));
    }
    float wu = tcx + fl0, wv = tcy + fl1;
    sb98_mirror(wu, wv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float unblocker = sb98_sample_u8(alu, unb, P.uw, P.uh, tcx * P.unb_scale[0], tcy * P.unb_scale[1]);
    const float lfv = fl2;
    bool prior = false;
    if (lfv < P.unb_thresh) unblocker = 0.0f;
    if (lfv > P.motion_thresh) prior = true;
    float R[4];
    sb98_sample_h4(baseref, P.GW, P.GH, tcx, tcy, R);
    const bool green_only = R[3] < 0.0f;
    R[3] = sb98_fabs(R[3]) * SB98_INV1024;   // 9.8: the guide stores variance x 1024
    float C[4];
    if (P.biquad != 0) sb98_biquad_abs(alt, P.GW, P.GH, wu, wv, P.ts[0], P.ts[1], P.ts[2], P.ts[3], C);
    else sb98_bicubic_abs(alu, alt, P.GW, P.GH, wu, wv, P.ts[0], P.ts[1], P.ts[2], P.ts[3], C);
    C[3] = C[3] * SB98_INV1024;
    const float luma = green_only ? R[1] : sb98_dot13(R[0], R[1], R[2]);
    float n0[4], n1[4];
    const float lu = sb98_mad(luma, P.nsb[0], P.nsb[2]);
    sb98_sample_lut(lut, lu, sb98_mad(0.0f, P.nsb[1], P.nsb[3]), n0);
    sb98_sample_lut(lut, lu, sb98_mad(1.0f, P.nsb[1], P.nsb[3]), n1);
    const float k = green_only ? P.k_green : P.k_rgb;
    float rn[3], cn[3];
    for (int c = 0; c < 3; ++c) { rn[c] = n0[c] * k; cn[c] = n1[c] * k; }
    R[3] = R[3] * k;
    C[3] = C[3] * k;
    float pv = sb98_min(R[3], C[3]);
    const float minv = green_only ? rn[1] : sb98_dot13(rn[0], rn[1], rn[2]);
    float boost = 1.0f;
    if (R[3] > P.boost_var * minv && prior) boost = P.boost;
    float nvar[3];
    for (int c = 0; c < 3; ++c) nvar[c] = rn[c] + cn[c];
    pv = pv * 2.0f;
    float d2[3];
    for (int c = 0; c < 3; ++c) {
        const float d = C[c] - R[c];
        const float dd = d * d;
        d2[c] = sb98_max(0.0f, dd - nvar[c]);
        d2[c] = sb98_g_div(alu, d2[c], sb98_max(pv, nvar[c]));
    }
    float dist = green_only ? P.cdm[1] * d2[1] : P.cdm[0] * sb98_dot13(d2[0], d2[1], d2[2]);
    dist = dist * boost;
    const float w = sb98_g_exp2(alu, sb98_min(-dist, 0.0f));
    const float weight = sb98_min(1.0f - unblocker, w);
    return sb98_to_unorm8(1.0f - weight);
}

// ------------------------------------------------------------------ dilate (passes98.h dilate_pixel), quarter resolution
// 5 x 5 rejection texels around the output centre; 1 - (sum - 0.2) / 2 -> R8 code
inline sb98_u32 sb98_dilate_pixel(sb98_alu_t alu, Sb98DilateP P, SB98_DEV const sb98_u8 *rej, float tcx, float tcy) {
    float r = 0.0f, g[4];
#define SB98_G(ox, oy) sb98_gather_u8(alu, rej, P.GW, P.GH, sb98_mad(ox, P.ts[2], tcx), sb98_mad(oy, P.ts[3], tcy), g)
#define SB98_D4 (((g[0] + g[1]) + g[2]) + g[3])
    SB98_G(-1.5f, -1.5f); r += SB98_D4;
    SB98_G(0.5f, -1.5f); r += SB98_D4;
    SB98_G(1.5f, -1.5f); r += g[2]; r += g[1];
    SB98_G(-1.5f, 0.5f); r += SB98_D4;
    SB98_G(0.5f, 0.5f); r += SB98_D4;
    SB98_G(1.5f, 0.5f); r += g[2]; r += g[1];
    SB98_G(-1.5f, 1.5f); r += g[0]; r += g[1];
    SB98_G(0.5f, 1.5f); r += g[0]; r += g[1];
    SB98_G(1.5f, 1.5f); r += g[1];
#undef SB98_G
#undef SB98_D4
    r = r - P.bias;
    r = r * P.inv_div;   // RCam: r / 2.0f (= r * 0.5f exactly)
    return sb98_to_unorm8(1.0f - r);
}

// ------------------------------------------------------------------ accumulate (mfm98.cpp: unorm8 ONE,ONE blend)
// d = texture(dilated) at the quarter-res fragment, src = d * rcp(scale) exported as fp16 (toward zero), added to the
// R8 accumulated mask with the reference's rule (sb98_accum_rule)
inline sb98_u32 sb98_accum_pixel(sb98_alu_t alu, Sb98AccumP P, SB98_DEV const sb98_u8 *dil, float tcx, float tcy, sb98_u32 accum) {
    const float d = sb98_sample_u8(alu, dil, P.MW, P.MH, tcx, tcy);
    const float src = sb98_g_div(alu, d, P.scale);
    return sb98_accum_rule(alu, accum, sb98_f2h(src, true));
}

// ------------------------------------------------------------------ merge (passes98.h merge_pixel + blend_add16)
// Kernel weight of tap (i, j) (offsets i - 1, j - 1). The reference GPU's compiler evaluates the cross term of RCam's
// kernel distance ox*ox*cx + oy*oy*cy + ox*oy*cz*2 per unrolled tap as ox * (oy * cz) when the tap has an x offset,
// (ox * cz) * oy for the centre column's upper / lower taps, (ox * oy) * cz for the centre tap.
inline float sb98_kernel_weight(sb98_alu_t alu, int i, int j, float subx, float suby, float cx, float cy, float cz) {
    const float ox = subx + (float)(i - 1), oy = suby + (float)(j - 1);
    float cross;
    if (i != 1) cross = ox * (oy * cz);
    else if (j != 1) cross = (ox * cz) * oy;
    else cross = (ox * oy) * cz;
    const float t1 = (ox * ox) * cx;
    const float t2 = (oy * oy) * cy;
    const float kd = (t1 + t2) + cross * 2.0f;
    return sb98_g_exp2(alu, -0.5f * kd) + SB98_K_5EM5;
}
// one frame's contribution to output pixel (tcx, tcy), added to the six fp16 accumulators (blend: source exported to
// fp16 toward zero, sum toward zero)
inline void sb98_merge_pixel(sb98_alu_t alu, Sb98MergeP P, SB98_DEV const sb98_u16 *raw, SB98_DEV const sb98_u32 *cov,
                             SB98_DEV const sb98_u8 *dil, SB98_DEV const sb98_u16 *flow, float tcx, float tcy,
                             SB98_THREAD sb98_u32 *acc6) {
    float fw = 1.0f;
    if (P.frame_w != 0.0f) fw = sb98_sample_u8(alu, dil, P.QW, P.QH, tcx, tcy);
    float fl0 = 0.0f, fl1 = 0.0f;
    if (!P.is_base) {   // the base frame's flow texture is RCam's 4 x 4 zero texture
        const int fxi = sb98_nearest_index(sb98_mad(tcx, P.fso[0], P.fso[2]), P.tw);
        const int fyi = sb98_nearest_index(sb98_mad(tcy, P.fso[1], P.fso[3]), P.th);
        const sb98_i64 fo = ((sb98_i64)fyi * P.tw + fxi) * 4;
        fl0 = sb98_h2f(flow[fo]);
        fl1 = sb98_h2f(flow[fo + 1]);
        if (P.pre_on != 0) {   // global pre-alignment (not RCam's), as in the rejection pass
            fl0 = fl0 + sb98_mad(tcx, P.pre[0], sb98_mad(tcy, P.pre[1], P.pre[2]));
            fl1 = fl1 + sb98_mad(tcx, P.pre[3], sb98_mad(tcy, P.pre[4], P.pre[5]));
        }
    }
    float su = tcx + fl0, sv = tcy + fl1;
    sb98_mirror(su, sv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float cvs[3];
    sb98_sample_cov(alu, cov, P.GW, P.GH, su, sv, cvs);
    const float cx = sb98_mad(cvs[0], P.cov_rg[1], P.cov_rg[0]);
    const float cy = sb98_mad(cvs[1], P.cov_rg[3], P.cov_rg[2]);
    const float cz = sb98_mad(cvs[2], P.cov_b[1], P.cov_b[0]);
    const float csx = su * (P.ts[0] * 2.0f), csy = sv * (P.ts[1] * 2.0f);
    const int px = (int)csx, py = (int)csy;
    const float subx = (sb98_floor(csx) + 0.5f) - csx, suby = (sb98_floor(csy) + 0.5f) - csy;
    // 3x3 raw values m[i][j] = pixel (px + i - 1, py + j - 1) read from the extracted texture (texel clamped, the
    // component by the pixel's position in its quad)
    float m[3][3], w[3][3];
    for (int j = 0; j < 3; ++j)
     )SB98",
R"SB98(   for (int i = 0; i < 3; ++i) {
            const int X = px + i - 1, Y = py + j - 1;
            m[i][j] = sb98_ext_px(raw, P.W, P.GW, P.GH, X >> 1, Y >> 1, ((Y & 1) << 1) | (X & 1));
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[i][j] = sb98_kernel_weight(alu, i, j, subx, suby, cx, cy, cz);
    const int type = (((py + P.type_off_y) & 1) << 1) + ((px + P.type_off_x) & 1);
    // gains reorder per type: rgba, grab, barg, abgr
    int ro[4];
    if (type == 0) { ro[0] = 0; ro[1] = 1; ro[2] = 2; ro[3] = 3; }
    else if (type == 1) { ro[0] = 1; ro[1] = 0; ro[2] = 3; ro[3] = 2; }
    else if (type == 2) { ro[0] = 2; ro[1] = 3; ro[2] = 0; ro[3] = 1; }
    else { ro[0] = 3; ro[1] = 2; ro[2] = 1; ro[3] = 0; }
    const float gr[4] = {P.gains[ro[0]], P.gains[ro[1]], P.gains[ro[2]], P.gains[ro[3]]};
    const float br[4] = {P.blt[ro[0]], P.blt[ro[1]], P.blt[ro[2]], P.blt[ro[3]]};
    float I[4], Wr[4];
    {
        const float a0 = sb98_mad(m[0][0], gr[0], br[0]), a1 = sb98_mad(m[0][2], gr[0], br[0]);
        const float a2 = sb98_mad(m[2][0], gr[0], br[0]), a3 = sb98_mad(m[2][2], gr[0], br[0]);
        // the 4-term corner dot product is compiled as a fused chain (the 2-term ones are not)
        I[0] = sb98_fma(a3, w[2][2], sb98_fma(a2, w[2][0], sb98_fma(a1, w[0][2], a0 * w[0][0])));
        const float b0 = sb98_mad(m[1][0], gr[1], br[1]), b1 = sb98_mad(m[1][2], gr[1], br[1]);
        const float pb0 = b0 * w[1][0], pb1 = b1 * w[1][2];
        I[1] = pb0 + pb1;
        const float c0 = sb98_mad(m[0][1], gr[2], br[2]), c1 = sb98_mad(m[2][1], gr[2], br[2]);
        const float pc0 = c0 * w[0][1], pc1 = c1 * w[2][1];
        I[2] = pc0 + pc1;
        I[3] = sb98_mad(m[1][1], gr[3], br[3]) * w[1][1];
        Wr[0] = ((w[0][0] + w[0][2]) + w[2][0]) + w[2][2];
        Wr[1] = w[1][0] + w[1][2];
        Wr[2] = w[0][1] + w[2][1];
        Wr[3] = w[1][1];
    }
    const float Is0 = I[ro[0]], Is1 = I[ro[1]], Is2 = I[ro[2]], Is3 = I[ro[3]];
    const float Ws0 = Wr[ro[0]], Ws1 = Wr[ro[1]], Ws2 = Wr[ro[2]], Ws3 = Wr[ro[3]];
    float src[6];
    src[0] = Is0 * fw;
    src[1] = (Is1 + Is2) * fw;
    src[2] = Is3 * fw;
    src[3] = Ws0 * fw;
    src[4] = (Ws1 + Ws2) * fw;
    src[5] = Ws3 * fw;
    for (int i = 0; i < 6; ++i) {
        const float s = sb98_h2f(sb98_f2h(src[i], true));
        acc6[i] = sb98_f2h(sb98_h2f(acc6[i]) + s, true);
    }
}

// ------------------------------------------------------------------ normalise (mfm98.cpp) -> RGBA16F bits
inline void sb98_norm_pixel(sb98_alu_t alu, Sb98NormP P, SB98_DEV const sb98_u8 *accum, float tcx, float tcy,
                            SB98_THREAD const sb98_u32 *acc6, SB98_THREAD sb98_u32 *out4) {
    const float al = sb98_sample_u8(alu, accum, P.QW, P.QH, tcx, tcy);
    const float alpha = sb98_mad(al, P.a_scale, P.a_bias);
    for (int c = 0; c < 3; ++c) {
        const float wsum = sb98_h2f(acc6[3 + c]);
        const float inv = sb98_q16(sb98_g_rcp(alu, sb98_max(wsum, SB98_K_1EM7)));
        out4[c] = sb98_f2h(sb98_h2f(acc6[c]) * inv, true);
    }
    out4[3] = sb98_f2h(alpha, true);
}


// guide (+ kernel covariance) of one frame: GW x GH
kernel void sb98_k_guide(constant Sb98GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb98_guide_pixel(alu, p, raw, lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const sb98_i64 i = (sb98_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[i] = cc;
}

// base reference filter of guide 0: GW x GH
kernel void sb98_k_baseref(constant Sb98BaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                           device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb98_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const sb98_i64 i = (sb98_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = (ushort)o4[c];
}

// rejection of one alternate frame: GW x GH
kernel void sb98_k_reject(constant Sb98RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *baseref [[buffer(2)]], device const ushort *alt [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb98_i64)gid.y * p.GW + gid.x] = (uchar)sb98_reject_pixel(alu, p, baseref, alt, flow, unb, lut, tcx[gid.x], tcy[gid.y]);
}

// dilate: QW x QH (quarter resolution), reads the GW x GH rejection
kernel void sb98_k_dilate(constant Sb98DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tqx [[buffer(3)]],
                          device const float *tqy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.QW || (int)gid.y >= p.QH) return;
    dil[(sb98_i64)gid.y * p.QW + gid.x] = (uchar)sb98_dilate_pixel(alu, p, rej, tqx[gid.x], tqy[gid.y]);
}

// accumulated mask += texture(dilated) / weight_scale: QW x QH
kernel void sb98_k_accum(constant Sb98AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tqx [[buffer(3)]],
                         device const float *tqy [[buffer(4)]], device uchar *accum [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.QW || (int)gid.y >= p.QH) return;
    const sb98_i64 i = (sb98_i64)gid.y * p.QW + gid.x;
    accum[i] = (uchar)sb98_accum_pixel(alu, p, dil, tqx[gid.x], tqy[gid.y], (uint)accum[i]);
}

// one frame into the six fp16 accumulators of the output band rows [y0, y0 + rows)
kernel void sb98_k_merge(constant Sb98MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const uint *cov [[buffer(3)]],
                         device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                         device const float *tcx [[buffer(6)]], device const float *tcy [[buffer(7)]],
                         device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb98_i64 i = ((sb98_i64)gid.y * p.OW + gid.x) * 6;
    uint a6[6];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i + c];
    sb98_merge_pixel(alu, p, raw, cov, dil, flow, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6);
    for (int c = 0; c < 6; ++c) acc[i + c] = (ushort)a6[c];
}

// normalise the band: RGBA16F
kernel void sb98_k_norm(constant Sb98NormP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const uchar *accum [[buffer(2)]], device const float *tcx [[buffer(3)]],
                        device const float *tcy [[buffer(4)]], device const ushort *acc [[buffer(5)]],
                        device ushort *norm [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb98_i64 i = (sb98_i64)gid.y * p.OW + gid.x;
    uint a6[6], o4[4];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i * 6 + c];
    sb98_norm_pixel(alu, p, accum, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6, o4);
    for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (ushort)o4[c];
}
)SB98",
nullptr};

static const char *const kMfm98ResolveSrc[] = {
R"SB98(// Metal compute kernels of the RCam 9.8 resolve (sb98_resolve.h), the GPU twin of cpu/resolve98.cpp's resolve98_rows:
// bit-identical output (integer demosaic on 16-bit lanes + the blend's float operations each rounded on its own).
// Compiled at run time from mfm98_metal_src.h (kMfm98ResolveSrc) ALWAYS with fast math off -- also when the merge
// kernels use the fast variant -- so the resolve never depends on the compiler's fast-math choices.
// Binding: buffer(0) = parameters (setBytes), then the data buffers in argument order. 2-D grids (x = column, y = row).
#if !defined(SB98_SHIM)
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif

// sb98_resolve.h - the RCam 9.8 resolve (cpu/resolve98.cpp: integer demosaic of the merged mosaic + blend with the
// merged colour) as per-pixel functions, written once for Metal (Mfm98Resolve.metal) and C++ (the CPU device, the PC
// proof). Same integer operations on the same 16-bit lanes and the same float operations in the same order as
// resolve98.cpp, so the output equals resolve98_rows bit for bit (Mfm98Resolve.metal is compiled with fast math OFF).
//
// Every value of resolve98's strip planes is a pure function of the normalised texture within 4 pixels (mosaic M:
// one texel; greens at G sites: M within 1; greens at R / B sites: M within 3; R / B: G and M within 1, i.e. M within
// 4), so a band of output rows needs the texture rows of the band +- 5 (+ the CFA offset): the engine merges every
// band with 8 extra rows above and below. Pass 1 (sb98r_green) writes the green plane of the band +- 1 row / column,
// pass 2 (sb98r_output) the output pixels.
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


// parameters of both passes (one struct, constant buffer 0). Texture: RGBA16F bits (4 ushort per pixel), rows
// [ty0, ty0 + rows held) of the W x H normalised texture, row stride 4 W.
struct Sb98ResolveP {
    int W, H;          // texture = output size
    int ty0;           // first texture row in the buffer
    int oy, ox;        // CFA phase offset (resolve98 cfa_offset)
    int y0, rows;      // output rows [y0, y0 + rows)
    int gy0, gx0;      // green plane origin: (y0 - 1, -1)
    int gw, gh;        // green plane size: (W + 2, rows + 2)
    sb98_u32 keep;     // 16-bit green weight (resolve98 green_weight)
    float scale;       // demosaic_scale
    float inv;         // 1 / demosaic_scale
    float blend_scale, blend_bias;
    float gain[3], range[3], black[3];
};

// ------------------------------------------------------------------ 16-bit lane helpers (resolve98.cpp)
inline int sb98r_wrap16(int v) { return ((v & 0xffff) ^ 0x8000) - 0x8000; }
inline int sb98r_sat16(int v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : v); }
inline int sb98r_avg_up(int a, int b) { return (a + b + 1) >> 1; }
inline int sb98r_avg_dn(int a, int b) { return (a + b) >> 1; }
inline sb98_u32 sb98r_absdiff16(int a, int b) { const int d = a - b; return (sb98_u32)(d < 0 ? -d : d) & 0xffffu; }
inline int sb98r_clz32(sb98_u32 v) {
#if defined(__METAL_VERSION__)
    return (int)metal::clz(v);   // 32 for 0
#else
    return v ? __builtin_clz(v) : 32;
#endif
}
inline int sb98r_clz16(sb98_u32 v) { v &= 0xffffu; return v ? sb98r_clz32(v) - 16 : 16; }
inline int sb98r_max(int a, int b) { return a < b ? b : a; }
inline int sb98r_min(int a, int b) { return b < a ? b : a; }
inline sb98_u32 sb98r_umax(sb98_u32 a, sb98_u32 b) { return a < b ? b : a; }
inline sb98_u32 sb98r_umin(sb98_u32 a, sb98_u32 b) { return b < a ? b : a; }
// shift of a 16-bit lane by the signed low byte of amount (left if positive, arithmetic right if negative)
inline int sb98r_shift16(int x, int amount) {
    x = sb98r_wrap16(x);
    int s = ((amount & 0xff) ^ 0x80) - 0x80;
    if (s >= 0) return s >= 16 ? 0 : sb98r_wrap16((int)((sb98_u32)(x & 0xffff) << (sb98_u32)s));
    s = -s;
    return s >= 16 ? (x < 0 ? -1 : 0) : (x >> s);
}
inline bool sb98r_isnan(float f) { return f != f; }
// ARM float min / max (a NaN operand gives NaN)
inline float sb98r_arm_min(float a, float b) {
    if (sb98r_isnan(a) || sb98r_isnan(b)) return sb98_bitsf(0x7fc00000u);
    return a < b ? a : b;
}
inline float sb98r_arm_max(float a, float b) {
    if (sb98r_isnan(a) || sb98r_isnan(b)) return sb98_bitsf(0x7fc00000u);
    return a > b ? a : b;
}
// RCam's half -> float: bits moved into place, exponent rebiased by +112, no special cases
inline float sb98r_h2f(sb98_u32 h) {
    sb98_u32 bits = ((h << 16) & 0x80000000u) | ((h << 13) & 0x0fffe000u);
    bits += 0x38000000u;
    return sb98_bitsf(bits);
}
inline float sb98r_rint(float f) {
#if defined(__METAL_VERSION__)
    return metal::rint(f);
#else
    return std::nearbyint(f);
#endif
}
// float -> int16 mosaic value (round to nearest even, clamp as std::min / std::max, NaN -> 0)
inline int sb98r_to_dn16(float f) {
    float r = sb98r_rint(f);
    if (sb98r_isnan(r)) return 0;
    r = (32767.0f < r) ? 32767.0f : r;
    r = (r < -32768.0f) ? -32768.0f : r;
    return (int)r;
}
// float -> uint16 output (round to nearest even, ARM clamp to [0, 65535], NaN -> 0)
inline sb98_u32 sb98r_to_u16(float f) {
    float r = sb98r_rint(f);
    r = sb98r_arm_min(r, 65535.0f);
    r = sb98r_arm_max(r, 0.0f);
    if (sb98r_isnan(r)) return 0u;
    return (sb98_u32)r;
}
inline int sb98r_half_log2(int v) {
    const int c = sb98r_clz16((sb98_u32)v);
    const int next = sb98r_shift16(v, c - 14) & 1;
    return 30 - 2 * c + next;
}
inline int sb98r_residual_correct(int est, int ref_est, int ref) {
    const int top = sb98r_max(sb98r_max(sb98r_max(ref_est, ref), est), 0);
    const int d = sb98r_wrap16(sb98r_half_log2(sb98r_max(est, 0)) - sb98r_half_log2(top));
    const int k = sb98r_max(d >> 1, -15);
    int t = sb98r_shift16(sb98r_sat16(ref - ref_est), k);
    t = sb98r_wrap16(t + (sb98r_wrap16((d & 1) * t) >> 1));
    return sb98r_sat16(est + t);
}
inline int sb98r_side_weight_shift(sb98_u32 d1, sb98_u32 d2) {
    return sb98r_clz16(sb98r_umax((d1 + d2) & 0xffffu, 1u)) - sb98r_clz16(sb98r_umin(d1, d2));
}
inline int sb98r_toward(int nearv, int farv, int shift) {
    return sb98r_wrap16(nearv + sb98r_shift16(sb98r_wrap16(farv - nearv), shift));
}
inline int sb98r_pair_estimate(int ref, int c1, int c2, int g1, int g2) {
    const sb98_u32 d1 = sb98r_absdiff16(ref, g1) >> 1, d2 = sb98r_a)SB98",
R"SB98(bsdiff16(ref, g2) >> 1;
    const bool second_closer = d1 > d2;
    const int cn = second_closer ? c2 : c1, cf = second_closer ? c1 : c2;
    const int gn = second_closer ? g2 : g1, gf = second_closer ? g1 : g2;
    const int s = sb98r_side_weight_shift(d1, d2);
    return sb98r_residual_correct(sb98r_toward(cn, cf, s), sb98r_toward(gn, gf, s), ref);
}
inline int sb98r_gradient_mix(int est1, sb98_u32 grad1, int est2, sb98_u32 grad2) {
    const sb98_u32 q1 = (grad1 * grad1) >> 1, q2 = (grad2 * grad2) >> 1;
    const bool two_rougher = q2 > q1;
    const int base = two_rougher ? est1 : est2, other = two_rougher ? est2 : est1;
    int s = sb98r_wrap16(sb98r_clz32(sb98r_umax(q1 + q2, 1u)) - sb98r_clz32(sb98r_umin(q1, q2)));
    s = sb98r_max(sb98r_min(s, 15), -15);
    return sb98r_wrap16(base + sb98r_shift16(sb98r_wrap16(other - base), s));
}

// ------------------------------------------------------------------ planes as functions
enum { SB98R_R = 0, SB98R_G = 1, SB98R_B = 2 };
inline int sb98r_site(int y, int x) {
    const bool yo = (y & 1) != 0, xo = (x & 1) != 0;
    return (!yo && !xo) ? SB98R_R : ((yo && xo) ? SB98R_B : SB98R_G);
}
// texture pixel of output / plane position (y, x): CFA offset, clamped to the image, then to the buffer's rows
inline SB98_DEV const sb98_u16 *sb98r_tex(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, int y, int x) {
    const int yi = sb98r_min(sb98r_max(y + P.oy, 0), P.H - 1);
    const int xi = sb98r_min(sb98r_max(x + P.ox, 0), P.W - 1);
    return tex + ((sb98_i64)(yi - P.ty0) * P.W + xi) * 4;
}
// mosaic: the pixel's own CFA colour of the texture, as an int16 DN
inline int sb98r_M(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, int y, int x) {
    const sb98_u32 h = sb98r_tex(P, tex, y, x)[sb98r_site(y, x)];
    return sb98r_to_dn16(sb98r_h2f(h) * P.scale);
}
// green at a G site: own value blended with avg(own, 4 diagonal greens) by the 16-bit weight (9.8: / 65536, rounded)
inline int sb98r_green_gsite(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, int y, int x) {
    const int c = sb98r_M(P, tex, y, x);
    const int sum = 4 * c + sb98r_M(P, tex, y - 1, x - 1) + sb98r_M(P, tex, y - 1, x + 1) + sb98r_M(P, tex, y + 1, x - 1) +
                    sb98r_M(P, tex, y + 1, x + 1);
    const sb98_u32 avg_u = ((sb98_u32)sb98r_wrap16((sum + 4) >> 3) & 0xffffu) ^ 0x8000u;
    const sb98_u32 own_u = ((sb98_u32)c & 0xffffu) ^ 0x8000u;
    // keep <= 65535: keep * own + (65536 - keep) * avg + 32768 <= 65536 * 65535 + 32768 < 2^32 (exact in 32 bits)
    const sb98_u32 t = P.keep * own_u + (65536u - P.keep) * avg_u + 32768u;
    return sb98r_wrap16((int)((t >> 16) ^ 0x8000u));
}
// green at an R / B site (resolve98 demosaic_strip step 3)
inline int sb98r_green_rb(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, int y, int x) {
#define SB98R_M(yy, xx) sb98r_M(P, tex, (yy), (xx))
#define SB98R_G(yy, xx) sb98r_green_gsite(P, tex, (yy), (xx))
    const int C = SB98R_M(y, x);
    const int Cw = SB98R_M(y, x - 2), Ce = SB98R_M(y, x + 2), Cn = SB98R_M(y - 2, x), Cs = SB98R_M(y + 2, x);
    const int Wg = SB98R_G(y, x - 1), Eg = SB98R_G(y, x + 1), Ng = SB98R_G(y - 1, x), Sg = SB98R_G(y + 1, x);
    const int Xnw = SB98R_M(y - 1, x - 1), Xne = SB98R_M(y - 1, x + 1), Xsw = SB98R_M(y + 1, x - 1), Xse = SB98R_M(y + 1, x + 1);
    const int Gl_n = SB98R_G(y - 1, x - 2), Gr_n = SB98R_G(y - 1, x + 2), Gl_s = SB98R_G(y + 1, x - 2), Gr_s = SB98R_G(y + 1, x + 2);
    const int Gt_w = SB98R_G(y - 2, x - 1), Gt_e = SB98R_G(y - 2, x + 1), Gb_w = SB98R_G(y + 2, x - 1), Gb_e = SB98R_G(y + 2, x + 1);
#undef SB98R_M
#undef SB98R_G
    const int mid_h = sb98r_avg_up(sb98r_avg_dn(Wg, Eg), C);
    const int east = sb98r_avg_up(sb98r_avg_dn(C, Ce), Eg), west = sb98r_avg_up(sb98r_avg_dn(Cw, C), Wg);
    const sb98_u32 dE = sb98r_absdiff16(mid_h, east) >> 1, dW = sb98r_absdiff16(mid_h, west) >> 1;
    const bool h_east = dW > dE;
    const int sh_h = sb98r_side_weight_shift(dW, dE);
    const int g_h = sb98r_toward(h_east ? Eg : Wg, h_east ? Wg : Eg, sh_h);
    const int r_h = sb98r_toward(h_east ? east : west, h_east ? west : east, sh_h);
    const int mid_v = sb98r_avg_up(sb98r_avg_dn(Ng, Sg), C);
    const int south = sb98r_avg_up(sb98r_avg_dn(C, Cs), Sg), north = sb98r_avg_up(sb98r_avg_dn(Cn, C), Ng);
    const sb98_u32 dS = sb98r_absdiff16(mid_v, south) >> 1, dN = sb98r_absdiff16(mid_v, north) >> 1;
    const bool v_south = dN > dS;
    const int sh_v = sb98r_side_weight_shift(dN, dS);
    const int g_v = sb98r_toward(v_south ? Sg : Ng, v_south ? Ng : Sg, sh_v);
    const int r_v = sb98r_toward(v_south ? south : north, v_south ? north : south, sh_v);
    const int H_est = sb98r_residual_correct(g_h, r_h, mid_h);
    const int V_est = sb98r_residual_correct(g_v, r_v, mid_v);
    const int cen_h = sb98r_avg_dn(sb98r_avg_up(Wg, Eg), C);
    const int cen_v = sb98r_avg_dn(sb98r_avg_up(Ng, Sg), C);
    const int top = sb98r_avg_dn(sb98r_avg_up(Xnw, Xne), Ng), bot = sb98r_avg_dn(sb98r_avg_up(Xsw, Xse), Sg);
    const int top2 = sb98r_avg_dn(sb98r_avg_up(Gt_w, Gt_e), Cn), bot2 = sb98r_avg_dn(sb98r_avg_up(Gb_w, Gb_e), Cs);
    const int left = sb98r_avg_dn(sb98r_avg_up(Xnw, Xsw), Wg), right = sb98r_avg_dn(sb98r_avg_up(Xne, Xse), Eg);
    const int left2 = sb98r_avg_dn(sb98r_avg_up(Gl_n, Gl_s), Cw), right2 = sb98r_avg_dn(sb98r_avg_up(Gr_n, Gr_s), Ce);
    const int outer_tb = sb98r_avg_up(top2, bot2);
    const int outer_lr = sb98r_avg_up(left2, right2);
    const sb98_u32 o_tb = sb98r_absdiff16(cen_h, outer_tb), o_lr = sb98r_absdiff16(cen_v, outer_lr);
    sb98_u32 grad_tb = ((sb98r_absdiff16(top, bot) >> 1) + (((((o_tb >> 2) * 9u) & 0xffffu)) >> 3)) & 0xffffu;
    sb98_u32 grad_lr = ((sb98r_absdiff16(left, right) >> 1) + (((((o_lr >> 2) * 9u) & 0xffffu)) >> 3)) & 0xffffu;
    const sb98_u32 fine_tb = sb98r_absdiff16(cen_h, sb98r_avg_up(top, bot));
    const sb98_u32 fine_lr = sb98r_absdiff16(cen_v, sb98r_avg_up(left, right));
    grad_tb = (grad_tb + (fine_tb >> 3)) & 0xffffu;
    grad_lr = (grad_lr + (fine_lr >> 3)) & 0xffffu;
    return sb98r_gradient_mix(V_est, grad_tb, H_est, grad_lr);
}
// pass 1: the green plane value at (y, x)
inline int sb98r_green(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, int y, int x) {
    return sb98r_site(y, x) == SB98R_G ? sb98r_green_gsite(P, tex, y, x) : sb98r_green_rb(P, tex, y, x);
}
// pass 2: output pixel (y, x) (rows [y0, y0 + rows)) from the green plane g (gw x gh at (gy0, gx0)); out3 = R, G, B
inline void sb98r_output(Sb98ResolveP P, SB98_DEV const sb98_u16 *tex, SB98_DEV const short *g, int y, int x,
                         SB98_THREAD sb98_u32 *out3) {
#define SB98R_GP(yy, xx) ((int)g[(sb98_i64)((yy) - P.gy0) * P.gw + ((xx) - P.gx0)])
#define SB98R_M(yy, xx) sb98r_M(P, tex, (yy), (xx))
    const int st = sb98r_site(y, x);
    const int gc = SB98R_GP(y, x);
    int rb[2];
    for (int ch = 0; ch < 2; ++ch) {   // 0: R, 1: B
        const int own = ch == 0 ? SB98R_R : SB98R_B;
        if (st == own) {
            rb[ch] = SB98R_M(y, x);
        } else if (st == SB98R_G) {
            const bool own_row = ch == 0 ? ((y & 1) == 0) : ((y & 1) != 0);
            if (own_row)
                rb[ch] = sb98r_pair_estimate(gc, SB98R_M(y, x - 1), SB98R_M(y, x + 1), SB98R_GP(y, x - 1), SB98R_GP(y, x + 1));
            else
                rb[ch] = sb98r_pair_estimate(gc, SB98R_M(y - 1, x), SB98R_M(y + 1, x), SB98R_GP(y - 1, x), SB98R_GP(y + 1, x));
        } else {
            const int c0 = SB98R_M(y, x);
            const int cnw = SB98R_M(y - 1, x - 1), cse = SB98R_M(y + 1, x + 1), csw = SB98R_M(y + 1, x - 1), cne = SB98R_M(y - 1, x + 1);
            const int e1 = sb98r_pair_estimate(gc, cnw, cse, SB98R_GP(y - 1, x - 1), SB98R_GP(y + 1, x + 1));
            const int e2 = sb98r_pair_estimate(gc, csw, cne, SB98R_GP(y + 1, x - 1), SB98R_GP(y - 1, x + 1));
            const sb98_u32 g1 = (sb98r_absdiff16(c0, cnw) + sb98r_absdiff16(c0, cse) + 1u) >> 1;
            const sb98_u32 g2 = (sb98r_absdiff16(c0, csw) + sb98r_absdiff16(c0, cne) + 1u) >> 1;
            rb[ch] = sb98r_gradient_mix(e1, g1, e2, g2);
        }
    }
#undef SB98R_GP
#undef SB98R_M
    const int dem[3] = {rb[0], gc, rb[1]};
    // blend (resolve98 resolve_rows_impl): the same float operations in the same order, each rounded on its own
    SB98_DEV const sb98_u16 *px = sb98r_tex(P, tex, y, x);
    float b = P.blend_scale * sb98r_h2f(px[3]);
    b = b + P.blend_bias;
    b = sb98r_arm_max(sb98r_arm_min(b, 1.0f), 0.0f);
    const float nb = 1.0f - b;
    for (int c = 0; c < 3; ++c) {
        const float merged = sb98r_h2f(px[c]);
        const float dm = P.inv * (float)dem[c];
        const float m1 = nb * merged;
        const float m2 = b * dm;
        float v = m1 + m2;
        v = v * P.gain[c];
        v = v * P.range[c];
        v = P.black[c] + v;
        out3[c] = sb98r_to_u16(v);
    }
}


// pass 1: green plane of the band, gw x gh at (gy0, gx0) = rows y0 - 1 .. y0 + rows, columns -1 .. W
kernel void sb98_k_res_green(constant Sb98ResolveP &p [[buffer(0)]], device const ushort *tex [[buffer(1)]],
                             device short *g [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    g[(sb98_i64)gid.y * p.gw + gid.x] = (short)sb98r_green(p, tex, p.gy0 + (int)gid.y, p.gx0 + (int)gid.x);
}

// pass 2: output rows [y0, y0 + rows), RGB uint16, row stride 3 W
kernel void sb98_k_res_output(constant Sb98ResolveP &p [[buffer(0)]], device const ushort *tex [[buffer(1)]],
                              device const short *g [[buffer(2)]], device ushort *out [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.W || (int)gid.y >= p.rows) return;
    uint o3[3];
    sb98r_output(p, tex, g, p.y0 + (int)gid.y, (int)gid.x, o3);
    const sb98_i64 i = ((sb98_i64)gid.y * p.W + gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)o3[c];
}
)SB98",
nullptr};
