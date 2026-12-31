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
#pragma once
#include "mfm61_base.h"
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
// into 128-byte pages; identical pages are stored once (most of the exp2 binades repeat), so a bit is found through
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
        const int ey = (int)((uy >> 23) & 255u), uby = ey - 127, oddy = uby & 1;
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
inline float sb61_mt_rcp(sb61_alu_t mt, float x) { return sb61_rcp_dev(x, sb61_mt_dev(mt, SB61_MT_RCP, sb61_fbits(x) & 0x7fffffu)); }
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
// exact integer sum with 8-bit weights, round to nearest even to 8 (unorm8) / 7 (unorm10) fractional code bits, then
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
