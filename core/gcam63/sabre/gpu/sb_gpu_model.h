// sb_gpu_model.h - the reference's GPU model (scratchpad/sabre63_repro/src/gpu.h, default settings) in exact
// integer / single-float arithmetic, dual-language (Metal + C++). Every function returns the same bits as the
// reference function named in its comment for every input the passes can produce; the PC tools prove it
// (tools/gcam63_sabre: exhaustive checks of the ALU functions, random + full-burst checks of the samplers).
//
// The reference evaluates several rules in double / long double; here:
//   * texture-coordinate fixed point  ((double)u*n - 0.5)*256 rounded to even  -> exact 64-bit integer form;
//   * fp16 bilinear (exact weighted sum, truncate 20 bits below the lead, round up to 17 bits) -> 64-bit integers;
//   * fp32 bilinear of the 10-texel noise LUT (floor to 29 bits, ties-toward-zero to 24 bits) -> 64-bit integers;
//   * GPU sqrt / rsqrt / rcp = correctly rounded value (integer square roots / division) + the measured +-1 ulp
//     deviation (2-bit tables in the ALU blob);
//   * GPU exp2 = (float)exp2((double)x) (Q62 fixed-point exp2, proven equal on all 2^32 inputs) + the measured
//     deviations (blob tables for the binades 2^-25 .. 2^0, the fractional-part rule above 1).
//
// SB_FAST (defined before including): the FAST variant for shipping (Config::gcam63_rob_exact off). The passes'
// code is unchanged; only the GPU-rounding emulation below is replaced by native operations: sqrt / rsqrt /
// reciprocal / exp2 in hardware, fp16 and unorm stores by the native conversions (Metal), texture filtering by a
// float bilinear with the same 8-bit sub-texel weights (no fixed-point emulation, no ALU-table reads: the 44 MB
// blob is not used). Same algorithm and operation order as the exact path; values differ only in the last bits.
#pragma once
#include "sb_base.h"
#if defined(SB_FAST) && !defined(SB_FAST_NO_MATH)
#define SB_FAST_MATH 1
#endif
#if defined(SB_FAST) && !defined(SB_FAST_NO_TEX)
#define SB_FAST_TEX 1
#endif

// ------------------------------------------------------------------ ALU blob layout (Resources/sabre63_alu.bin)
// Built by tools/gcam63_sabre/make_alu_blob.cpp from scratchpad/sabre63_repro/gpu_tables (this PC's measured GPU).
// Byte offsets; every table 16-byte aligned. The header (256 bytes) is checked by the loader (sabre63_alu.h).
#define SB_ALU_MAGIC0 0x33364253u            // "SB63"
#define SB_ALU_MAGIC1 0x31554c41u            // "ALU1"
#define SB_ALU_HDR_EXPUP 16                  // header int index: 25 slots, exp-up bitmap slot per binade (-1 none)
#define SB_ALU_UNORM8 256u                   // float[65281]  filtered unorm8 fixed-point value -> float
#define SB_ALU_UNORM10 (SB_ALU_UNORM8 + 261136u)   // float[130945] unorm10 (7 fractional code bits)
#define SB_ALU_U8TOF (SB_ALU_UNORM10 + 523792u)    // float[256]    i / 255.0f
#define SB_ALU_RCP_DIFF (SB_ALU_U8TOF + 1024u)     // 2^23 bits
#define SB_ALU_RCP_UP (SB_ALU_RCP_DIFF + 1048576u)
#define SB_ALU_SQRT_DIFF (SB_ALU_RCP_UP + 1048576u) // 2^24 bits
#define SB_ALU_SQRT_UP (SB_ALU_SQRT_DIFF + 2097152u)
#define SB_ALU_RSQ_DIFF (SB_ALU_SQRT_UP + 2097152u)
#define SB_ALU_RSQ_UP (SB_ALU_RSQ_DIFF + 2097152u)
#define SB_ALU_EXP_DIFF (SB_ALU_RSQ_UP + 2097152u)  // 25 binades (exponent field 102 .. 126) x 2^23 bits
#define SB_ALU_EXP_UP (SB_ALU_EXP_DIFF + 25u * 1048576u)   // slots of 2^23 bits, see SB_ALU_HDR_EXPUP
#define SB_ALU_EXP_E0 102
#define SB_ALU_EXP_NB 25
// POSITIVE exp2 arguments (merge: an indefinite quantised covariance gives dist < 0): this GPU deviates there too
// (measured by tools/gcam63_sabre/exp2_pos_probe.py; the reference sabre63_repro assumed correct rounding). Binades
// 103 .. 126 tabulated (none below, none in 104), >= 127 by the fractional part x - floor(x). Offsets in the header.
#define SB_ALU_HDR_EXPP_DIFF 4                // header int: byte offset of 24 x 2^23-bit diff bitmaps
#define SB_ALU_HDR_EXPP_UP 5                  // header int: byte offset of the positive up slots
#define SB_ALU_HDR_EXPP_SLOTS 6               // header int: byte offset of the 24 positive up-slot ints (-1 none)
// (version 3; version 2 kept the 24 slots at header ints 48..71, which overran the 256-byte header into the first 8
//  UNORM8 entries: q = 0..7 read as 13..20 x 2^-149 instead of q / 65280 -- the full2x merge's fw)
#define SB_ALU_EXPP_E0 103
#define SB_ALU_EXPP_NB 24

typedef SB_DEV const sb_u8 *sb_alu_t;

inline bool sb_bit(sb_alu_t alu, sb_u32 off, sb_u32 idx) { return ((alu[off + (idx >> 3)] >> (idx & 7u)) & 1u) != 0u; }
inline float sb_alu_f32(sb_alu_t alu, sb_u32 off, sb_u32 idx) { return ((SB_DEV const float *)(alu + off))[idx]; }
inline int sb_alu_i32(sb_alu_t alu, sb_u32 idx) { return ((SB_DEV const int *)alu)[idx]; }
// +-1 ulp deviation of a 2-bit table entry: returns 0, +1 or -1
inline int sb_dev(sb_alu_t alu, sb_u32 diff_off, sb_u32 up_off, sb_u32 idx) {
    if (!sb_bit(alu, diff_off, idx)) return 0;
    return sb_bit(alu, up_off, idx) ? 1 : -1;
}

// ------------------------------------------------------------------ fp16 (gpu::h2f / gpu::f2h)
inline float sb_h2f(sb_u32 h) {
#if defined(SB_FAST_TEX) && defined(__METAL_VERSION__)
    return (float)as_type<half>((ushort)h);
#endif
    const sb_u32 s = (h & 0x8000u) << 16;
    const sb_u32 e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return sb_bitsf(s);
        const float v = (float)m * sb_bitsf(0x33800000u);   // m * 2^-24, exact
        return s ? -v : v;
    }
    if (e == 31u) return sb_bitsf(s | 0x7f800000u | (m << 13));
    return sb_bitsf(s | ((e + 112u) << 23) | (m << 13));
}
// float -> half bits; rtz = round toward zero (saturating to 65504), else round to nearest even
inline sb_u32 sb_f2h(float f, bool rtz) {
#if defined(SB_FAST_TEX) && defined(__METAL_VERSION__)
    return (sb_u32)as_type<ushort>((half)f);
#endif
    const sb_u32 u = sb_fbits(f);
    const sb_u32 s = (u >> 16) & 0x8000u;
    const sb_u32 a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u);
    if (a >= 0x477ff000u) return rtz ? (s | 0x7bffu) : (s | 0x7c00u);
    const int e = (int)(a >> 23) - 127;
    if (e < -25) return s;
    const sb_u32 mant = (a & 0x7fffffu) | 0x800000u;
    int shift;
    sb_u32 he;
    if (e < -14) { shift = 13 + (-14 - e); he = 0u; }
    else { shift = 13; he = (sb_u32)(e + 15); }
    sb_u32 q = mant >> shift;
    const sb_u32 rem = mant & ((1u << shift) - 1u), hf = 1u << (shift - 1);
    if (!rtz && (rem > hf || (rem == hf && (q & 1u)))) q++;
    sb_u32 r;
    if (he == 0u) r = q;
    else r = (he << 10) + (q - 0x400u);
    if (!rtz && he != 0u && r >= 0x7c00u) r = 0x7c00u;
    return s | r;
}
inline float sb_q16(float f) { return sb_h2f(sb_f2h(f, true)); }   // gpu::q16 (f16_rtz = 1)

// unorm render targets: fp16 export (round toward zero), then round to nearest even of x * max
// (gpu::to_unorm8 / to_unorm10). x * max is exact in float (11 + 10 bits).
inline sb_u32 sb_rne_pos_int(float t) {   // t >= 0, integral part < 2^23
    const sb_u32 i = (sb_u32)t;
    const float fr = t - (float)i;
    if (fr > 0.5f || (fr == 0.5f && (i & 1u))) return i + 1u;
    return i;
}
#ifdef SB_FAST_TEX
inline sb_u32 sb_to_unorm8(float x) { return (sb_u32)(sb_clamp01(x) * 255.0f + 0.5f); }
inline sb_u32 sb_to_unorm10(float x) { return (sb_u32)(sb_clamp01(x) * 1023.0f + 0.5f); }
#else
inline sb_u32 sb_to_unorm8(float x) { return sb_rne_pos_int(sb_h2f(sb_f2h(sb_clamp01(x), true)) * 255.0f); }
inline sb_u32 sb_to_unorm10(float x) { return sb_rne_pos_int(sb_h2f(sb_f2h(sb_clamp01(x), true)) * 1023.0f); }
#endif

// v * 2^k for a positive normal v with a possibly subnormal result (round to nearest even), as std::ldexp
inline float sb_ldexp_rne(float v, int k) {
    const sb_u32 u = sb_fbits(v);
    const int e = (int)((u >> 23) & 255u) + k;
    if (e >= 1) return sb_ldexp_exact(v, k);
    const int sh = 1 - e;   // >= 1
    if (sh > 25) return 0.0f;
    const sb_u32 m = (u & 0x7fffffu) | 0x800000u;
    sb_u32 q = m >> sh;
    const sb_u32 rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (q & 1u))) q++;
    return sb_bitsf(q);
}

// ------------------------------------------------------------------ correctly rounded mantissa functions
// 1 / (1.m), m = 23-bit mantissa: bits of the float in (0.5, 1]
inline sb_u32 sb_cr_rcp_mant(sb_u32 m) {
    if (m == 0u) return 0x3f800000u;
    const sb_u64 M = (sb_u64)(m | 0x800000u);
    const sb_u64 num = 1ull << 47;
    sb_u64 q = num / M;
    const sb_u64 rem = num - q * M;
    if (2ull * rem > M) q++;
    if (q >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb_u32)(q - (1ull << 23));
}
// floor(sqrt(N)) for N < 2^50, from a float estimate fixed up in integers (result independent of the estimate)
inline sb_u64 sb_isqrt(sb_u64 N) {
    sb_u64 s = (sb_u64)sb_sqrt_estimate((float)N);
    while (s * s > N) s--;
    while ((s + 1ull) * (s + 1ull) <= N) s++;
    return s;
}
// sqrt of the table argument: idx < 2^23 -> x in [0.5, 1) = (2^23 + m) 2^-24; else x in [1, 2) = (2^23 + m) 2^-23
inline sb_u32 sb_cr_sqrt_tab(sb_u32 idx) {
    const sb_u64 M = (sb_u64)((idx & 0x7fffffu) | 0x800000u);
    if (idx >= (1u << 23)) {   // [1, 2): sqrt(M 2^23) 2^-23
        const sb_u64 N = M << 23;
        sb_u64 s = sb_isqrt(N);
        if (N - s * s > s) s++;
        return (127u << 23) | (sb_u32)(s - (1ull << 23));
    }
    const sb_u64 N = M << 24;   // [0.5, 1): sqrt(M 2^24) 2^-24
    sb_u64 s = sb_isqrt(N);
    if (N - s * s > s) s++;
    if (s >= (1ull << 24)) return 0x3f800000u;
    return (126u << 23) | (sb_u32)(s - (1ull << 23));
}
// (q^2 * M) compared with 2^p, q < 2^25, M < 2^24: returns -1, 0, +1
inline int sb_cmp_q2m_pow2(sb_u64 q2, sb_u64 M, int p) {
    sb_u64 hi, lo;
    sb_mul128(q2, M, hi, lo);
    const sb_u64 phi = p >= 64 ? (1ull << (p - 64)) : 0ull, plo = p >= 64 ? 0ull : (1ull << p);
    if (hi != phi) return hi < phi ? -1 : 1;
    if (lo != plo) return lo < plo ? -1 : 1;
    return 0;
}
// 1 / sqrt of the table argument (same indexing as sb_cr_sqrt_tab)
inline sb_u32 sb_cr_rsq_tab(sb_u32 idx) {
    const sb_u64 M = (sb_u64)((idx & 0x7fffffu) | 0x800000u);
    // [1, 2): value = q 2^-24, q = RN(sqrt(2^71 / M)) in (2^23.5, 2^24]
    // [0.5, 1): value = q 2^-23, q = RN(sqrt(2^70 / M)) in [2^23, 2^23.5]
    const bool hi_half = idx >= (1u << 23);
    const int P = hi_half ? 71 : 70;
    const float xf = hi_half ? (float)M * sb_bitsf(0x34000000u) : (float)M * sb_bitsf(0x33800000u);   // x', exact
    sb_u64 q = (sb_u64)((hi_half ? 16777216.0f : 8388608.0f) / sb_sqrt_estimate(xf));
    while (q > 0ull && sb_cmp_q2m_pow2(q * q, M, P) > 0) q--;
    while (sb_cmp_q2m_pow2((q + 1ull) * (q + 1ull), M, P) <= 0) q++;
    // round up iff (2q+1)^2 M < 2^(P+2)  (equality impossible)
    if (sb_cmp_q2m_pow2((2ull * q + 1ull) * (2ull * q + 1ull), M, P + 2) < 0) q++;
    if (hi_half) {
        if (q >= (1ull << 24)) return 0x3f800000u;
        return (126u << 23) | (sb_u32)(q - (1ull << 23));
    }
    return (127u << 23) | (sb_u32)(q - (1ull << 23));
}

// ------------------------------------------------------------------ GPU sqrt / rsqrt / rcp (gpu::g_sqrt / g_rsq / g_rcp)
// Inputs the passes produce are >= 0 normal or zero; zero / non-finite / subnormal inputs follow the reference's
// fallbacks (std::sqrt / 1 / std::sqrt / 1 / x) with the results that matter: sqrt(+-0) = +-0, sqrt(<0) = NaN.
inline float sb_g_sqrt(sb_alu_t alu, float x) {
#ifdef SB_FAST_MATH
    (void)alu;
    return sb_fast_sqrt(x);
#endif
    const sb_u32 u = sb_fbits(x);
    if (!(x > 0.0f) || (u & 0x7f800000u) == 0x7f800000u) {
        if (x == 0.0f) return x;
        if (x != x) return x;
        if (x < 0.0f) return sb_bitsf(0xffc00000u);
        return x;   // +inf
    }
    const int e = (int)((u >> 23) & 255u);
    if (e == 0) {   // subnormal (not reached by the passes): correctly rounded via scaling by 2^24 (exact)
        const float y = x * 16777216.0f;
        const sb_u32 uy = sb_fbits(y);
        const int ey = (int)((uy >> 23) & 255u), uby = ey - 127, oddy = uby & 1;
        const sb_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const int sh = oddy ? (uby + 1) / 2 : uby / 2;
        return sb_ldexp_exact(sb_bitsf(sb_cr_sqrt_tab(idx)), sh - 12);
    }
    const int ub = e - 127, odd = ub & 1;
    const sb_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb_u32 t = sb_cr_sqrt_tab(idx) + (sb_u32)sb_dev(alu, SB_ALU_SQRT_DIFF, SB_ALU_SQRT_UP, idx);
    return sb_ldexp_exact(sb_bitsf(t), sh);
}
inline float sb_g_rsq(sb_alu_t alu, float x) {
#ifdef SB_FAST_MATH
    (void)alu;
    return sb_fast_rsqrt(x);
#endif
    const sb_u32 u = sb_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (!(x > 0.0f) || e == 255 || e == 0) {   // fallback 1 / sqrt(x) (not reached by the passes)
        if (x == 0.0f) return (u >> 31) ? sb_bitsf(0xff800000u) : sb_bitsf(0x7f800000u);
        if (x != x || x < 0.0f) return sb_bitsf(0x7fc00000u);
        if (e == 255) return 0.0f;
        // subnormal (not reached by the passes): the reference's 1.0f / std::sqrt(x), both correctly rounded
        const float y = x * 16777216.0f;
        const sb_u32 uy = sb_fbits(y);
        const int uby = (int)((uy >> 23) & 255u) - 127, oddy = uby & 1;
        const sb_u32 idx = (oddy ? 0u : (1u << 23)) | (uy & 0x7fffffu);
        const float s = sb_ldexp_exact(sb_bitsf(sb_cr_sqrt_tab(idx)), (oddy ? (uby + 1) / 2 : uby / 2) - 12);
        const sb_u32 us = sb_fbits(s);
        return sb_ldexp_exact(sb_bitsf(sb_cr_rcp_mant(us & 0x7fffffu)), 127 - (int)((us >> 23) & 255u));
    }
    const int ub = e - 127, odd = ub & 1;
    const sb_u32 idx = (odd ? 0u : (1u << 23)) | (u & 0x7fffffu);
    const int sh = odd ? (ub + 1) / 2 : ub / 2;
    const sb_u32 t = sb_cr_rsq_tab(idx) + (sb_u32)sb_dev(alu, SB_ALU_RSQ_DIFF, SB_ALU_RSQ_UP, idx);
    return sb_ldexp_exact(sb_bitsf(t), -sh);
}
inline float sb_g_rcp(sb_alu_t alu, float x) {
#ifdef SB_FAST_MATH
    (void)alu;
    return 1.0f / x;
#endif
    const sb_u32 u = sb_fbits(x);
    const int e = (int)((u >> 23) & 255u);
    if (x == 0.0f) return (u >> 31) ? sb_bitsf(0xff800000u) : sb_bitsf(0x7f800000u);
    if (e == 255) return (u & 0x7fffffu) ? x : sb_bitsf(u & 0x80000000u);
    if (e == 0) {   // subnormal (not reached by the passes): the reference's 1.0f / x, correctly rounded
        const float y = x * sb_bitsf(0x5f800000u);   // x 2^64, exact and normal
        const sb_u32 uy = sb_fbits(y);
        const int ey = (int)((uy >> 23) & 255u);
        const int k = 127 - ey + 64;                  // 1/x = RN(1/1.m) 2^k
        if (k > 128) return (u >> 31) ? sb_bitsf(0xff800000u) : sb_bitsf(0x7f800000u);
        const float r = sb_ldexp_exact(sb_bitsf(sb_cr_rcp_mant(uy & 0x7fffffu)), k);
        return (u >> 31) ? -r : r;
    }
    const sb_u32 m = u & 0x7fffffu;
    const sb_u32 t = sb_cr_rcp_mant(m) + (sb_u32)sb_dev(alu, SB_ALU_RCP_DIFF, SB_ALU_RCP_UP, m);
    // ldexp(t, 127 - e): exact for a normal result; e >= 253 gives subnormals (rounded to nearest even)
    const float r = sb_ldexp_rne(sb_bitsf(t), 127 - e);
    return (u >> 31) ? -r : r;
}
#ifdef SB_FAST_MATH
inline float sb_g_div(sb_alu_t alu, float a, float b) { (void)alu; return a / b; }
#else
inline float sb_g_div(sb_alu_t alu, float a, float b) { return a * sb_g_rcp(alu, b); }
#endif

// ------------------------------------------------------------------ exp2
// Q62 fixed point: 2^(j/32), ln 2, 1/k! (math constants, rounded to nearest)
inline sb_u64 sb_q62_mul(sb_u64 a, sb_u64 b) {   // (a * b) >> 62
    sb_u64 hi, lo;
    sb_mul128(a, b, hi, lo);
    return (hi << 2) | (lo >> 62);
}
inline sb_u64 sb_exp2_tab(int j) {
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
// rounded to nearest even (subnormal results included). Equality with the reference's libm expression on all
// 2^32 inputs is checked by tools/gcam63_sabre/check_alu (with the exception list below when non-empty).
inline float sb_exp2_dr(float x) {
    const sb_u32 u = sb_fbits(x);
    // the reference expression's two values (of 2^32) that differ from the correctly rounded result
    if (u == 0x3b429d37u) return sb_bitsf(0x3f804384u);
    if (u == 0xbcf3a937u) return sb_bitsf(0x3f7ac6b0u);
    const sb_u32 a = u & 0x7fffffffu;
    const bool neg = (u >> 31) != 0u;
    if (a > 0x7f800000u) return sb_bitsf(u | 0x00400000u);   // NaN (quieted)
    if (a == 0x7f800000u) return neg ? 0.0f : x;
    if (a < 0x30800000u) return 1.0f;                        // |x| < 2^-30
    if (!neg && a >= 0x43000000u) return sb_bitsf(0x7f800000u);   // x >= 128
    if (neg && a >= 0x43200000u) return 0.0f;                // x <= -160
    const int ex = (int)(a >> 23);
    const sb_u64 M = (sb_u64)((a & 0x7fffffu) | 0x800000u);
    const int E = ex - 150;   // x = +-M 2^E
    sb_i64 I;                 // integer part of |x|
    sb_u64 F;                 // fractional part of |x|, Q62
    if (E >= 0) { I = (sb_i64)(M << E); F = 0ull; }
    else {
        const int d = -E;     // 1 .. 53
        I = d >= 24 ? 0 : (sb_i64)(M >> d);
        const sb_u64 fr = d >= 64 ? M : (M & ((1ull << d) - 1ull));
        F = fr << (62 - d);
    }
    sb_i64 n;
    sb_u64 f;
    if (!neg) { n = I; f = F; }
    else if (F == 0ull) { n = -I; f = 0ull; }
    else { n = -I - 1; f = (1ull << 62) - F; }
    // 2^f, f in [0, 1): j = top 5 bits, r = rest, 2^r = e^(r ln2)
    const int j = (int)(f >> 57);
    const sb_u64 r = f & ((1ull << 57) - 1ull);
    const sb_u64 z = sb_q62_mul(r, 0x2c5c85fdf473de6bull);
    sb_u64 p = 0x00000b8ef1d2ab64ull;                                   // 1/9!
    p = 0x0000680680680680ull + sb_q62_mul(z, p);                       // 1/8!
    p = 0x0003403403403403ull + sb_q62_mul(z, p);                       // 1/7!
    p = 0x0016c16c16c16c17ull + sb_q62_mul(z, p);                       // 1/6!
    p = 0x0088888888888889ull + sb_q62_mul(z, p);                       // 1/5!
    p = 0x02aaaaaaaaaaaaabull + sb_q62_mul(z, p);                       // 1/4!
    p = 0x0aaaaaaaaaaaaaabull + sb_q62_mul(z, p);                       // 1/3!
    p = 0x2000000000000000ull + sb_q62_mul(z, p);                       // 1/2!
    p = 0x4000000000000000ull + sb_q62_mul(z, p);                       // 1/1!
    p = 0x4000000000000000ull + sb_q62_mul(z, p);                       // 1/0!
    sb_u64 y = sb_q62_mul(sb_exp2_tab(j), p);                           // 2^f in [1, 2), Q62
    if (y < (1ull << 62)) y = 1ull << 62;
    // round y 2^n to float
    int nn = (int)n;
    if (nn >= -126) {
        sb_u64 mant = y >> 39;
        const sb_u64 rem = y & ((1ull << 39) - 1ull), hf = 1ull << 38;
        if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
        if (mant >= (1ull << 24)) { mant >>= 1; nn++; }
        if (nn > 127) return sb_bitsf(0x7f800000u);
        return sb_bitsf((sb_u32)((nn + 127) << 23) | (sb_u32)(mant & 0x7fffffull));
    }
    const int sh = 39 + (-126 - nn);   // > 39
    if (sh > 63) return 0.0f;
    sb_u64 mant = y >> sh;
    const sb_u64 rem = y & ((1ull << sh) - 1ull), hf = 1ull << (sh - 1);
    if (rem > hf || (rem == hf && (mant & 1ull))) mant++;
    return sb_bitsf((sb_u32)mant);   // subnormal (a carry into 2^23 is the smallest normal, as it should be)
}
// gpu::g_exp2: the reference's value plus the GPU's measured +-1 ulp deviations for negative x in the exponent
// range 87 .. 132 (|x| in [2^-40, 64)). Deviations are zero below binade 102 and in binade 103; above |x| = 1 the
// deviation equals that of the fractional part x - floor(x) - 1 (checked exhaustively when the blob is built).
inline float sb_g_exp2_pos(sb_alu_t alu, float x, float r) {
    sb_u32 u = sb_fbits(x);
    int e = (int)((u >> 23) & 255u);
    if (e < SB_ALU_EXPP_E0 || e > 132) return r;
    if (e >= 127) {
        const float xf = x - sb_floor(x);             // exact, [0, 1)
        if (xf == 0.0f) return r;                     // integral x: no deviation (checked)
        u = sb_fbits(xf);
        e = (int)((u >> 23) & 255u);
        if (e < SB_ALU_EXPP_E0) return r;
    }
    const int bi = e - SB_ALU_EXPP_E0;   // 0 .. 23
    const sb_u32 idx = u & 0x7fffffu;
    if (!sb_bit(alu, (sb_u32)sb_alu_i32(alu, SB_ALU_HDR_EXPP_DIFF) + (sb_u32)bi * 1048576u, idx)) return r;
    const int slot = sb_alu_i32(alu, (sb_u32)sb_alu_i32(alu, SB_ALU_HDR_EXPP_SLOTS) / 4u + (sb_u32)bi);
    const bool up = slot >= 0 && sb_bit(alu, (sb_u32)sb_alu_i32(alu, SB_ALU_HDR_EXPP_UP) + (sb_u32)slot * 1048576u, idx);
    return sb_bitsf(sb_fbits(r) + (up ? 1u : 0xffffffffu));
}
inline float sb_g_exp2(sb_alu_t alu, float x) {
#ifdef SB_FAST_MATH
    (void)alu;
    return sb_fast_exp2(x);
#endif
    const float r = sb_exp2_dr(x);
    if (x > 0.0f) return sb_g_exp2_pos(alu, x, r);
    if (!(x < 0.0f)) return r;
    sb_u32 u = sb_fbits(x);
    int e = (int)((u >> 23) & 255u);
    if (e < SB_ALU_EXP_E0 || e > 132) return r;
    if (e >= 127) {
        const float xf = (x - sb_floor(x)) - 1.0f;    // exact
        if (xf == -1.0f) return r;                    // integral x: no deviation (checked)
        u = sb_fbits(xf);
        e = (int)((u >> 23) & 255u);
        if (e < SB_ALU_EXP_E0) return r;
    }
    const int bi = e - SB_ALU_EXP_E0;   // 0 .. 24
    const sb_u32 idx = u & 0x7fffffu;
    if (!sb_bit(alu, SB_ALU_EXP_DIFF + (sb_u32)bi * 1048576u, idx)) return r;
    const int slot = sb_alu_i32(alu, SB_ALU_HDR_EXPUP + bi);
    const bool up = slot >= 0 && sb_bit(alu, SB_ALU_EXP_UP + (sb_u32)slot * 1048576u, idx);
    return sb_bitsf(sb_fbits(r) + (up ? 1u : 0xffffffffu));
}

// ------------------------------------------------------------------ texture addressing
// gpu::fixcoord (sub_bits 8, round to nearest even, coord_dbl): q = RNE(((double)u * n - 0.5) * 256), evaluated
// exactly: u = +-M 2^E, so q = RNE(+-M n 2^(E+8) - 128). i0 = q >> 8 (floor), k = q & 255 (fraction k / 256).
struct SbFix { int i0; int k; };
inline SbFix sb_fixcoord(float u, int n) {
#ifdef SB_FAST_TEX
    {   // the texture unit's 8-bit sub-texel position, in float
        const int q = (int)sb_floor(sb_mad(u, (float)n, -0.5f) * 256.0f + 0.5f);
        SbFix r;
        r.i0 = q >> 8;
        r.k = q & 255;
        return r;
    }
#endif
    const sb_u32 b = sb_fbits(u);
    const int ex = (int)((b >> 23) & 255u);
    const sb_u32 m = b & 0x7fffffu;
    const bool neg = (b >> 31) != 0u;
    sb_i64 q;
    if (ex == 0 && m == 0u) q = -128;
    else {
        const sb_i64 M = ex == 0 ? (sb_i64)m : (sb_i64)(m | 0x800000u);
        const int E = ex == 0 ? -149 : ex - 150;
        const sb_i64 P = M * (sb_i64)n;   // < 2^39
        const int s = E + 8;
        if (s >= 0) {
            const sb_i64 v = P * ((sb_i64)1 << (s > 22 ? 22 : s));
            q = (neg ? -v : v) - 128;
        } else {
            const int d = -s;
            if (d > 45) q = -128;
            else {
                const sb_i64 num = (neg ? -P : P) - ((sb_i64)128 << d);
                sb_i64 fl = num >> d;                                   // floor
                const sb_i64 rem = num - fl * ((sb_i64)1 << d);         // [0, 2^d)
                const sb_i64 hf = (sb_i64)1 << (d - 1);
                if (rem > hf || (rem == hf && (fl & 1))) fl++;
                q = fl;
            }
        }
    }
    SbFix r;
    r.i0 = (int)(q >> 8);
    r.k = (int)(q & 255);
    return r;
}
// gpu::sample_nearest: floor(u * (float)w), clamped
inline int sb_nearest_index(float u, int n) { return sb_clampi((int)sb_floor(u * (float)n), 0, n - 1); }

// ------------------------------------------------------------------ fp16 bilinear (gpu::sample_linear on f16, filt_q16 3)
// t[i]: the 4 texel values (x0,y0), (x1,y0), (x0,y1), (x1,y1); W[i] their 8.8-bit weight products (sum 65536)
inline float sb_f16_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3) {
#ifdef SB_FAST_TEX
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
        if ((sb_fbits(tv[i]) & 0x7f800000u) == 0x7f800000u) fin = false;
        if (Wv[i] > 0) mx = sb_max(mx, sb_fabs(tv[i]));
    }
    if (!fin || mx == 0.0f) {
        // plain weighted sum (all weighted texels are +-0, or a texel is not finite): float products are exact
        // signed zeros / the same inf and NaN as the reference's double sum
        const float k = sb_bitsf(0x37800000u);   // 2^-16
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    const int E = (int)((sb_fbits(mx) >> 23) & 255u) - 126;   // frexp exponent of mx (mx normal)
    sb_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        if (Wv[i] == 0) continue;
        const sb_u32 bt = sb_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 0) continue;   // +-0 (texels are fp16 values: never fp32-subnormal)
        const sb_i64 Mt = (sb_i64)((bt & 0x7fffffu) | 0x800000u);
        const int sh = E + 127 - et;   // >= 1: trunc(t / 2^(E-23)) = Mt >> sh
        const sb_i64 a = sh >= 31 ? 0 : (Mt >> sh);
        S += ((bt >> 31) ? -a : a) * (sb_i64)Wv[i];
    }
    if (S == 0) return 0.0f;
    const sb_u64 aS = (sb_u64)(S < 0 ? -S : S);
    const int L = sb_bitlen64(aS);
    sb_i64 T = S;
    if (L > 21) T = (S >> (L - 21)) * ((sb_i64)1 << (L - 21));   // floor to 21 bits below / at the lead
    sb_i64 R = T;
    if (L > 17) R = -(((-T) >> (L - 17)) * ((sb_i64)1 << (L - 17)));   // ceil to 2^(L-17)
    // value = R 2^(E - 39); R has <= 18 significant bits
    return sb_ldexp_exact((float)R, E - 39);
}

// ------------------------------------------------------------------ fp32 bilinear (gpu::sample_linear lerp_mode 5)
// exact weighted sum, floored to 29 significant bits, then positive: round to 24 bits with ties toward zero,
// negative: truncate toward zero. Used only for the 10x1 noise LUT, where the sum of the (<= 2 non-zero) products
// is exact in 64 bits; *overflow is set when it is not (never on LUT data; the reference's long double would round).
inline float sb_f32_bilerp(float t0, float t1, float t2, float t3, int W0, int W1, int W2, int W3, SB_THREAD bool &overflow) {
#ifdef SB_FAST_TEX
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
        const sb_u32 bt = sb_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (et == 255) fin = false;
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        emin = e < emin ? e : emin;
        emax = e > emax ? e : emax;
        any = true;
    }
    const float k = sb_bitsf(0x37800000u);   // 2^-16
    if (!fin || !any) {
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    if (emax - emin > 21) {   // not exact in 64 bits: approximate (flagged)
        overflow = true;
        float s = tv[0] * ((float)Wv[0] * k);
        s = s + tv[1] * ((float)Wv[1] * k);
        s = s + tv[2] * ((float)Wv[2] * k);
        s = s + tv[3] * ((float)Wv[3] * k);
        return s;
    }
    sb_i64 S = 0;
    for (int i = 0; i < 4; ++i) {
        const sb_u32 bt = sb_fbits(tv[i]);
        const int et = (int)((bt >> 23) & 255u);
        if (Wv[i] == 0 || (bt & 0x7fffffffu) == 0u) continue;
        const sb_i64 Mt = et == 0 ? (sb_i64)(bt & 0x7fffffu) : (sb_i64)((bt & 0x7fffffu) | 0x800000u);
        const int e = (et == 0 ? 1 : et) - 150 - 16;
        const sb_i64 v = Mt * (sb_i64)Wv[i] * ((sb_i64)1 << (e - emin));   // < 2^62
        S += (bt >> 31) ? -v : v;
    }
    if (S == 0) return 0.0f;
    const bool negS = S < 0;
    sb_u64 aS = (sb_u64)(negS ? -S : S);
    const int L = sb_bitlen64(aS);
    // floor (toward -inf) to 29 significant bits
    sb_i64 Q = S;
    if (L > 29) Q = (S >> (L - 29)) * ((sb_i64)1 << (L - 29));
    const sb_u64 aQ = (sb_u64)(Q < 0 ? -Q : Q);
    const int L2 = sb_bitlen64(aQ);
    const int sh = L2 - 24;
    sb_i64 R = Q;
    if (sh > 0) {
        if (Q > 0) {
            const sb_i64 fr = Q & (((sb_i64)1 << sh) - 1);
            bool up;
            if (sh >= 5) up = fr >= ((sb_i64)17 << (sh - 5));
            else up = (fr << 5) >= ((sb_i64)17 << sh);
            R = ((Q >> sh) + (up ? 1 : 0)) * ((sb_i64)1 << sh);
        } else {
            R = -(((-Q) >> sh) * ((sb_i64)1 << sh));
        }
    }
    // value = R 2^emin, R has <= 24 significant bits (25 after a carry: a power of two)
    const float fr = (float)R;   // exact
    return sb_ldexp_exact(fr, emin);
}
