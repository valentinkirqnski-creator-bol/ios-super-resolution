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
#pragma once
#include "sb98_base.h"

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
    const sb98_u32 d1 = sb98r_absdiff16(ref, g1) >> 1, d2 = sb98r_absdiff16(ref, g2) >> 1;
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
