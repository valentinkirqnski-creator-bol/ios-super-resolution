// sb71_resolve.h - RCam 7.1's resolve (its CPU demosaic of the merged picture's own mosaic, blended in where few frames
// were merged) as dual-language (Metal / C++) per-pixel functions, strip by strip. Value for value cpu/resolve71.cpp:
// integers throughout, floats only for the mosaic values and the output blend.
//
// Coordinates: output pixels (x, y); the mosaic takes the normalised pixel (x + ox, y + oy) clamped to the picture and is
// RGGB in output coordinates. The planes m, g, gx (short) cover columns [-RH, OW + RH) and rows [y0 - RH, y0 + rows + RH):
// 1 row for the greens, 2 for the crosses, 1 for red and blue.
#pragma once
#include "sb84_gpu_model.h"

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
    const sb84_u32 t = p.keep * own_u + (65535u - p.keep) * avg_u + 32768u;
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
