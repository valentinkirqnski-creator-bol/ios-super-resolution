// mfm61_hhsr.h - the Handheld MFSR merge inside the RCam 6.1 MFM engine (EngineOptions::hhsr_merge, Settings "Handheld
// MFSR Merge"): the fusion stage of the 2026 revision of Lafenetre's handheld multi-frame super-resolution (Wronski et
// al. 2019; MIT, see core/rcam61/mfm/LICENSE-handheld-mfsr), ported earlier stage for stage as this app's Handheld MFSR
// merge. Only its merge is used: per frame and band the precision matrices (the anisotropic kernel from the frame's own
// structure tensor), then the fusion sum(w x raw) / sum(w) per channel over the 3 x 3 raw pixels around the aligned
// position. Alignment and robustness are the 6.1 engine's:
//   * flow: the frame's 6.1 flow texture, looked up exactly like the 6.1 per-frame merge does (flow_scale_offset, with
//     the Tile Grid Offset when on, nearest texel at the 6.1 fragment coordinate);
//   * per-frame robustness r: the 6.1 merge's frame weight at the output pixel (the dilated mask sampled at the
//     undisplaced position, 0 where the displaced position leaves the frame);
//   * reference boost: the base frame's precision is divided by ref_boost (2) where the accumulated robustness is
//     below frame_t (4) frames; the accumulated robustness is the 6.1 accumulated weights as the 6.1 base merge reads
//     them (bilinear R8 sample x 25).
// The 6.1 base merge and denoise passes are not run: num / den goes straight to the 6.1 output encoding (white-balanced
// u16, black / white of the final pass).
//
// Merge domain: the merge works on an RGGB mosaic (its own convention: a BGGR burst is merged rotated by 180 degrees).
// flip = 1 (BGGR view): merge-domain raw pixel (x, y) = view pixel (W - 1 - x, H - 1 - y), output pixel (x, y) of the
// viewport = merge-domain (ow - 1 - x, oh - 1 - y), flow negated. The arithmetic in the merge domain is the earlier
// port's, value for value (exact path: the deterministic division / square root / exp2 below; SB61_FAST: native).
//
// Buffers:
//   dn     ushort  W x H            the frame's view (sensor values, view orientation)
//   dnl    float   4 x 65536        per merge-domain site (0 R, 1 = (1,0), 2 = (0,1), 3 B) and sensor value: the
//                                   normalised, white-balanced value (x the frame's exposure gain)
//   lut    float   3 x 10 x 4       the merge's Monte-Carlo noise LUT (row 2 = R, averaged green, B)
//   prec   float   gw x prows x 4   precision matrices of merge-domain guide rows [py0, py0 + prows)
//   flow   ushort  tw x th x 4      the frame's 6.1 flow texture (fp16); mask uchar GW x GH: the frame's 6.1 dilated
//                                   weight (comparison frame) or the 6.1 accumulated weights (base frame)
//   num, den float 3 per pixel of a band (viewport columns x band rows); out ushort 3 per pixel (the final encoding)
#pragma once
#include "mfm61_passes.h"

struct Sb61HhP {
    int W, H, gw, gh, ow, oh;   // view raw size, guide size (W / 2 x H / 2), output size (S W x S H)
    int flip;                   // 1: BGGR view, merged in the 180-degree-rotated (RGGB) domain
    int is_ref;                 // the base frame (no flow, weight 1, reference boost)
    int py0, prows;             // precision window: merge-domain guide rows [py0, py0 + prows)
    int y0, rows;               // band: viewport rows [y0, y0 + rows)
    int GW, GH, tw, th;         // the 6.1 guide grid and flow texture
    int lut_w, pad0;
    float fso[4];               // the frame's 6.1 flow_scale_offset
    float noise_off_x, noise_off_y, noise_scale_x, noise_scale_y;
    float pp1_x, pp1_y, pp1_z, pp1_w, pp2_x, pp2_y;
    float frame_t, ref_boost, aws;
    float black, white, pad1;   // output encoding (the 6.1 final pass)
};

// ------------------------------------------------------------------ maths (exact: correctly rounded, deterministic)
inline float sb61_hh_absf(float a) { return sb61_bitsf(sb61_fbits(a) & 0x7fffffffu); }
inline float sb61_hh_sat(float a) { return sb61_min(1.0f, sb61_max(0.0f, a)); }
inline float sb61_hh_lerp(float a, float b, float t) { return a + t * (b - a); }
inline float sb61_hh_next_up(float x) {
    const sb61_u32 u = sb61_fbits(x);
    if ((u & 0x7fffffffu) == 0u) return sb61_bitsf(1u);
    return sb61_bitsf((u >> 31) != 0u ? u - 1u : u + 1u);
}
inline float sb61_hh_next_down(float x) { return -sb61_hh_next_up(-x); }
inline bool sb61_hh_finite_normal(float x) {
    const sb61_u32 e = (sb61_fbits(x) >> 23) & 255u;
    return e != 0u && e != 255u;
}
inline float sb61_hh_div(float a, float b) {
#ifdef SB61_FAST
    return a / b;
#else
    const float q = a / b;
    if (!sb61_hh_finite_normal(q) || !sb61_hh_finite_normal(b) || !sb61_hh_finite_normal(a)) return q;
    float c = sb61_hh_next_down(sb61_hh_next_down(q));
    float best = c;
    float br = sb61_hh_absf(sb61_fma(-c, b, a));
    for (int i = 0; i < 4; ++i) {
        c = sb61_hh_next_up(c);
        const float r = sb61_hh_absf(sb61_fma(-c, b, a));
        if (r < br) { best = c; br = r; }
    }
    return best;
#endif
}
inline float sb61_hh_sqrt(float x) {
#ifdef SB61_FAST
    return sb61_fast_sqrt(x);
#else
    if (!(x > 0.0f)) return x == 0.0f ? x : sb61_sqrt_estimate(x);
    const float s = sb61_sqrt_estimate(x);
    if (!sb61_hh_finite_normal(s) || !sb61_hh_finite_normal(x)) return s;
    const float c0 = sb61_hh_next_down(sb61_hh_next_down(s));
    float best = c0;
    float br = sb61_hh_absf(sb61_fma(-c0, c0, x));
    float c = c0;
    for (int i = 0; i < 4; ++i) {
        c = sb61_hh_next_up(c);
        const float r = sb61_hh_absf(sb61_fma(-c, c, x));
        if (r < br) { best = c; br = r; }
    }
    return best;
#endif
}
// round half to even
inline float sb61_hh_rint(float x) {
    const float r = sb61_floor(x);
    const float d = x - r;
    if (d > 0.5f) return r + 1.0f;
    if (d < 0.5f) return r;
    const int ri = (int)r;
    return (ri & 1) != 0 ? r + 1.0f : r;
}
inline float sb61_hh_exp2(float x) {
#ifdef SB61_FAST
    return sb61_fast_exp2(x);
#else
    if (x != x) return x;
    if (x < -125.0f) return 0.0f;
    if (x > 127.0f) return sb61_bitsf(0x7f800000u);
    const float n = sb61_floor(x + 0.5f);
    const float f = x - n;
    float p = 1.5252733804059840e-05f;
    p = p * f; p = p + 1.5403530393381608e-04f;
    p = p * f; p = p + 1.3333558146428443e-03f;
    p = p * f; p = p + 9.6181291076284772e-03f;
    p = p * f; p = p + 5.5504108664821580e-02f;
    p = p * f; p = p + 2.4022650695910071e-01f;
    p = p * f; p = p + 6.9314718055994531e-01f;
    p = p * f; p = p + 1.0f;
    const int ni = (int)n;
    return p * sb61_bitsf((sb61_u32)(ni + 127) << 23);
#endif
}
inline float sb61_hh_flush(float x) { return sb61_hh_absf(x) < 7.8886090522101181e-31f ? 0.0f : x; }

// ------------------------------------------------------------------ texture reads (float bilinear, clamp to edge)
// the frame's normalised, white-balanced value at merge-domain raw pixel (x, y)
inline float sb61_hh_raw(SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int W, int H, int flip, int x, int y) {
    const int vx = flip != 0 ? W - 1 - x : x, vy = flip != 0 ? H - 1 - y : y;
    return dnl[(((y & 1) << 1) | (x & 1)) * 65536 + (int)dn[(sb61_i64)vy * W + vx]];
}
inline float sb61_hh_lut_y(SB61_DEV const float *lut, int lw, float u, int ch) {
    const float px = u * (float)lw - 0.5f;
    const float fx0 = sb61_floor(px);
    const float ax = px - fx0;
    const int x0 = (int)fx0;
    const int xa = sb61_clampi(x0, 0, lw - 1);
    const int xb = sb61_clampi(x0 + 1, 0, lw - 1);
    return sb61_hh_lerp(lut[xa * 4 + ch], lut[xb * 4 + ch], ax);
}
inline float sb61_hh_lut_sample(SB61_DEV const float *lut, int lw, float u, float v, int ch) {
    const float py = v * 3.0f - 0.5f;
    const float fy0 = sb61_floor(py);
    const float ay = py - fy0;
    const int y0 = (int)fy0;
    const int ya = sb61_clampi(y0, 0, 2);
    const int yb = sb61_clampi(y0 + 1, 0, 2);
    const float a = sb61_hh_lut_y(lut + ya * lw * 4, lw, u, ch);
    const float b = sb61_hh_lut_y(lut + yb * lw * 4, lw, u, ch);
    return sb61_hh_lerp(a, b, ay);
}
// bilinear of the precision window (guide rows [y0, y0 + rows) of a w x h texture, 4 floats per texel)
inline void sb61_hh_tex4_rows(SB61_DEV const float *t, int w, int h, int y0, int rows, float u, float v, SB61_THREAD float *o) {
    const float px = u * (float)w - 0.5f;
    const float py = v * (float)h - 0.5f;
    const float fx0 = sb61_floor(px);
    const float fy0 = sb61_floor(py);
    const float ax = px - fx0;
    const float ay = py - fy0;
    const int x0 = (int)fx0;
    const int yi = (int)fy0;
    const int xa = sb61_clampi(x0, 0, w - 1);
    const int xb = sb61_clampi(x0 + 1, 0, w - 1);
    const int ya = sb61_clampi(sb61_clampi(yi, 0, h - 1) - y0, 0, rows - 1);
    const int yb = sb61_clampi(sb61_clampi(yi + 1, 0, h - 1) - y0, 0, rows - 1);
    for (int c = 0; c < 4; ++c) {
        const float top = sb61_hh_lerp(t[((sb61_i64)ya * w + xa) * 4 + c], t[((sb61_i64)ya * w + xb) * 4 + c], ax);
        const float bot = sb61_hh_lerp(t[((sb61_i64)yb * w + xa) * 4 + c], t[((sb61_i64)yb * w + xb) * 4 + c], ax);
        o[c] = sb61_hh_lerp(top, bot, ay);
    }
}

// ------------------------------------------------------------------ precision matrices (merge-domain guide pixel)
inline void sb61_hh_diag_add(float ne, float se, SB61_THREAD float *t) {
    t[0] = t[0] + ne * ne;
    t[1] = t[1] + se * se;
    t[2] = t[2] + ne * se;
}
// guide pixel (ox, py0 + ly) -> prec[(ly * gw + ox) * 4 ..]
inline void sb61_hh_precision_pixel(Sb61HhP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, SB61_DEV const float *lut,
                                    int ox, int ly, SB61_DEV float *out) {
    const int oy = ly + P.py0;
    const int w = P.gw;
    const int h = P.gh;
    float g1a[9];
    float g2a[9];
    float mean_luma = 0.0f;
    float m0g = 0.0f;
    float m1g = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int qx = sb61_clampi(ox + x, 0, w - 1);
            const int qy = sb61_clampi(oy + y, 0, h - 1);
            const float r = sb61_hh_sqrt(sb61_max(0.0f, sb61_hh_raw(dn, dnl, P.W, P.H, P.flip, 2 * qx, 2 * qy)));
            const float g1 = sb61_hh_sqrt(sb61_max(0.0f, sb61_hh_raw(dn, dnl, P.W, P.H, P.flip, 2 * qx + 1, 2 * qy)));
            const float g2 = sb61_hh_sqrt(sb61_max(0.0f, sb61_hh_raw(dn, dnl, P.W, P.H, P.flip, 2 * qx, 2 * qy + 1)));
            const float b = sb61_hh_sqrt(sb61_max(0.0f, sb61_hh_raw(dn, dnl, P.W, P.H, P.flip, 2 * qx + 1, 2 * qy + 1)));
            g1a[(y + 1) * 3 + x + 1] = g1;
            g2a[(y + 1) * 3 + x + 1] = g2;
            const float luma = 0.25f * (((r + g1) + g2) + b);
            const float wt = (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f) * 0.0625f;
            mean_luma = mean_luma + wt * luma;
            m0g = m0g + (g1 + g2);
            const float q1 = g1 * g1;
            const float q2 = g2 * g2;
            m1g = m1g + (q1 + q2);
        }
    }
    m0g = sb61_hh_div(m0g, 18.0f);
    m1g = sb61_hh_div(m1g, 18.0f);
    const float green_var = sb61_max(0.0f, m1g - m0g * m0g);
    float t[3];
    t[0] = 0.0f; t[1] = 0.0f; t[2] = 0.0f;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            const float g00 = g1a[y * 3 + x], g01 = g1a[y * 3 + x + 1];
            const float g10 = g2a[y * 3 + x], g11 = g2a[y * 3 + x + 1];
            const float g20 = g1a[(y + 1) * 3 + x], g21 = g1a[(y + 1) * 3 + x + 1];
            const float g30 = g2a[(y + 1) * 3 + x], g31 = g2a[(y + 1) * 3 + x + 1];
            sb61_hh_diag_add(0.5f * ((g00 - g10) + (g11 - g20)), 0.5f * ((g11 - g00) + (g20 - g10)), t);
            sb61_hh_diag_add(0.5f * ((g21 - g31) + (g11 - g20)), 0.5f * ((g21 - g11) + (g31 - g20)), t);
            sb61_hh_diag_add(0.5f * (g01 - g20), 0.5f * (g21 - g00), t);
            sb61_hh_diag_add(0.5f * (g11 - g30), 0.5f * (g31 - g10), t);
        }
    }
    const float a0 = t[0] * 0.0625f;
    const float a1 = t[1] * 0.0625f;
    const float a2 = t[2] * 0.0625f;
    const float trace0 = a0 + a1;
    const float txx = 0.5f * trace0 + a2;
    const float tyy = 0.5f * trace0 - a2;
    const float txy = 0.5f * (a1 - a0);
    const float nu = (mean_luma - P.noise_off_x) * P.noise_scale_x;
    const float nv = (0.0f - P.noise_off_y) * P.noise_scale_y;
    const float gnv = 2.0f * sb61_hh_lut_sample(lut, P.lut_w, nu, nv, 1);
    const float tnv = 0.75f * gnv;
    float green_signal = 0.0f;
    if (green_var > 0.0f) green_signal = sb61_hh_sqrt(green_var * sb61_hh_div(green_var, green_var + gnv));
    const float trace = txx + tyy;
    const float delta = txx - tyy;
    const float t2 = 2.0f * txy;
    const float gap = sb61_hh_sqrt(delta * delta + t2 * t2);
    float l1 = sb61_max(0.0f, 0.5f * (trace + gap));
    const float l2 = sb61_max(0.0f, 0.5f * (trace - gap));
    float e1x = 1.0f;
    float e1y = 0.0f;
    if (gap > 0.0f) {
        const float dx = delta >= 0.0f ? gap + delta : 2.0f * txy;
        const float dy = delta >= 0.0f ? 2.0f * txy : gap - delta;
        const float n = sb61_hh_sqrt(dx * dx + dy * dy);
        e1x = sb61_hh_div(dx, n);
        e1y = sb61_hh_div(dy, n);
    }
    const float e2x = -e1y;
    const float e2y = e1x;
    const float s1 = sb61_hh_sqrt(l1);
    const float s2 = sb61_hh_sqrt(l2);
    const float coherence = sb61_hh_div(s1 - s2, (s1 + s2) + 1e-6f);
    if (l1 > 0.0f) l1 = l1 * sb61_hh_div(l1, l1 + tnv);
    const float strength = sb61_hh_sqrt(l1);
    const float blur_strength = sb61_max(strength, green_signal);
    const float t_blurr = sb61_hh_sat(1.0f - P.pp2_y * (blur_strength - P.pp1_z));
    const float tshrink = sb61_min(coherence, 5.0f * strength);
    const float k1 = sb61_hh_lerp(sb61_hh_lerp(P.pp1_w, P.pp1_x, tshrink), P.pp2_x, t_blurr);
    const float k2 = sb61_hh_lerp(sb61_hh_lerp(P.pp1_w, P.pp1_y, coherence), P.pp2_x, t_blurr);
    const float kk1 = k1 * k1;
    const float kk2 = k2 * k2;
    const sb61_i64 o = ((sb61_i64)ly * w + ox) * 4;
    out[o] = kk1 * (e1x * e1x) + kk2 * (e2x * e2x);
    out[o + 1] = kk1 * (e1y * e1y) + kk2 * (e2y * e2y);
    out[o + 2] = kk1 * (e1x * e1y) + kk2 * (e2x * e2y);
    out[o + 3] = 0.0f;
}

// ------------------------------------------------------------------ fusion: one frame at viewport pixel (x, y0 + y)
// nd: the frame's contributions n0 n1 n2 (sum of w x value per channel) and d0 d1 d2 (sum of w). tcx / tcy: the 6.1
// fragment coordinates of the pixel (the engine's tox / toy), for the 6.1 lookups. Returns false when the frame adds
// nothing here (FAST: rejected or outside the frame; the exact path always computes, like the earlier port).
inline bool sb61_hh_fusion_pixel(sb61_alu_t alu, Sb61HhP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl,
                                 SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *mask, SB61_DEV const float *prec,
                                 float tcx, float tcy, int x, int vy, SB61_THREAD float *nd) {
    // 6.1 side (viewport orientation): the per-frame merge's weight and flow lookup, the base merge's accumulated weights
    const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
    float r = 1.0f, fl0 = 0.0f, fl1 = 0.0f, accr = 0.0f;
    if (P.is_ref == 0) {
        r = sb61_sample_u8(alu, mask, P.GW, P.GH, zx, zy);
        const float ftx = sb61_mad(zx, P.fso[0], P.fso[2]), fty = sb61_mad(zy, P.fso[1], P.fso[3]);
        const int fx = sb61_nearest_index(ftx, P.tw), fy = sb61_nearest_index(fty, P.th);
        const sb61_i64 fi = ((sb61_i64)fy * P.tw + fx) * 4;
        const float f0 = sb61_h2f((sb61_u32)flow[fi]), f1 = sb61_h2f((sb61_u32)flow[fi + 1]);
        const float su = zx + f0, sv = zy + f1;
        const bool outside = sb61_fabs(su - 0.5f) > 0.5f || sb61_fabs(sv - 0.5f) > 0.5f;
        r *= outside ? 0.0f : 1.0f;
#ifdef SB61_FAST
        if (r == 0.0f) return false;
#endif
        fl0 = P.flip != 0 ? -f0 : f0;
        fl1 = P.flip != 0 ? -f1 : f1;
    } else {
        accr = sb61_sample_u8(alu, mask, P.GW, P.GH, zx, zy) * P.aws;
    }
    // merge domain
    const int xm = P.flip != 0 ? P.ow - 1 - x : x, ym = P.flip != 0 ? P.oh - 1 - vy : vy;
    const float u = sb61_hh_div((float)xm + 0.5f, (float)P.ow);
    const float v = sb61_hh_div((float)ym + 0.5f, (float)P.oh);
    const float mu = u + fl0;
    const float mv = v + fl1;
    float pm[4];
    sb61_hh_tex4_rows(prec, P.gw, P.gh, P.py0, P.prows, mu, mv, pm);
    if (P.is_ref != 0 && accr < P.frame_t) {
        pm[0] = sb61_hh_div(pm[0], P.ref_boost);
        pm[1] = sb61_hh_div(pm[1], P.ref_boost);
        pm[2] = sb61_hh_div(pm[2], P.ref_boost);
    }
    const float jx = mu * (float)P.W - 0.5f;
    const float jy = mv * (float)P.H - 0.5f;
    const int cx = (int)sb61_hh_rint(jx);
    const int cy = (int)sb61_hh_rint(jy);
    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            const int ix = cx + dj;
            const int iy = cy + di;
            if (ix < 0 || iy < 0 || ix >= P.W || iy >= P.H) continue;
            const int ch = (ix & 1) + (iy & 1);
            const float dx = (float)ix - jx;
            const float dy = (float)iy - jy;
            const float mx = pm[0] * dx + pm[2] * dy;
            const float my = pm[2] * dx + pm[1] * dy;
            const float ds = dx * mx + dy * my;
            const float wgt = sb61_hh_flush(r * sb61_hh_exp2(-0.5f * ds));
            const float s = sb61_hh_raw(dn, dnl, P.W, P.H, P.flip, ix, iy);
            if (ch == 0) { n0 = n0 + wgt * s; d0 = d0 + wgt; }
            else if (ch == 1) { n1 = n1 + wgt * s; d1 = d1 + wgt; }
            else { n2 = n2 + wgt * s; d2 = d2 + wgt; }
        }
    }
    nd[0] = n0; nd[1] = n1; nd[2] = n2;
    nd[3] = d0; nd[4] = d1; nd[5] = d2;
    return true;
}

// ------------------------------------------------------------------ num / den -> the 6.1 final encoding
// (white-balanced value x (white - black) + black, clamped to [1, white], rounded; NaN -> 0)
inline void sb61_hh_resolve_pixel(Sb61HhP P, SB61_DEV const float *num, SB61_DEV const float *den, sb61_i64 i,
                                  SB61_THREAD sb61_u32 *outv) {
    float dn[3];
    for (int c = 0; c < 3; ++c) dn[c] = num[i + c] / den[i + c];
    const float wsc = P.white - P.black;
    float o[3] = {0.0f, 0.0f, 0.0f};
    if (!(dn[0] != dn[0] || dn[1] != dn[1] || dn[2] != dn[2]))
        for (int c = 0; c < 3; ++c) o[c] = sb61_min(sb61_max(sb61_mad(dn[c], wsc, P.black), 1.0f), P.white);
    for (int c = 0; c < 3; ++c) outv[c] = (sb61_u32)(o[c] + 0.5f);
}
