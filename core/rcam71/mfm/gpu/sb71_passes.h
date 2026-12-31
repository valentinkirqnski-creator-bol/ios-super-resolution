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
#pragma once
#include "sb84_passes.h"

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
    float m0[3] = {0.0f, 0.0f, 0.0f}, m1[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0.0f, 0.0f, 0.0f};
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
    r = r + g[0]; r = r + g[1];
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
