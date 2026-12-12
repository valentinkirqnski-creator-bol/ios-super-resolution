// passes71.h - our C++ re-expression of the GPU passes of RCam 7.1.015's MFM (guide, base reference filter,
// rejection, dilate, accumulated mask, merge, normalise), started from the 8.4.167 replica (passes84.h) and changed
// where 7.1 differs (see ../SPEC.md, "per pass").  Each function computes one output pixel the way the pass does on
// this PC's GPU (the reference: Google's 7.1 code in the emulator, its GLSL on this GPU), with the texture / export /
// ALU conventions of gpu.h.
//
// Input: 7.1 with a 16-bit raw view (MfmProcessor raw_bits 16) binds the raw frame as an R16UI texture of the full
// view (W x H); there is no extracted-Bayer pass.  (On a Pixel 3 the RAW10 zero-copy path reads the same integer
// values through a packed texture; the values the passes see are identical.)
#pragma once
#include <cstdlib>
#include "gpu71.h"

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

namespace s71 {

using gpu::Tex;

inline float mad(float a, float b, float c) { return a * b + c; }                // GLSL a*b+c, not contracted
inline float cdiv(float a, float c) { return a * (1.0f / c); }                    // x / const -> x * (1/const)
inline float vdiv(float a, float b) { return gpu::g_div(a, b); }                  // a / b -> a * rcp(b)
inline float dot13(float x, float y, float z) { return ((x + y) + z) * (1.0f / 3.0f); }   // dot(v, vec3(1/3))

inline void mirror(float &u, float &v, const float b[4]) {
    if (u <= b[0]) u = 2.0f * b[0] - u;
    if (v <= b[1]) v = 2.0f * b[1] - v;
    if (u > b[2]) u = 2.0f * b[2] - u;
    if (v > b[3]) v = 2.0f * b[3] - v;
}

// compile-variant switches (diagnosis; defaults = the variant that matches this PC's GPU, see SPEC.md)
struct Variants {
    int guide_rgbvar = 0;    // 0: (9/64) * (((a+b)+c) * (1/3));  1: ((a+b)+c) * (9/64 * 1/3)
    int rej_noise = 0;       // reserved
    int dilate_div = 0;      // 0: r * (1/3);  1: r / 3 (correctly rounded);  2: r * rcp(3)
    int merge_acc = 0;       // 0: per-tap a + i * w (no fusion);  1: fused fma per tap;  2: x-outer tap order
    int merge_kd = 0;        // kernel distance association / fusion (diagnosis)
    int merge_fetch = 0;     // 0: v * gain + blt;  1: fma(v, gain, blt)
    int merge_cs = 0;        // 0: uv * size - 0.5;  1: fma(uv, size, -0.5)
    int merge_exp = 0;       // 0: measured GPU exp2;  1: correctly rounded exp2
};
inline Variants &V() { static Variants v; return v; }

// ------------------------------------------------------------------------------------------------ uniforms
struct GuideP {
    float ts[4];                 // tex_size: the FULL raw view (W, H, 1/W, 1/H)
    float gains[4], blt[4];      // R, G (R row), G (B row), B
    float border[4], nsb[4], cov1[4], cov2[4];
    float force_rgb;
    float cov_rg_f[4], cov_b_f[2];
};
struct RejectP {
    float ts[4], fso[4], unb_scale[2], unb_thresh, nsb[4], border[4];
    float boost, boost_var, motion_thresh, cdm[2];
};
struct MergeP {
    float ts[4], fso[4], gains[4], blt[4], border[4], cov_rg[4], cov_b[2];
    float frame_w;
    bool rggb = false;           // BAYER_RGGB (else BGGR; 7.1 MFM supports only these two)
    // app (mfm71::Options::grid_kernel_width_*, NOT RCam): the kernel's inverse covariance x this for the taps of output
    // channel R, G, B (1 / width^2; x 1 is exact: RCam's arithmetic unchanged)
    float kprec[3] = {1.0f, 1.0f, 1.0f};
};

// non-Android merge (mfm71::Options::non_android): zoomed_tc = M (tc - 0.5) + 0.5, M = diag(m, m, 1, 1) with translation
// t (column 3; 0 unless Options::grid_scale), the zero terms of the matrix product exact, homog.w = 1; separate
// statements (no contraction). With t = 0, b + t == b (the view_zoom path unchanged).
inline float zoom_tc(float tc, float m, float t = 0.0f) {
    const float a = tc - 0.5f;
    const float b = m * a;
    const float c = (b + t) / 1.0f;
    return c + 0.5f;
}

// raw view as the R16UI texture: integer texel values (as float), clamp to edge
struct RawTex {
    const uint16_t *p = nullptr;
    int w = 0, h = 0;
    float at(int x, int y) const {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return (float)p[(size_t)y * w + x];
    }
    // textureGather: x=(x0,y1) y=(x1,y1) z=(x1,y0) w=(x0,y0)
    void gather(float u, float v, float out[4]) const {
        int x0, y0; float fx, fy;
        gpu::fixcoord(u, w, x0, fx);
        gpu::fixcoord(v, h, y0, fy);
        out[0] = at(x0, y0 + 1); out[1] = at(x0 + 1, y0 + 1); out[2] = at(x0 + 1, y0); out[3] = at(x0, y0);
    }
};

// B-spline bicubic through four bilinear taps, |texel|
inline void bicubic_abs(const Tex &t, float u, float v, const float ts[4], float out[4]) {
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u, v};
    for (int a = 0; a < 2; ++a) {
        float x = mad(uv[a], ts[a], 0.5f);
        float iuv = std::floor(x);
        float f = x - iuv;
        const float s6 = 1.0f / 6.0f;
        float w0 = s6 * mad(f, mad(f, -f + 3.0f, -3.0f), 1.0f);
        float w1 = s6 * mad(f * f, mad(3.0f, f, -6.0f), 4.0f);
        float w2 = s6 * mad(f, mad(f, mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
        float w3 = s6 * (f * f * f);
        g0[a] = w0 + w1;
        g1[a] = w2 + w3;
        float h0 = -1.0f + vdiv(w1, g0[a]);
        float h1 = 1.0f + vdiv(w3, g1[a]);
        p00[a] = (iuv + h0 - 0.5f) * ts[2 + a];
        p11[a] = (iuv + h1 - 0.5f) * ts[2 + a];
    }
    float s0[4], s1[4], s2[4], s3[4];
    gpu::sample_linear(t, p00[0], p00[1], s0);
    gpu::sample_linear(t, p11[0], p00[1], s1);
    gpu::sample_linear(t, p00[0], p11[1], s2);
    gpu::sample_linear(t, p11[0], p11[1], s3);
    for (int k = 0; k < 4; ++k) {
        float top = mad(g0[0], std::fabs(s0[k]), g1[0] * std::fabs(s1[k]));
        float bot = mad(g0[0], std::fabs(s2[k]), g1[0] * std::fabs(s3[k]));
        out[k] = mad(g0[1], top, g1[1] * bot);
    }
}

// ------------------------------------------------------------------------------------------------ guide
// Half-res output; reads the raw view through three gathers per row (GetThreeRggbValues of the non-zero-copy path):
// quad (TL, TR, BL, BR) = gather.wzxy, then for BGGR .wyzx -> (R = BR, G = TR, G = BL, B = TL).
inline void guide_pixel(const RawTex &raw, const Tex &lut, const GuideP &P, bool rggb, float tcx, float tcy,
                        float out[4], float cov[3]) {
    float u = tcx, v = tcy;
    mirror(u, v, P.border);
    float m0[3] = {0, 0, 0}, m1[3] = {0, 0, 0}, avg[3] = {0, 0, 0};
    float m0g = 0, m1g = 0, center_green = 0;
    float g0v[9], g1v[9];
    static const float Wt[3] = {0.25f, 0.5f, 0.25f};
    for (int y = -1; y <= 1; ++y) {
        const float py = v + (2.0f * (float)y) * P.ts[3];
        float vals[3][4];
        for (int q = 0; q < 3; ++q) {
            const float px = u + (q == 0 ? -2.0f * P.ts[2] : (q == 2 ? 2.0f * P.ts[2] : 0.0f));
            float g[4], s[4];
            raw.gather(px, py, g);
            const float t4[4] = {g[3], g[2], g[0], g[1]};               // .wzxy = TL TR BL BR
            if (rggb) { for (int k = 0; k < 4; ++k) s[k] = t4[k]; }
            else { s[0] = t4[3]; s[1] = t4[1]; s[2] = t4[2]; s[3] = t4[0]; }   // .wyzx
            for (int k = 0; k < 4; ++k) vals[q][k] = mad(s[k], P.gains[k], P.blt[k]);
        }
        for (int x = -1; x <= 1; ++x) {
            float q4[4], lin[4];
            for (int k = 0; k < 4; ++k) { lin[k] = std::max(0.0f, vals[x + 1][k]); q4[k] = gpu::g_sqrt(lin[k]); }
            const float rgb[3] = {q4[0], 0.5f * (q4[1] + q4[2]), q4[3]};
            const int idx = (y + 1) * 3 + x + 1;
            g0v[idx] = q4[1];
            g1v[idx] = q4[2];
            const float w = Wt[x + 1] * Wt[y + 1];
            for (int c = 0; c < 3; ++c) avg[c] = mad(rgb[c], w, avg[c]);
            if (x == 0 && y == 0) center_green = rgb[1];
            for (int c = 0; c < 3; ++c) m0[c] += rgb[c];
            // the compiler folds sqrt(v) * sqrt(v) -> v (as in 8.4)
            m1[0] += lin[0];
            m1[1] = mad(rgb[1], rgb[1], m1[1]);
            m1[2] += lin[3];
            m0g += q4[1] + q4[2];
            m1g += lin[1] + lin[2];
        }
    }
    float rgbvar[3];
    for (int c = 0; c < 3; ++c) {
        m0[c] = cdiv(m0[c], 9.0f);
        m1[c] = cdiv(m1[c], 9.0f);
        rgbvar[c] = std::max(0.0f, m1[c] - m0[c] * m0[c]);
    }
    m0g = cdiv(m0g, 18.0f);
    m1g = cdiv(m1g, 18.0f);
    const float gvar = std::max(0.0f, m1g - m0g * m0g);
    const float luma = mad(avg[2], 0.25f, mad(avg[1], 0.5f, avg[0] * 0.25f));
    const float nu = mad(luma, P.nsb[0], P.nsb[2]);
    const float nv = mad(0.0f, P.nsb[1], P.nsb[3]);
    float ln[4];
    gpu::sample_linear(lut, nu, nv, ln);
    const float gvn = 2.0f * ln[1];
    float rc[3], rvar;
    if (gvar > 3.0f * gvn && P.force_rgb == 0.0f) {
        rc[0] = avg[0]; rc[1] = center_green; rc[2] = avg[2];
        rvar = -std::max(rgbvar[1], gvar);
    } else {
        rc[0] = avg[0]; rc[1] = avg[1]; rc[2] = avg[2];
        if (V().guide_rgbvar == 0) rvar = (9.0f / 64.0f) * dot13(rgbvar[0], rgbvar[1], rgbvar[2]);
        else rvar = ((rgbvar[0] + rgbvar[1]) + rgbvar[2]) * ((9.0f / 64.0f) * (1.0f / 3.0f));
    }
    out[0] = rc[0]; out[1] = rc[1]; out[2] = rc[2]; out[3] = rvar;
    // ---- structure tensor from the two green planes (16 derivative sites), as 8.4
    float st[3] = {0, 0, 0};
    auto acc = [&](float dx, float dy) { st[0] = mad(dx, dx, st[0]); st[1] = mad(dy, dy, st[1]); st[2] = mad(dx, dy, st[2]); };
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float g00 = g0v[y * 3 + x], g01 = g0v[y * 3 + x + 1];
            const float g10 = g1v[y * 3 + x], g11 = g1v[y * 3 + x + 1];
            const float g20 = g0v[(y + 1) * 3 + x], g21 = g0v[(y + 1) * 3 + x + 1];
            const float g30 = g1v[(y + 1) * 3 + x], g31 = g1v[(y + 1) * 3 + x + 1];
            acc(0.5f * ((g11 - g00) + (g20 - g10)), 0.5f * ((g00 - g10) + (g11 - g20)));
            acc(0.5f * ((g21 - g11) + (g31 - g20)), 0.5f * ((g21 - g31) + (g11 - g20)));
            acc(0.5f * (g21 - g00), 0.5f * (g01 - g20));
            acc(0.5f * (g31 - g10), 0.5f * (g11 - g30));
        }
    for (int k = 0; k < 3; ++k) st[k] = st[k] / 16.0f;
    const float nterm = 0.75f;
    const float c0 = 0.5f * (st[0] + st[1]), c1 = 0.5f * (st[1] - st[0]);
    const float sxx = c0 + st[2], syy = c0 - st[2], sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sqd = gpu::g_sqrt(std::max(mad(diff, diff, 4.0f * sxy * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f, e2 = (trace - sqd) * 0.5f;
    float ev1[2] = {1.f, 0.f}, ev2[2] = {0.f, 1.f};
    if (std::fabs(sxy) > 0.0001f) {
        const float a = sxy, b = e1 - sxx;
        const float inv = gpu::g_rsq(mad(b, b, a * a));
        const float sg = sxy > 0 ? 1.f : (sxy < 0 ? -1.f : 0.f);
        ev1[0] = (a * inv) * -sg;
        ev1[1] = (b * inv) * -sg;
        ev2[0] = -ev1[1];
        ev2[1] = ev1[0];
    } else if (sxx < syy) {
        ev1[0] = 0; ev1[1] = 1; ev2[0] = 1; ev2[1] = 0;
    }
    const float sv1 = gpu::g_sqrt(e1), sv2 = gpu::g_sqrt(std::max(e2, 0.0f));
    e1 = e1 * vdiv(e1, e1 + nterm * gvn);
    const float sv1d = gpu::g_sqrt(e1);
    const float coherence = vdiv(sv1 - sv2, sv1 + sv2 + 1.0e-6f);
    const float strength = sv1d;
    const float gstd = gpu::g_sqrt(vdiv(gvar * gvar, gvar + gvn));
    const float dom = std::max(strength, gstd) - P.cov1[2];
    const float blur = gpu::clamp01(1.0f - dom * P.cov2[1]);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    auto mix = [](float a, float b, float t) { return a + (b - a) * t; };
    const float aniso = mix(base, shr, std::min(coherence, strength * 5.0f));
    const float s1 = mix(aniso, bls, blur);
    const float s2 = mix(mix(base, str, coherence), bls, blur);
    const float l1 = s1 * s1, l2 = s2 * s2;
    const float rr00 = std::fmaf(ev1[1] * l2, ev1[1], (ev1[0] * l1) * ev1[0]);
    const float rr11 = std::fmaf(ev2[1] * l2, ev2[1], (ev2[0] * l1) * ev2[0]);
    const float rr01 = ev1[0] * std::fmaf(ev1[1], l2, -(ev1[1] * l1));
    cov[0] = gpu::clamp01(mad(rr00, P.cov_rg_f[1], P.cov_rg_f[0]));
    cov[1] = gpu::clamp01(mad(rr11, P.cov_rg_f[3], P.cov_rg_f[2]));
    cov[2] = gpu::clamp01(mad(rr01, P.cov_b_f[1], P.cov_b_f[0]));
}

// ------------------------------------------------------------------------------------------------ base ref filter
inline void base_ref_pixel(const Tex &guide, const float ts[4], float tcx, float tcy, float out[4]) {
    bicubic_abs(guide, tcx, tcy, ts, out);
    float c[4];
    gpu::sample_linear(guide, tcx, tcy, c);
    if (c[3] < 0.0f) out[3] = -out[3];
}

// ------------------------------------------------------------------------------------------------ rejection
inline thread_local float *g_rej_dbg = nullptr;
// returns 1 - weight (pre unorm8).  7.1: one LUT row (the reference frame's model, read at v = 0), noise * 9/64 for RGB
// rejection, noise and pixel variance doubled; no kFilterVarianceScale.
inline float rejection_pixel(const Tex &base_ref, const Tex &alt_guide, const Tex &flow, const Tex &unb, const Tex &lut,
                             const RejectP &P, float tcx, float tcy) {
    float fl[4];
    gpu::sample_nearest(flow, mad(tcx, P.fso[0], P.fso[2]), mad(tcy, P.fso[1], P.fso[3]), fl);
    float wu = tcx + fl[0], wv = tcy + fl[1];
    mirror(wu, wv, P.border);
    float ub[4];
    gpu::sample_linear(unb, tcx * P.unb_scale[0], tcy * P.unb_scale[1], ub);
    float unblocker = ub[0];
    const float lfv = fl[2];
    bool prior = false;
    if (lfv < P.unb_thresh) unblocker = 0.0f;
    if (lfv > P.motion_thresh) prior = true;
    float R[4];
    gpu::sample_linear(base_ref, tcx, tcy, R);
    const bool green_only = R[3] < 0.0f;
    R[3] = std::fabs(R[3]);
    float C[4];
    bicubic_abs(alt_guide, wu, wv, P.ts, C);
    const float luma = green_only ? R[1] : dot13(R[0], R[1], R[2]);
    float n0[4];
    gpu::sample_linear(lut, mad(luma, P.nsb[0], P.nsb[2]), mad(0.0f, P.nsb[1], P.nsb[3]), n0);
    float nv[3] = {n0[0], n0[1], n0[2]};
    if (!green_only) for (int c = 0; c < 3; ++c) nv[c] = nv[c] * (9.0f / 64.0f);
    float pv = std::min(R[3], C[3]);
    const float minv = green_only ? nv[1] : dot13(nv[0], nv[1], nv[2]);
    float boost = 1.0f;
    if (R[3] > P.boost_var * minv && prior) boost = P.boost;
    for (int c = 0; c < 3; ++c) nv[c] = nv[c] * 2.0f;
    pv *= 2.0f;
    float d2[3];
    for (int c = 0; c < 3; ++c) {
        const float d = C[c] - R[c];
        d2[c] = std::max(0.0f, d * d - nv[c]);
        d2[c] = vdiv(d2[c], std::max(pv, nv[c]));
    }
    float dist = green_only ? P.cdm[1] * d2[1] : P.cdm[0] * dot13(d2[0], d2[1], d2[2]);
    dist *= boost;
    const float w = gpu::g_exp2(std::min(-dist, 0.0f));
    const float weight = std::min(1.0f - unblocker, w);
    if (g_rej_dbg) {
        const float d[16] = {R[0], R[1], R[2], R[3], C[0], C[1], C[2], C[3], d2[2], boost, pv, nv[1], d2[0], d2[1], dist, w};
        for (int i = 0; i < 16; ++i) g_rej_dbg[i] = d[i];
    }
    return 1.0f - weight;
}

// ------------------------------------------------------------------------------------------------ dilate
// 7.1: output at the rejection resolution (half res); the same 9-gather footprint as 8.4, then rejection / 3
inline float dilate_pixel(const Tex &rej, const float ts[4], float tcx, float tcy) {
    float r = 0.0f, g[4];
    auto G = [&](float ox, float oy) { gpu::gather(rej, mad(ox, ts[2], tcx), mad(oy, ts[3], tcy), g); };
    auto dot4 = [&]() { return ((g[0] + g[1]) + g[2]) + g[3]; };
    G(-1.5f, -1.5f); r += dot4();
    G(0.5f, -1.5f); r += dot4();
    G(1.5f, -1.5f); r += g[2]; r += g[1];
    G(-1.5f, 0.5f); r += dot4();
    G(0.5f, 0.5f); r += dot4();
    G(1.5f, 0.5f); r += g[2]; r += g[1];
    G(-1.5f, 1.5f); r += g[0]; r += g[1];
    G(0.5f, 1.5f); r += g[0]; r += g[1];
    G(1.5f, 1.5f); r += g[1];
    if (V().dilate_div == 0) r = r * (1.0f / 3.0f);
    else if (V().dilate_div == 1) r = r / 3.0f;
    else r = r * gpu::g_rcp(3.0f);
    return 1.0f - r;
}

// ------------------------------------------------------------------------------------------------ merge
// GetKernelWeight: exp2(-0.5 * (ox^2 cx + oy^2 cy + ox oy cz 2)) + 5e-5.  The cross term's rounding follows what this
// PC's shader compiler made of the unrolled 3x3 loop (measured, tools/replay_merge71.py): in the row y = -1 it is
// (ox * (oy * cz)) * 2 (oy * cz shared by the row), in the rows y = 0, +1 ((ox * oy) * cz) * 2.
inline float kernel_weight(float ox, float oy, const float cv[3], int row = 0) {
    float kd;
    switch (V().merge_kd) {
    case 1: kd = std::fmaf(ox * ox, cv[0], (oy * oy) * cv[1]) + ((ox * oy) * cv[2]) * 2.0f; break;
    case 2: kd = ((ox * ox) * cv[0] + (oy * oy) * cv[1]) + ((ox * oy) * cv[2]) * 2.0f; break;   // one form for all rows
    default: {
        const float cross = row < 0 ? ox * (oy * cv[2]) : (ox * oy) * cv[2];
        kd = ((ox * ox) * cv[0] + (oy * oy) * cv[1]) + cross * 2.0f;
        break;
    }
    }
    return (V().merge_exp ? (float)std::exp2((double)(-0.5f * kd)) : gpu::g_exp2(-0.5f * kd)) + 0.00005f;
}
inline thread_local float *g_merge_dbg = nullptr;

// contribution of one frame to output pixel (tcx, tcy) on the full raw grid: colour rgb + weights rgb.
// 7.1 non-zero-copy path: coord = uv * tex_size - 0.5, anchor = round(coord), 3x3 texelFetch of the raw texture, each
// tap's value goes to its CFA channel (FetchInputPixel) and is accumulated in loop order (y outer, x inner).
inline void merge_pixel(const RawTex &raw, const Tex &cov, const Tex *dil, const Tex &flow, const MergeP &P, float tcx,
                        float tcy, float col[3], float wts[3]) {
    float fl[4];
    gpu::sample_nearest(flow, mad(tcx, P.fso[0], P.fso[2]), mad(tcy, P.fso[1], P.fso[3]), fl);
    float fw = 1.0f;
    if (P.frame_w != 0.0f) { float d[4]; gpu::sample_linear(*dil, tcx, tcy, d); fw = d[0]; }
    float su = tcx + fl[0], sv = tcy + fl[1];
    mirror(su, sv, P.border);
    float cvs[4];
    gpu::sample_linear(cov, su, sv, cvs);
    const float cv[3] = {mad(cvs[0], P.cov_rg[1], P.cov_rg[0]), mad(cvs[1], P.cov_rg[3], P.cov_rg[2]), mad(cvs[2], P.cov_b[1], P.cov_b[0])};
    float cvc[3][3];   // per output channel (app: grid_kernel_width_*; P.kprec = 1: = cv)
    for (int c = 0; c < 3; ++c) for (int i = 0; i < 3; ++i) cvc[c][i] = cv[i] * P.kprec[c];
    const float csx = V().merge_cs ? std::fmaf(su, P.ts[0], -0.5f) : su * P.ts[0] - 0.5f;
    const float csy = V().merge_cs ? std::fmaf(sv, P.ts[1], -0.5f) : sv * P.ts[1] - 0.5f;
    const float rx = std::nearbyint(csx), ry = std::nearbyint(csy);
    const float subx = rx - csx, suby = ry - csy;
    const int ix = (int)rx, iy = (int)ry;
    float ai[3] = {0, 0, 0}, aw[3] = {0, 0, 0};
    for (int t = 0; t < 9; ++t) {
            const int y = V().merge_acc == 2 ? t % 3 - 1 : t / 3 - 1, x = V().merge_acc == 2 ? t / 3 - 1 : t % 3 - 1;
            const int X = ix + x, Y = iy + y;
            const float val = raw.at(X, Y);
            const int ind = ((Y & 1) << 1) + (X & 1);
            int ch, gi;   // output channel, gains index
            if (ind == 0) { ch = P.rggb ? 0 : 2; gi = P.rggb ? 0 : 3; }
            else if (ind == 1) { ch = 1; gi = 1; }
            else if (ind == 2) { ch = 1; gi = 2; }
            else { ch = P.rggb ? 2 : 0; gi = P.rggb ? 3 : 0; }
            const float f = V().merge_fetch ? std::fmaf(val, P.gains[gi], P.blt[gi]) : mad(val, P.gains[gi], P.blt[gi]);
            const float w = kernel_weight(subx + (float)x, suby + (float)y, cvc[ch], y);
            if (V().merge_acc != 1) { ai[ch] = ai[ch] + f * w; aw[ch] = aw[ch] + w; }
            else { ai[ch] = std::fmaf(f, w, ai[ch]); aw[ch] = aw[ch] + w; }
        }
    for (int c = 0; c < 3; ++c) { col[c] = ai[c] * fw; wts[c] = aw[c] * fw; }
}

// fp16 additive blend: source converted to fp16 (toward zero), result rounded toward zero
inline float blend_add16(float dst, float src) {
    const float s = gpu::h2f(gpu::f2h(src, true));
    return gpu::h2f(gpu::f2h(dst + s, true));
}

}  // namespace s71

}  // namespace rcam71m
