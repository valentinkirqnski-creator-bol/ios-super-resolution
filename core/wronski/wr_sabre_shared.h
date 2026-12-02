// GCam SABRE 6.3.017-style robustness (Config::robustness_model = SABRE63), per-pixel code written once
// for C++ (wr_shaders_cpu.cpp) and Metal (WronskiKernels.metal), like wr_shaders_shared.h. Our own
// implementation of the behaviour described in Documents/super/SABRE_6.3.017_ROBUSTNESS_COMPLETE.md:
//
//  guide     per guide pixel (one Bayer quad): sqrt-space colours of the 3x3 quads around a centre quad
//            that is kept 2.5 quads away from the frame border by reflection; a [1,2,1] x [1,2,1]
//            weighted mean colour, the 9-quad colour variance and the 18-green variance; where the green
//            variance exceeds 3x twice the noise LUT's averaged-green variance, the pixel is "green only":
//            (mean R, centre green, mean B, -max(green colour variance, green variance)); otherwise
//            (mean RGB, 9/64 x mean channel variance). Stored at half precision.
//  base      the reference guide resampled at its own texel centres with the cubic B-spline filter of
//            absolute values; the variance keeps the green-only sign of the unfiltered texel. Half.
//  reject    reference (filtered base) vs the B-spline sample of the comparison guide at the flow-warped,
//            border-reflected position; noise-subtracted squared colour difference normalised by
//            max(local variance, noise variance), weighted per mode, boosted on moving textured areas,
//            weight = 2^-distance, limited by 1 - unblocker; stored as the 8-bit value of 1 - weight.
//  dilate    1 - (sum of the 5x5 stored values) / 3, clamped, 8-bit: the frame's merge weight.
//  edge shift (optional, before the 8-bit store): on the alignment grey, the difference r = warped
//            comparison - reference over a 5x5 window is tested for being a shifted copy of the local
//            edge profile: correlation rho with the reference gradient across the edge, and the implied
//            shift u = cov / var(gradient) in guide px; weight 1 - smoothstep(lo, hi, |rho|) x
//            smoothstep(tau, 2 tau, |u|) where the gradient is well above the noise, 1 elsewhere.
#pragma once

#include "wr_align_shared.h"

#ifdef __METAL_VERSION__
#define WR_F16(x) float(half(x))   // float -> half conversion, round to nearest even
#else
#include <cmath>
// float -> IEEE half (round to nearest even, subnormals, overflow to infinity) -> float
inline float wr_f16_rne(float x) {
    if (!(std::fabs(x) < 65520.0f)) return std::fabs(x) >= 65520.0f ? std::copysign(INFINITY, x) : x;
    int e = 0;
    std::frexp(x, &e);
    const int q = (e > -13 ? e : -13) - 11;   // half quantum: 2^(exponent - 10), 2^-24 below the normals
    return std::ldexp(std::nearbyint(std::ldexp(x, -q)), q);
}
#define WR_F16(x) wr_f16_rne(x)
#endif

#ifdef __METAL_VERSION__
#define WR_ATAN2(y, x) precise::atan2(y, x)
#define WR_COS(x) precise::cos(x)
#define WR_SIN(x) precise::sin(x)
#else
#define WR_ATAN2(y, x) std::atan2(y, x)
#define WR_COS(x) std::cos(x)
#define WR_SIN(x) std::sin(x)
#endif

struct WrSabreParams {
    int gw, gh;                         // guide grid (raw / 2)
    int rw, rh;                         // raw size
    float gain0, gain1, gain2, gain3;   // per RGGB site (0,0) R, (1,0) G1, (0,1) G2, (1,1) B: WB x exposure
    WrFlowMap flow;
    float unb_scale_u, unb_scale_v;     // unblocker grid uv = guide uv * scale
    float unb_threshold;                // flow.z below it: no unblocker
    float motion_threshold;             // flow.z above it: motion prior (boost allowed)
    float mult_rgb, mult_green;         // colour-difference multipliers
    float boost, boost_var_ratio;       // motion boost and its variance gate (x minimum noise variance)
    float green_only_ratio;             // green-only guide when the green variance > ratio x 2 x LUT green (3)
    float dilate_divisor;               // merge weight = 1 - (5x5 sum) / divisor (3)
    // edge shift
    int es_enabled;
    int flow_w, flow_h;                 // flow tile grid (16 px tiles, stride 8, on the grey)
    float es_tau, es_rho_lo, es_rho_hi;
    float es_alpha, es_beta;            // mean of the 4 normalised noise-profile planes (no white balance)
};

inline WrV4 wr_v4_f16(WrV4 a) {
    WrV4 r = {WR_F16(a.x), WR_F16(a.y), WR_F16(a.z), WR_F16(a.w)};
    return r;
}
inline WrV4 wr_v4_abs(WrV4 a) {
    WrV4 r = {WR_FABS(a.x), WR_FABS(a.y), WR_FABS(a.z), WR_FABS(a.w)};
    return r;
}
// reflect a uv coordinate into [lo, hi] (one reflection at each end)
inline float wr_sabre_reflect(float t, float lo, float hi) {
    if (t <= lo) t = lo + (lo - t);
    if (t > hi) t = hi - (t - hi);
    return t;
}
// the 8-bit store of a [0, 1] value, read back as float
inline float wr_unorm8(float v) {
    const float c = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
    return WR_RINT(c * 255.0f) / 255.0f;
}

// noise LUT (10 columns, signal levels i / 9 in sqrt space): linear interpolation at luma * 9, clamped
WR_TPL(typename L)
inline WrV4 wr_sabre_noise(WR_TEX(L, lut), float luma) {
    float pos = luma * 9.0f;
    if (!(pos > 0.f)) pos = 0.f;
    if (pos > 9.f) pos = 9.f;
    const int i0 = (int)WR_FLOOR(pos);
    const int i1 = i0 < 9 ? i0 + 1 : 9;
    return wr_lerp4(WR_LOAD4(lut, i0, 0), WR_LOAD4(lut, i1, 0), pos - (float)i0);
}

// Cubic B-spline resampling of an RGBA texture through four bilinear taps (the Sigg-Hadwiger trick),
// taking the absolute value of every bilinear tap (the guide's variance carries a sign flag).
WR_TPL(typename S)
inline WrV4 wr_bspline_abs(WR_TEX(S, tex), float u, float v, int w, int h) {
    WR_NOCONTRACT
    const float sx = u * (float)w + 0.5f, sy = v * (float)h + 0.5f;
    const float bx = WR_FLOOR(sx), by = WR_FLOOR(sy);
    const float fx = sx - bx, fy = sy - by;
    const float sixth = 1.0f / 6.0f;
    // B-spline basis at fraction f: b0 = (1-f)^3/6, b1 = (3f^3 - 6f^2 + 4)/6, b2 = (-3f^3 + 3f^2 + 3f + 1)/6, b3 = f^3/6
    const float b0x = sixth * (fx * (fx * (3.0f - fx) - 3.0f) + 1.0f), b0y = sixth * (fy * (fy * (3.0f - fy) - 3.0f) + 1.0f);
    const float b1x = sixth * (fx * fx * (3.0f * fx - 6.0f) + 4.0f), b1y = sixth * (fy * fy * (3.0f * fy - 6.0f) + 4.0f);
    const float b2x = sixth * (fx * (fx * (3.0f - 3.0f * fx) + 3.0f) + 1.0f), b2y = sixth * (fy * (fy * (3.0f - 3.0f * fy) + 3.0f) + 1.0f);
    const float b3x = sixth * (fx * fx * fx), b3y = sixth * (fy * fy * fy);
    const float lx = b0x + b1x, ly = b0y + b1y;        // weight of the lower tap pair
    const float rx = b2x + b3x, ry = b2y + b3y;        // weight of the upper tap pair
    const float invw = 1.0f / (float)w, invh = 1.0f / (float)h;
    const float u0 = (bx + (b1x / lx - 1.0f) - 0.5f) * invw, v0 = (by + (b1y / ly - 1.0f) - 0.5f) * invh;
    const float u1 = (bx + (b3x / rx + 1.0f) - 0.5f) * invw, v1 = (by + (b3y / ry + 1.0f) - 0.5f) * invh;
    const WrV4 t00 = wr_v4_abs(WR_SAMPLE_LIN(tex, u0, v0)), t10 = wr_v4_abs(WR_SAMPLE_LIN(tex, u1, v0));
    const WrV4 t01 = wr_v4_abs(WR_SAMPLE_LIN(tex, u0, v1)), t11 = wr_v4_abs(WR_SAMPLE_LIN(tex, u1, v1));
    WrV4 o;
    o.x = ly * (lx * t00.x + rx * t10.x) + ry * (lx * t01.x + rx * t11.x);
    o.y = ly * (lx * t00.y + rx * t10.y) + ry * (lx * t01.y + rx * t11.y);
    o.z = ly * (lx * t00.z + rx * t10.z) + ry * (lx * t01.z + rx * t11.z);
    o.w = ly * (lx * t00.w + rx * t10.w) + ry * (lx * t01.w + rx * t11.w);
    return o;
}

// ---------------------------------------------------------------- guide (one Bayer quad)
WR_TPL(typename R, typename L)
inline WrV4 wr_sabre_guide(WR_TEX(R, raw), WR_TEX(L, lut), int gx, int gy, WrSabreParams p) {
    WR_NOCONTRACT
    // centre position in guide uv, reflected to stay 2.5 quads inside the frame
    const float eu = 2.5f / (float)p.gw, ev = 2.5f / (float)p.gh;
    const float cu = wr_sabre_reflect(((float)gx + 0.5f) / (float)p.gw, eu, 1.0f - eu);
    const float cv = wr_sabre_reflect(((float)gy + 0.5f) / (float)p.gh, ev, 1.0f - ev);
    const float inv_rw = 1.0f / (float)p.rw, inv_rh = 1.0f / (float)p.rh;
    const float snap = 0.5f - 1.0e-3f;   // a position between texels selects the quad to its upper left
    float mean_r = 0.f, mean_g = 0.f, mean_b = 0.f;
    float s_r = 0.f, s_g = 0.f, s_b = 0.f, q_r = 0.f, q_g = 0.f, q_b = 0.f;   // sums / sums of squares
    float s_gg = 0.f, q_gg = 0.f;                                              // over the 18 greens
    float centre_g = 0.f;
    for (int j = -1; j <= 1; ++j) {
        const float qv = cv + (2.0f * (float)j) * inv_rh;
        const int y0 = (int)(qv * (float)p.rh - snap);
        for (int i = -1; i <= 1; ++i) {
            const float qu = cu + (2.0f * (float)i) * inv_rw;
            const int x0 = (int)(qu * (float)p.rw - snap);
            const float r = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, x0, y0) * p.gain0));
            const float g1 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, x0 + 1, y0) * p.gain1));
            const float g2 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, x0, y0 + 1) * p.gain2));
            const float b = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, x0 + 1, y0 + 1) * p.gain3));
            const float g = 0.5f * (g1 + g2);
            const float wgt = (i == 0 ? 0.5f : 0.25f) * (j == 0 ? 0.5f : 0.25f);
            mean_r += r * wgt;
            mean_g += g * wgt;
            mean_b += b * wgt;
            if (i == 0 && j == 0) centre_g = g;
            s_r += r; s_g += g; s_b += b;
            q_r += r * r; q_g += g * g; q_b += b * b;
            s_gg += g1 + g2;
            q_gg += g1 * g1 + g2 * g2;
        }
    }
    s_r /= 9.0f; s_g /= 9.0f; s_b /= 9.0f;
    q_r /= 9.0f; q_g /= 9.0f; q_b /= 9.0f;
    const float var_r = WR_MAX(0.f, q_r - s_r * s_r), var_g = WR_MAX(0.f, q_g - s_g * s_g), var_b = WR_MAX(0.f, q_b - s_b * s_b);
    s_gg /= 18.0f;
    q_gg /= 18.0f;
    const float var_gg = WR_MAX(0.f, q_gg - s_gg * s_gg);
    const float luma = (mean_r * 0.25f + mean_g * 0.5f) + mean_b * 0.25f;
    const float green_noise = 2.0f * wr_sabre_noise(lut, luma).y;   // the LUT holds the averaged-green variance
    const float third = 1.0f / 3.0f;
    WrV4 o;
    if (var_gg > p.green_only_ratio * green_noise) {
        o.x = mean_r; o.y = centre_g; o.z = mean_b;
        o.w = -WR_MAX(var_g, var_gg);                                  // negative: compare on green only
    } else {
        o.x = mean_r; o.y = mean_g; o.z = mean_b;
        o.w = 0.140625f * ((var_r * third + var_g * third) + var_b * third);   // 9/64: variance of the 1-2-1 mean
    }
    return wr_v4_f16(o);
}

// ---------------------------------------------------------------- filtered base guide
WR_TPL(typename S)
inline WrV4 wr_sabre_base(WR_TEX(S, guide), int x, int y, int w, int h) {
    WrV4 f = wr_bspline_abs(guide, ((float)x + 0.5f) / (float)w, ((float)y + 0.5f) / (float)h, w, h);
    if (WR_LOAD4(guide, x, y).w < 0.f) f.w = -f.w;
    return wr_v4_f16(f);
}

// ---------------------------------------------------------------- edge shift (alignment grey, guide grid)
inline float wr_smoothstep(float a, float b, float x) {
    float t = (x - a) / (b - a);
    if (!(t > 0.f)) t = 0.f;   // NaN -> 0
    if (t > 1.f) t = 1.f;
    return t * t * (3.0f - 2.0f * t);
}
// central differences, 0 on the first / last column (x) and row (y)
inline WrF2 wr_es_grad(WR_GP const float* g, int w, int h, int x, int y) {
    WrF2 d;
    d.x = (x > 0 && x < w - 1) ? (g[y * w + x + 1] - g[y * w + x - 1]) / 2.0f : 0.f;
    d.y = (y > 0 && y < h - 1) ? (g[(y + 1) * w + x] - g[(y - 1) * w + x]) / 2.0f : 0.f;
    return d;
}
// reference gradient across the local edge: the gradient projected on the dominant orientation of the
// 5x5 structure tensor (replicated border)
inline float wr_es_normal_grad(WR_GP const float* g, int w, int h, int x, int y) {
    WR_NOCONTRACT
    float sxx = 0.f, sxy = 0.f, syy = 0.f;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            const WrF2 d = wr_es_grad(g, w, h, wr_clampi(x + i, 0, w - 1), wr_clampi(y + j, 0, h - 1));
            sxx += d.x * d.x;
            sxy += d.x * d.y;
            syy += d.y * d.y;
        }
    const float ang = 0.5f * WR_ATAN2(2.0f * sxy, sxx - syy);
    const WrF2 d = wr_es_grad(g, w, h, x, y);
    const float c = WR_COS(ang), s = WR_SIN(ang);
    return c * d.x + s * d.y;
}
// flow tile of a guide pixel: floor((x + 0.5 - 4) / 8), clamped (= the point-sampled flow texture)
inline int wr_es_tile(int x, int n) {
    const int t2 = 2 * x - 7;   // 16 (x + 0.5 - 4) / 8, doubled
    const int t = t2 < 0 ? -1 : t2 / 16;
    return t < 0 ? 0 : (t > n - 1 ? n - 1 : t);
}
// the comparison grey warped like the merge, bilinear, replicated border. Flow (grey px): mode 0 the tile flow
// fdx / fdy of the pixel's tile; mode 1 the GCam flow texture looked up at the pixel (uv x guide size).
WR_TPL(typename F)
inline float wr_es_warp(WR_GP const float* mov, int w, int h, WR_GP const float* fdx, WR_GP const float* fdy,
                        WR_TEX(F, flow), WrSabreParams p, int x, int y) {
    WR_NOCONTRACT
    float dx, dy;
    if (p.flow.mode == 1) {
        const WrV4 f = wr_flow_lookup(flow, ((float)x + 0.5f) / (float)w, ((float)y + 0.5f) / (float)h, p.flow);
        dx = f.x * (float)w;
        dy = f.y * (float)h;
    } else {
        const int k = wr_es_tile(y, p.flow_h) * p.flow_w + wr_es_tile(x, p.flow_w);
        dx = fdx[k];
        dy = fdy[k];
    }
    const float px = (float)x + dx, py = (float)y + dy;
    const float fx0 = WR_FLOOR(px), fy0 = WR_FLOOR(py);
    const float ax = px - fx0, ay = py - fy0;
    const int x0 = (int)fx0, y0 = (int)fy0;
    const float v00 = wr_ld(mov, w, h, x0, y0), v10 = wr_ld(mov, w, h, x0 + 1, y0);
    const float v01 = wr_ld(mov, w, h, x0, y0 + 1), v11 = wr_ld(mov, w, h, x0 + 1, y0 + 1);
    const float top = v00 + ax * (v10 - v00), bot = v01 + ax * (v11 - v01);
    return top + ay * (bot - top);
}
// edge-shift weight of guide pixel (x, y)
inline float wr_es_weight(WR_GP const float* ref, WR_GP const float* gn, WR_GP const float* wk, int w, int h, int x,
                          int y, WrSabreParams p) {
    WR_NOCONTRACT
    float s_ref = 0.f, s_g = 0.f, s_gg = 0.f, s_r = 0.f, s_rr = 0.f, s_rg = 0.f;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            const int k = wr_clampi(y + j, 0, h - 1) * w + wr_clampi(x + i, 0, w - 1);
            const float a = ref[k], g = gn[k], r = wk[k] - a;
            s_ref += a;
            s_g += g;
            s_gg += g * g;
            s_r += r;
            s_rr += r * r;
            s_rg += r * g;
        }
    const int c = y * w + x;
    if (ref[c] > 0.97f || wk[c] > 0.97f) return 1.0f;   // clipped highlights
    const float n = 25.0f;
    const float var_g = (p.es_alpha * WR_MAX(s_ref / n, 0.f) + p.es_beta) / 4.0f;   // grey noise variance
    const float g_spread = s_gg - s_g * s_g / n;
    if (!(g_spread > 9.0f * n * var_g / 2.0f)) return 1.0f;   // gradient not clearly above the noise
    const float cov = s_rg - s_r * s_g / n;
    const float vr = WR_MAX(s_rr - s_r * s_r / n, 1e-30f), vg = WR_MAX(g_spread, 1e-30f);
    const float rho = cov / (WR_SQRT(vr) * WR_SQRT(vg));
    const float shift = cov / vg;
    return 1.0f - wr_smoothstep(p.es_rho_lo, p.es_rho_hi, WR_FABS(rho)) *
                      wr_smoothstep(p.es_tau, 2.0f * p.es_tau, WR_FABS(shift));
}

// ---------------------------------------------------------------- rejection: the stored 1 - weight
WR_TPL(typename B, typename A, typename F, typename U, typename L)
// grey_ref / gn / warped: edge-shift inputs (alignment grey of the reference, its normal gradient, the warped
// comparison grey), read only when p.es_enabled.
inline float wr_sabre_reject(int x, int y, WR_TEX(B, base), WR_TEX(A, alt), WR_TEX(F, flow), WR_TEX(U, unblocker),
                             WR_TEX(L, lut), WR_GP const float* grey_ref, WR_GP const float* gn,
                             WR_GP const float* warped, WrSabreParams p) {
    WR_NOCONTRACT
    const float u = ((float)x + 0.5f) / (float)p.gw, v = ((float)y + 0.5f) / (float)p.gh;
    const WrV4 fl = wr_flow_lookup(flow, u, v, p.flow);
    const float eu = 1.5f / (float)p.gw, ev = 1.5f / (float)p.gh;
    const float wu = wr_sabre_reflect(u + fl.x, eu, 1.0f - eu), wv = wr_sabre_reflect(v + fl.y, ev, 1.0f - ev);
    float unb = WR_SAMPLE_LIN(unblocker, u * p.unb_scale_u, v * p.unb_scale_v).x;
    if (fl.z < p.unb_threshold) unb = 0.f;
    const bool moving = fl.z > p.motion_threshold;

    WrV4 ref = WR_LOAD4(base, x, y);
    const bool green_only = ref.w < 0.f;
    ref.w = WR_FABS(ref.w);
    const WrV4 cur = wr_bspline_abs(alt, wu, wv, p.gw, p.gh);
    const float third = 1.0f / 3.0f;
    const float luma = green_only ? ref.y : (ref.x * third + ref.y * third) + ref.z * third;
    WrV4 nz = wr_sabre_noise(lut, luma);
    if (!green_only) {   // the RGB guide colours are 1-2-1 means
        nz.x *= 0.140625f;
        nz.y *= 0.140625f;
        nz.z *= 0.140625f;
    }
    float local_var = WR_MIN(ref.w, cur.w);
    const float min_noise = green_only ? nz.y : (nz.x * third + nz.y * third) + nz.z * third;
    const float boost = (ref.w > p.boost_var_ratio * min_noise && moving) ? p.boost : 1.0f;
    // a difference of two equally noisy values has twice their variance
    nz.x *= 2.0f; nz.y *= 2.0f; nz.z *= 2.0f;
    local_var *= 2.0f;
    float dr = cur.x - ref.x, dg = cur.y - ref.y, db = cur.z - ref.z;
    dr = WR_MAX(0.f, dr * dr - nz.x);
    dg = WR_MAX(0.f, dg * dg - nz.y);
    db = WR_MAX(0.f, db * db - nz.z);
    dr /= WR_MAX(local_var, nz.x);
    dg /= WR_MAX(local_var, nz.y);
    db /= WR_MAX(local_var, nz.z);
    float dist = green_only ? p.mult_green * dg : p.mult_rgb * ((dr * third + dg * third) + db * third);
    dist *= boost;
    const float weight = WR_EXP2(WR_MIN(-dist, 0.f));
    float w = WR_MIN(1.0f - unb, weight);
    if (p.es_enabled != 0) w = WR_MIN(w, wr_es_weight(grey_ref, gn, warped, p.gw, p.gh, x, y, p));
    return wr_unorm8(1.0f - w);
}

// ---------------------------------------------------------------- dilation: the frame's merge weight
WR_TPL(typename R)
inline float wr_sabre_dilate(int x, int y, int w, int h, WR_TEX(R, rej), float divisor) {
    float s = 0.f;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            const int tx = x + i < 0 ? 0 : (x + i > w - 1 ? w - 1 : x + i);
            const int ty = y + j < 0 ? 0 : (y + j > h - 1 ? h - 1 : y + j);
            s += WR_LOAD1(rej, tx, ty);
        }
    return wr_unorm8(1.0f - s / divisor);
}
