// Per-pixel code of the Slang compute shaders of Downloads/wronskietalplusunblocker
// (handheld_super_resolution/shaders/*.slang), written once for two compilers:
//  - Metal (core/wronski/WronskiKernels.metal): the app's GPU path, real textures and samplers;
//  - C++ (core/wronski/wr_shaders_cpu.cpp): the PC twin used for parity tests against the reference.
// Texture access goes through macros so the same arithmetic runs on both:
//   Metal: texture2d<float> arguments, hardware sampling through constexpr clamp-to-edge samplers
//          (linear / nearest, normalized coordinates) -- the reference's samplers;
//   C++:   template arguments with load(x, y) / sample(u, v) (wr_shaders_cpu.cpp).
// HLSL semantics kept: round = half to even, lerp(a, b, t) = a + t * (b - a),
// Texture.Load outside the texture = 0.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define WR_T thread
#define WR_SQRT(x) precise::sqrt(x)
#define WR_EXP(x) precise::exp(x)
#define WR_EXP2(x) precise::exp2(x)
#define WR_FLOOR(x) floor(x)
#define WR_RINT(x) rint(x)
#define WR_FABS(x) fabs(x)
#define WR_MIN(a, b) min(a, b)
#define WR_MAX(a, b) max(a, b)
#else
#include <cmath>
#include <algorithm>
#define WR_T
#define WR_SQRT(x) std::sqrt(x)
#define WR_EXP(x) std::exp(x)
#define WR_EXP2(x) std::exp2(x)
#define WR_FLOOR(x) std::floor(x)
#define WR_RINT(x) std::nearbyint(x)
#define WR_FABS(x) std::fabs(x)
#define WR_MIN(a, b) std::fmin(a, b)   // NaN-ignoring like Metal min() (a flat clipped patch gives sqrt(-0.0000x) = NaN)
#define WR_MAX(a, b) std::fmax(a, b)
#endif

struct WrV4 {
    float x, y, z, w;
};

#ifdef __METAL_VERSION__
constexpr sampler wr_linear_s(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler wr_point_s(coord::normalized, address::clamp_to_edge, filter::nearest);
inline WrV4 wr_v4(float4 c) {
    WrV4 r = {c.x, c.y, c.z, c.w};
    return r;
}
inline float wr_load1_tex(texture2d<float> t, int x, int y) {
    if (x < 0 || y < 0 || x >= (int)t.get_width() || y >= (int)t.get_height()) return 0.f;
    return t.read(uint2(x, y)).x;
}
#define WR_TPL(...)
#define WR_TEX(T, n) texture2d<float> n
#define WR_SAMPLE_LIN(t, u, v) wr_v4(t.sample(wr_linear_s, float2(u, v), level(0)))
#define WR_SAMPLE_PT(t, u, v) wr_v4(t.sample(wr_point_s, float2(u, v), level(0)))
#define WR_LOAD4(t, x, y) wr_v4(t.read(uint2(x, y)))
#define WR_LOAD1(t, x, y) wr_load1_tex(t, x, y)
#else
#define WR_TPL(...) template <__VA_ARGS__>
#define WR_TEX(T, n) const T& n
#define WR_SAMPLE_LIN(t, u, v) t.sample(u, v)
#define WR_SAMPLE_PT(t, u, v) t.sample(u, v)
#define WR_LOAD4(t, x, y) t.load(x, y)
#define WR_LOAD1(t, x, y) t.load(x, y)
#endif

inline float wr_lerp(float a, float b, float t) { return a + t * (b - a); }
inline WrV4 wr_lerp4(WrV4 a, WrV4 b, float t) {
    WrV4 r = {wr_lerp(a.x, b.x, t), wr_lerp(a.y, b.y, t), wr_lerp(a.z, b.z, t), wr_lerp(a.w, b.w, t)};
    return r;
}

// Flow texture mapping of a frame (identical layout in C++ and Metal).
//  mode 0 (the Wronski aligner's grid): point sample at ((u, v) - offset) * scale.
//  mode 1 (the GCam 6.3 aligner's TileLayout grid, a dense guide-resolution flow): the guide pixel that
//         contains (u, v) is mapped to the aligner's (original sensor) orientation, its centre tc is mapped
//         as GCam's shaders do, flow_tc = tc * scale + offset, the texel is taken nearest with clamp-to-edge,
//         and the vector is flipped back to the engine's RGGB orientation (dx -> -dx under an x flip).
struct WrFlowMap {
    int mode;
    int gw, gh;                  // guide grid (mode 1)
    int tw, th;                  // flow texture size (mode 1)
    int flip_x, flip_y;          // mode 1
    float scale_u, scale_v, offset_u, offset_v;
};

WR_TPL(typename P)
inline WrV4 wr_flow_lookup(WR_TEX(P, flow), float u, float v, WrFlowMap m) {
    if (m.mode == 0) return WR_SAMPLE_PT(flow, (u - m.offset_u) * m.scale_u, (v - m.offset_v) * m.scale_v);
    int gx = (int)WR_FLOOR(u * (float)m.gw), gy = (int)WR_FLOOR(v * (float)m.gh);
    gx = gx < 0 ? 0 : (gx > m.gw - 1 ? m.gw - 1 : gx);
    gy = gy < 0 ? 0 : (gy > m.gh - 1 ? m.gh - 1 : gy);
    if (m.flip_x != 0) gx = m.gw - 1 - gx;
    if (m.flip_y != 0) gy = m.gh - 1 - gy;
    const float tcu = ((float)gx + 0.5f) / (float)m.gw, tcv = ((float)gy + 0.5f) / (float)m.gh;
    const float fu = tcu * m.scale_u, fv = tcv * m.scale_v;
    int tx = (int)WR_FLOOR((fu + m.offset_u) * (float)m.tw), ty = (int)WR_FLOOR((fv + m.offset_v) * (float)m.th);
    tx = tx < 0 ? 0 : (tx > m.tw - 1 ? m.tw - 1 : tx);
    ty = ty < 0 ? 0 : (ty > m.th - 1 ? m.th - 1 : ty);
    WrV4 f = WR_LOAD4(flow, tx, ty);
    if (m.flip_x != 0) f.x = -f.x;
    if (m.flip_y != 0) f.y = -f.y;
    return f;
}

// Uniform blocks (identical layout in C++ and Metal: 4-byte scalars only).
struct WrGuideParams {
    int out_w, out_h;            // guide = raw / 2
    float k_green_diff_impact;
    int filter;                  // LocalStatsWarpFilter: 0 bilinear, 1 bezier, 2 biquadratic
};

struct WrRejectParams {
    int w, h;                    // guide size
    int noise_correction;
    int filter;
    float noise_offset_u, noise_offset_v, noise_scale_u, noise_scale_v;
    WrFlowMap flow;
    float R_mult, R_threshold, M_th, k_std;
    float R_boost;
    // unblocker (rejection_mask.slang): weight = min(1 - unblocker, weight); the unblocker grid is
    // sampled (linear, clamp) at uv * unblocker_uv_scale where the local flow spread > threshold.
    float unblocker_motion_threshold;
    float unblocker_uv_scale_u, unblocker_uv_scale_v;
};

struct WrPrecisionParams {
    int w, h;                    // guide size
    int is_isotropic, enable_green_diff, noise_correction;
    float noise_offset_u, noise_offset_v, noise_scale_u, noise_scale_v;
    float p1x, p1y, p1z, p1w;    // precision_parameters1
    float p2x, p2y;              // precision_parameters2
};

struct WrFusionParams {
    int out_w, out_h;            // full output size (uv of an output pixel is relative to it)
    int lr_w, lr_h;              // raw size
    int band_y0, band_h;         // the output rows held by the accumulation band
    WrFlowMap flow;
    // fusion.slang reference fallback: for the reference frame (merged last), the precision matrix
    // is divided by reference_fallback_boost where the accumulated rejection (linear, at uv) < frame_t.
    int is_reference;
    float frame_t, reference_fallback_boost;
};

// ---------------------------------------------------------------- guide_image.slang computeGuide
WR_TPL(typename R)
inline WrV4 wr_guide(WR_TEX(R, raw), int ox, int oy, WrGuideParams p) {
    const int mx = p.out_w - 1, my = p.out_h - 1;
    float ar = 0.f, ag = 0.f, ab = 0.f;
    float m0r = 0.f, m0g = 0.f, m0b = 0.f, m1r = 0.f, m1g = 0.f, m1b = 0.f;
    float green_differences = 0.f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int qx = ox + x, qy = oy + y;
            qx = qx < 0 ? 0 : (qx > mx ? mx : qx);
            qy = qy < 0 ? 0 : (qy > my ? my : qy);
            const float r = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx, 2 * qy)));
            const float g1 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx + 1, 2 * qy)));
            const float g2 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx, 2 * qy + 1)));
            const float b = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx + 1, 2 * qy + 1)));
            const float cr = r, cg = g1 + g2, cb = b;
            m0r += cr; m0g += cg; m0b += cb;
            m1r += cr * cr; m1g += cg * cg; m1b += cb * cb;
            const float wx = x == 0 ? .5f : .25f;
            const float wy = y == 0 ? .5f : .25f;
            const float w = wx * wy;
            ar += cr * w; ag += cg * w; ab += cb * w;
            green_differences += WR_FABS(g1 - g2) * w;
        }
    }
    m0r /= 9.f; m0g /= 9.f; m0b /= 9.f;
    m1r /= 9.f; m1g /= 9.f; m1b /= 9.f;
    const float var = (m1r - m0r * m0r) + (m1g - m0g * m0g) + (m1b - m0b * m0b);
    float stdv = WR_SQRT(var) / 3.f;
    stdv = WR_MAX(stdv, green_differences);
    // RGBToYCoCg
    const float Y = 0.25f * (ar + ag + ab);
    const float Cg = 0.25f * (ag - ar - ab);
    const float Co = 0.5f * (ar - ab);
    const float gdi = WR_MIN(1.0f, p.k_green_diff_impact * green_differences);
    WrV4 o = {wr_lerp(Y, 0.5f * Cg, gdi), wr_lerp(Cg, 0.f, gdi), wr_lerp(Co, 0.f, gdi), stdv};
    return o;
}

// ---------------------------------------------------------------- local_stats_warp_filter.slang
WR_TPL(typename S)
inline WrV4 wr_warp_local_stats(float u, float v, float tsu, float tsv, WR_TEX(S, tex), int filter) {
    const float px = u / tsu - 0.5f, py = v / tsv - 0.5f;
    float lux, luy, hux, huy, hwx, hwy;
    if (filter == 1) {  // Bezier (cubic B-spline)
        const float bx = WR_FLOOR(px), by = WR_FLOOR(py);
        const float tx = px - bx, ty = py - by;
        const float ux = 1.0f - tx, uy = 1.0f - ty;
        const float w0x = ux * ux * ux / 6.0f, w0y = uy * uy * uy / 6.0f;
        const float w1x = (4.0f + tx * tx * (3.0f * tx - 6.0f)) / 6.0f, w1y = (4.0f + ty * ty * (3.0f * ty - 6.0f)) / 6.0f;
        const float w2x = (4.0f + ux * ux * (3.0f * ux - 6.0f)) / 6.0f, w2y = (4.0f + uy * uy * (3.0f * uy - 6.0f)) / 6.0f;
        const float w3x = tx * tx * tx / 6.0f, w3y = ty * ty * ty / 6.0f;
        hwx = w2x + w3x; hwy = w2y + w3y;
        lux = (bx - 0.5f + w1x / (w0x + w1x)) * tsu; luy = (by - 0.5f + w1y / (w0y + w1y)) * tsv;
        hux = (bx + 1.5f + w3x / hwx) * tsu; huy = (by + 1.5f + w3y / hwy) * tsv;
    } else if (filter == 2) {  // Biquadratic
        const float bx = WR_FLOOR(px + 0.5f), by = WR_FLOOR(py + 0.5f);
        const float tx = px - bx, ty = py - by;
        const float lwx = 0.5f * (0.5f - tx) * (0.5f - tx), lwy = 0.5f * (0.5f - ty) * (0.5f - ty);
        hwx = 0.5f * (0.5f + tx) * (0.5f + tx); hwy = 0.5f * (0.5f + ty) * (0.5f + ty);
        lux = (bx + 0.5f - lwx / (1.0f - hwx)) * tsu; luy = (by + 0.5f - lwy / (1.0f - hwy)) * tsv;
        hux = (bx + 1.5f) * tsu; huy = (by + 1.5f) * tsv;
    } else {
        return WR_SAMPLE_LIN(tex, u, v);
    }
    const WrV4 top = wr_lerp4(WR_SAMPLE_LIN(tex, lux, luy), WR_SAMPLE_LIN(tex, hux, luy), hwx);
    const WrV4 bottom = wr_lerp4(WR_SAMPLE_LIN(tex, lux, huy), WR_SAMPLE_LIN(tex, hux, huy), hwx);
    return wr_lerp4(top, bottom, hwy);
}

// guide_image.slang blurLocalStats
WR_TPL(typename S)
inline WrV4 wr_blur_local_stats(int x, int y, int w, int h, WR_TEX(S, stats), int filter) {
    const float tsu = 1.0f / (float)w, tsv = 1.0f / (float)h;
    const float u = ((float)x + 0.5f) * tsu, v = ((float)y + 0.5f) * tsv;
    return wr_warp_local_stats(u, v, tsu, tsv, stats, filter);
}

// ---------------------------------------------------------------- rejection_mask.slang
WR_TPL(typename L, typename S, typename P, typename N, typename U)
inline float wr_rejection(int x, int y, WR_TEX(L, ref_stats), WR_TEX(S, mov_stats), WR_TEX(P, flow),
                          WR_TEX(N, noise_lut), WR_TEX(U, unblocker), WrRejectParams p) {
    const float tsu = 1.0f / (float)p.w, tsv = 1.0f / (float)p.h;
    const float u = ((float)x + 0.5f) * tsu, v = ((float)y + 0.5f) * tsv;
    const WrV4 lf = wr_flow_lookup(flow, u, v, p.flow);
    const WrV4 rs = WR_LOAD4(ref_stats, x, y);
    const WrV4 ms = wr_warp_local_stats(u + lf.x, v + lf.y, tsu, tsv, mov_stats, p.filter);
    float stdv = WR_MIN(rs.w, ms.w);
    float dx = rs.x - ms.x, dy = rs.y - ms.y, dz = rs.z - ms.z;
    dx *= dx; dy *= dy; dz *= dz;
    float boost = 1.0f;
    if (p.noise_correction != 0) {
        const WrV4 nz = WR_SAMPLE_LIN(noise_lut, (rs.x - p.noise_offset_u) * p.noise_scale_u, (0.0f - p.noise_offset_v) * p.noise_scale_v);
        stdv = WR_MAX(stdv, nz.w);
        dx *= dx / WR_MAX(dx + 2.0f * nz.x, 1e-30f);
        dy *= dy / WR_MAX(dy + 2.0f * nz.y, 1e-30f);
        dz *= dz / WR_MAX(dz + 2.0f * nz.z, 1e-30f);
        if (lf.z >= p.M_th && stdv >= p.k_std * nz.w) boost = p.R_boost;
    }
    const float cd = dx + dy + dz;
    const float r = cd / WR_MAX(stdv * stdv, 1e-30f);
    const float weight = WR_EXP2(WR_MIN(-r * p.R_mult * boost + p.R_threshold, 0.f));
    float unb = 0.f;
    if (lf.z > p.unblocker_motion_threshold)
        unb = WR_SAMPLE_LIN(unblocker, u * p.unblocker_uv_scale_u, v * p.unblocker_uv_scale_v).x;
    return WR_MIN(1.0f - unb, weight);
}

// ---------------------------------------------------------------- 5x5min.slang
// min5x5 (min5x5AndAccumulate also adds the result to the accumulated rejection: done by the callers).
WR_TPL(typename R)
inline float wr_min5x5(int x, int y, int w, int h, WR_TEX(R, src)) {
    float m = WR_LOAD1(src, x, y);
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            int tx = x + i, ty = y + j;
            tx = tx < 0 ? 0 : (tx > w - 1 ? w - 1 : tx);
            ty = ty < 0 ? 0 : (ty > h - 1 ? h - 1 : ty);
            m = WR_MIN(m, WR_LOAD1(src, tx, ty));
        }
    return m;
}

// ---------------------------------------------------------------- precision_matrices.slang
WR_TPL(typename R, typename N)
inline WrV4 wr_precision(int ox, int oy, WR_TEX(R, raw), WR_TEX(N, noise_lut), WrPrecisionParams p) {
    if (p.is_isotropic != 0) {
        const float pr = p.p1w * p.p1w;
        WrV4 o = {pr, pr, 0.f, 0.f};
        return o;
    }
    float luma[3][3];
    float meanLuma = 0.f, green_diff = 0.f;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int qx = ox + x, qy = oy + y;
            qx = qx < 0 ? 0 : (qx > p.w - 1 ? p.w - 1 : qx);
            qy = qy < 0 ? 0 : (qy > p.h - 1 ? p.h - 1 : qy);
            const float r = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx, 2 * qy)));
            const float g1 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx + 1, 2 * qy)));
            const float g2 = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx, 2 * qy + 1)));
            const float b = WR_SQRT(WR_MAX(0.f, WR_LOAD1(raw, 2 * qx + 1, 2 * qy + 1)));
            luma[y + 1][x + 1] = 0.25f * (r + g1 + g2 + b);
            const float weight = (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f) / 16.0f;
            meanLuma += weight * luma[y + 1][x + 1];
            green_diff += WR_FABS(g1 - g2) * weight;
        }
    float tnene = 0.f, tsese = 0.f, tnese = 0.f;
    for (int y = 0; y <= 1; ++y)
        for (int x = 0; x <= 1; ++x) {
            const float gne = luma[y][x + 1] - luma[y + 1][x];
            const float gse = luma[y + 1][x + 1] - luma[y][x];
            tnene += gne * gne;
            tsese += gse * gse;
            tnese += gse * gne;
        }
    const float sx = tnene / 8.f, sy = tsese / 8.f, sz = tnese / 8.f;
    // rotateStructTensor
    const float trace0 = sx + sy;
    const float txx = 0.5f * trace0 + sz, tyy = 0.5f * trace0 - sz, txy = 0.5f * (sy - sx);
    float var_noise_luma = 0.f;
    if (p.noise_correction != 0) {
        const WrV4 np = WR_SAMPLE_LIN(noise_lut, (meanLuma - p.noise_offset_u) * p.noise_scale_u, (1.0f - p.noise_offset_v) * p.noise_scale_v);
        var_noise_luma = np.x;
        if (green_diff > 0.f) green_diff *= green_diff / (green_diff + np.y);
    }
    // analyzeStructTensor
    const float trace = txx + tyy, delta = txx - tyy;
    const float gap = WR_SQRT(delta * delta + (2.0f * txy) * (2.0f * txy));
    float l1 = WR_MAX(0.f, 0.5f * (trace + gap));
    const float l2 = WR_MAX(0.f, 0.5f * (trace - gap));
    float e1x = 1.f, e1y = 0.f;
    if (gap > 0.f) {
        float dx, dy;
        if (delta >= 0.f) { dx = gap + delta; dy = 2.0f * txy; }
        else { dx = 2.0f * txy; dy = gap - delta; }
        const float n = WR_SQRT(dx * dx + dy * dy);
        e1x = dx / n;
        e1y = dy / n;
    }
    const float e2x = -e1y, e2y = e1x;
    const float s1 = WR_SQRT(l1), s2 = WR_SQRT(l2);
    const float coherence = (s1 - s2) / (s1 + s2 + 1e-6f);
    if (p.noise_correction != 0 && l1 > 0.f) l1 *= l1 / (l1 + var_noise_luma);
    float strength = WR_SQRT(l1);
    // buildPrecisionMatrix
    strength = WR_MAX(strength, p.enable_green_diff != 0 ? green_diff : 0.f);
    const float inv_sigma_shrink = p.p1x, inv_sigma_stretch = p.p1y, inv_sigma_base = p.p1w, inv_sigma_blurr = p.p2x;
    const float gradient_clip = p.p1z, gradient_transition = p.p2y;
    float t_blurr = 1.f - gradient_transition * (strength - gradient_clip);
    t_blurr = t_blurr < 0.f ? 0.f : (t_blurr > 1.f ? 1.f : t_blurr);
    const float tshrink = WR_MIN(coherence, 5.f * strength);
    const float k1s = wr_lerp(inv_sigma_base, inv_sigma_shrink, tshrink);
    const float k2s = wr_lerp(inv_sigma_base, inv_sigma_stretch, coherence);
    const float k1 = wr_lerp(k1s, inv_sigma_blurr, t_blurr);
    const float k2 = wr_lerp(k2s, inv_sigma_blurr, coherence);
    const float a = k1 * k1, b = k2 * k2;
    WrV4 o = {a * (e1x * e1x) + b * (e2x * e2x), a * (e1y * e1y) + b * (e2y * e2y), a * (e1x * e1y) + b * (e2x * e2y), 0.f};
    return o;
}

// ---------------------------------------------------------------- fusion.slang
// Contribution of one frame to output pixel (ox, oy): num[0..2], den[0..2] (channel 3 is unused).
WR_TPL(typename R, typename P, typename S, typename Q, typename A)
inline void wr_fusion(int ox, int oy, WR_TEX(R, raw), WR_TEX(P, flow), WR_TEX(S, precision),
                      WR_TEX(Q, robustness), WR_TEX(A, accumulated), WrFusionParams p, WR_T float* num,
                      WR_T float* den) {
    const float u = ((float)ox + 0.5f) / (float)p.out_w, v = ((float)oy + 0.5f) / (float)p.out_h;
    const WrV4 fl = wr_flow_lookup(flow, u, v, p.flow);
    const float r = WR_SAMPLE_LIN(robustness, u, v).x;
    const float um = u + fl.x, vm = v + fl.y;
    const WrV4 pm = WR_SAMPLE_LIN(precision, um, vm);
    float a = pm.x, c = pm.z, d = pm.y;   // float2x2(x, z, z, y)
    if (p.is_reference != 0 && WR_SAMPLE_LIN(accumulated, u, v).x < p.frame_t) {
        a /= p.reference_fallback_boost;
        d /= p.reference_fallback_boost;
        c /= p.reference_fallback_boost;
    }
    const float jx = um * (float)p.lr_w - 0.5f, jy = vm * (float)p.lr_h - 0.5f;
    const int cx = (int)WR_RINT(jx), cy = (int)WR_RINT(jy);
    for (int k = 0; k < 3; ++k) { num[k] = 0.f; den[k] = 0.f; }
    for (int di = -1; di <= 1; ++di)
        for (int dj = -1; dj <= 1; ++dj) {
            const int jx_ = cx + dj, jy_ = cy + di;
            if (jx_ < 0 || jy_ < 0 || jx_ >= p.lr_w || jy_ >= p.lr_h) continue;
            const int ch = (jx_ & 1) + (jy_ & 1);
            const float ddx = (float)jx_ - jx, ddy = (float)jy_ - jy;
            // dot(d, mul(sigmaInv, d)), sigmaInv rows (a, c), (c, d)
            const float m0 = a * ddx + c * ddy, m1 = c * ddx + d * ddy;
            const float dist2 = WR_MAX(0.f, ddx * m0 + ddy * m1);
            const float wgt = r * WR_EXP(-0.5f * dist2);
            num[ch] += wgt * WR_LOAD1(raw, jx_, jy_);
            den[ch] += wgt;
        }
}
