// sb84_passes.h - the texture reads shared by the 8.4 and 7.1 merge passes, as dual-language (Metal / C++) functions over
// plain buffers: clamp to edge, gather, bilinear fp16 / unorm8 / unorm10 textures, B-spline bicubic of |texel|. The rules
// (or, with SB84_FAST, their native versions) are sb84_gpu_model.h's.
#pragma once
#include "sb84_gpu_model.h"

// float constants of the reference's expressions (checked by make_alu_blob84 against the C++ literals)
#define SB84_K_1_9 sb84_bitsf(0x3de38e39u)
#define SB84_K_1_18 sb84_bitsf(0x3d638e39u)
#define SB84_K_1_3 sb84_bitsf(0x3eaaaaabu)
#define SB84_K_1_6 sb84_bitsf(0x3e2aaaabu)
#define SB84_K_1EM4 sb84_bitsf(0x38d1b717u)   // 0.0001f
#define SB84_K_1EM6 sb84_bitsf(0x358637bdu)   // 1.0e-6f
#define SB84_K_5EM5 sb84_bitsf(0x3851b717u)   // 0.00005f
#define SB84_K_1EM7 sb84_bitsf(0x33d6bf95u)   // 0.0000001f

// ------------------------------------------------------------------ texel access (clamp to edge)
// extracted Bayer texture value of a raw sample (s84::extract_texel): fp16 (toward zero) of v + 1e-4
inline float sb84_ext(sb84_u32 v) { return sb84_h2f(sb84_f2h((float)v + SB84_K_1EM4, true)); }
// component comp (0 TL, 1 TR, 2 BL, 3 BR) of extracted texel (tx, ty), clamped to the texture
inline float sb84_ext_px(SB84_DEV const sb84_u16 *raw, int W, int GW, int GH, int tx, int ty, int comp) {
    tx = sb84_clampi(tx, 0, GW - 1);
    ty = sb84_clampi(ty, 0, GH - 1);
    return sb84_ext((sb84_u32)raw[(sb84_i64)(2 * ty + (comp >> 1)) * W + 2 * tx + (comp & 1)]);
}
inline float sb84_h4_px(SB84_DEV const sb84_u16 *t, int w, int h, int x, int y, int c) {
    return sb84_h2f((sb84_u32)t[(sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)) * 4 + c]);
}
inline int sb84_u8_px(SB84_DEV const sb84_u8 *t, int w, int h, int x, int y) {
    return (int)t[sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)];
}
inline sb84_u32 sb84_cov_px(SB84_DEV const sb84_u32 *t, int w, int h, int x, int y) {
    return t[sb84_clampi(y, 0, h - 1) * w + sb84_clampi(x, 0, w - 1)];
}
// gpu::gather (component 0) of an R8 texture, values as the reference stores them (code / 255.0f):
// (x0,y1), (x1,y1), (x1,y0), (x0,y0)
inline void sb84_gather_u8(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
#ifdef SB84_FAST_TEX
    (void)alu;
    out[0] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[1] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), 255.0f, 1.0f / 255.0f);
    out[2] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0), 255.0f, 1.0f / 255.0f);
    out[3] = sb84_fast_divc((float)sb84_u8_px(t, w, h, fx.i0, fy.i0), 255.0f, 1.0f / 255.0f);
    return;
#endif
    out[0] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1));
    out[1] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1));
    out[2] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0));
    out[3] = sb84_alu_f32(alu, SB84_H_U8TOF, (sb84_u32)sb84_u8_px(t, w, h, fx.i0, fy.i0));
}
#if defined(SB84_FAST_TEX)
// one texel of a 4-channel fp16 texture (element i, a multiple of 4), read in one go: on a GPU four 16-bit reads cost more
// than the arithmetic that follows. Values, not arrays: those can end up in the GPU's stack memory
struct Sb84V4 { float x, y, z, w; };
inline Sb84V4 sb84_texel4(SB84_DEV const sb84_u16 *t, int i) {
    Sb84V4 o;
#if defined(__METAL_VERSION__) && !defined(SB84_SHIM)
    const uint2 q = *(device const uint2 *)(t + i);
    o.x = sb84_h2f(q.x & 0xffffu); o.y = sb84_h2f(q.x >> 16); o.z = sb84_h2f(q.y & 0xffffu); o.w = sb84_h2f(q.y >> 16);
#else
    o.x = sb84_h2f((sb84_u32)t[i]); o.y = sb84_h2f((sb84_u32)t[i + 1]); o.z = sb84_h2f((sb84_u32)t[i + 2]); o.w = sb84_h2f((sb84_u32)t[i + 3]);
#endif
    return o;
}
// bilinear between the texels a, b (above) and c, d (below); kx, ky of 256
inline Sb84V4 sb84_sample4(SB84_DEV const sb84_u16 *t, int a, int b, int c, int d, int kx, int ky) {
    const Sb84V4 p = sb84_texel4(t, a), q = sb84_texel4(t, b), r = sb84_texel4(t, c), s = sb84_texel4(t, d);
    Sb84V4 o;
    o.x = sb84_bilerp17(p.x, q.x, r.x, s.x, kx, ky);
    o.y = sb84_bilerp17(p.y, q.y, r.y, s.y, kx, ky);
    o.z = sb84_bilerp17(p.z, q.z, r.z, s.z, kx, ky);
    o.w = sb84_bilerp17(p.w, q.w, r.w, s.w, kx, ky);
    return o;
}
#endif
// bilinear of an RGBA16F texture (4 channels)
inline void sb84_sample_h4(SB84_DEV const sb84_u16 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
#ifdef SB84_FAST_TEX
    const int xa = sb84_clampi(fx.i0, 0, w - 1) * 4, xb = fx.k != 0 ? sb84_clampi(fx.i0 + 1, 0, w - 1) * 4 : xa;   // (a texel of weight 0: its neighbour)
    const int ya = sb84_clampi(fy.i0, 0, h - 1) * w * 4, yb = fy.k != 0 ? sb84_clampi(fy.i0 + 1, 0, h - 1) * w * 4 : ya;
    const Sb84V4 r = sb84_sample4(t, ya + xa, ya + xb, yb + xa, yb + xb, fx.k, fy.k);
    out[0] = r.x; out[1] = r.y; out[2] = r.z; out[3] = r.w;
    return;
#endif
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < 4; ++c)
        out[c] = sb84_f16_bilerp(sb84_h4_px(t, w, h, fx.i0, fy.i0, c), sb84_h4_px(t, w, h, fx.i0 + 1, fy.i0, c),
                                 sb84_h4_px(t, w, h, fx.i0, fy.i0 + 1, c), sb84_h4_px(t, w, h, fx.i0 + 1, fy.i0 + 1, c), W0, W1, W2, W3);
}
// bilinear of an R8 unorm texture
inline float sb84_sample_u8_at(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, Sb84Fix fx, Sb84Fix fy) {
    const sb84_u32 q = sb84_unorm_q(sb84_u8_px(t, w, h, fx.i0, fy.i0), sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                    sb84_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb84_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB84_FAST_TEX
    (void)alu;
    return sb84_fast_divc((float)q, 65280.0f, 1.0f / 65280.0f);   // q / (256 * 255)
#else
    return sb84_alu_f32(alu, SB84_H_UNORM8, q);
#endif
}
inline float sb84_sample_u8(sb84_alu_t alu, SB84_DEV const sb84_u8 *t, int w, int h, float u, float v) {
    return sb84_sample_u8_at(alu, t, w, h, sb84_fixcoord(u, w), sb84_fixcoord(v, h));
}
// bilinear of the RGB10_A2 covariance texture (3 channels)
inline void sb84_sample_cov(sb84_alu_t alu, SB84_DEV const sb84_u32 *t, int w, int h, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, w), fy = sb84_fixcoord(v, h);
    const sb84_u32 a = sb84_cov_px(t, w, h, fx.i0, fy.i0), b = sb84_cov_px(t, w, h, fx.i0 + 1, fy.i0);
    const sb84_u32 c = sb84_cov_px(t, w, h, fx.i0, fy.i0 + 1), d = sb84_cov_px(t, w, h, fx.i0 + 1, fy.i0 + 1);
    for (int ch = 0; ch < 3; ++ch) {
        const int s = 10 * ch;
        const sb84_u32 q = sb84_unorm_q((int)((a >> s) & 1023u), (int)((b >> s) & 1023u), (int)((c >> s) & 1023u),
                                        (int)((d >> s) & 1023u), fx.k, fy.k, 9);
#ifdef SB84_FAST_TEX
        out[ch] = sb84_fast_divc((float)q, 130944.0f, 1.0f / 130944.0f);   // q / (128 * 1023)
#else
        out[ch] = sb84_alu_f32(alu, SB84_H_UNORM10, q);
#endif
    }
}
// the 10 x 2 RGBA32F noise LUT (lerp_mode 5)
inline void sb84_sample_lut(SB84_DEV const float *lut, float u, float v, SB84_THREAD float *out) {
    const Sb84Fix fx = sb84_fixcoord(u, 10), fy = sb84_fixcoord(v, 2);
    const int x0 = sb84_clampi(fx.i0, 0, 9), x1 = sb84_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb84_clampi(fy.i0, 0, 1), y1 = sb84_clampi(fy.i0 + 1, 0, 1);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb84_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                                 lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}

// ------------------------------------------------------------------ shared pieces of the passes
inline void sb84_mirror(SB84_THREAD float &u, SB84_THREAD float &v, float b0, float b1, float b2, float b3) {
    if (u <= b0) u = 2.0f * b0 - u;
    if (v <= b1) v = 2.0f * b1 - v;
    if (u > b2) u = 2.0f * b2 - u;
    if (v > b3) v = 2.0f * b3 - v;
}
inline float sb84_dot13(float x, float y, float z) { return ((x + y) + z) * SB84_K_1_3; }
// B-spline bicubic of |texel| through four bilinear taps (passes84.h bicubic_abs) on an RGBA16F texture
inline void sb84_bicubic_abs(sb84_alu_t alu, SB84_DEV const sb84_u16 *t, int w, int h, float u, float v, float ts0, float ts1,
                             float ts2, float ts3, SB84_THREAD float *out) {
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u, v};
    const float tsz[2] = {ts0, ts1}, tsi[2] = {ts2, ts3};
    for (int a = 0; a < 2; ++a) {
        const float x = sb84_mad(uv[a], tsz[a], 0.5f);
        const float iuv = sb84_floor(x);
        const float f = x - iuv;
        const float s6 = SB84_K_1_6;
        const float w0 = s6 * sb84_mad(f, sb84_mad(f, -f + 3.0f, -3.0f), 1.0f);
        const float w1 = s6 * sb84_mad(f * f, sb84_mad(3.0f, f, -6.0f), 4.0f);
        const float w2 = s6 * sb84_mad(f, sb84_mad(f, sb84_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
        const float ff = f * f;
        const float w3 = s6 * (ff * f);
        g0[a] = w0 + w1;
        g1[a] = w2 + w3;
        const float h0 = -1.0f + sb84_g_div(alu, w1, g0[a]);
        const float h1 = 1.0f + sb84_g_div(alu, w3, g1[a]);
        const float a0 = iuv + h0, a1 = iuv + h1;
        p00[a] = (a0 - 0.5f) * tsi[a];
        p11[a] = (a1 - 0.5f) * tsi[a];
    }
    float s0[4], s1[4], s2[4], s3[4];
    sb84_sample_h4(t, w, h, p00[0], p00[1], s0);
    sb84_sample_h4(t, w, h, p11[0], p00[1], s1);
    sb84_sample_h4(t, w, h, p00[0], p11[1], s2);
    sb84_sample_h4(t, w, h, p11[0], p11[1], s3);
    for (int k = 0; k < 4; ++k) {
        const float top = sb84_mad(g0[0], sb84_fabs(s0[k]), g1[0] * sb84_fabs(s1[k]));
        const float bot = sb84_mad(g0[0], sb84_fabs(s2[k]), g1[0] * sb84_fabs(s3[k]));
        out[k] = sb84_mad(g0[1], top, g1[1] * bot);
    }
}
