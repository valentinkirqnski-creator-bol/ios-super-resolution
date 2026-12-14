// sb_passes.h - the MFM 6.3.017 GPU passes of the reference (scratchpad/mfm63_repro/src/passes.h, merge.h and
// the per-pixel loops of mfm63.cpp, all at their default settings) as dual-language per-pixel functions over
// plain buffers. Operation order, rounding and every texture / export rule are the reference's; the texture-unit
// rules come from sb_gpu_model.h. BGGR shader variant only (as the reference).
//
// Buffers (all row-major, no padding):
//   raw    ushort  W x H            the frame's mosaic (DN)
//   lut    float   10 x 1 x 4       noise-estimates LUT (RGBA32F)
//   tcx/y  float   per column / row the GPU's fragment texture coordinate (gpu::frag_tc), computed on the CPU
//   guide  ushort  GW x GH x 4      fp16 bits (RGBA16F)            baseref: same
//   cov    uint    GW x GH          RGB10_A2 codes c0 | c1 << 10 | c2 << 20
//   flow   ushort  tw x th x 4      fp16 bits
//   unb    uchar   uw x uh          unblocker (R8)
//   rej / dil / accum  uchar GW x GH (R8)
//   acc    ushort  6 per output pixel: colour rgb + weights rgb as fp16 bits (the RGBA16F + RG16F targets)
//   norm   ushort  4 per output pixel: the normalised RGBA16F texture
#pragma once
#include "sb_gpu_model.h"

// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct SbGuideP {
    float ts[4];              // bayer W, H, 1/W, 1/H
    float gains[4], blt[4];   // uniform order R, G, G, B
    float border[4];          // frame_border_padded (2.5 texels)
    float nsb[4];             // noise_texture_scale_bias
    float cov1[4], cov2[4];   // covariance_parameters1 / 2
    float cov_rg_f[4];
    float cov_b_f[2];
    float force_rgb;
    float green_ratio;        // green-only trigger: gvar > green_ratio * gvn (RCam shader constant 3.0; tunable)
    int W, H, GW, GH;
    int skip_cov;             // 1: no merge-kernel covariance (cov_code = 0): the robustness alone does not read it
    int perm[4];              // gather texel of R, G, G, B (BGGR, RCam's shader variant: 1, 2, 0, 3; any CFA)
};
struct SbBaseRefP {
    float ts[4];   // guide W, H, 1/W, 1/H
    int GW, GH;
    int biquad;    // 1: biquadratic |texel| sampling (sb_biquad_abs) instead of the B-spline bicubic
};
struct SbRejectP {
    float ts[4];              // guide W, H, 1/W, 1/H
    float fso[4];             // flow_scale_offset
    float unb_scale[2];
    float unb_thresh;
    float nsb[4];
    float border[4];          // frame_border_padded (1.5 texels)
    float boost, boost_var_thresh, motion_thresh;
    float cdm[2];
    int GW, GH, tw, th, uw, uh;
    int biquad;               // 1: biquadratic sampling of the alternate frame (sb_biquad_abs)
};
struct SbDilateP {
    float ts[4];
    float inv_div;            // 1 / dilate divisor (RCam: 1.0f / 3.0f; tunable)
    int GW, GH;
};
struct SbAccumP {
    float scale;   // accumulated_weight_scale
    int n;         // GW * GH
};
struct SbMergeP {
    float ts[4];              // bayer
    float fso[4];
    float gains[4], blt[4];
    float border[4];          // 1.5 texels
    float cov_rg[4], cov_b[2];
    float frame_w;            // frame_info.w (0 for the base frame)
    int W, H, GW, GH, tw, th;
    int OW, y0, rows;         // output grid width, band start row, band rows
    int is_base;              // the base frame: zero flow, no frame weight
};
struct SbNormP {
    float a_scale, a_bias;
    int OW, y0, rows, GW, GH;
};

// float constants of the reference's expressions (1.0f / 9.0f etc., checked on the PC against the C++ literals)
#define SB_K_1_9 sb_bitsf(0x3de38e39u)
#define SB_K_1_18 sb_bitsf(0x3d638e39u)
#define SB_K_1_3 sb_bitsf(0x3eaaaaabu)
#define SB_K_1_6 sb_bitsf(0x3e2aaaabu)
#define SB_K_1EM4 sb_bitsf(0x38d1b717u)   // 0.0001f
#define SB_K_1EM6 sb_bitsf(0x358637bdu)   // 1.0e-6f
#define SB_K_5EM5 sb_bitsf(0x3851b717u)   // 0.00005f
#define SB_K_1EM7 sb_bitsf(0x33d6bf95u)   // 0.0000001f

// ------------------------------------------------------------------ texel access (clamp to edge)
inline float sb_raw_px(SB_DEV const sb_u16 *raw, int W, int H, int x, int y) {
    return (float)raw[(sb_i64)sb_clampi(y, 0, H - 1) * W + sb_clampi(x, 0, W - 1)];
}
inline float sb_h4_px(SB_DEV const sb_u16 *t, int w, int h, int x, int y, int c) {
    return sb_h2f((sb_u32)t[((sb_i64)sb_clampi(y, 0, h - 1) * w + sb_clampi(x, 0, w - 1)) * 4 + c]);
}
inline int sb_u8_px(SB_DEV const sb_u8 *t, int w, int h, int x, int y) {
    return (int)t[(sb_i64)sb_clampi(y, 0, h - 1) * w + sb_clampi(x, 0, w - 1)];
}
inline sb_u32 sb_cov_px(SB_DEV const sb_u32 *t, int w, int h, int x, int y) {
    return t[(sb_i64)sb_clampi(y, 0, h - 1) * w + sb_clampi(x, 0, w - 1)];
}

// gpu::gather (component 0) of the raw mosaic: (x0,y1), (x1,y1), (x1,y0), (x0,y0)
inline void sb_gather_raw(SB_DEV const sb_u16 *raw, int W, int H, float u, float v, SB_THREAD float *out) {
    const SbFix fx = sb_fixcoord(u, W), fy = sb_fixcoord(v, H);
    out[0] = sb_raw_px(raw, W, H, fx.i0, fy.i0 + 1);
    out[1] = sb_raw_px(raw, W, H, fx.i0 + 1, fy.i0 + 1);
    out[2] = sb_raw_px(raw, W, H, fx.i0 + 1, fy.i0);
    out[3] = sb_raw_px(raw, W, H, fx.i0, fy.i0);
}
// gpu::gather of an R8 texture, values as the reference stores them (code / 255.0f)
inline void sb_gather_u8(sb_alu_t alu, SB_DEV const sb_u8 *t, int w, int h, float u, float v, SB_THREAD float *out) {
    const SbFix fx = sb_fixcoord(u, w), fy = sb_fixcoord(v, h);
#ifdef SB_FAST_TEX
    (void)alu;
    out[0] = (float)sb_u8_px(t, w, h, fx.i0, fy.i0 + 1) * (1.0f / 255.0f);
    out[1] = (float)sb_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1) * (1.0f / 255.0f);
    out[2] = (float)sb_u8_px(t, w, h, fx.i0 + 1, fy.i0) * (1.0f / 255.0f);
    out[3] = (float)sb_u8_px(t, w, h, fx.i0, fy.i0) * (1.0f / 255.0f);
    return;
#endif
    out[0] = sb_alu_f32(alu, SB_ALU_U8TOF, (sb_u32)sb_u8_px(t, w, h, fx.i0, fy.i0 + 1));
    out[1] = sb_alu_f32(alu, SB_ALU_U8TOF, (sb_u32)sb_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1));
    out[2] = sb_alu_f32(alu, SB_ALU_U8TOF, (sb_u32)sb_u8_px(t, w, h, fx.i0 + 1, fy.i0));
    out[3] = sb_alu_f32(alu, SB_ALU_U8TOF, (sb_u32)sb_u8_px(t, w, h, fx.i0, fy.i0));
}
// bilinear of an RGBA16F texture (4 channels)
inline void sb_sample_h4(SB_DEV const sb_u16 *t, int w, int h, float u, float v, SB_THREAD float *out) {
    const SbFix fx = sb_fixcoord(u, w), fy = sb_fixcoord(v, h);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < 4; ++c)
        out[c] = sb_f16_bilerp(sb_h4_px(t, w, h, fx.i0, fy.i0, c), sb_h4_px(t, w, h, fx.i0 + 1, fy.i0, c),
                               sb_h4_px(t, w, h, fx.i0, fy.i0 + 1, c), sb_h4_px(t, w, h, fx.i0 + 1, fy.i0 + 1, c), W0, W1, W2, W3);
}
// unorm bilinear: exact integer sum with 8-bit weights, round to nearest even to 8 (unorm8) / 7 (unorm10)
// fractional code bits, then the GPU's fixed -> float table
inline sb_u32 sb_unorm_q(int na, int nb, int nc, int nd, int kx, int ky, int fb_shift) {
    const sb_i64 Sx = ((sb_i64)na * (256 - kx) + (sb_i64)nb * kx) * (256 - ky) + ((sb_i64)nc * (256 - kx) + (sb_i64)nd * kx) * ky;
    sb_i64 q = Sx >> fb_shift;
    const sb_i64 rem = Sx - (q << fb_shift), hf = (sb_i64)1 << (fb_shift - 1);
    if (rem > hf || (rem == hf && (q & 1))) q++;
    return (sb_u32)q;
}
inline float sb_sample_u8(sb_alu_t alu, SB_DEV const sb_u8 *t, int w, int h, float u, float v) {
    const SbFix fx = sb_fixcoord(u, w), fy = sb_fixcoord(v, h);
    const sb_u32 q = sb_unorm_q(sb_u8_px(t, w, h, fx.i0, fy.i0), sb_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                sb_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB_FAST_TEX
    (void)alu;
    return (float)q * (1.0f / 65280.0f);   // q / (256 * 255)
#else
    return sb_alu_f32(alu, SB_ALU_UNORM8, q);
#endif
}
inline void sb_sample_cov(sb_alu_t alu, SB_DEV const sb_u32 *t, int w, int h, float u, float v, SB_THREAD float *out) {
    const SbFix fx = sb_fixcoord(u, w), fy = sb_fixcoord(v, h);
    const sb_u32 a = sb_cov_px(t, w, h, fx.i0, fy.i0), b = sb_cov_px(t, w, h, fx.i0 + 1, fy.i0);
    const sb_u32 c = sb_cov_px(t, w, h, fx.i0, fy.i0 + 1), d = sb_cov_px(t, w, h, fx.i0 + 1, fy.i0 + 1);
    for (int ch = 0; ch < 3; ++ch) {
        const int s = 10 * ch;
        const sb_u32 q = sb_unorm_q((int)((a >> s) & 1023u), (int)((b >> s) & 1023u), (int)((c >> s) & 1023u),
                                    (int)((d >> s) & 1023u), fx.k, fy.k, 9);
#ifdef SB_FAST_TEX
        out[ch] = (float)q * (1.0f / 130944.0f);   // q / (128 * 1023)
#else
        out[ch] = sb_alu_f32(alu, SB_ALU_UNORM10, q);
#endif
    }
}
// the 10 x 1 RGBA32F noise LUT (lerp_mode 5)
inline void sb_sample_lut(SB_DEV const float *lut, float u, float v, SB_THREAD float *out) {
    const SbFix fx = sb_fixcoord(u, 10), fy = sb_fixcoord(v, 1);
    const int x0 = sb_clampi(fx.i0, 0, 9), x1 = sb_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb_clampi(fy.i0, 0, 0), y1 = sb_clampi(fy.i0 + 1, 0, 0);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                               lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}

// ------------------------------------------------------------------ shared pieces of the passes
inline void sb_mirror(SB_THREAD float &u, SB_THREAD float &v, float b0, float b1, float b2, float b3) {
    if (u <= b0) u = 2.0f * b0 - u;
    if (v <= b1) v = 2.0f * b1 - v;
    if (u > b2) u = 2.0f * b2 - u;
    if (v > b3) v = 2.0f * b3 - v;
}
inline float sb_dot13(float x, float y, float z) { return ((x + y) + z) * SB_K_1_3; }
// B-spline bicubic of |texel| through four bilinear taps (passes.h bicubic_abs) on an RGBA16F texture
inline void sb_bicubic_abs(sb_alu_t alu, SB_DEV const sb_u16 *t, int w, int h, float u, float v, float ts0, float ts1,
                           float ts2, float ts3, SB_THREAD float *out) {
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u, v};
    const float tsz[2] = {ts0, ts1}, tsi[2] = {ts2, ts3};
    for (int a = 0; a < 2; ++a) {
        const float x = sb_mad(uv[a], tsz[a], 0.5f);
        const float iuv = sb_floor(x);
        const float f = x - iuv;
        const float s6 = SB_K_1_6;
        const float w0 = s6 * sb_mad(f, sb_mad(f, -f + 3.0f, -3.0f), 1.0f);
        const float w1 = s6 * sb_mad(f * f, sb_mad(3.0f, f, -6.0f), 4.0f);
        const float w2 = s6 * sb_mad(f, sb_mad(f, sb_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
        const float ff = f * f;
        const float w3 = s6 * (ff * f);
        g0[a] = w0 + w1;
        g1[a] = w2 + w3;
        const float h0 = -1.0f + sb_g_div(alu, w1, g0[a]);
        const float h1 = 1.0f + sb_g_div(alu, w3, g1[a]);
        const float a0 = iuv + h0, a1 = iuv + h1;
        p00[a] = (a0 - 0.5f) * tsi[a];
        p11[a] = (a1 - 0.5f) * tsi[a];
    }
    float s0[4], s1[4], s2[4], s3[4];
    sb_sample_h4(t, w, h, p00[0], p00[1], s0);
    sb_sample_h4(t, w, h, p11[0], p00[1], s1);
    sb_sample_h4(t, w, h, p00[0], p11[1], s2);
    sb_sample_h4(t, w, h, p11[0], p11[1], s3);
    for (int k = 0; k < 4; ++k) {
        const float top = sb_mad(g0[0], sb_fabs(s0[k]), g1[0] * sb_fabs(s1[k]));
        const float bot = sb_mad(g0[0], sb_fabs(s2[k]), g1[0] * sb_fabs(s3[k]));
        out[k] = sb_mad(g0[1], top, g1[1] * bot);
    }
}

// Dodgson approximating quadratic of |texel| through four bilinear taps (RCam 8.4 SampleBiquadraticAbsolute, the
// sampler of its REJECTION_ONLY build): per axis c = f^2 - f + 1/2, f = fract(uv * size); taps at uv -/+ c texels;
// the mean of the four |taps|. A 3 x 3 footprint (weights 1/8, 3/4, 1/8 on a texel centre) vs the bicubic's 4 x 4.
inline void sb_biquad_abs(SB_DEV const sb_u16 *t, int w, int h, float u, float v, float ts0, float ts1, float ts2,
                          float ts3, SB_THREAD float *out) {
    const float xu = u * ts0, xv = v * ts1;
    const float fu = xu - sb_floor(xu), fv = xv - sb_floor(xv);
    const float cu = sb_mad(fu, fu, -fu) + 0.5f, cv = sb_mad(fv, fv, -fv) + 0.5f;
    const float u0 = sb_mad(-cu, ts2, u), u1 = sb_mad(cu, ts2, u);
    const float v0 = sb_mad(-cv, ts3, v), v1 = sb_mad(cv, ts3, v);
    float s0[4], s1[4], s2[4], s3[4];
    sb_sample_h4(t, w, h, u0, v0, s0);
    sb_sample_h4(t, w, h, u0, v1, s1);
    sb_sample_h4(t, w, h, u1, v1, s2);
    sb_sample_h4(t, w, h, u1, v0, s3);
    for (int k = 0; k < 4; ++k)
        out[k] = (((sb_fabs(s0[k]) + sb_fabs(s1[k])) + sb_fabs(s2[k])) + sb_fabs(s3[k])) * 0.25f;
}

// ------------------------------------------------------------------ guide pass (passes.h guide_pixel)
// writes the RGBA16F guide (RTZ) and the RGB10_A2 covariance codes of guide pixel (gx, gy)
inline void sb_guide_pixel(sb_alu_t alu, SbGuideP P, SB_DEV const sb_u16 *raw, SB_DEV const float *lut, float tcx, float tcy,
                           SB_THREAD sb_u32 *guide_h4, SB_THREAD sb_u32 &cov_code) {
    float u = tcx, v = tcy;
    sb_mirror(u, v, P.border[0], P.border[1], P.border[2], P.border[3]);
    float m1[3] = {0.0f, 0.0f, 0.0f}, m0[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0.0f, 0.0f, 0.0f};
    float m0g = 0.0f, m1g = 0.0f, center_green = 0.0f;
    float tap_rgb[9][3], tap_g[9][2], tap_lin4[9][4];
    float g0v[9], g1v[9];
    const float Wt[3] = {0.25f, 0.5f, 0.25f};
    for (int y = -1; y <= 1; ++y) {
        float vals[3][4];
        for (int q = 0; q < 3; ++q) {
            const float su = u + ((float)(q - 1) * 2.0f) * P.ts[2];
            const float sv = v + (2.0f * (float)y) * P.ts[3];
            float g[4];
            sb_gather_raw(raw, P.W, P.H, su, sv, g);
            const float r[4] = {g[P.perm[0]], g[P.perm[1]], g[P.perm[2]], g[P.perm[3]]};
            for (int k = 0; k < 4; ++k) vals[q][k] = sb_mad(r[k], P.gains[k], P.blt[k]);
        }
        for (int x = -1; x <= 1; ++x) {
            float q4[4];
            for (int k = 0; k < 4; ++k) q4[k] = sb_g_sqrt(alu, sb_max(0.0f, vals[x + 1][k]));
            const float rgb[3] = {q4[0], 0.5f * (q4[1] + q4[2]), q4[3]};
            const int idx = (y + 1) * 3 + x + 1;
            g0v[idx] = q4[1];
            g1v[idx] = q4[2];
            const float w = Wt[x + 1] * Wt[y + 1];
            for (int c = 0; c < 3; ++c) avg[c] = sb_mad(rgb[c], w, avg[c]);
            if (x == 0 && y == 0) center_green = rgb[1];
            for (int c = 0; c < 3; ++c) tap_rgb[idx][c] = rgb[c];
            tap_g[idx][0] = q4[1];
            tap_g[idx][1] = q4[2];
            for (int k = 0; k < 4; ++k) tap_lin4[idx][k] = sb_max(0.0f, vals[x + 1][k]);
        }
    }
    // second moments: the GPU compiler folds sqrt(v) * sqrt(v) -> v (acc_order 0)
    for (int i = 0; i < 9; ++i) {
        for (int c = 0; c < 3; ++c) m0[c] += tap_rgb[i][c];
        m1[0] += tap_lin4[i][0];
        m1[1] = sb_mad(tap_rgb[i][1], tap_rgb[i][1], m1[1]);
        m1[2] += tap_lin4[i][3];
        m0g += tap_g[i][0] + tap_g[i][1];
        m1g += tap_lin4[i][1] + tap_lin4[i][2];
    }
    float rgbvar[3];
    for (int c = 0; c < 3; ++c) {
        m0[c] = m0[c] * SB_K_1_9;
        m1[c] = m1[c] * SB_K_1_9;
        const float sq = m0[c] * m0[c];
        rgbvar[c] = sb_max(0.0f, m1[c] - sq);
    }
    m0g = m0g * SB_K_1_18;
    m1g = m1g * SB_K_1_18;
    const float sqg = m0g * m0g;
    const float gvar = sb_max(0.0f, m1g - sqg);
    const float luma = sb_mad(avg[2], 0.25f, sb_mad(avg[1], 0.5f, avg[0] * 0.25f));
    const float nu = sb_mad(luma, P.nsb[0], P.nsb[2]);
    const float nv = sb_mad(0.0f, P.nsb[1], P.nsb[3]);
    float ln[4];
    sb_sample_lut(lut, nu, nv, ln);
    const float gvn = 2.0f * ln[1];
    float out[4];
    if (gvar > P.green_ratio * gvn && P.force_rgb == 0.0f) {
        out[0] = avg[0]; out[1] = center_green; out[2] = avg[2];
        out[3] = -sb_max(rgbvar[1], gvar);
    } else {
        out[0] = avg[0]; out[1] = avg[1]; out[2] = avg[2];
        out[3] = (9.0f / 64.0f) * sb_dot13(rgbvar[0], rgbvar[1], rgbvar[2]);
    }
    if (P.skip_cov) {
        cov_code = 0u;
        for (int i = 0; i < 4; ++i) guide_h4[i] = sb_f2h(out[i], true);
        return;
    }
    // structure tensor from the two green planes (16 diagonal derivative sites)
    float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float g00 = g0v[y * 3 + x], g01 = g0v[y * 3 + x + 1];
            const float g10 = g1v[y * 3 + x], g11 = g1v[y * 3 + x + 1];
            const float g20 = g0v[(y + 1) * 3 + x], g21 = g0v[(y + 1) * 3 + x + 1];
            const float g30 = g1v[(y + 1) * 3 + x], g31 = g1v[(y + 1) * 3 + x + 1];
            float dx[4], dy[4];
            dx[0] = 0.5f * ((g11 - g00) + (g20 - g10)); dy[0] = 0.5f * ((g00 - g10) + (g11 - g20));
            dx[1] = 0.5f * ((g21 - g11) + (g31 - g20)); dy[1] = 0.5f * ((g21 - g31) + (g11 - g20));
            dx[2] = 0.5f * (g21 - g00); dy[2] = 0.5f * (g01 - g20);
            dx[3] = 0.5f * (g31 - g10); dy[3] = 0.5f * (g11 - g30);
            for (int i = 0; i < 4; ++i) {
                st0 = sb_mad(dx[i], dx[i], st0);
                st1 = sb_mad(dy[i], dy[i], st1);
                st2 = sb_mad(dx[i], dy[i], st2);
            }
        }
    st0 = st0 * 0.0625f; st1 = st1 * 0.0625f; st2 = st2 * 0.0625f;   // / 16.0f (exact)
    const float nterm = 0.75f;
    const float c0 = 0.5f * (st0 + st1), c1 = 0.5f * (st1 - st0);
    const float sxx = c0 + st2, syy = c0 - st2, sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sxy4 = 4.0f * sxy;
    const float sqd = sb_g_sqrt(alu, sb_max(sb_mad(diff, diff, sxy4 * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f;
    const float e2 = (trace - sqd) * 0.5f;
    float ev1[2] = {1.0f, 0.0f}, ev2[2] = {0.0f, 1.0f};
    if (sb_fabs(sxy) > SB_K_1EM4) {
        const float a = sxy, b = e1 - sxx;
        const float inv = sb_g_rsq(alu, sb_mad(b, b, a * a));
        const float sg = sxy > 0.0f ? 1.0f : (sxy < 0.0f ? -1.0f : 0.0f);
        ev1[0] = (a * inv) * -sg;
        ev1[1] = (b * inv) * -sg;
        ev2[0] = -ev1[1];
        ev2[1] = ev1[0];
    } else if (sxx < syy) {
        ev1[0] = 0.0f; ev1[1] = 1.0f; ev2[0] = 1.0f; ev2[1] = 0.0f;
    }
    const float sv1 = sb_g_sqrt(alu, e1), sv2 = sb_g_sqrt(alu, sb_max(e2, 0.0f));
    const float ncorr = nterm * gvn;
    e1 = e1 * sb_g_div(alu, e1, e1 + ncorr);
    const float sv1d = sb_g_sqrt(alu, e1);
    const float coherence = sb_g_div(alu, sv1 - sv2, (sv1 + sv2) + SB_K_1EM6);
    const float strength = sv1d;
    const float gstd = sb_g_sqrt(alu, sb_g_div(alu, gvar * gvar, gvar + gvn));
    const float dom = sb_max(strength, gstd) - P.cov1[2];
    const float blur = sb_clamp01(1.0f - dom * P.cov2[1]);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    const float tmix = sb_min(coherence, strength * 5.0f);
    const float aniso = base + (shr - base) * tmix;
    const float s1 = aniso + (bls - aniso) * blur;
    const float m2 = base + (str - base) * coherence;
    const float s2 = m2 + (bls - m2) * blur;
    const float l1 = s1 * s1, l2 = s2 * s2;
    // RCam's transpose(R) * diag(l1, l2) * R as the GPU compiler evaluates it (found by scratchpad/mfm63_fast,
    // tools/diag_guide.py + fit_rr.py; with it the covariance codes, accumulators and image equal Google's run 100 %).
    // The reference mfm63_repro used the unfused textbook sums here (its only residual vs Google).
    const float p00a = ev1[0] * l1, p00b = ev1[1] * l2;
    const float rr00 = sb_fma(p00b, ev1[1], p00a * ev1[0]);
    const float p11a = ev2[0] * l1, p11b = ev2[1] * l2;
    const float rr11 = sb_fma(p11b, ev2[1], p11a * ev2[0]);
    const float p01 = ev1[1] * l1;
    const float rr01 = ev1[0] * sb_fma(ev1[1], l2, -p01);
    const sb_u32 c0q = sb_to_unorm10(sb_clamp01(sb_mad(rr00, P.cov_rg_f[1], P.cov_rg_f[0])));
    const sb_u32 c1q = sb_to_unorm10(sb_clamp01(sb_mad(rr11, P.cov_rg_f[3], P.cov_rg_f[2])));
    const sb_u32 c2q = sb_to_unorm10(sb_clamp01(sb_mad(rr01, P.cov_b_f[1], P.cov_b_f[0])));
    cov_code = c0q | (c1q << 10) | (c2q << 20);
    for (int i = 0; i < 4; ++i) guide_h4[i] = sb_f2h(out[i], true);
}

// ------------------------------------------------------------------ base reference filter (passes.h base_ref_pixel)
inline void sb_baseref_pixel(sb_alu_t alu, SbBaseRefP P, SB_DEV const sb_u16 *guide0, float tcx, float tcy,
                             SB_THREAD sb_u32 *out_h4) {
    float out[4], c[4];
    if (P.biquad != 0) sb_biquad_abs(guide0, P.GW, P.GH, tcx, tcy, P.ts[0], P.ts[1], P.ts[2], P.ts[3], out);
    else sb_bicubic_abs(alu, guide0, P.GW, P.GH, tcx, tcy, P.ts[0], P.ts[1], P.ts[2], P.ts[3], out);
    sb_sample_h4(guide0, P.GW, P.GH, tcx, tcy, c);
    if (c[3] < 0.0f) out[3] = -out[3];
    for (int i = 0; i < 4; ++i) out_h4[i] = sb_f2h(out[i], true);
}

// ------------------------------------------------------------------ rejection (passes.h rejection_pixel) -> R8 code of 1 - w
inline sb_u32 sb_reject_pixel(sb_alu_t alu, SbRejectP P, SB_DEV const sb_u16 *baseref, SB_DEV const sb_u16 *alt,
                              SB_DEV const sb_u16 *flow, SB_DEV const sb_u8 *unb, SB_DEV const float *lut, float tcx, float tcy) {
    const int fxi = sb_nearest_index(sb_mad(tcx, P.fso[0], P.fso[2]), P.tw);
    const int fyi = sb_nearest_index(sb_mad(tcy, P.fso[1], P.fso[3]), P.th);
    const sb_i64 fo = ((sb_i64)fyi * P.tw + fxi) * 4;
    const float fl0 = sb_h2f(flow[fo]), fl1 = sb_h2f(flow[fo + 1]), fl2 = sb_h2f(flow[fo + 2]);
    float wu = tcx + fl0, wv = tcy + fl1;
    sb_mirror(wu, wv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float unblocker = sb_sample_u8(alu, unb, P.uw, P.uh, tcx * P.unb_scale[0], tcy * P.unb_scale[1]);
    const float lfv = fl2;
    bool prior = false;
    if (lfv < P.unb_thresh) unblocker = 0.0f;
    if (lfv > P.motion_thresh) prior = true;
    float R[4];
    sb_sample_h4(baseref, P.GW, P.GH, tcx, tcy, R);
    const bool green_only = R[3] < 0.0f;
    R[3] = sb_fabs(R[3]);
    float C[4];
    if (P.biquad != 0) sb_biquad_abs(alt, P.GW, P.GH, wu, wv, P.ts[0], P.ts[1], P.ts[2], P.ts[3], C);
    else sb_bicubic_abs(alu, alt, P.GW, P.GH, wu, wv, P.ts[0], P.ts[1], P.ts[2], P.ts[3], C);
    const float luma = green_only ? R[1] : sb_dot13(R[0], R[1], R[2]);
    float nv[4];
    sb_sample_lut(lut, sb_mad(luma, P.nsb[0], P.nsb[2]), sb_mad(0.0f, P.nsb[1], P.nsb[3]), nv);
    float n3[3] = {nv[0], nv[1], nv[2]};
    if (!green_only)
        for (int c = 0; c < 3; ++c) n3[c] = n3[c] * (9.0f / 64.0f);
    float pv = sb_min(R[3], C[3]);
    const float minv = green_only ? n3[1] : sb_dot13(n3[0], n3[1], n3[2]);
    float boost = 1.0f;
    if (R[3] > P.boost_var_thresh * minv && prior) boost = P.boost;
    for (int c = 0; c < 3; ++c) n3[c] = n3[c] * 2.0f;
    pv = pv * 2.0f;
    float d2[3];
    for (int c = 0; c < 3; ++c) {
        const float d = C[c] - R[c];
        d2[c] = sb_max(0.0f, sb_mad(d, d, -n3[c]));
        d2[c] = sb_g_div(alu, d2[c], sb_max(pv, n3[c]));
    }
    float dist = green_only ? P.cdm[1] * d2[1] : P.cdm[0] * sb_dot13(d2[0], d2[1], d2[2]);
    dist = dist * boost;
    const float w = sb_g_exp2(alu, sb_min(-dist, 0.0f));
    const float weight = sb_min(1.0f - unblocker, w);
    return sb_to_unorm8(1.0f - weight);
}

// ------------------------------------------------------------------ dilate (passes.h dilate_pixel): 25 taps / 3 -> R8 code
inline sb_u32 sb_dilate_pixel(sb_alu_t alu, SbDilateP P, SB_DEV const sb_u8 *rej, float tcx, float tcy) {
    float r = 0.0f, g[4];
#define SB_G(ox, oy) sb_gather_u8(alu, rej, P.GW, P.GH, sb_mad(ox, P.ts[2], tcx), sb_mad(oy, P.ts[3], tcy), g)
#define SB_D4 (((g[0] + g[1]) + g[2]) + g[3])
    SB_G(-1.5f, -1.5f); r += SB_D4;
    SB_G(0.5f, -1.5f); r += SB_D4;
    SB_G(1.5f, -1.5f); r += g[2]; r += g[1];
    SB_G(-1.5f, 0.5f); r += SB_D4;
    SB_G(0.5f, 0.5f); r += SB_D4;
    SB_G(1.5f, 0.5f); r += g[2]; r += g[1];
    SB_G(-1.5f, 1.5f); r += g[0]; r += g[1];
    SB_G(0.5f, 1.5f); r += g[0]; r += g[1];
    SB_G(1.5f, 1.5f); r += g[1];
#undef SB_G
#undef SB_D4
    r = r * P.inv_div;
    return sb_to_unorm8(1.0f - r);
}

// ------------------------------------------------------------------ accumulate (mfm63.cpp: ONE,ONE blend into R8)
// src = (dil / 255) * rcp(scale) exported as fp16 (RTZ); new = RNE(accum + 255 src) clamped to [0, 255]
// (the reference's double expression; 255 src is never within 2^-24 of a half-integer, so this is exact)
inline sb_u32 sb_accum_pixel(sb_alu_t alu, float scale, sb_u32 dil, sb_u32 accum) {
    const float src = sb_alu_f32(alu, SB_ALU_U8TOF, dil) * sb_g_rcp(alu, scale);
    const sb_u32 h = sb_f2h(src, true);
    const sb_u32 he = (h >> 10) & 0x1fu, hm = h & 0x3ffu;
    sb_i64 add = 0;
    if (he != 0u || hm != 0u) {
        const sb_i64 mant = he == 0u ? (sb_i64)hm : (sb_i64)(hm | 0x400u);
        const int ex = he == 0u ? -24 : (int)he - 25;   // value = mant 2^ex
        const sb_i64 v = 255 * mant;
        if (ex >= 0) add = v << ex;
        else {
            const int d = -ex;
            add = v >> d;
            const sb_i64 rem = v - (add << d);
            if (2 * rem > ((sb_i64)1 << d)) add++;
        }
    }
    const sb_i64 r = (sb_i64)accum + add;
    return (sb_u32)(r > 255 ? 255 : (r < 0 ? 0 : r));
}

// ------------------------------------------------------------------ merge (merge.h merge_pixel + blend_add16)
// one frame's contribution to output pixel (tcx, tcy), added to the six fp16 accumulators
inline void sb_merge_pixel(sb_alu_t alu, SbMergeP P, SB_DEV const sb_u16 *raw, SB_DEV const sb_u32 *cov, SB_DEV const sb_u8 *dil,
                           SB_DEV const sb_u16 *flow, float tcx, float tcy, SB_THREAD sb_u32 *acc6) {
    float fw = 1.0f;
    if (P.frame_w != 0.0f) fw = sb_sample_u8(alu, dil, P.GW, P.GH, tcx, tcy);
    float fl0 = 0.0f, fl1 = 0.0f;
    if (!P.is_base) {
        const int fxi = sb_nearest_index(sb_mad(tcx, P.fso[0], P.fso[2]), P.tw);
        const int fyi = sb_nearest_index(sb_mad(tcy, P.fso[1], P.fso[3]), P.th);
        const sb_i64 fo = ((sb_i64)fyi * P.tw + fxi) * 4;
        fl0 = sb_h2f(flow[fo]);
        fl1 = sb_h2f(flow[fo + 1]);
    }
    float su = tcx + fl0, sv = tcy + fl1;
    sb_mirror(su, sv, P.border[0], P.border[1], P.border[2], P.border[3]);
    float cv[3];
    sb_sample_cov(alu, cov, P.GW, P.GH, su, sv, cv);
    const float cx = sb_mad(cv[0], P.cov_rg[1], P.cov_rg[0]);
    const float cy = sb_mad(cv[1], P.cov_rg[3], P.cov_rg[2]);
    const float cz = sb_mad(cv[2], P.cov_b[1], P.cov_b[0]);
    const float psx = su * P.ts[0], psy = sv * P.ts[1];
    const float csx = psx - 0.5f, csy = psy - 0.5f;
    const float rx = sb_rint(csx), ry = sb_rint(csy);
    const float subx = rx - csx, suby = ry - csy;
    const int ix = (int)rx, iy = (int)ry;
    float acc[3] = {0.0f, 0.0f, 0.0f}, aw[3] = {0.0f, 0.0f, 0.0f};
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            const int px = ix + x, py = iy + y;
            const float ox = subx + (float)x, oy = suby + (float)y;
            const float v = sb_raw_px(raw, P.W, P.H, px, py);
            const int ind = ((py & 1) << 1) + (px & 1);
            int ch, gi;   // BAYER_BGGR: site 0 blue (gains[3]), 1 / 2 green (gains[1] / [2]), 3 red (gains[0])
            if (ind == 0) { ch = 2; gi = 3; }
            else if (ind == 1) { ch = 1; gi = 1; }
            else if (ind == 2) { ch = 1; gi = 2; }
            else { ch = 0; gi = 0; }
            const float c = sb_mad(v, P.gains[gi], P.blt[gi]);
            const float oxx = ox * ox, oyy = oy * oy;
            const float t1 = oxx * cx;
            const float t2 = sb_mad(oyy, cy, t1);
            // cross term ((ox * oy) * cz) * 2: Google's GPU compile multiplies the first tap row (y = -1) as
            // ox * (oy * cz) (oy * cz shared by the row), the other rows as (ox * oy) * cz. Found with
            // scratchpad/g63fix/mergeoracle.py (the RCam-identical merge GLSL on this PC's GPU vs this model):
            // with it every fp16 accumulator of burst12 1x is identical after every frame.
            const float cross = (y == -1) ? ox * (oy * cz) : (ox * oy) * cz;
            const float dist = sb_mad(cross, 2.0f, t2);
            const float w = sb_g_exp2(alu, -0.5f * dist) + SB_K_5EM5;
            for (int k = 0; k < 3; ++k) {
                const float ci = (k == ch) ? c : 0.0f;
                const float wi = (k == ch) ? 1.0f : 0.0f;
                acc[k] = sb_mad(ci, w, acc[k]);
                aw[k] = sb_mad(wi, w, aw[k]);
            }
        }
    const float src[6] = {acc[0] * fw, acc[1] * fw, acc[2] * fw, aw[0] * fw, aw[1] * fw, aw[2] * fw};
    for (int i = 0; i < 6; ++i) {
        const float s = sb_h2f(sb_f2h(src[i], true));
        acc6[i] = sb_f2h(sb_h2f(acc6[i]) + s, true);
    }
}

// ------------------------------------------------------------------ normalise (mfm63.cpp) -> RGBA16F bits
inline void sb_norm_pixel(sb_alu_t alu, SbNormP P, SB_DEV const sb_u8 *accum, float tcx, float tcy,
                          SB_THREAD const sb_u32 *acc6, SB_THREAD sb_u32 *out4) {
    const float al = sb_sample_u8(alu, accum, P.GW, P.GH, tcx, tcy);
    const float alpha = sb_q16(sb_mad(al, P.a_scale, P.a_bias));
    for (int c = 0; c < 3; ++c) {
        const float wsum = sb_h2f(acc6[3 + c]);
        float inv = sb_g_rcp(alu, sb_max(wsum, SB_K_1EM7));
        inv = sb_q16(inv);
        out4[c] = sb_f2h(sb_h2f(acc6[c]) * inv, true);
    }
    out4[3] = sb_f2h(alpha, false);
}
