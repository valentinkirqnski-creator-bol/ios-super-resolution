// mfm61_passes.h - the GPU passes of the RCam 6.1 MFM as dual-language (Metal / C++) per-pixel functions over plain
// buffers: guide (+ kernel covariance), rejection, dilate, accumulated weights, per-frame merge, base-frame merge, the two
// bilateral denoise passes and the final pass. Operation order, rounding and every texture / export rule are the
// reference's (the texture-unit rules: mfm61_gpu_model.h). Both Bayer layouts of the reference shaders (BGGR, RGGB; the
// engine maps GRBG / GBRG onto them with a one-column shift of the raw view).
//
// Exact path = this code compiled as plain C++ (CPU device, the ALU blob). Fast path (SB61_FAST) = the same code with the
// GPU-model rules replaced by native operations (mfm61_gpu_model.h), compiled for Metal (or as C++ through the msl shim
// on the PC). The few exact rules that need double precision are compiled only outside Metal: the exact path never
// runs on Metal.
//
// Buffers (row-major, no padding):
//   pk      uchar   WB x H          the frame's RAW10 mosaic, packed (4 pixels in 5 bytes: 4 high bytes + 1 byte of
//                                   2-bit low parts), as the reference's R8 bayer texture
//   lut     float   10 x 2 x 4      noise-estimates LUT (RGBA32F)
//   tcx/y   float   per column/row  the fragment texture coordinate of each column / row of a pass grid (CPU)
//   guide   ushort  GW x GH x 4     fp16 bits (RGBA16F)
//   cov     ushort  GW x GH x 3     fp16 bits of the kernel covariance (RGBA16F target, alpha 0 not stored)
//   flow    ushort  tw x th x 4     fp16 bits
//   unb     uchar   uw x uh         unblocker (R8)
//   rej, dil, accw  uchar GW x GH   rejection (1 - weight), dilated weight, accumulated weights (R8)
//   acc     ushort  6 per target pixel of a band: colour r g b + weights r g b (six R16F targets), fp16 bits
//   pl      ushort  3 per target pixel of a band: the r g b planes after the base merge / a denoise pass
//   out     ushort  3 per output pixel (the final pass: the merged u16 value)
#pragma once
#include "mfm61_gpu_model.h"

#define SB61_K_1EM6 sb61_bitsf(0x358637bdu)    // 1.0e-6f
#define SB61_K_1EM4 sb61_bitsf(0x38d1b717u)    // 0.0001f
#define SB61_K_5EM5 sb61_bitsf(0x3851b717u)    // 0.00005f
#define SB61_K_1_6 sb61_bitsf(0x3e2aaaabu)     // 1.0f / 6.0f
#define SB61_K_1_9 sb61_bitsf(0x3de38e39u)     // 1.0f / 9.0f
#define SB61_K_1_3 sb61_bitsf(0x3eaaaaabu)     // 1.0f / 3.0f
#define SB61_K_1_5 sb61_bitsf(0x3e4ccccdu)     // 1.0f / 5.0f
#define SB61_K_HLN2 sb61_bitsf(0x3f38aa3bu)    // (float)(0.5 / ln 2)
#define SB61_K_2EM32 sb61_bitsf(0x2f800000u)   // 2.0f / 8589934592.0f

// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct Sb61GuideP {
    int W, H, WB, GW, GH;
    int mode;        // 0 guide only (base frame), 1 guide + covariance, 2 covariance only
    int rggb;        // 1 = RGGB shader variant, 0 = BGGR
    int co0, co1;    // crop_offset
    float ts[4], gains[4], blt[4], fpbis[4], nsb[4], cov1[4], cov2[4];
    float gcp0;
    int qt;          // the frame's square-root table in the lut buffer (sb61_raw_sqrt), in floats; 0 = none
    int mt;          // 1: buffer(1) holds the mask tables (mfm61_gpu_model.h), 0: the ALU blob
};
struct Sb61RejectP {
    int GW, GH, tw, th, uw, uh;
    float ts[4], fso[4], unb_scale[2], nsb[4], rp[4];
    float unb_thr, boost, boost_thr, motion_thr;
    float rg[4];     // Rigid Flow (sb61_flow_at)
    int ax;          // 1: tcx / tcy hold the reference sample's axis values behind their coordinates (sb61_reject_pixel)
    int lt;          // the prepared noise-LUT samples in the lut buffer (SB61_LT_N x 4 floats), in floats; 0 = none
    int mt;          // as Sb61GuideP
};
struct Sb61DilateP {
    int GW, GH;
    float ts[4];
};
struct Sb61AccumP {
    int GW, GH;
    float aws;
    int mt;          // as Sb61GuideP
};
// per-frame merge (base = 0) and base-frame merge (base = 1) of the target rows [r0, r0 + rows_buf) held by the band
// buffers; the dispatch covers viewport rows [y0, y0 + rows) (target row VY + y), all viewport columns
struct Sb61MergeP {
    int W, H, WB, GW, GH, tw, th, rggb, base;
    int TWs, THs, VX, VY, VW, VH, y0, rows, r0, rows_buf;
    int co0, co1;
    float ts[4], fso[4], gains[4], blt[4], fbp[4], fpbis[4], kbp[4], its[2], ito[2];
    float aws;
    float rg[4];     // Rigid Flow (sb61_flow_at)
};
// denoise pass (pass 0 / 1) or final pass (final = 1, pass 2): input planes rows [ri0, ri0 + ri_n) of the target,
// output planes rows [ro0, ro0 + ro_n) (or, final, output rows of the viewport image starting at viewport row y0)
struct Sb61DenoiseP {
    int TWs, THs, VX, VY, VW, VH, GW, GH;
    int y0, rows, ri0, ri_n, ro0, ro_n, final_out;
    float ts[4], dil[4], ynm[4], its[2], ito[2], fb[4];
    float denoise, osm, lrf, grain, wts, wtb, black, white;
};

// ------------------------------------------------------------------ texel access (clamp to edge)
inline int sb61_u8_px(SB61_DEV const sb61_u8 *t, int w, int h, int x, int y) {
    return (int)t[sb61_clampi(y, 0, h - 1) * w + sb61_clampi(x, 0, w - 1)];
}
inline float sb61_hn_px(SB61_DEV const sb61_u16 *t, int w, int h, int stride, int x, int y, int c) {
    return sb61_h2f((sb61_u32)t[((sb61_i64)sb61_clampi(y, 0, h - 1) * w + sb61_clampi(x, 0, w - 1)) * stride + c]);
}
// bilinear of an fp16 texture with `stride` halfs per texel, the first n channels
// line: the caller expects positions on a texel row or column (the reference's own samples): the shorter forms
inline void sb61_sample_hn(SB61_DEV const sb61_u16 *t, int w, int h, int stride, int n, float u, float v, SB61_THREAD float *out,
                           bool line = false) {
    const Sb61Fix fx = sb61_fixcoord(u, w), fy = sb61_fixcoord(v, h);
    // (a neighbour of weight 0 is replaced by the texel beside it: sb61_bilerp17)
    const int x0 = sb61_clampi(fx.i0, 0, w - 1), x1 = fx.k != 0 ? sb61_clampi(fx.i0 + 1, 0, w - 1) : x0;
    const int y0 = sb61_clampi(fy.i0, 0, h - 1), y1 = fy.k != 0 ? sb61_clampi(fy.i0 + 1, 0, h - 1) : y0;
    SB61_DEV const sb61_u16 *a = t + ((sb61_i64)y0 * w + x0) * stride, *b = t + ((sb61_i64)y0 * w + x1) * stride;
    SB61_DEV const sb61_u16 *c0 = t + ((sb61_i64)y1 * w + x0) * stride, *d = t + ((sb61_i64)y1 * w + x1) * stride;
#ifdef SB61_FAST_TEX
    (void)line;
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    for (int c = 0; c < n; ++c)
        out[c] = sb61_f16_bilerp(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)b[c]), sb61_h2f((sb61_u32)c0[c]), sb61_h2f((sb61_u32)d[c]), W0, W1, W2, W3);
#else
    if (line && fx.k == 0 && fy.k == 0) {   // on a texel (11 bits: nothing to round)
        for (int c = 0; c < n; ++c) out[c] = sb61_h2f((sb61_u32)a[c]);
    } else if (line && (fx.k == 0 || fy.k == 0)) {
        SB61_DEV const sb61_u16 *e = fy.k == 0 ? b : c0;
        const int k = fx.k + fy.k;
        for (int c = 0; c < n; ++c) out[c] = sb61_lerp17(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)e[c]), k);
    } else {
        for (int c = 0; c < n; ++c)
            out[c] = sb61_bilerp17(sb61_h2f((sb61_u32)a[c]), sb61_h2f((sb61_u32)b[c]), sb61_h2f((sb61_u32)c0[c]), sb61_h2f((sb61_u32)d[c]), fx.k, fy.k);
    }
#endif
}
#if !defined(SB61_FAST_TEX)
// one texel of a 4-channel fp16 texture (element i, a multiple of 4), read in one go: on a GPU four 16-bit reads cost more
// than the arithmetic that follows. Values, not arrays: those can end up in the GPU's stack memory
struct Sb61V4 { float x, y, z, w; };
inline Sb61V4 sb61_texel4(SB61_DEV const sb61_u16 *t, int i) {
    Sb61V4 o;
#if defined(__METAL_VERSION__) && !defined(SB61_SHIM)
    const uint2 q = *(device const uint2 *)(t + i);
    o.x = sb61_h2f(q.x & 0xffffu); o.y = sb61_h2f(q.x >> 16); o.z = sb61_h2f(q.y & 0xffffu); o.w = sb61_h2f(q.y >> 16);
#else
    o.x = sb61_h2f((sb61_u32)t[i]); o.y = sb61_h2f((sb61_u32)t[i + 1]); o.z = sb61_h2f((sb61_u32)t[i + 2]); o.w = sb61_h2f((sb61_u32)t[i + 3]);
#endif
    return o;
}
// bilinear between the texels a, b (above) and c, d (below); kx, ky of 256
inline Sb61V4 sb61_sample4(SB61_DEV const sb61_u16 *t, int a, int b, int c, int d, int kx, int ky) {
    const Sb61V4 p = sb61_texel4(t, a), q = sb61_texel4(t, b), r = sb61_texel4(t, c), s = sb61_texel4(t, d);
    Sb61V4 o;
    o.x = sb61_bilerp17(p.x, q.x, r.x, s.x, kx, ky);
    o.y = sb61_bilerp17(p.y, q.y, r.y, s.y, kx, ky);
    o.z = sb61_bilerp17(p.z, q.z, r.z, s.z, kx, ky);
    o.w = sb61_bilerp17(p.w, q.w, r.w, s.w, kx, ky);
    return o;
}
// between two texels; k of 256 towards b
inline Sb61V4 sb61_sample4_line(SB61_DEV const sb61_u16 *t, int a, int b, int k) {
    const Sb61V4 p = sb61_texel4(t, a), q = sb61_texel4(t, b);
    Sb61V4 o;
    o.x = sb61_lerp17(p.x, q.x, k);
    o.y = sb61_lerp17(p.y, q.y, k);
    o.z = sb61_lerp17(p.z, q.z, k);
    o.w = sb61_lerp17(p.w, q.w, k);
    return o;
}
#endif
// bilinear of an R8 unorm texture
inline float sb61_sample_u8_at(sb61_alu_t alu, SB61_DEV const sb61_u8 *t, int w, int h, Sb61Fix fx, Sb61Fix fy, bool mt) {
    const sb61_u32 q = sb61_unorm_q(sb61_u8_px(t, w, h, fx.i0, fy.i0), sb61_u8_px(t, w, h, fx.i0 + 1, fy.i0),
                                    sb61_u8_px(t, w, h, fx.i0, fy.i0 + 1), sb61_u8_px(t, w, h, fx.i0 + 1, fy.i0 + 1), fx.k, fy.k, 8);
#ifdef SB61_FAST_TEX
    (void)alu;
    (void)mt;
    return sb61_fast_divc((float)q, 65280.0f, 1.0f / 65280.0f);   // q / (256 * 255)
#else
    if (mt) return sb61_mt_f32(alu, SB61_MT_UNORM8, q);
    return sb61_alu_f32(alu, SB61_H_UNORM8, q);
#endif
}
inline float sb61_sample_u8(sb61_alu_t alu, SB61_DEV const sb61_u8 *t, int w, int h, float u, float v, bool mt = false) {
    return sb61_sample_u8_at(alu, t, w, h, sb61_fixcoord(u, w), sb61_fixcoord(v, h), mt);
}
// the texel i / 255 of an R8 texture as the shader reads it (the correctly rounded quotient: 0 of 256 differ from the ALU
// table U8TOF)
inline float sb61_u8_tof(int i) {
    const float x = (float)i, inv = 1.0f / 255.0f, q = x * inv;
    return sb61_fma(sb61_fma(-q, 255.0f, x), inv, q);
}
// the 10 x 2 RGBA32F noise LUT
inline void sb61_sample_lut_at(SB61_DEV const float *lut, Sb61Fix fx, float v, SB61_THREAD float *out) {
    const Sb61Fix fy = sb61_fixcoord(v, 2);
    const int x0 = sb61_clampi(fx.i0, 0, 9), x1 = sb61_clampi(fx.i0 + 1, 0, 9);
    const int y0 = sb61_clampi(fy.i0, 0, 1), y1 = sb61_clampi(fy.i0 + 1, 0, 1);
    const int W0 = (256 - fx.k) * (256 - fy.k), W1 = fx.k * (256 - fy.k), W2 = (256 - fx.k) * fy.k, W3 = fx.k * fy.k;
    bool ovf = false;
    for (int c = 0; c < 4; ++c)
        out[c] = sb61_f32_bilerp(lut[(y0 * 10 + x0) * 4 + c], lut[(y0 * 10 + x1) * 4 + c], lut[(y1 * 10 + x0) * 4 + c],
                                 lut[(y1 * 10 + x1) * 4 + c], W0, W1, W2, W3, ovf);
}
inline void sb61_sample_lut(SB61_DEV const float *lut, float u, float v, SB61_THREAD float *out) {
    sb61_sample_lut_at(lut, sb61_fixcoord(u, 10), v, out);
}
// the LUT's samples of one row at every sub-texel position: position q = i0 256 + k of [-256, 10 256) at q + 256; both
// ends are flat
#define SB61_LT_N 2816
inline int sb61_lt_index(float u) {
    const Sb61Fix fx = sb61_fixcoord(u, 10);
    return sb61_clampi(fx.i0 * 256 + fx.k + 256, 0, SB61_LT_N - 1);
}
// nearest texel of an fp16 plane texture held in band rows [r0, r0 + n) (stride halfs per texel, channel c)
inline float sb61_band_nearest(SB61_DEV const sb61_u16 *t, int w, int h, int r0, int n, int stride, int c, float u, float v) {
    const int x = sb61_nearest_index(u, w), y = sb61_nearest_index(v, h);
    const int yb = sb61_clampi(y - r0, 0, n - 1);
    return sb61_h2f((sb61_u32)t[((sb61_i64)yb * w + x) * stride + c]);
}

// ------------------------------------------------------------------ small helpers
inline float sb61_mixf(float a, float b, float t) {
    const float p = (b - a) * t;   // its own statement: never fused with the sum
    return a + p;
}
inline float sb61_clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
// fp16 export of a colour (round toward zero)
inline sb61_u32 sb61_h(float f) { return sb61_f2h(f, true); }

// ------------------------------------------------------------------ packed RAW10 texture (R8, nearest)
inline sb61_u32 sb61_pk_at(SB61_DEV const sb61_u8 *pk, int WB, int H, int x, int y) {
    return (sb61_u32)pk[(sb61_i64)sb61_clampi(y, 0, H - 1) * WB + sb61_clampi(x, 0, WB - 1)];
}
// textureGather at the texel corner (cx, cy): x=(cx-1,cy) y=(cx,cy) z=(cx,cy-1) w=(cx-1,cy-1)
inline void sb61_pk_gather(SB61_DEV const sb61_u8 *pk, int WB, int H, int cx, int cy, SB61_THREAD sb61_u32 *o) {
    o[0] = sb61_pk_at(pk, WB, H, cx - 1, cy);
    o[1] = sb61_pk_at(pk, WB, H, cx, cy);
    o[2] = sb61_pk_at(pk, WB, H, cx, cy - 1);
    o[3] = sb61_pk_at(pk, WB, H, cx - 1, cy - 1);
}
// texel corner of a gather at u: the texture unit's sub-texel position; corner gathers land on fraction 1/2
inline int sb61_gcorner(float u, int n) { return sb61_fixcoord(u, n).i0 + 1; }

// GetThreeBayerQuad (guide): the three 2x2 quads at pixel_pos - 2, pixel_pos, pixel_pos + 2; each (TL, TR, BL, BR)
inline void sb61_three_quads(SB61_DEV const sb61_u8 *pk, int WB, int H, float posx, float posy, float ts0, float ts1, int cox,
                             int coy, float rs2, float rs3, SB61_THREAD sb61_u32 *q /* [3][4] */) {
    const float ppx = sb61_mad(sb61_floor(posx * ts0 / 2.0f), 2.0f, (float)cox);
    const float ppy = sb61_mad(sb61_floor(posy * ts1 / 2.0f), 2.0f, (float)coy);
    const float spx = (sb61_floor(ppx / 4.0f) * 5.0f) * rs2, spy = (ppy + 1.0f) * rs3;
    const int type = ((int)(ppx + 1.5f)) % 4;
    sb61_u32 r1[4], r2[4], r3[4], r4[4], r5[4];
    const int cy = sb61_gcorner(spy, H);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(spx, WB), cy, r1);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(2.0f, rs2, spx), WB), cy, r2);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(4.0f, rs2, spx), WB), cy, r3);
    sb61_u32 v1[4], v2[4], v3[4];
    v1[0] = (r1[2] << 2) + (r3[2] & 3u); v1[2] = (r1[1] << 2) + (r3[1] & 3u);
    v1[1] = (r2[3] << 2) + ((r3[2] >> 2) & 3u); v1[3] = (r2[0] << 2) + ((r3[1] >> 2) & 3u);
    v2[0] = (r2[2] << 2) + ((r3[2] >> 4) & 3u); v2[2] = (r2[1] << 2) + ((r3[1] >> 4) & 3u);
    v2[1] = (r3[3] << 2) + ((r3[2] >> 6) & 3u); v2[3] = (r3[0] << 2) + ((r3[1] >> 6) & 3u);
    const float sp1x = sb61_mad(type < 2 ? -2.0f : 6.0f, rs2, spx);
    sb61_pk_gather(pk, WB, H, sb61_gcorner(sp1x, WB), cy, r4);
    if (type < 2) for (int k = 0; k < 4; ++k) r5[k] = r1[k];
    else sb61_pk_gather(pk, WB, H, sb61_gcorner(sb61_mad(4.0f, rs2, sp1x), WB), cy, r5);
    const int sh = 6 - 2 * type;
    const sb61_u32 lx = r5[3] >> sh, ly = r5[0] >> sh;
    v3[0] = (r4[3] << 2) + (lx & 3u); v3[2] = (r4[0] << 2) + (ly & 3u);
    v3[1] = (r4[2] << 2) + ((lx >> 2) & 3u); v3[3] = (r4[1] << 2) + ((ly >> 2) & 3u);
    for (int k = 0; k < 4; ++k) {
        q[0 * 4 + k] = type < 2 ? v3[k] : v1[k];
        q[1 * 4 + k] = type < 2 ? v1[k] : v2[k];
        q[2 * 4 + k] = type < 2 ? v2[k] : v3[k];
    }
}

// bytes at .. at + 9 of a packed frame as little-endian words (the last one's upper half is not valid)
inline void sb61_pk_words(SB61_DEV const sb61_u8 *pk, int at, SB61_THREAD sb61_u32 &w0, SB61_THREAD sb61_u32 &w1, SB61_THREAD sb61_u32 &w2) {
#if defined(__METAL_VERSION__) && !defined(SB61_SHIM)
    // aligned 32-bit reads (on a GPU ten single bytes cost more); the fourth only where the bytes reach into it
    device const uint *p = (device const uint *)pk + (at >> 2);
    const uint k = ((uint)at & 3u) * 8u, a = p[0], b = p[1], c = p[2], d = k == 24u ? p[3] : 0u;
    w0 = k == 0u ? a : (a >> k) | (b << (32u - k));
    w1 = k == 0u ? b : (b >> k) | (c << (32u - k));
    w2 = k == 0u ? c : (c >> k) | (d << (32u - k));
#else
    SB61_DEV const sb61_u8 *g = pk + at;
    w0 = (sb61_u32)g[0] | ((sb61_u32)g[1] << 8) | ((sb61_u32)g[2] << 16) | ((sb61_u32)g[3] << 24);
    w1 = (sb61_u32)g[4] | ((sb61_u32)g[5] << 8) | ((sb61_u32)g[6] << 16) | ((sb61_u32)g[7] << 24);
    w2 = (sb61_u32)g[8] | ((sb61_u32)g[9] << 8);
#endif
}

// the same three quads and those of the rows above and below, q[row][quad][4], read directly: away from the frame's edges the
// shader's gathers give exactly the packed pixels (px, py): the middle quad's first pixel, px even; false: use the gathers
inline bool sb61_nine_quads(SB61_DEV const sb61_u8 *pk, int WB, int H, int px, int py, SB61_THREAD sb61_u32 *q /* [3][3][4] */) {
    const int x0 = px - 2, y0 = py - 2;
    if ((x0 & 1) != 0 || x0 < 8 || (x0 >> 2) * 5 + 20 > WB || y0 < 2 || y0 + 8 > H) return false;
    const bool o = (x0 & 3) != 0;                        // the six pixels lie in two packed groups, from pixel 0 or 2
    int at = (x0 >> 2) * 5 + (y0 - 1) * WB;              // (a packed frame has far fewer than 2^31 bytes)
#define SB61_QROW(t) \
    { \
        at += WB; \
        sb61_u32 w0, w1, w2;   /* the bytes 0 .. 3, 4 .. 7, 8 .. 11 of the two groups (10, 11: not used) */ \
        sb61_pk_words(pk, at, w0, w1, w2); \
        const sb61_u32 lo = ((w1 & 255u) | (w2 & 0xff00u)) >> (o ? 4 : 0);   /* group 2's low bits start at bit 8 */ \
        const sb61_u32 b2 = (w0 >> 16) & 255u, b3 = w0 >> 24, b5 = (w1 >> 8) & 255u, b6 = (w1 >> 16) & 255u; \
        q[t] = ((o ? b2 : w0 & 255u) << 2) | (lo & 3u); \
        q[t + 1] = ((o ? b3 : (w0 >> 8) & 255u) << 2) | ((lo >> 2) & 3u); \
        q[t + 4] = ((o ? b5 : b2) << 2) | ((lo >> 4) & 3u); \
        q[t + 5] = ((o ? b6 : b3) << 2) | ((lo >> 6) & 3u); \
        q[t + 8] = ((o ? w1 >> 24 : b5) << 2) | ((lo >> 8) & 3u); \
        q[t + 9] = ((o ? w2 & 255u : b6) << 2) | ((lo >> 10) & 3u); \
    }
    SB61_QROW(0) SB61_QROW(2) SB61_QROW(12) SB61_QROW(14) SB61_QROW(24) SB61_QROW(26)
#undef SB61_QROW
    return true;
}

// Get3x3FromPacked10 (merge): m[i * 3 + j] = raw pixel (px + i - 1, py + j - 1) as the shader reconstructs it
inline void sb61_get3x3(SB61_DEV const sb61_u8 *pk, int WB, int H, int px, int py, float fs2, float fs3, SB61_THREAD float *m) {
    const int type = px % 4;
    const int ppx = px / 4 * 5 + px % 4;
    float p1x = (float)ppx + (type == 0 ? -1.0f : 0.0f), p1y = (float)py;
    float p2x = p1x + 2.0f, p2y = p1y;
    float p3x = (float)((px + 1) / 4 * 5 + 4), p3y = (float)py;
    for (int row = 0; row < 2; ++row) {
        sb61_u32 a[4], b[4], c[4];
        sb61_pk_gather(pk, WB, H, sb61_gcorner(p1x * fs2, WB), sb61_gcorner(p1y * fs3, H), a);
        sb61_pk_gather(pk, WB, H, sb61_gcorner(p2x * fs2, WB), sb61_gcorner(p2y * fs3, H), b);
        if (type == 2) for (int k = 0; k < 4; ++k) c[k] = b[k];
        else sb61_pk_gather(pk, WB, H, sb61_gcorner(p3x * fs2, WB), sb61_gcorner(p3y * fs3, H), c);
        const int nrow = row == 0 ? 2 : 1;
        for (int rr = 0; rr < nrow; ++rr) {
            int iw, iz;
            if (row == 0) { iw = rr == 0 ? 3 : 0; iz = rr == 0 ? 2 : 1; }
            else { iw = 0; iz = 1; }
            const sb61_u32 A_w = a[iw], A_z = a[iz], B_w = b[iw], B_z = b[iz], C_z = c[iz];
            sb61_u32 m0, m1, m2;
            m0 = (A_w << 2) + (type == 0 ? (A_z >> 6) & 3u : (type == 3 ? (B_w >> 4) & 3u : (C_z >> (2 * type - 2)) & 3u));
            m1 = type == 0 ? (B_w << 2) + (C_z & 3u) : (type == 3 ? (A_z << 2) + ((B_w >> 6) & 3u) : (A_z << 2) + ((C_z >> (2 * type)) & 3u));
            m2 = type == 0 ? (B_z << 2) + ((C_z >> 2) & 3u) : (type == 3 ? (B_z << 2) + (C_z & 3u) : (B_w << 2) + ((C_z >> (2 * type + 2)) & 3u));
            const int j = row == 0 ? rr : 2;
            m[0 * 3 + j] = (float)m0; m[1 * 3 + j] = (float)m1; m[2 * 3 + j] = (float)m2;
        }
        p1y += 1.0f; p2y += 1.0f; p3y += 1.0f;
    }
}

// ------------------------------------------------------------------ guide pass
// the guide's black-corrected, white-balanced raw value and its square root, for the 1024 raw values of each of the four
// colour sites: table[(site * 1024 + raw) * 2 + {0, 1}] (filled per frame by the engine)
#define SB61_QT_FLOATS 8192
inline void sb61_raw_sqrt(sb61_alu_t alu, float raw, float gain, float blt, SB61_THREAD float &lin, SB61_THREAD float &root) {
    lin = sb61_max(0.0f, sb61_mad(raw, gain, blt));
    root = sb61_g_sqrt(alu, lin);
}
// the kernel covariance's functions: with the mask tables bound (the fast path) the hardware's, as in the fast merge
inline float sb61_c_sqrt(sb61_alu_t alu, bool mt, float x) { return mt ? sb61_sqrt_estimate(x) : sb61_g_sqrt(alu, x); }
inline float sb61_c_rsq(sb61_alu_t alu, bool mt, float x) { return mt ? 1.0f / sb61_sqrt_estimate(x) : sb61_g_rsq(alu, x); }
inline float sb61_c_div(sb61_alu_t alu, bool mt, float a, float b) { return mt ? a / b : sb61_g_div(alu, a, b); }
// one quad (v0 .. v3: TL, TR, BL, BR) of the guide's 3 x 3, weight w
inline void sb61_guide_tap(sb61_alu_t alu, SB61_THREAD const Sb61GuideP &P, SB61_DEV const float *lut, bool cov_only, sb61_u32 v0, sb61_u32 v1,
                           sb61_u32 v2, sb61_u32 v3, float w, SB61_THREAD float &sum, SB61_THREAD float *avg, SB61_THREAD float *m0,
                           SB61_THREAD float *m1, SB61_THREAD float &gd) {
    const sb61_u32 raw0 = P.rggb != 0 ? v0 : v3, raw3 = P.rggb != 0 ? v3 : v0;   // BGGR: .wyzx
    float lin0, lin3, s0, s1, s2, s3;
#if !defined(SB61_MASKS_ONLY)   // (the mask kernels always have the table)
    if (P.qt <= 0) {
        float l;
        sb61_raw_sqrt(alu, (float)raw0, P.gains[0], P.blt[0], lin0, s0);
        sb61_raw_sqrt(alu, (float)v1, P.gains[1], P.blt[1], l, s1);
        sb61_raw_sqrt(alu, (float)v2, P.gains[2], P.blt[2], l, s2);
        sb61_raw_sqrt(alu, (float)raw3, P.gains[3], P.blt[3], lin3, s3);
    } else
#endif
    {
        const sb61_u32 at = (sb61_u32)P.qt;
#if defined(SB61_MASKS_ONLY)   // (the table's linear values are these, in the same arithmetic)
        lin0 = sb61_max(0.0f, sb61_mad((float)raw0, P.gains[0], P.blt[0]));
        lin3 = sb61_max(0.0f, sb61_mad((float)raw3, P.gains[3], P.blt[3]));
#else
        lin0 = lut[at + raw0 * 2u];
        lin3 = lut[at + (3072u + raw3) * 2u];
#endif
        s0 = lut[at + raw0 * 2u + 1u];
        s1 = lut[at + (1024u + v1) * 2u + 1u];
        s2 = lut[at + (2048u + v2) * 2u + 1u];
        s3 = lut[at + (3072u + raw3) * 2u + 1u];
    }
    const float rgb0 = s0, rgb1 = s1 + s2, rgb2 = s3;
    const float t0 = rgb0 * 0.25f, t1 = rgb1 * 0.25f, t2 = rgb2 * 0.25f;
    sum = (t0 + t1) + t2;
    avg[0] = sb61_mad(rgb0, w, avg[0]);
    avg[1] = sb61_mad(rgb1, w, avg[1]);
    avg[2] = sb61_mad(rgb2, w, avg[2]);
    if (!cov_only) {
        m0[0] = m0[0] + rgb0; m0[1] = m0[1] + rgb1; m0[2] = m0[2] + rgb2;
        m1[0] = m1[0] + lin0;                  // sqrt(v) * sqrt(v) folded to v (single-site channels)
        m1[1] = sb61_mad(rgb1, rgb1, m1[1]);
        m1[2] = m1[2] + lin3;
    }
    gd = sb61_mad(sb61_fabs(s1 - s2), w, gd);
}
// o0: guide RGBA (modes 0, 1); o1: kernel covariance (modes 1, 2)
// (gx, gy): the pixel, tcx, tcy: its texture coordinate
inline void sb61_guide_pixel(sb61_alu_t alu, Sb61GuideP P, SB61_DEV const sb61_u8 *pk, SB61_DEV const float *lut, int gx, int gy, float tcx,
                             float tcy, SB61_THREAD float *o0, SB61_THREAD float *o1) {
    const bool cov_only = P.mode == 2;
    float m1[3] = {0.0f, 0.0f, 0.0f}, m0[3] = {0.0f, 0.0f, 0.0f}, avg[3] = {0.0f, 0.0f, 0.0f};
    float sums[9];
    float gd = 0.0f;
    sb61_u32 q9[36];
    const bool direct = sb61_nine_quads(pk, P.WB, P.H, 2 * gx + P.co0, 2 * gy + P.co1, q9);
    if (!direct) {
        sb61_three_quads(pk, P.WB, P.H, tcx, sb61_mad(-2.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9);
        sb61_three_quads(pk, P.WB, P.H, tcx, sb61_mad(0.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9 + 12);
        sb61_three_quads(pk, P.WB, P.H, tcx, sb61_mad(2.0f, P.ts[3], tcy), P.ts[0], P.ts[1], P.co0, P.co1, P.fpbis[2], P.fpbis[3], q9 + 24);
    }
    // the nine quads in raster order, written out: a loop over q9 keeps it in the GPU's stack memory (measured on a Radeon)
#define SB61_GTAP(n, w) sb61_guide_tap(alu, P, lut, cov_only, q9[4 * n], q9[4 * n + 1], q9[4 * n + 2], q9[4 * n + 3], w, sums[n], avg, m0, m1, gd);
    SB61_GTAP(0, 0.0625f) SB61_GTAP(1, 0.125f) SB61_GTAP(2, 0.0625f)
    SB61_GTAP(3, 0.125f) SB61_GTAP(4, 0.25f) SB61_GTAP(5, 0.125f)
    SB61_GTAP(6, 0.0625f) SB61_GTAP(7, 0.125f) SB61_GTAP(8, 0.0625f)
#undef SB61_GTAP
    float mean[3];
    {
        const float a0 = avg[0] * 0.25f, a1 = avg[1] * 0.25f, a2 = avg[2] * 0.25f;
        mean[0] = (a0 + a1) + a2;
        const float b0 = avg[0] * -0.25f, b2 = avg[2] * -0.25f;
        mean[1] = (b0 + a1) + b2;
        const float c0 = avg[0] * 0.5f, c2 = avg[2] * -0.5f;
        mean[2] = c0 + c2;
    }
    if (!cov_only) {
        const float n9 = SB61_K_1_9;
        float v[3];
        for (int c = 0; c < 3; ++c) {
            m0[c] = m0[c] * n9;
            m1[c] = m1[c] * n9;
            const float sq = m0[c] * m0[c];
            v[c] = m1[c] - sq;
        }
        const float dv = ((v[0] + v[1]) + v[2]) * n9;
        float sd = SB61_MT(P.mt) ? sb61_mt_sqrt11(alu, sb61_max(dv, 0.0f)) : sb61_g_sqrt(alu, sb61_max(dv, 0.0f));
        sd = sb61_max(sd, gd);
        const float impact = sb61_min(P.gcp0 * gd, 1.0f);
        const float ml0 = 0.5f * avg[1];
        o0[0] = sb61_mixf(mean[0], ml0, impact);
        o0[1] = sb61_mixf(mean[1], 0.0f, impact);
        o0[2] = sb61_mixf(mean[2], 0.0f, impact);
        o0[3] = sd;
    }
    if (P.mode == 0) return;   // the base frame's first guide pass writes the guide only
    float np[4];
    sb61_sample_lut(lut, sb61_mad(mean[0], P.nsb[0], P.nsb[2]), sb61_mad(1.0f, P.nsb[1], P.nsb[3]), np);
    gd = gd * sb61_c_div(alu, SB61_MT(P.mt), gd, gd + np[0]);
    float dxx = 0.0f, dyy = 0.0f, dxy = 0.0f;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            const float dx = sums[(y + 1) * 3 + (x + 1)] - sums[y * 3 + x];
            const float dy = sums[y * 3 + (x + 1)] - sums[(y + 1) * 3 + x];
            dxx = sb61_mad(dx, dx, dxx);
            dyy = sb61_mad(dy, dy, dyy);
            dxy = sb61_mad(dx, dy, dxy);
        }
    const float cv0 = dxx / 8.0f, cv1 = dyy / 8.0f, cv2 = dxy / 8.0f;
    const float c0 = 0.5f * (cv0 + cv1), c1 = 0.5f * (cv1 - cv0);
    const float sxx = c0 + cv2, syy = c0 - cv2, sxy = c1;
    const float trace = sxx + syy, diff = sxx - syy;
    const float sqd = sb61_c_sqrt(alu, SB61_MT(P.mt), sb61_max(sb61_mad(diff, diff, (4.0f * sxy) * sxy), 0.0f));
    float e1 = (trace + sqd) * 0.5f;
    const float e2 = (trace - sqd) * 0.5f;
    float ev10 = 1.0f, ev11 = 0.0f, ev20 = 0.0f, ev21 = 1.0f;
    const bool general = sb61_fabs(sxy) > 0.0001f;
    if (general) {
        const float a = sxy, b = e1 - sxx;
        const float inv = sb61_c_rsq(alu, SB61_MT(P.mt), sb61_mad(b, b, a * a));
        const float sg = sxy > 0.0f ? 1.0f : (sxy < 0.0f ? -1.0f : 0.0f);
        ev10 = (a * inv) * -sg;
        ev11 = (b * inv) * -sg;
        ev20 = -ev11;
        ev21 = ev10;
    } else if (sxx < syy) {
        ev10 = 0.0f; ev11 = 1.0f; ev20 = 1.0f; ev21 = 0.0f;
    }
    const float sv1 = sb61_c_sqrt(alu, SB61_MT(P.mt), e1), sv2 = sb61_c_sqrt(alu, SB61_MT(P.mt), sb61_max(e2, 0.0f));
    e1 = e1 * sb61_c_div(alu, SB61_MT(P.mt), e1, e1 + np[1]);
    const float sv1d = sb61_c_sqrt(alu, SB61_MT(P.mt), e1);
    const float coh = sb61_c_div(alu, SB61_MT(P.mt), sv1 - sv2, (sv1 + sv2) + SB61_K_1EM6);
    const float strength = sv1d;
    const float dom = sb61_max(strength, gd) - P.cov1[2];
    const float blur = sb61_clampf(sb61_mad(-dom, P.cov2[1], 1.0f), 0.0f, 1.0f);
    const float base = P.cov1[3], shr = P.cov1[0], str = P.cov1[1], bls = P.cov2[0];
    const float aniso = sb61_mixf(base, shr, sb61_min(coh, strength * 5.0f));
    const float s1 = sb61_mixf(aniso, bls, blur);
    const float s2 = sb61_mixf(sb61_mixf(base, str, coh), bls, blur);
    const float l1 = s1 * s1, l2 = s2 * s2;
    // transpose(R) * diag(l1, l2) * R as the reference GPU compiler evaluates it
    o1[0] = sb61_fma(ev11 * l2, ev11, (ev10 * l1) * ev10);
    o1[1] = sb61_fma(ev21 * l2, ev21, (ev20 * l1) * ev20);
    if (general) o1[2] = ev10 * sb61_fma(ev11, l2, -(ev11 * l1));
    else {
        const float a = (ev20 * l1) * ev10, b = (ev21 * l2) * ev11;
        o1[2] = a + b;
    }
}

// ------------------------------------------------------------------ rejection: 1 - weight
// SampleBicubic along one axis (coordinate u, size n, its inverse rn): the two weights and the two tap positions
inline void sb61_bicubic_axis(sb61_alu_t alu, bool mt, float u, float n, float rn, SB61_THREAD float *o) {
    const float x = sb61_mad(u, n, 0.5f);
    const float iuv = sb61_floor(x);
    const float f = x - iuv;
    const float s6 = SB61_K_1_6;
    const float w0 = s6 * sb61_mad(f, sb61_mad(f, -f + 3.0f, -3.0f), 1.0f);
    const float w1 = s6 * sb61_mad(f * f, sb61_mad(3.0f, f, -6.0f), 4.0f);
    const float w2 = s6 * sb61_mad(f, sb61_mad(f, sb61_mad(-3.0f, f, 3.0f), 3.0f), 1.0f);
    const float w3 = s6 * ((f * f) * f);
    o[0] = w0 + w1;
    o[1] = w2 + w3;
#ifndef SB61_FAST
    if (mt) {
        // the quotients only move the positions iuv + h, which keep far fewer bits: where the hardware's division, 2^-21 of
        // itself down and up (its error and the reference's together stay below that), gives one position, it is the exact
        // one; else the table
        const float q0 = w1 / o[0], q1 = w3 / o[1], dn = 1.0f - 4.76837158203125e-7f, up = 1.0f + 4.76837158203125e-7f;
        const float a0 = -1.0f + q0 * dn, b0 = -1.0f + q0 * up, a1 = 1.0f + q1 * dn, b1 = 1.0f + q1 * up;
        float s0 = iuv + a0, s1 = iuv + a1;
        const float t0 = iuv + b0, t1 = iuv + b1;
        if (!(s0 == t0 && s1 == t1)) {
            const float r0 = w1 * sb61_mt_rcp(alu, o[0]), r1 = w3 * sb61_mt_rcp(alu, o[1]);
            const float h0 = -1.0f + r0, h1 = 1.0f + r1;
            s0 = iuv + h0;
            s1 = iuv + h1;
        }
        o[2] = (s0 - 0.5f) * rn;
        o[3] = (s1 - 0.5f) * rn;
        return;
    }
#endif
    const float r0 = sb61_g_div(alu, w1, o[0]);
    const float r1 = sb61_g_div(alu, w3, o[1]);
    const float h0 = -1.0f + r0;
    const float h1 = 1.0f + r1;
    o[2] = ((iuv + h0) - 0.5f) * rn;
    o[3] = ((iuv + h1) - 0.5f) * rn;
}
// SampleBicubic of an RGBA16F guide from its two axes: 4 bilinear taps; keeps the y weights and the two row sums for the
// rejection
inline void sb61_bicubic(SB61_DEV const sb61_u16 *t, int w, int h, SB61_THREAD const float *ax, SB61_THREAD const float *ay,
                         SB61_THREAD float *out, SB61_THREAD float &gy0, SB61_THREAD float &gy1, SB61_THREAD float *top,
                         SB61_THREAD float *bot, bool line) {
    gy0 = ay[0];
    gy1 = ay[1];
#ifndef SB61_FAST_TEX
    // the columns and rows of the four samples (a neighbour of weight 0: the texel itself), as elements of t
    const Sb61Fix X0 = sb61_fixcoord(ax[2], w), X1 = sb61_fixcoord(ax[3], w), Y0 = sb61_fixcoord(ay[2], h), Y1 = sb61_fixcoord(ay[3], h);
    const int xa = sb61_clampi(X0.i0, 0, w - 1) * 4, xb = X0.k != 0 ? sb61_clampi(X0.i0 + 1, 0, w - 1) * 4 : xa;
    const int xc = sb61_clampi(X1.i0, 0, w - 1) * 4, xd = X1.k != 0 ? sb61_clampi(X1.i0 + 1, 0, w - 1) * 4 : xc;
    const int w4 = w * 4;
    const int ya = sb61_clampi(Y0.i0, 0, h - 1) * w4, yb = Y0.k != 0 ? sb61_clampi(Y0.i0 + 1, 0, h - 1) * w4 : ya;
    const int yc = sb61_clampi(Y1.i0, 0, h - 1) * w4, yd = Y1.k != 0 ? sb61_clampi(Y1.i0 + 1, 0, h - 1) * w4 : yc;
    Sb61V4 v0, v1, v2, v3;
    if (line && (X0.k == 0 || X1.k == 0) && (Y0.k == 0 || Y1.k == 0)) {
        // the reference's own samples: in each direction one of the two positions lies on a texel (tx, ty), which one depends
        // on the rounding of the coordinate; the other between two (fa, fb; ga, gb)
        const bool sx = X1.k != 0, sy = Y1.k != 0;   // the first position is the one on a texel
        const int tx = sx ? xa : xc, fa = sx ? xc : xa, fb = sx ? xd : xb, kx = sx ? X1.k : X0.k;
        const int ty = sy ? ya : yc, ga = sy ? yc : ya, gb = sy ? yd : yb, ky = sy ? Y1.k : Y0.k;
        const Sb61V4 ff = sb61_sample4(t, ga + fa, ga + fb, gb + fa, gb + fb, kx, ky);
        const Sb61V4 tf = sb61_sample4_line(t, ga + tx, gb + tx, ky), ft = sb61_sample4_line(t, ty + fa, ty + fb, kx), tt = sb61_texel4(t, ty + tx);
#define SB61_PICK(m) \
        { \
            const float f0 = sx ? tf.m : ff.m, f1 = sx ? ff.m : tf.m, t0 = sx ? tt.m : ft.m, t1 = sx ? ft.m : tt.m; \
            v0.m = sy ? t0 : f0; v1.m = sy ? t1 : f1; v2.m = sy ? f0 : t0; v3.m = sy ? f1 : t1; \
        }
        SB61_PICK(x) SB61_PICK(y) SB61_PICK(z) SB61_PICK(w)
#undef SB61_PICK
    } else {
        v0 = sb61_sample4(t, ya + xa, ya + xb, yb + xa, yb + xb, X0.k, Y0.k);
        v1 = sb61_sample4(t, ya + xc, ya + xd, yb + xc, yb + xd, X1.k, Y0.k);
        v2 = sb61_sample4(t, yc + xa, yc + xb, yd + xa, yd + xb, X0.k, Y1.k);
        v3 = sb61_sample4(t, yc + xc, yc + xd, yd + xc, yd + xd, X1.k, Y1.k);
    }
#define SB61_BC(k, m) \
    top[k] = sb61_mad(ax[0], v0.m, ax[1] * v1.m); \
    bot[k] = sb61_mad(ax[0], v2.m, ax[1] * v3.m); \
    out[k] = sb61_mad(ay[0], top[k], ay[1] * bot[k]);
    SB61_BC(0, x) SB61_BC(1, y) SB61_BC(2, z) SB61_BC(3, w)
#undef SB61_BC
#else
    const float g0[2] = {ax[0], ay[0]}, g1[2] = {ax[1], ay[1]}, p00[2] = {ax[2], ay[2]}, p11[2] = {ax[3], ay[3]};
    float s0[4], s1[4], s2[4], s3[4];
    sb61_sample_hn(t, w, h, 4, 4, p00[0], p00[1], s0, line);
    sb61_sample_hn(t, w, h, 4, 4, p11[0], p00[1], s1, line);
    sb61_sample_hn(t, w, h, 4, 4, p00[0], p11[1], s2, line);
    sb61_sample_hn(t, w, h, 4, 4, p11[0], p11[1], s3, line);
    for (int k = 0; k < 4; ++k) {
        const float tp = sb61_mad(g0[0], s0[k], g1[0] * s1[k]);
        const float bt = sb61_mad(g0[0], s2[k], g1[0] * s3[k]);
        top[k] = tp;
        bot[k] = bt;
        out[k] = sb61_mad(g0[1], tp, g1[1] * bt);
    }
#endif
}

// the frame's flow (texture units) at the normalised coordinate (tcx, tcy): the texel the flow_scale_offset lookup
// selects; lfv = its local flow variation. Rigid Flow (rg[0] = the tile stride > 0; 0 = the reference's translation): the
// texel's 4th channel is s = sin(theta) of the tile's rotation about its centre, (stride i + rg[1], stride j + rg[2]) in
// guide px. At r px from that centre the tile moves by d + (R - I) r, with
// 1 - cos(theta) = s^2 / 2 + s^4 / 8 (|theta| <= 0.42: within 0.005 px over a tile).
inline void sb61_flow_at(SB61_DEV const sb61_u16 *flow, float tcx, float tcy, SB61_THREAD const float *fso, int tw, int th,
                         int GW, int GH, SB61_THREAD const float *rg, SB61_THREAD float &f0, SB61_THREAD float &f1,
                         SB61_THREAD float &lfv) {
    const int fx = sb61_nearest_index(sb61_mad(tcx, fso[0], fso[2]), tw);
    const int fy = sb61_nearest_index(sb61_mad(tcy, fso[1], fso[3]), th);
    const int fi = (fy * tw + fx) * 4;
    f0 = sb61_h2f((sb61_u32)flow[fi]);
    f1 = sb61_h2f((sb61_u32)flow[fi + 1]);
    lfv = sb61_h2f((sb61_u32)flow[fi + 2]);
    if (rg[0] > 0.0f) {
        const float s = sb61_h2f((sb61_u32)flow[fi + 3]), e8 = 0.125f * s * s;
        const float c1 = s * s * (0.5f + e8);
        const float px = tcx * (float)GW, py = tcy * (float)GH;
        const float rx = px - sb61_mad(rg[0], (float)fx, rg[1]);
        const float ry = py - sb61_mad(rg[0], (float)fy, rg[2]);
        const float ax = c1 * rx, ay = s * ry, bx = s * rx, by = c1 * ry;
        f0 = f0 - (ax + ay) / (float)GW;
        f1 = f1 + (bx - by) / (float)GH;
    }
}

// tx, ty: the column's and the row's texture coordinate, followed (P.ax = 1) by the axis values of the reference sample
// there, axx, axy (sb61_bicubic_axis: the same for every frame)
// the R8 value the pass stores
inline sb61_u32 sb61_reject_pixel(sb61_alu_t alu, Sb61RejectP P, SB61_DEV const sb61_u16 *bg, SB61_DEV const sb61_u16 *ag,
                               SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *unb, SB61_DEV const float *lut, float tcx, float tcy,
                               SB61_DEV const float *axx, SB61_DEV const float *axy) {
    float fl0, fl1, lfv;
    sb61_flow_at(flow, tcx, tcy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, fl0, fl1, lfv);
    const float wu = tcx + fl0, wv = tcy + fl1;
    float unblocker = sb61_sample_u8(alu, unb, P.uw, P.uh, tcx * P.unb_scale[0], tcy * P.unb_scale[1], SB61_MT(P.mt));
    bool prior = false;
    if (lfv < P.unb_thr) unblocker = 0.0f;
    if (lfv > P.motion_thr) prior = true;
    float R[4], C[4], topR[4], botR[4], topC[4], botC[4], gy0R, gy1R, gy0C, gy1C;
    float ax[4], ay[4];
#if defined(SB61_MASKS_ONLY)   // (the mask kernels always have the prepared values: no other code, no stack memory for it)
    const bool prepared = true;
#else
    const bool prepared = P.ax != 0;
#endif
    if (prepared) {
        for (int i = 0; i < 4; ++i) { ax[i] = axx[i]; ay[i] = axy[i]; }
    } else {
        sb61_bicubic_axis(alu, SB61_MT(P.mt), tcx, P.ts[0], P.ts[2], ax);
        sb61_bicubic_axis(alu, SB61_MT(P.mt), tcy, P.ts[1], P.ts[3], ay);
    }
    sb61_bicubic(bg, P.GW, P.GH, ax, ay, R, gy0R, gy1R, topR, botR, true);
    sb61_bicubic_axis(alu, SB61_MT(P.mt), wu, P.ts[0], P.ts[2], ax);
    sb61_bicubic_axis(alu, SB61_MT(P.mt), wv, P.ts[1], P.ts[3], ay);
    sb61_bicubic(ag, P.GW, P.GH, ax, ay, C, gy0C, gy1C, topC, botC, false);
    float np[4];
    if (prepared) {
        const int at = P.lt + 4 * sb61_lt_index(sb61_mad(R[0], P.nsb[0], P.nsb[2]));
        for (int i = 0; i < 4; ++i) np[i] = lut[at + i];
    } else {
        sb61_sample_lut(lut, sb61_mad(R[0], P.nsb[0], P.nsb[2]), sb61_mad(0.0f, P.nsb[1], P.nsb[3]), np);
    }
    float sd = sb61_min(R[3], C[3]);
    const float min_sd = np[3];
    float boost = 1.0f;
    if (sd > P.boost_thr * min_sd && prior) boost = P.boost;
    sd = sb61_max(sd, min_sd);
    float q2[3], qn[3], d2[3];
    for (int c = 0; c < 3; ++c) {
        const float n2 = np[c] * 2.0f;
        float d;
        if (c == 0) d = C[0] - R[0];
        else {   // (C - g1y * bot_R) - g0y * top_R
            const float b = gy1R * botR[c];
            const float t = gy0R * topR[c];
            d = (C[c] - b) - t;
        }
        const float q = d * d;
        q2[c] = q;
        qn[c] = q + n2;
    }
#ifndef SB61_FAST
    if (SB61_MT(P.mt)) {
        // the unblocker's mask value; the pass stores the larger one (1 - min(1 - unblocker, w) falls as either rises)
        const sb61_u32 ub = sb61_to_unorm8(1.0f - (1.0f - unblocker));
        const float s2 = sd * sd, scale = P.rp[0] * boost;
        // with the hardware's own divisions the exponent is off by less than 2^-20 of itself: where the mask value is the
        // same at both ends of twice that range, it is the exact one
        for (int c = 0; c < 3; ++c) d2[c] = q2[c] * (q2[c] / qn[c]);
        const float a = (((d2[0] + d2[1]) + d2[2]) / s2) * scale;
        if (P.rp[1] == 0.0f && a >= 0.0f && a < 1.0e30f) {
            const float da = a * 1.9073486328125e-6f;   // 2^-19
            const int n = sb61_mt_expval(alu, -a);
            const bool lo = n == 255 || -(a + da) > sb61_mt_f32(alu, SB61_MT_EXP, (sb61_u32)n + 1u);
            const bool hi = n == 0 || -(a - da) <= sb61_mt_f32(alu, SB61_MT_EXP, (sb61_u32)n);
            if (lo && hi) return (sb61_u32)n > ub ? (sb61_u32)n : ub;
        }
        for (int c = 0; c < 3; ++c) d2[c] = q2[c] * (q2[c] * sb61_mt_rcp(alu, qn[c]));
        float dist = (d2[0] + d2[1]) + d2[2];
        dist = (dist * sb61_mt_rcp(alu, s2)) * scale;
        const float x = sb61_min(-dist + P.rp[1], 0.0f);
        const sb61_u32 n = x != x ? 0u : (sb61_u32)sb61_mt_expval(alu, x);   // (NaN: the unblocker alone)
        return n > ub ? n : ub;
    }
#endif
    for (int c = 0; c < 3; ++c) d2[c] = q2[c] * sb61_g_div(alu, q2[c], qn[c]);
    float dist = (d2[0] + d2[1]) + d2[2];
    dist = sb61_g_div(alu, dist, sd * sd);
    dist = dist * (P.rp[0] * boost);
    const float w = sb61_g_exp2(alu, sb61_min(-dist + P.rp[1], 0.0f));
    const float weight = sb61_min(1.0f - unblocker, w);
    return sb61_to_unorm8(1.0f - weight);
}

// ------------------------------------------------------------------ dilate
inline float sb61_dilate_pixel(sb61_alu_t alu, Sb61DilateP P, SB61_DEV const sb61_u8 *rej, float tcx, float tcy) {
    (void)alu;
    float r = 0.0f, g[4];
    // textureGather at -1.5, 0.5, 1.5 texels from the centre, each way: the first of its two columns / rows
    const float off[3] = {-1.5f, 0.5f, 1.5f};
    int cx[3], cy[3];
    for (int i = 0; i < 3; ++i) {
        cx[i] = sb61_fixcoord(sb61_mad(off[i], P.ts[2], tcx), P.GW).i0;
        cy[i] = sb61_fixcoord(sb61_mad(off[i], P.ts[3], tcy), P.GH).i0;
    }
// (x0, y1), (x1, y1), (x1, y0), (x0, y0)
#define SB61_G(ix, iy) \
    g[0] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix], cy[iy] + 1)); \
    g[1] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix] + 1, cy[iy] + 1)); \
    g[2] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix] + 1, cy[iy])); \
    g[3] = sb61_u8_tof(sb61_u8_px(rej, P.GW, P.GH, cx[ix], cy[iy]))
#define SB61_DOT4 (((g[0] + g[1]) + g[2]) + g[3])
    SB61_G(0, 0); r += SB61_DOT4;
    SB61_G(1, 0); r += SB61_DOT4;
    SB61_G(2, 0); r += g[2]; r += g[1];
    SB61_G(0, 1); r += SB61_DOT4;
    SB61_G(1, 1); r += SB61_DOT4;
    SB61_G(2, 1); r += g[2]; r += g[1];
    SB61_G(0, 2); r += g[0]; r += g[1];
    SB61_G(1, 2); r += g[0]; r += g[1];
    SB61_G(2, 2); r += g[1];
#undef SB61_G
#undef SB61_DOT4
    r = r * SB61_K_1_3;
    return 1.0f - r;
}

// ------------------------------------------------------------------ accumulated weights (+= dilated / weight scale)
inline sb61_u32 sb61_accum_pixel(sb61_alu_t alu, Sb61AccumP P, SB61_DEV const sb61_u8 *dil, float tcx, float tcy, sb61_u32 a) {
    const float s = sb61_sample_u8(alu, dil, P.GW, P.GH, tcx, tcy, SB61_MT(P.mt));
    const float src = s / P.aws;
    return sb61_accum_rule(alu, SB61_MT(P.mt), a, sb61_f2h(src, true));
}

// ------------------------------------------------------------------ merge
inline float sb61_kernel_weight(sb61_alu_t alu, int i, int j, float subx, float suby, float cx, float cy, float cz) {
    const float ox = subx + (float)(i - 1), oy = suby + (float)(j - 1);
    const float a = (ox * ox) * cx, b = (oy * oy) * cy;
    const float c = ((2.0f * cz) * ox) * oy;
    const float kd = (a + b) + c;
    return sb61_g_exp2(alu, -0.5f * kd) + SB61_K_5EM5;
}
inline float sb61_zoom_tc(float t) { return (t - 0.5f) + 0.5f; }

// one frame's contribution at viewport coordinate (tcx, tcy): colour + weights (frame weight applied).
// base: the base-frame variant (zero flow, no rejection, kernel blurring by the accumulated weights)
inline void sb61_merge_contrib(sb61_alu_t alu, Sb61MergeP P, SB61_DEV const sb61_u8 *pk, SB61_DEV const sb61_u16 *cov,
                               SB61_DEV const sb61_u8 *dil, SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *accw,
                               float tcx, float tcy, SB61_THREAD float *col, SB61_THREAD float *wts) {
    const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
    float fw = 1.0f;
    float su = zx, sv = zy;
    if (!P.base) {
        fw = sb61_sample_u8(alu, dil, P.GW, P.GH, zx, zy);
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, f0, f1, lfv);
        su = zx + f0;
        sv = zy + f1;
        const bool outside = sb61_fabs(su - 0.5f) > 0.5f || sb61_fabs(sv - 0.5f) > 0.5f;
        fw *= outside ? 0.0f : 1.0f;
#ifdef SB61_FAST
        if (fw == 0.0f) {   // rejected / outside: no contribution (the exact path adds the same zeros through the blend)
            col[0] = col[1] = col[2] = 0.0f;
            wts[0] = wts[1] = wts[2] = 0.0f;
            return;
        }
#endif
    } else {
        su = zx + 0.0f;
        sv = zy + 0.0f;
    }
    su = sb61_max(su, P.fbp[0]);
    sv = sb61_max(sv, P.fbp[1]);
    su = sb61_min(su, P.fbp[2]);
    sv = sb61_min(sv, P.fbp[3]);
    float cv[3];
    sb61_sample_hn(cov, P.GW, P.GH, 3, 3, su, sv, cv);
    if (P.base) {
        const float a = sb61_sample_u8(alu, accw, P.GW, P.GH, zx, zy);
        const float wsf = a * P.aws;
        if (wsf < P.kbp[0]) { cv[0] *= P.kbp[1]; cv[1] *= P.kbp[1]; cv[2] *= P.kbp[1]; }
    }
    const float csx = su * P.ts[0], csy = sv * P.ts[1];
    const int px = (int)csx + P.co0, py = (int)csy + P.co1;
    const float subx = (sb61_floor(csx) + 0.5f) - csx, suby = (sb61_floor(csy) + 0.5f) - csy;
    float m[9];
    sb61_get3x3(pk, P.WB, P.H, px, py, P.fpbis[2], P.fpbis[3], m);
    float w[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[i * 3 + j] = sb61_kernel_weight(alu, i, j, subx, suby, cv[0], cv[1], cv[2]);
    int type = 2 * (py & 1) + (px & 1);
    if (P.rggb) type = 3 - type;
    // gains_reorder: type 0 rbga, 1 brag, 2 garb, 3 agbr; intensities_rggb: type 0 rbga, 1 garb, 2 brag, 3 agbr
    int gro[4], iro[4];
    if (type == 0) { gro[0] = 0; gro[1] = 2; gro[2] = 1; gro[3] = 3; iro[0] = 0; iro[1] = 2; iro[2] = 1; iro[3] = 3; }
    else if (type == 1) { gro[0] = 2; gro[1] = 0; gro[2] = 3; gro[3] = 1; iro[0] = 1; iro[1] = 3; iro[2] = 0; iro[3] = 2; }
    else if (type == 2) { gro[0] = 1; gro[1] = 3; gro[2] = 0; gro[3] = 2; iro[0] = 2; iro[1] = 0; iro[2] = 3; iro[3] = 1; }
    else { gro[0] = 3; gro[1] = 1; gro[2] = 2; gro[3] = 0; iro[0] = 3; iro[1] = 1; iro[2] = 2; iro[3] = 0; }
    const float gr0 = P.gains[gro[0]], gr1 = P.gains[gro[1]], gr2 = P.gains[gro[2]], gr3 = P.gains[gro[3]];
    const float br0 = P.blt[gro[0]], br1 = P.blt[gro[1]], br2 = P.blt[gro[2]], br3 = P.blt[gro[3]];
    const float wc0 = w[0 * 3 + 0], wc1 = w[0 * 3 + 2], wc2 = w[2 * 3 + 0], wc3 = w[2 * 3 + 2];
    const float wud0 = w[1 * 3 + 0], wud1 = w[1 * 3 + 2];
    const float wlr0 = w[0 * 3 + 1], wlr1 = w[2 * 3 + 1];
    float I[4], Wr[4];
    {
        const float a0 = sb61_mad(m[0 * 3 + 0], gr0, br0), a1 = sb61_mad(m[0 * 3 + 2], gr0, br0);
        const float a2 = sb61_mad(m[2 * 3 + 0], gr0, br0), a3 = sb61_mad(m[2 * 3 + 2], gr0, br0);
        I[0] = sb61_fma(a3, wc3, sb61_fma(a2, wc2, sb61_fma(a1, wc1, a0 * wc0)));
        const float b0 = sb61_mad(m[1 * 3 + 0], gr1, br1), b1 = sb61_mad(m[1 * 3 + 2], gr1, br1);
        { const float p = b0 * wud0, q = b1 * wud1; I[1] = p + q; }
        const float c0 = sb61_mad(m[0 * 3 + 1], gr2, br2), c1 = sb61_mad(m[2 * 3 + 1], gr2, br2);
        { const float p = c0 * wlr0, q = c1 * wlr1; I[2] = p + q; }
        I[3] = sb61_mad(m[1 * 3 + 1], gr3, br3) * w[1 * 3 + 1];
        Wr[0] = ((wc0 + wc1) + wc2) + wc3;
        Wr[1] = wud0 + wud1;
        Wr[2] = wlr0 + wlr1;
        Wr[3] = w[1 * 3 + 1];
    }
    const float Is0 = I[iro[0]], Is1 = I[iro[1]], Is2 = I[iro[2]], Is3 = I[iro[3]];
    const float Ws0 = Wr[iro[0]], Ws1 = Wr[iro[1]], Ws2 = Wr[iro[2]], Ws3 = Wr[iro[3]];
    col[0] = Is0 * fw;
    col[1] = (Is1 + Is2) * fw;
    col[2] = Is3 * fw;
    wts[0] = Ws0 * fw;
    wts[1] = (Ws1 + Ws2) * fw;
    wts[2] = Ws3 * fw;
}

// fp16 additive blend (ONE, ONE): source and result toward zero
inline sb61_u32 sb61_blend_add16(sb61_u32 dst, float src) {
    const float s = sb61_h2f(sb61_f2h(src, true));
    return sb61_f2h(sb61_h2f(dst) + s, true);
}
// fp16 blend (SRC_ALPHA, SRC_COLOR) of the base merge: src.r * src.a + dst * src.r with an fp16 (toward zero) source.
// Exact (reference GPU, measured): exact products, the smaller one truncated toward zero at the larger one's fp32 ulp,
// exact sum, fp32 toward zero, fp16 toward zero. Double precision: CPU (exact path) only.
inline sb61_u32 sb61_blend_alpha_color16(float sr, float sa, sb61_u32 dst_bits) {
    const float dst = sb61_h2f(dst_bits);
#if defined(__METAL_VERSION__) || defined(SB61_FAST)
    return sb61_f2h(sr * sa + dst * sr, true);
#else
    const double p = (double)sr * sa, q = (double)dst * sr;
    const double big = std::fabs(p) >= std::fabs(q) ? p : q, sm = std::fabs(p) >= std::fabs(q) ? q : p;
    double r = big;
    if (big != 0.0) {
        const double u = std::ldexp(1.0, std::ilogb(big) - 23);
        r = big + std::trunc(sm / u) * u;
    }
    float f = (float)r;   // toward zero
    if (std::fabs((double)f) > std::fabs(r)) f = std::nextafter(f, 0.0f);
    return sb61_f2h(f, true);
#endif
}

// ------------------------------------------------------------------ bilateral denoise / final
inline void sb61_to_yuv(SB61_THREAD float *c) {
    const float r = c[0], g = c[1], b = c[2];
    c[0] = sb61_fma(0.0721923f, b, sb61_fma(0.7151688f, g, 0.2126390f * r));
    c[1] = sb61_fma(0.0721923f, b, sb61_fma(0.7151688f, g, -0.7873610f * r));
    c[2] = sb61_fma(-0.9278077f, b, sb61_fma(0.7151688f, g, 0.2126390f * r));
}
inline void sb61_from_yuv(SB61_THREAD float *c) {
    const float y = c[0], u = c[1], v = c[2];
    c[0] = sb61_fma(0.0f, v, sb61_fma(-1.0f, u, 1.0f * y));
    c[1] = sb61_fma(0.100944f, v, sb61_fma(0.297327f, u, 1.0f * y));
    c[2] = sb61_fma(-1.0f, v, sb61_fma(0.0f, u, 1.0f * y));
}
inline float sb61_smoothstep_q(float x) {   // smoothstep(0.25, 0.5, x): (x - 0.25) / 0.25 is exact as * 4
    const float t = sb61_clampf((x - 0.25f) * 4.0f, 0.0f, 1.0f);
    return (t * t) * (3.0f - 2.0f * t);
}
inline float sb61_weyl_hash(int cx, int cy) {
    const sb61_i32 x = (sb61_i32)((sb61_u32)0x3504f333u * (sb61_u32)cx * (sb61_u32)cx + (sb61_u32)cy);
    const sb61_i32 y = (sb61_i32)((sb61_u32)0xf1bbcdcbu * (sb61_u32)cy * (sb61_u32)cy + (sb61_u32)cx);
    const sb61_i32 p = (sb61_i32)((sb61_u32)x * (sb61_u32)y);
    return (float)p * SB61_K_2EM32;
}
// in: the three planes (3 halfs per texel) of target rows [ri0, ri0 + ri_n); out: 3 floats (pre export), or for the
// final pass the three merged u16 values in outv
inline void sb61_denoise_pixel(sb61_alu_t alu, Sb61DenoiseP P, SB61_DEV const sb61_u16 *in, SB61_DEV const sb61_u8 *accw, float tcx,
                               float tcy, SB61_THREAD float *out, SB61_THREAD sb61_u32 *outv) {
    const float tx = sb61_mad(tcx, P.its[0], P.ito[0]), ty = sb61_mad(tcy, P.its[1], P.ito[1]);
    const float minx = sb61_max(tx + -1.0f * P.dil[0], P.fb[0]), miny = sb61_max(ty + -1.0f * P.dil[1], P.fb[1]);
    const float maxx = sb61_min(tx + 1.0f * P.dil[0], P.fb[2]), maxy = sb61_min(ty + 1.0f * P.dil[1], P.fb[3]);
    const float X[3] = {minx, tx, maxx}, Y[3] = {miny, ty, maxy};
    float s[27];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < 3; ++c)
                s[(j * 3 + i) * 3 + c] = sb61_band_nearest(in, P.TWs, P.THs, P.ri0, P.ri_n, 3, c, X[i], Y[j]);
    if (P.dil[2] == 0.0f)
        for (int k = 0; k < 9; ++k) sb61_to_yuv(&s[k * 3]);
    const float col0 = s[4 * 3 + 0], col1 = s[4 * 3 + 1], col2 = s[4 * 3 + 2];
    float key = col0;
    float nmv;
    {
        const float a = P.ynm[0] * sb61_fabs(col0), b = P.ynm[1] * sb61_fabs(col1), c = P.ynm[2] * sb61_fabs(col2);
        nmv = ((a + b) + c) + P.ynm[3];
    }
    float bsig = nmv;
    const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
    const float a = sb61_sample_u8(alu, accw, P.GW, P.GH, zx, zy);
    const float nmf = sb61_mad(a, P.wts, P.wtb);
    const float blurry = sb61_clampf(1.25f - nmf * 0.25f, 0.0f, 1.0f);
    bsig = bsig * P.denoise;
    const float pw = blurry * (P.dil[2] == 0.0f ? 1.0f : 0.0f);
    const float pk = ((((s[0 * 3] + s[2 * 3]) + s[4 * 3]) + s[6 * 3]) + s[8 * 3]) * SB61_K_1_5;
    key = sb61_mixf(key, pk, pw);
    float inv = sb61_g_rcp(alu, bsig);
    inv = inv * nmf;
    inv = inv * SB61_K_HLN2;
    const float invo = P.osm * inv;
    float ac[4] = {col0 * 0.25f, col1 * 0.25f, col2 * 0.25f, 0.25f};
    float aw[4] = {ac[0], ac[1], ac[2], ac[3]};
    const int XY[8] = {-1, -1, 0, -1, 1, -1, 1, 0};
    const float WT[3] = {0.25f, 0.5f, 0.25f};
    for (int t = 0; t < 4; ++t) {
        const int x = XY[2 * t], y = XY[2 * t + 1];
        const int ip = ((y + 1) * 3 + x + 1) * 3, io = ((-y + 1) * 3 - x + 1) * 3;
        const float diff = (s[ip] + s[io]) * 0.5f - key;
        const float dsq = diff * diff;
        const float ww = WT[x + 1] * WT[y + 1];
        const float w1 = ww * sb61_g_exp2(alu, -dsq * inv);
        const float w2 = ww * sb61_g_exp2(alu, -dsq * invo);
        for (int c = 0; c < 3; ++c) {
            const float sum = s[ip + c] + s[io + c];
            ac[c] = ac[c] + sum * w1;
            aw[c] = aw[c] + sum * w2;
        }
        ac[3] = ac[3] + 2.0f * w1;
        aw[3] = aw[3] + 2.0f * w2;
    }
    float dn[3], dw[3];
    for (int c = 0; c < 3; ++c) {
        dn[c] = sb61_g_div(alu, ac[c], ac[3]);
        dw[c] = sb61_g_div(alu, aw[c], aw[3]);
    }
    const float ow = (1.0f - sb61_smoothstep_q(ac[3])) * blurry;
    for (int c = 0; c < 3; ++c) dn[c] = sb61_mixf(dn[c], dw[c], ow);
    {
        const float p = dn[0] * (1.0f - P.lrf), q = col0 * P.lrf;
        dn[0] = p + q;
    }
    if (P.dil[2] == 2.0f) {
        const float nm = (sb61_g_sqrt(alu, sb61_g_div(alu, nmv, nmf)) * P.grain) * blurry;
        const float un = sb61_weyl_hash((int)(tcx * P.ts[0]), (int)(tcy * P.ts[1]));
        dn[0] = dn[0] + un * nm;
        sb61_from_yuv(dn);
    }
    if (!P.final_out) {
        out[0] = dn[0]; out[1] = dn[1]; out[2] = dn[2];
        return;
    }
    const float wsc = P.white - P.black;
    float den[3] = {0.0f, 0.0f, 0.0f};
    if (!(dn[0] != dn[0] || dn[1] != dn[1] || dn[2] != dn[2]))
        for (int c = 0; c < 3; ++c) den[c] = sb61_min(sb61_max(sb61_mad(dn[c], wsc, P.black), 1.0f), P.white);
    for (int c = 0; c < 3; ++c) outv[c] = (sb61_u32)(den[c] + 0.5f);   // UintBitsToHalfFloat(v): the stored bits are v
}
