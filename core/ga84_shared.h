// ga84_shared.h - per-pixel / per-tile pieces of the "SABRE replica alignment" (Config::ga84_align_enabled): our own
// clean-room reimplementation of the burst alignment of Google Camera 8.4.167 (the FuzeFrame GCam 8.4 replica's
// core/gcam84/sabre/cpu/gcam84_align.cpp, split into independent per-pixel / per-tile functions).
//
// One text for the CPU (core/ga84_align.cpp loops over it) and Metal (the ga84_* kernels in HHSRKernels.metal), so the
// PC build runs exactly the arithmetic the GPU runs. The CPU build reproduces the replica's aligner bit for bit
// (-ffp-contract=off, real fused multiply-add where GA_FMA is written); the GPU follows the same operations.
//
// Images: int16 planes with an absolute origin (ga_geom). A tile field is three float planes (dx, dy, cost) over a
// tile-index box, stored plane after plane. Coordinates are those of the replica: gray pixel = one Bayer quad.
#pragma once

#if defined(__METAL_VERSION__)
#define GA_C device const
#define GA_T thread
#define GA_FN inline
#define GA_FMA(a, b, c) fma((a), (b), (c))
#define GA_RINT(v) rint(v)
#define GA_FLOOR(v) floor(v)
#define GA_FABS(v) fabs(v)
#define GA_FMIN(a, b) min((a), (b))
#define GA_FMAX(a, b) max((a), (b))
typedef short ga_s16;
typedef uint ga_u32;
typedef long ga_s64;
typedef ulong ga_u64;
#define GA_DIV(a, b) ga_div_rn((a), (b))
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define GA_C const
#define GA_T
#define GA_FN static inline
#define GA_FMA(a, b, c) std::fma((a), (b), (c))
#define GA_RINT(v) std::nearbyint(v)
#define GA_FLOOR(v) std::floor(v)
#define GA_FABS(v) std::fabs(v)
#define GA_FMIN(a, b) ((b) < (a) ? (b) : (a))
#define GA_FMAX(a, b) ((a) < (b) ? (b) : (a))
typedef int16_t ga_s16;
typedef uint32_t ga_u32;
typedef int64_t ga_s64;
typedef uint64_t ga_u64;
#define GA_DIV(a, b) ((a) / (b))
#endif

// absolute origin + size of an int16 plane, or the tile-index box of a field
struct ga_geom {
    int x0, y0, w, h;
};

// raw -> gray (one gray pixel per Bayer quad). The input is this app's normalised Bayer plane
// ((sensor + 1e-4 - black_c) / (white - black_c) * wb_c / wb_G, exposure-matched); the sensor value is rebuilt per site
// and rounded, then GCam's quad sum, [1 2 1] x [1 2 1] filter, scale and black offset follow.
struct ga_gray_p {
    int raw_w, raw_h;     // Bayer plane, origin 0
    float inv_wb[4];      // per site (2 * row + col): 1 / (wb_c / wb_G)
    float span[4];        // white - black_c
    float black[4];       // black_c (sensor units)
    float c, k;           // scale / 64, fma(black_sum * scale, -0.25, 0.5)
    ga_geom out;          // gray ROI (absolute quad coordinates)
    int qx0, qy0;         // absolute quad coordinate of the plane's quad (0, 0) (the replica's RawFrame x0 / 2, y0 / 2)
};

// one pyramid step (2x tent [2 4 2], input clamped)
struct ga_down_p {
    ga_geom in, out;
};

// per-tile stages; base and alt planes share the geometry g of their level
struct ga_tile_p {
    ga_geom g;            // level plane
    ga_geom init;         // incoming field (L1: read clamped)
    int box[4];           // tile box (min x, min y, max x, max y), inclusive
    int T;                // tile size == stride
    int radius;           // L1 search radius
    int np;               // tiles in the box (products / LK field plane size)
    int pad;
};

// candidate upsampling ("UpsampleAlignment")
struct ga_up_p {
    ga_geom g;            // level plane (base and alt)
    ga_geom coarse;       // coarse field box
    int box[4];           // output tile box
    int rate, bdx, bdy, stride, T, pad0;
    float ext_x, ext_y, scale, bias;
};

GA_FN int ga_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// a / b correctly rounded (IEEE round to nearest even) from the operands' bits with 64-bit integers, for the GPU, whose
// float division is not guaranteed to be correctly rounded. Normal finite operands and results (all the aligner divides);
// anything else falls back to the native division. The CPU build divides natively (IEEE), see GA_DIV.
GA_FN float ga_div_rn(float a, float b) {
#if defined(__METAL_VERSION__)
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
#else
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
#endif
    const int ea = (int)((ua >> 23) & 255u), eb = (int)((ub >> 23) & 255u);
    if (ea == 0 || ea == 255 || eb == 0 || eb == 255) return a / b;
    const ga_u64 ma = (ga_u64)((ua & 0x7fffffu) | 0x800000u), mb = (ga_u64)((ub & 0x7fffffu) | 0x800000u);
    const ga_u64 num = ma << 26;            // [2^49, 2^50)
    const ga_u64 q = num / mb;              // (2^25, 2^27)
    const bool rem = (num - q * mb) != 0;
    ga_u64 keep;
    int round_bit, biased;
    bool sticky;
    if (q >= ((ga_u64)1 << 26)) {           // ma >= mb: 27 bits, value 1.x * 2^(ea - eb)
        keep = q >> 3;
        round_bit = (int)((q >> 2) & 1);
        sticky = rem || (q & 3) != 0;
        biased = ea - eb + 127;
    } else {                                // 26 bits, value 1.x * 2^(ea - eb - 1)
        keep = q >> 2;
        round_bit = (int)((q >> 1) & 1);
        sticky = rem || (q & 1) != 0;
        biased = ea - eb + 126;
    }
    if (round_bit != 0 && (sticky || (keep & 1) != 0)) keep++;
    if (keep == ((ga_u64)1 << 24)) { keep >>= 1; biased++; }
    if (biased <= 0 || biased >= 255) return a / b;   // subnormal / overflow: never in the aligner
    const ga_u32 bits = ((ua ^ ub) & 0x80000000u) | ((ga_u32)biased << 23) | ((ga_u32)keep & 0x7fffffu);
#if defined(__METAL_VERSION__)
    return as_type<float>(bits);
#else
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
#endif
}
GA_FN int ga_sat16(int v) { return ga_clampi(v, -32768, 32767); }
GA_FN int ga_iabs(int v) { return v < 0 ? -v : v; }

// clamped read of an int16 plane at absolute (x, y)
GA_FN int ga_px(GA_C ga_s16 *p, ga_geom g, int x, int y) {
    x = ga_clampi(x, g.x0, g.x0 + g.w - 1);
    y = ga_clampi(y, g.y0, g.y0 + g.h - 1);
    return (int)p[(y - g.y0) * g.w + (x - g.x0)];
}
// clamped read of field plane c at tile (tx, ty)
GA_FN float ga_fpx(GA_C float *f, ga_geom b, int c, int tx, int ty) {
    tx = ga_clampi(tx, b.x0, b.x0 + b.w - 1);
    ty = ga_clampi(ty, b.y0, b.y0 + b.h - 1);
    return f[c * b.w * b.h + (ty - b.y0) * b.w + (tx - b.x0)];
}

// ---------------------------------------------------------------- raw -> gray
GA_FN int ga_dn(GA_C float *raw, ga_gray_p P, int x, int y) {
    const int s = ((y & 1) << 1) | (x & 1);
    const float v = raw[y * P.raw_w + x];
    float d = GA_RINT((v * P.inv_wb[s]) * P.span[s] + P.black[s]);
    d = GA_FMIN(GA_FMAX(d, 0.0f), 65535.0f);
    return (int)d;
}
GA_FN int ga_quad(GA_C float *raw, ga_gray_p P, int qx, int qy) {
    qx = ga_clampi(qx, 0, P.raw_w / 2 - 1);
    qy = ga_clampi(qy, 0, P.raw_h / 2 - 1);
    const int x = 2 * qx, y = 2 * qy;
    return ga_dn(raw, P, x, y) + ga_dn(raw, P, x + 1, y) + ga_dn(raw, P, x, y + 1) + ga_dn(raw, P, x + 1, y + 1);
}
GA_FN ga_s16 ga_gray_px(GA_C float *raw, ga_gray_p P, int qx, int qy) {
    int s = 0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const int w = (a == 0 ? 2 : 1) * (b == 0 ? 2 : 1);
            s += w * ga_quad(raw, P, qx + b - P.qx0, qy + a - P.qy0);
        }
    float v = GA_FMA((float)s, P.c, P.k);
    v = GA_FMIN(GA_FMAX(v, -16383.0f), 16383.0f);
    return (ga_s16)(int)v;   // truncation toward zero
}

// ---------------------------------------------------------------- pyramid step: output pixel at absolute (X, Y)
GA_FN ga_s16 ga_down_px(GA_C ga_s16 *in, ga_geom g, int X, int Y) {
    int s = 0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const int w = (a == 0 ? 4 : 2) * (b == 0 ? 4 : 2);
            s += w * ga_px(in, g, 2 * X + b, 2 * Y + a);
        }
    return (ga_s16)((s + 32) >> 6);
}

// ---------------------------------------------------------------- base structure tensor of tile (tx, ty)
// 5 values: XX/D, YY/D, XY/D, XI/(D/2), YI/(D/2), D = 4 T^2; the replica's summation order (4 row slots x 4 lanes)
GA_FN void ga_products_tile(GA_C ga_s16 *b, ga_geom g, int T, int tx, int ty, GA_T float *out5) {
    float acc[5][4][4];
    for (int k = 0; k < 5; ++k)
        for (int s = 0; s < 4; ++s)
            for (int l = 0; l < 4; ++l) acc[k][s][l] = 0.0f;
    const int ox = T * tx, oy = T * ty;
    for (int r = 0; r < T; ++r) {
        const int y = oy + r, s = r & 3;
        for (int c = 0; c < T; ++c) {
            const int x = ox + c, l = c & 3;
            const int I = ga_px(b, g, x, y);
            const int gx = ga_sat16(ga_px(b, g, x + 1, y) - ga_px(b, g, x - 1, y));
            const int gy = ga_sat16(ga_px(b, g, x, y + 1) - ga_px(b, g, x, y - 1));
            acc[0][s][l] = acc[0][s][l] + (float)(gx * gx);
            acc[1][s][l] = acc[1][s][l] + (float)(gy * gy);
            acc[2][s][l] = acc[2][s][l] + (float)(gx * gy);
            acc[3][s][l] = GA_FMA((float)I, (float)gx, acc[3][s][l]);
            acc[4][s][l] = GA_FMA((float)I, (float)gy, acc[4][s][l]);
        }
    }
    const float i4 = 1.0f / (4.0f * (float)T * (float)T), i2 = 1.0f / (2.0f * (float)T * (float)T);
    for (int k = 0; k < 5; ++k) {
        float v[4];
        for (int l = 0; l < 4; ++l) v[l] = ((acc[k][0][l] + acc[k][1][l]) + acc[k][2][l]) + acc[k][3][l];
        const float h = ((v[0] + v[1]) + v[2]) + v[3];
        out5[k] = h * (k < 3 ? i4 : i2);
    }
}

// ---------------------------------------------------------------- L1 search of tile (tx, ty) around the incoming vector
GA_FN float ga_vertex(bool interior, ga_u32 c0, ga_u32 cm, ga_u32 cp) {
    if (!interior) return 0.0f;
    const float den = (float)(ga_u32)(cm + cp) - ((float)c0 + (float)c0);
    const float hd = den * 0.5f;   // (not `half`: a type name in Metal)
    float v = 0.0f;
    if (GA_FABS(hd) > 1e-6f) v = GA_DIV(hd - (float)(ga_u32)(cp - c0), den);
    return GA_FMAX(GA_FMIN(v, 0.5f), -0.5f);
}
GA_FN void ga_l1_tile(GA_C ga_s16 *base, GA_C ga_s16 *alt, ga_geom g, GA_C float *init, ga_geom gi, int T, int radius,
                      int tx, int ty, GA_T float *o3) {
    const int n = 2 * radius + 1;   // radius <= 3
    ga_u32 cost[49];
    const int ix = (int)GA_RINT(ga_fpx(init, gi, 0, tx, ty));
    const int iy = (int)GA_RINT(ga_fpx(init, gi, 1, tx, ty));
    const int ox = T * tx, oy = T * ty;
    for (int a = 0; a < n; ++a)
        for (int b2 = 0; b2 < n; ++b2) {
            const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
            ga_u32 s = 0;
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < T; ++c)
                    s += (ga_u32)ga_iabs(ga_px(base, g, ox + c, oy + r) - ga_px(alt, g, sx + c, sy + r));
            cost[a * n + b2] = s;
        }
    int best = 0;
    for (int k = 1; k < n * n; ++k)
        if (cost[k] < cost[best]) best = k;
    const int ky = best / n, kx = best % n;
    const ga_u32 c0 = cost[best];
    const float sxp = ga_vertex(kx > 0 && kx < n - 1, c0, kx > 0 ? cost[ky * n + kx - 1] : 0u,
                                kx < n - 1 ? cost[ky * n + kx + 1] : 0u);
    const float syp = ga_vertex(ky > 0 && ky < n - 1, c0, ky > 0 ? cost[(ky - 1) * n + kx] : 0u,
                                ky < n - 1 ? cost[(ky + 1) * n + kx] : 0u);
    o3[0] = sxp + (float)(ix + kx - radius);
    o3[1] = syp + (float)(iy + ky - radius);
    o3[2] = (float)c0 * (1.0f / (float)(T * T));
}

// ---------------------------------------------------------------- one Lucas-Kanade step of tile (tx, ty)
// prod: the base products of the LK box (5 planes of np), ti: the tile's index in the box. (vx, vy) in, updated out.
GA_FN int ga_wq(float w) {
    float v = w * 32768.0f;
    v = GA_FMIN(GA_FMAX(v, -32768.0f), 32767.0f);
    return (int)v;
}
GA_FN void ga_lk_tile(GA_C ga_s16 *base, GA_C ga_s16 *alt, ga_geom g, GA_C float *prod, int np, int ti, int T, int tx,
                      int ty, GA_T float *vxy) {
    const float vx = vxy[0], vy = vxy[1];
    const float flx = GA_FLOOR(vx), fly = GA_FLOOR(vy);
    const float fx = vx - flx, fy = vy - fly;
    const float omx = (flx - vx) + 1.0f, omy = (fly - vy) + 1.0f;
    const int W11 = ga_wq(fx * fy), W10 = ga_wq(fy * omx), W01 = ga_wq(fx * omy), W00 = ga_wq(omx * omy);
    const int ix = (int)GA_FMIN(GA_FMAX(flx, -32768.0f), 32767.0f);
    const int iy = (int)GA_FMIN(GA_FMAX(fly, -32768.0f), 32767.0f);
    const int ox = T * tx, oy = T * ty;
    float ax[4] = {0, 0, 0, 0}, ay[4] = {0, 0, 0, 0}, bx[4] = {0, 0, 0, 0}, by[4] = {0, 0, 0, 0};
    for (int r = 0; r < T; r += 2)
        for (int c4 = 0; c4 < T; c4 += 4)
            for (int l = 0; l < 4; ++l) {
                const int c = c4 + l, x = ox + c;
                for (int odd = 0; odd < 2; ++odd) {
                    const int y = oy + r + odd;
                    // Q15 bilinear warp of the alt sample (the replica's aw[] value, computed where it is used)
                    const int wx = x + ix, wy = y + iy;
                    const ga_s64 s = (ga_s64)ga_px(alt, g, wx, wy) * W00 + (ga_s64)ga_px(alt, g, wx + 1, wy) * W01 +
                                     (ga_s64)ga_px(alt, g, wx, wy + 1) * W10 + (ga_s64)ga_px(alt, g, wx + 1, wy + 1) * W11;
                    const float a = (float)ga_sat16((int)((s + 16384) >> 15));
                    const float gxv = (float)ga_sat16(ga_px(base, g, x + 1, y) - ga_px(base, g, x - 1, y));
                    const float gyv = (float)ga_sat16(ga_px(base, g, x, y + 1) - ga_px(base, g, x, y - 1));
                    if (odd) {
                        bx[l] = GA_FMA(a, gxv, bx[l]);
                        by[l] = GA_FMA(a, gyv, by[l]);
                    } else {
                        ax[l] = GA_FMA(a, gxv, ax[l]);
                        ay[l] = GA_FMA(a, gyv, ay[l]);
                    }
                }
            }
    float sx = 0.0f, sy = 0.0f;
    for (int l = 0; l < 4; ++l) { sx = sx + ax[l]; sy = sy + ay[l]; }
    for (int l = 0; l < 4; ++l) { sx = sx + bx[l]; sy = sy + by[l]; }
    const float D2 = (float)(2 * T * T);
    const float P0 = prod[ti], P1 = prod[np + ti], P2 = prod[2 * np + ti];
    const float P3 = prod[3 * np + ti], P4 = prod[4 * np + ti];
    const float s3 = sx / D2 - P3;
    const float s2 = sy / D2 - P4;
    const float den = GA_FMA(P1, P0, -(P2 * P2)) + 1.0f;
    float dx = GA_DIV(GA_FMA(P2, s2, -(P1 * s3)), den);
    float dy = GA_DIV(GA_FMA(P2, s3, -(P0 * s2)), den);
    dx = GA_FMAX(GA_FMIN(dx, 1.0f), -1.0f);
    dy = GA_FMAX(GA_FMIN(dy, 1.0f), -1.0f);
    vxy[0] = vx + dx;
    vxy[1] = vy + dy;
}

// ---------------------------------------------------------------- candidate upsampling of output tile (fx, fy)
GA_FN float ga_mad(GA_C ga_s16 *base, GA_C ga_s16 *alt, ga_geom g, int bdx, int bdy, int T, int ox, int oy, int lox,
                   int loy, int mxx, int mxy, float vx, float vy) {
    const int ax = ga_clampi(ox + (int)GA_RINT(vx), lox, mxx);
    const int ay = ga_clampi(oy + (int)GA_RINT(vy), loy, mxy);
    ga_u32 s = 0;
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < T; ++c)
            s += (ga_u32)ga_iabs(ga_px(base, g, ox + c - bdx, oy + r - bdy) - ga_px(alt, g, ax + c - bdx, ay + r - bdy));
    return (float)s / (float)(T * T);
}
GA_FN void ga_up_tile(GA_C float *coarse, GA_C ga_s16 *base, GA_C ga_s16 *alt, ga_up_p P, int fx, int fy,
                      GA_T float *o3) {
    const int T = P.T, rate = P.rate;
    const int lox = P.g.x0 + P.bdx, loy = P.g.y0 + P.bdy;
    const int mxx = lox + P.g.w - T - 1, mxy = loy + P.g.h - T - 1;
    const int ox = ga_clampi(P.stride * fx, lox, mxx), oy = ga_clampi(P.stride * fy, loy, mxy);
    const int py = fy / rate, px = fx / rate;   // fy, fx >= 0
    const float cy = (float)(py * rate) + (float)(rate - 1) / 2.0f, cx = (float)(px * rate) + (float)(rate - 1) / 2.0f;
    const int ny = (float)fy < cy ? py - 1 : py + 1;
    const int nxx = (float)fx < cx ? px - 1 : px + 1;
    float bc = 0.0f, bx = 0.0f, by = 0.0f;
    for (int k = 0; k < 3; ++k) {
        const int cxk = k == 1 ? nxx : px, cyk = k == 2 ? ny : py;
        const float vx = P.scale * ga_fpx(coarse, P.coarse, 0, cxk, cyk);
        const float vy = P.scale * ga_fpx(coarse, P.coarse, 1, cxk, cyk);
        const float c = ga_mad(base, alt, P.g, P.bdx, P.bdy, T, ox, oy, lox, loy, mxx, mxy, vx, vy);
        if (k == 0 || c < bc) { bc = c; bx = vx; by = vy; }
    }
    const float ec = ga_mad(base, alt, P.g, P.bdx, P.bdy, T, ox, oy, lox, loy, mxx, mxy, P.ext_x, P.ext_y);
    if (ec < bc / P.bias) { bc = ec * P.bias; bx = P.ext_x; by = P.ext_y; }
    o3[0] = bx;
    o3[1] = by;
    o3[2] = bc;
}
