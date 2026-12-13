// rcam84_align_shared.h - per-pixel / per-tile pieces of RCam 8.4 Alignment (exact) (core/rcam84/align/rcam84_align.h):
// our own clean-room reimplementation of RCam 8.4.167's burst alignment, split into independent per-pixel / per-tile
// functions. The CPU build reproduces the 8.4 replica's aligner bit for bit (-ffp-contract=off, real fused multiply-add
// where A84_FMA is written). The text also compiles as Metal (__METAL_VERSION__) for a GPU backend, which this app does
// not build (RCam runs this stage on the CPU).
//
// Images: int16 planes with an absolute origin (a84_geom). A tile field is three float planes (dx, dy, cost) over a
// tile-index box, stored plane after plane. Coordinates are those of the replica: gray pixel = one Bayer quad.
#pragma once

#if defined(__METAL_VERSION__)
#define A84_C device const
#define A84_T thread
#define A84_FN inline
#define A84_FMA(a, b, c) fma((a), (b), (c))
#define A84_RINT(v) rint(v)
#define A84_FLOOR(v) floor(v)
#define A84_FABS(v) fabs(v)
#define A84_FMIN(a, b) min((a), (b))
#define A84_FMAX(a, b) max((a), (b))
typedef short a84_s16;
typedef uint a84_u32;
typedef long a84_s64;
typedef ulong a84_u64;
#define A84_DIV(a, b) a84_div_rn((a), (b))
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define A84_C const
#define A84_T
#define A84_FN static inline
#define A84_FMA(a, b, c) std::fma((a), (b), (c))
#define A84_RINT(v) std::nearbyint(v)
#define A84_FLOOR(v) std::floor(v)
#define A84_FABS(v) std::fabs(v)
#define A84_FMIN(a, b) ((b) < (a) ? (b) : (a))
#define A84_FMAX(a, b) ((a) < (b) ? (b) : (a))
typedef int16_t a84_s16;
typedef uint32_t a84_u32;
typedef int64_t a84_s64;
typedef uint64_t a84_u64;
#define A84_DIV(a, b) ((a) / (b))
#endif

// absolute origin + size of an int16 plane, or the tile-index box of a field
struct a84_geom {
    int x0, y0, w, h;
};

// raw -> gray (one gray pixel per Bayer quad). The input is a float plane; per site the value is mapped back to sensor
// units ((v * inv_wb) * span + black, then rounded; the aligner passes the sensor values themselves with inv_wb = span = 1,
// black = 0), then RCam's quad sum, [1 2 1] x [1 2 1] filter, scale and black offset follow.
struct a84_gray_p {
    int raw_w, raw_h;     // Bayer plane, origin 0
    float inv_wb[4];      // per site (2 * row + col): 1 / (wb_c / wb_G)
    float span[4];        // white - black_c
    float black[4];       // black_c (sensor units)
    float c, k;           // scale / 64, fma(black_sum * scale, -0.25, 0.5)
    a84_geom out;          // gray ROI (absolute quad coordinates)
    int qx0, qy0;         // absolute quad coordinate of the plane's quad (0, 0) (the replica's RawFrame x0 / 2, y0 / 2)
};

// one pyramid step (2x tent [2 4 2], input clamped)
struct a84_down_p {
    a84_geom in, out;
};

// per-tile stages; base and alt planes share the geometry g of their level
struct a84_tile_p {
    a84_geom g;            // level plane
    a84_geom init;         // incoming field (L1: read clamped)
    int box[4];           // tile box (min x, min y, max x, max y), inclusive
    int T;                // tile size == stride
    int radius;           // L1 search radius
    int np;               // tiles in the box (products / LK field plane size)
    int pad;
};

// candidate upsampling ("UpsampleAlignment")
struct a84_up_p {
    a84_geom g;            // level plane (base and alt)
    a84_geom coarse;       // coarse field box
    int box[4];           // output tile box
    int rate, bdx, bdy, stride, T, pad0;
    float ext_x, ext_y, scale, bias;
};

A84_FN int a84_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// a / b correctly rounded (IEEE round to nearest even) from the operands' bits with 64-bit integers, for the GPU, whose
// float division is not guaranteed to be correctly rounded. Normal finite operands and results (all the aligner divides);
// anything else falls back to the native division. The CPU build divides natively (IEEE), see A84_DIV.
A84_FN float a84_div_rn(float a, float b) {
#if defined(__METAL_VERSION__)
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
#else
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
#endif
    const int ea = (int)((ua >> 23) & 255u), eb = (int)((ub >> 23) & 255u);
    if (ea == 0 || ea == 255 || eb == 0 || eb == 255) return a / b;
    const a84_u64 ma = (a84_u64)((ua & 0x7fffffu) | 0x800000u), mb = (a84_u64)((ub & 0x7fffffu) | 0x800000u);
    const a84_u64 num = ma << 26;            // [2^49, 2^50)
    const a84_u64 q = num / mb;              // (2^25, 2^27)
    const bool rem = (num - q * mb) != 0;
    a84_u64 keep;
    int round_bit, biased;
    bool sticky;
    if (q >= ((a84_u64)1 << 26)) {           // ma >= mb: 27 bits, value 1.x * 2^(ea - eb)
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
    if (keep == ((a84_u64)1 << 24)) { keep >>= 1; biased++; }
    if (biased <= 0 || biased >= 255) return a / b;   // subnormal / overflow: never in the aligner
    const a84_u32 bits = ((ua ^ ub) & 0x80000000u) | ((a84_u32)biased << 23) | ((a84_u32)keep & 0x7fffffu);
#if defined(__METAL_VERSION__)
    return as_type<float>(bits);
#else
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
#endif
}
A84_FN int a84_sat16(int v) { return a84_clampi(v, -32768, 32767); }
A84_FN int a84_iabs(int v) { return v < 0 ? -v : v; }

// clamped read of an int16 plane at absolute (x, y)
A84_FN int a84_px(A84_C a84_s16 *p, a84_geom g, int x, int y) {
    x = a84_clampi(x, g.x0, g.x0 + g.w - 1);
    y = a84_clampi(y, g.y0, g.y0 + g.h - 1);
    return (int)p[(y - g.y0) * g.w + (x - g.x0)];
}
// clamped read of field plane c at tile (tx, ty)
A84_FN float a84_fpx(A84_C float *f, a84_geom b, int c, int tx, int ty) {
    tx = a84_clampi(tx, b.x0, b.x0 + b.w - 1);
    ty = a84_clampi(ty, b.y0, b.y0 + b.h - 1);
    return f[c * b.w * b.h + (ty - b.y0) * b.w + (tx - b.x0)];
}

// ---------------------------------------------------------------- raw -> gray
A84_FN int a84_dn(A84_C float *raw, a84_gray_p P, int x, int y) {
    const int s = ((y & 1) << 1) | (x & 1);
    const float v = raw[y * P.raw_w + x];
    float d = A84_RINT((v * P.inv_wb[s]) * P.span[s] + P.black[s]);
    d = A84_FMIN(A84_FMAX(d, 0.0f), 65535.0f);
    return (int)d;
}
A84_FN int a84_quad(A84_C float *raw, a84_gray_p P, int qx, int qy) {
    qx = a84_clampi(qx, 0, P.raw_w / 2 - 1);
    qy = a84_clampi(qy, 0, P.raw_h / 2 - 1);
    const int x = 2 * qx, y = 2 * qy;
    return a84_dn(raw, P, x, y) + a84_dn(raw, P, x + 1, y) + a84_dn(raw, P, x, y + 1) + a84_dn(raw, P, x + 1, y + 1);
}
A84_FN a84_s16 a84_gray_px(A84_C float *raw, a84_gray_p P, int qx, int qy) {
    int s = 0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const int w = (a == 0 ? 2 : 1) * (b == 0 ? 2 : 1);
            s += w * a84_quad(raw, P, qx + b - P.qx0, qy + a - P.qy0);
        }
    float v = A84_FMA((float)s, P.c, P.k);
    v = A84_FMIN(A84_FMAX(v, -16383.0f), 16383.0f);
    return (a84_s16)(int)v;   // truncation toward zero
}

// ---------------------------------------------------------------- pyramid step: output pixel at absolute (X, Y)
A84_FN a84_s16 a84_down_px(A84_C a84_s16 *in, a84_geom g, int X, int Y) {
    int s = 0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const int w = (a == 0 ? 4 : 2) * (b == 0 ? 4 : 2);
            s += w * a84_px(in, g, 2 * X + b, 2 * Y + a);
        }
    return (a84_s16)((s + 32) >> 6);
}

// ---------------------------------------------------------------- base structure tensor of tile (tx, ty)
// 5 values: XX/D, YY/D, XY/D, XI/(D/2), YI/(D/2), D = 4 T^2; the replica's summation order (4 row slots x 4 lanes)
A84_FN void a84_products_tile(A84_C a84_s16 *b, a84_geom g, int T, int tx, int ty, A84_T float *out5) {
    float acc[5][4][4];
    for (int k = 0; k < 5; ++k)
        for (int s = 0; s < 4; ++s)
            for (int l = 0; l < 4; ++l) acc[k][s][l] = 0.0f;
    const int ox = T * tx, oy = T * ty;
    for (int r = 0; r < T; ++r) {
        const int y = oy + r, s = r & 3;
        for (int c = 0; c < T; ++c) {
            const int x = ox + c, l = c & 3;
            const int I = a84_px(b, g, x, y);
            const int gx = a84_sat16(a84_px(b, g, x + 1, y) - a84_px(b, g, x - 1, y));
            const int gy = a84_sat16(a84_px(b, g, x, y + 1) - a84_px(b, g, x, y - 1));
            acc[0][s][l] = acc[0][s][l] + (float)(gx * gx);
            acc[1][s][l] = acc[1][s][l] + (float)(gy * gy);
            acc[2][s][l] = acc[2][s][l] + (float)(gx * gy);
            acc[3][s][l] = A84_FMA((float)I, (float)gx, acc[3][s][l]);
            acc[4][s][l] = A84_FMA((float)I, (float)gy, acc[4][s][l]);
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
A84_FN float a84_vertex(bool interior, a84_u32 c0, a84_u32 cm, a84_u32 cp) {
    if (!interior) return 0.0f;
    const float den = (float)(a84_u32)(cm + cp) - ((float)c0 + (float)c0);
    const float hd = den * 0.5f;   // (not `half`: a type name in Metal)
    float v = 0.0f;
    if (A84_FABS(hd) > 1e-6f) v = A84_DIV(hd - (float)(a84_u32)(cp - c0), den);
    return A84_FMAX(A84_FMIN(v, 0.5f), -0.5f);
}
A84_FN void a84_l1_tile(A84_C a84_s16 *base, A84_C a84_s16 *alt, a84_geom g, A84_C float *init, a84_geom gi, int T, int radius,
                      int tx, int ty, A84_T float *o3) {
    const int n = 2 * radius + 1;   // radius <= 3
    a84_u32 cost[49];
    const int ix = (int)A84_RINT(a84_fpx(init, gi, 0, tx, ty));
    const int iy = (int)A84_RINT(a84_fpx(init, gi, 1, tx, ty));
    const int ox = T * tx, oy = T * ty;
    for (int a = 0; a < n; ++a)
        for (int b2 = 0; b2 < n; ++b2) {
            const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
            a84_u32 s = 0;
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < T; ++c)
                    s += (a84_u32)a84_iabs(a84_px(base, g, ox + c, oy + r) - a84_px(alt, g, sx + c, sy + r));
            cost[a * n + b2] = s;
        }
    int best = 0;
    for (int k = 1; k < n * n; ++k)
        if (cost[k] < cost[best]) best = k;
    const int ky = best / n, kx = best % n;
    const a84_u32 c0 = cost[best];
    const float sxp = a84_vertex(kx > 0 && kx < n - 1, c0, kx > 0 ? cost[ky * n + kx - 1] : 0u,
                                kx < n - 1 ? cost[ky * n + kx + 1] : 0u);
    const float syp = a84_vertex(ky > 0 && ky < n - 1, c0, ky > 0 ? cost[(ky - 1) * n + kx] : 0u,
                                ky < n - 1 ? cost[(ky + 1) * n + kx] : 0u);
    o3[0] = sxp + (float)(ix + kx - radius);
    o3[1] = syp + (float)(iy + ky - radius);
    o3[2] = (float)c0 * (1.0f / (float)(T * T));
}

// ---------------------------------------------------------------- one Lucas-Kanade step of tile (tx, ty)
// prod: the base products of the LK box (5 planes of np), ti: the tile's index in the box. (vx, vy) in, updated out.
A84_FN int a84_wq(float w) {
    float v = w * 32768.0f;
    v = A84_FMIN(A84_FMAX(v, -32768.0f), 32767.0f);
    return (int)v;
}
A84_FN void a84_lk_tile(A84_C a84_s16 *base, A84_C a84_s16 *alt, a84_geom g, A84_C float *prod, int np, int ti, int T, int tx,
                      int ty, A84_T float *vxy) {
    const float vx = vxy[0], vy = vxy[1];
    const float flx = A84_FLOOR(vx), fly = A84_FLOOR(vy);
    const float fx = vx - flx, fy = vy - fly;
    const float omx = (flx - vx) + 1.0f, omy = (fly - vy) + 1.0f;
    const int W11 = a84_wq(fx * fy), W10 = a84_wq(fy * omx), W01 = a84_wq(fx * omy), W00 = a84_wq(omx * omy);
    const int ix = (int)A84_FMIN(A84_FMAX(flx, -32768.0f), 32767.0f);
    const int iy = (int)A84_FMIN(A84_FMAX(fly, -32768.0f), 32767.0f);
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
                    const a84_s64 s = (a84_s64)a84_px(alt, g, wx, wy) * W00 + (a84_s64)a84_px(alt, g, wx + 1, wy) * W01 +
                                     (a84_s64)a84_px(alt, g, wx, wy + 1) * W10 + (a84_s64)a84_px(alt, g, wx + 1, wy + 1) * W11;
                    const float a = (float)a84_sat16((int)((s + 16384) >> 15));
                    const float gxv = (float)a84_sat16(a84_px(base, g, x + 1, y) - a84_px(base, g, x - 1, y));
                    const float gyv = (float)a84_sat16(a84_px(base, g, x, y + 1) - a84_px(base, g, x, y - 1));
                    if (odd) {
                        bx[l] = A84_FMA(a, gxv, bx[l]);
                        by[l] = A84_FMA(a, gyv, by[l]);
                    } else {
                        ax[l] = A84_FMA(a, gxv, ax[l]);
                        ay[l] = A84_FMA(a, gyv, ay[l]);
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
    const float den = A84_FMA(P1, P0, -(P2 * P2)) + 1.0f;
    float dx = A84_DIV(A84_FMA(P2, s2, -(P1 * s3)), den);
    float dy = A84_DIV(A84_FMA(P2, s3, -(P0 * s2)), den);
    dx = A84_FMAX(A84_FMIN(dx, 1.0f), -1.0f);
    dy = A84_FMAX(A84_FMIN(dy, 1.0f), -1.0f);
    vxy[0] = vx + dx;
    vxy[1] = vy + dy;
}

// ---------------------------------------------------------------- candidate upsampling of output tile (fx, fy)
A84_FN float a84_mad(A84_C a84_s16 *base, A84_C a84_s16 *alt, a84_geom g, int bdx, int bdy, int T, int ox, int oy, int lox,
                   int loy, int mxx, int mxy, float vx, float vy) {
    const int ax = a84_clampi(ox + (int)A84_RINT(vx), lox, mxx);
    const int ay = a84_clampi(oy + (int)A84_RINT(vy), loy, mxy);
    a84_u32 s = 0;
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < T; ++c)
            s += (a84_u32)a84_iabs(a84_px(base, g, ox + c - bdx, oy + r - bdy) - a84_px(alt, g, ax + c - bdx, ay + r - bdy));
    return (float)s / (float)(T * T);
}
A84_FN void a84_up_tile(A84_C float *coarse, A84_C a84_s16 *base, A84_C a84_s16 *alt, a84_up_p P, int fx, int fy,
                      A84_T float *o3) {
    const int T = P.T, rate = P.rate;
    const int lox = P.g.x0 + P.bdx, loy = P.g.y0 + P.bdy;
    const int mxx = lox + P.g.w - T - 1, mxy = loy + P.g.h - T - 1;
    const int ox = a84_clampi(P.stride * fx, lox, mxx), oy = a84_clampi(P.stride * fy, loy, mxy);
    const int py = fy / rate, px = fx / rate;   // fy, fx >= 0
    const float cy = (float)(py * rate) + (float)(rate - 1) / 2.0f, cx = (float)(px * rate) + (float)(rate - 1) / 2.0f;
    const int ny = (float)fy < cy ? py - 1 : py + 1;
    const int nxx = (float)fx < cx ? px - 1 : px + 1;
    float bc = 0.0f, bx = 0.0f, by = 0.0f;
    for (int k = 0; k < 3; ++k) {
        const int cxk = k == 1 ? nxx : px, cyk = k == 2 ? ny : py;
        const float vx = P.scale * a84_fpx(coarse, P.coarse, 0, cxk, cyk);
        const float vy = P.scale * a84_fpx(coarse, P.coarse, 1, cxk, cyk);
        const float c = a84_mad(base, alt, P.g, P.bdx, P.bdy, T, ox, oy, lox, loy, mxx, mxy, vx, vy);
        if (k == 0 || c < bc) { bc = c; bx = vx; by = vy; }
    }
    const float ec = a84_mad(base, alt, P.g, P.bdx, P.bdy, T, ox, oy, lox, loy, mxx, mxy, P.ext_x, P.ext_y);
    if (ec < bc / P.bias) { bc = ec * P.bias; bx = P.ext_x; by = P.ext_y; }
    o3[0] = bx;
    o3[1] = by;
    o3[2] = bc;
}
