// mfm61_learned.h - the inputs of the Learned Robustness network (learnedrob61.h) as dual-language (Metal / C++) per-pixel
// functions: 68 numbers per guide pixel (one per Bayer quad) of a comparison frame, in units of the expected noise.
//
// They are made for a window of w x h guide pixels: an output part of ow x oh pixels plus a margin of m on every side
// (kSb61LrMargin: how far the largest neighbourhoods reach). Outside the image the nearest quad counts. The passes, each over
// the whole window, in this order (work = the window's scratch, float groups below; rc = its colours, half floats):
//   load   the reference's quad colours and the comparison frame's, fetched along the flow (Catmull-Rom)
//   sh sv  the comparison frame's brightness matched to the reference's over 9 x 9 quads (at most 7 %)
//   base   gradients, weights and differences: of the mean of the four colours (L, S) and of each colour (P)
//   lh lv  least-squares shift between the frames over 5, 9, 17 and 25 quads -> inputs 11 .. 26 without the leftovers
//   rh rv  what these shifts leave unexplained
//   ph pv qh qv  the same per colour, for one neighbourhood p.k (5, then 17): inputs 27 .. 42
//   point  everything that needs at most 5 x 5 neighbours: inputs 0 .. 10 and 43 .. 67
#pragma once
#include "mfm61_passes.h"

struct Sb61LrP {
    int W, GW, GH;      // columns of the frames' u16 view; guide size
    int x0, y0;         // guide position of the window's first pixel (may lie outside the image)
    int w, h, m;        // window size, margin
    int ow, oh;         // output part: window pixels [m, m + ow) x [m, m + oh)
    int oy0, on;        // it goes to the rows oy0 .. of a tile of on x on
    int tw, th;         // flow texture
    int k;              // ph .. qv: the neighbourhood
    int site[4];        // R, G beside R, G beside B, B: place in the quad (row * 2 + column)
    float fso[4], rg[4];
    float br[4], sr[4];  // white-balanced value of the reference = (sample - br) * sr,
    float bc[4], sc[4];  // of the comparison frame = (sample - bc) * sc
    float wb[4];
    float na, nb;       // variance of a raw sample v in [0, 1]: na v + nb
};

#define SB61_LR_CHANNELS 68
#define SB61_LR_MARGIN 32
// scratch groups: first float per window pixel, size
#define SB61_LR_C 0     // 4: the comparison colours after sv
#define SB61_LR_L 4     // 4: gx, gy, weight, difference
#define SB61_LR_S 8     // 4: mean squared difference in noise units, reference mean, comparison mean, noise of a mean
#define SB61_LR_P 12    // 16: gx x4, gy x4, weight x4, difference x4
#define SB61_LR_H 28    // 20: sums along the row
#define SB61_LR_U 48    // 8: shifts
#define SB61_LR_R 56    // 4: squared leftovers along the row
#define SB61_LR_WORK 60

#if defined(__METAL_VERSION__)
inline float sb61_lr_log(float x) { return metal::log(x); }
inline float sb61_lr_sin(float x) { return metal::sin(x); }
inline float sb61_lr_cos(float x) { return metal::cos(x); }
#else
inline float sb61_lr_log(float x) { return std::log(x); }
inline float sb61_lr_sin(float x) { return std::sin(x); }
inline float sb61_lr_cos(float x) { return std::cos(x); }
#endif
#define SB61_LR_CP SB61_THREAD const Sb61LrP &

inline float sb61_lr_sqrt(float x) { return sb61_fast_sqrt(x); }
inline float sb61_lr_l1p(float x) { return sb61_lr_log(1.0f + x); }
inline float sb61_lr_asinh(float x) {
    const float a = sb61_fabs(x), v = sb61_lr_log(a + sb61_lr_sqrt(a * a + 1.0f));
    return x < 0.0f ? -v : v;
}
inline float sb61_lr_clamp(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
inline int sb61_lr_at(SB61_LR_CP p, int x, int y) { return sb61_clampi(y, 0, p.h - 1) * p.w + sb61_clampi(x, 0, p.w - 1); }
inline int sb61_lr_g(SB61_LR_CP p, int group) { return group * p.w * p.h; }
// input `ch` of the output pixel at window pixel (x, y); nothing in the margin
inline void sb61_lr_put(SB61_LR_CP p, SB61_DEV sb61_u16 *out, int ch, int x, int y, float v) {
    const int ox = x - p.m, oy = y - p.m;
    if (ox < 0 || oy < 0 || ox >= p.ow || oy >= p.oh) return;
    out[(ch * p.on + p.oy0 + oy) * p.on + ox] = (sb61_u16)sb61_h(sb61_lr_clamp(v, -12.0f, 12.0f));
}
inline float sb61_lr_var(SB61_LR_CP p, int c, float v) {
    return (p.na * sb61_max(v / p.wb[c], 0.0f) + p.nb) * p.wb[c] * p.wb[c];
}

// ------------------------------------------------------------------ colours
// a colour of quad (qx, qy) as a half float, as the network learned with
inline float sb61_lr_raw(SB61_LR_CP p, SB61_DEV const sb61_u16 *dn, int c, int qx, int qy, float black, float scale) {
    const int s = p.site[c];
    return sb61_h2f(sb61_h(((float)dn[(2 * qy + (s >> 1)) * p.W + 2 * qx + (s & 1)] - black) * scale));
}
inline float sb61_lr_cubic(float a, float b, float c, float d, float t) {
    return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d + t * (3.0f * (b - c) + d - a)));
}
inline void sb61_lr_load(SB61_LR_CP p, SB61_DEV const sb61_u16 *dr, SB61_DEV const sb61_u16 *dc, SB61_DEV const sb61_u16 *flow,
                         SB61_DEV const float *tcx, SB61_DEV const float *tcy, int x, int y, SB61_DEV sb61_u16 *rc) {
    const int gx = sb61_clampi(p.x0 + x, 0, p.GW - 1), gy = sb61_clampi(p.y0 + y, 0, p.GH - 1);
    float f0, f1, lfv;
    sb61_flow_at(flow, tcx[gx], tcy[gy], p.fso, p.tw, p.th, p.GW, p.GH, p.rg, f0, f1, lfv);
    const float u = (float)gx + f0 * (float)p.GW, v = (float)gy + f1 * (float)p.GH;
    const float fu = sb61_floor(u), fv = sb61_floor(v), tu = u - fu, tv = v - fv;
    const int ix = (int)fu, iy = (int)fv, i = (y * p.w + x) * 8;
    int qx[4], qy[4];
    for (int j = 0; j < 4; ++j) {
        qx[j] = sb61_clampi(ix - 1 + j, 0, p.GW - 1);
        qy[j] = sb61_clampi(iy - 1 + j, 0, p.GH - 1);
    }
    for (int c = 0; c < 4; ++c) {
        rc[i + c] = (sb61_u16)sb61_h(sb61_lr_raw(p, dr, c, gx, gy, p.br[c], p.sr[c]));
        float r[4];
        for (int j = 0; j < 4; ++j)
            r[j] = sb61_lr_cubic(sb61_lr_raw(p, dc, c, qx[0], qy[j], p.bc[c], p.sc[c]), sb61_lr_raw(p, dc, c, qx[1], qy[j], p.bc[c], p.sc[c]),
                                 sb61_lr_raw(p, dc, c, qx[2], qy[j], p.bc[c], p.sc[c]), sb61_lr_raw(p, dc, c, qx[3], qy[j], p.bc[c], p.sc[c]), tu);
        rc[i + 4 + c] = (sb61_u16)sb61_h(sb61_lr_cubic(r[0], r[1], r[2], r[3], tv));
    }
}
inline void sb61_lr_sh(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int d = -4; d <= 4; ++d) {
        const int i = sb61_lr_at(p, x + d, y) * 8;
        for (int c = 0; c < 8; ++c) s[c] += sb61_h2f((sb61_u32)rc[i + c]);
    }
    const int o = sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20;
    for (int c = 0; c < 8; ++c) work[o + c] = s[c];
}
inline void sb61_lr_sv(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int d = -4; d <= 4; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_H) + sb61_lr_at(p, x, y + d) * 20;
        for (int c = 0; c < 8; ++c) s[c] += work[i + c];
    }
    const int i = y * p.w + x;
    for (int c = 0; c < 4; ++c) {
        const float g = sb61_lr_clamp(s[c] / sb61_max(s[4 + c], 81.0f * 1e-4f), 0.93f, 1.07f);
        work[sb61_lr_g(p, SB61_LR_C) + i * 4 + c] = sb61_h2f((sb61_u32)rc[i * 8 + 4 + c]) * g;
    }
}
inline float sb61_lr_r(SB61_DEV const sb61_u16 *rc, int i, int c) { return sb61_h2f((sb61_u32)rc[i * 8 + c]); }

// ------------------------------------------------------------------ gradients, weights, differences
inline void sb61_lr_base(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work) {
    const int i = y * p.w + x, C = sb61_lr_g(p, SB61_LR_C);
    const int l = sb61_lr_at(p, x - 1, y), r = sb61_lr_at(p, x + 1, y), t = sb61_lr_at(p, x, y - 1), b = sb61_lr_at(p, x, y + 1);
    float mr = 0.0f, mc = 0.0f, nl = 0.0f, md = 0.0f, gx = 0.0f, gy = 0.0f;
    const int P = sb61_lr_g(p, SB61_LR_P) + i * 16;
    for (int c = 0; c < 4; ++c) {
        const float vr = sb61_lr_r(rc, i, c), vc = work[C + i * 4 + c], vv = sb61_lr_var(p, c, vr) + sb61_lr_var(p, c, vc);
        const float A = (vr + vc) * 0.5f, D = vr - vc;
        const float hx = (sb61_lr_r(rc, r, c) + work[C + r * 4 + c] - sb61_lr_r(rc, l, c) - work[C + l * 4 + c]) * 0.25f;
        const float hy = (sb61_lr_r(rc, b, c) + work[C + b * 4 + c] - sb61_lr_r(rc, t, c) - work[C + t * 4 + c]) * 0.25f;
        work[P + c] = hx;
        work[P + 4 + c] = hy;
        work[P + 8 + c] = 1.0f / (vv + 4e-4f * A * A);
        work[P + 12 + c] = D;
        mr += vr * 0.25f;
        mc += vc * 0.25f;
        nl += vv * (1.0f / 16.0f);
        md += D * D / vv * 0.25f;
        gx += hx * 0.25f;
        gy += hy * 0.25f;
    }
    const float a = (mr + mc) * 0.5f;
    const int L = sb61_lr_g(p, SB61_LR_L) + i * 4, S = sb61_lr_g(p, SB61_LR_S) + i * 4;
    work[L] = gx;
    work[L + 1] = gy;
    work[L + 2] = 1.0f / (nl + 4e-4f * a * a);
    work[L + 3] = mr - mc;
    work[S] = md;
    work[S + 1] = mr;
    work[S + 2] = mc;
    work[S + 3] = nl;
}

// the shift (u, v) in quads from the weighted sums xx, yy, xy, xd, yd over n x n; e: what keeps it still where there is noise only
inline void sb61_lr_solve(SB61_THREAD const float *s, float n, float e, SB61_THREAD float &u, SB61_THREAD float &v) {
    const float q = 1.0f / (n * n), xx = s[0] * q + e, yy = s[1] * q + e, xy = s[2] * q, xd = s[3] * q, yd = s[4] * q;
    const float t = xx * yy - xy * xy;
    u = sb61_lr_clamp((yy * xd - xy * yd) / t, -2.0f, 2.0f);
    v = sb61_lr_clamp((xx * yd - xy * xd) / t, -2.0f, 2.0f);
}
inline int sb61_lr_radius(int z) { return z == 0 ? 2 : (z == 1 ? 4 : (z == 2 ? 8 : 12)); }

inline void sb61_lr_lh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    const int L = sb61_lr_g(p, SB61_LR_L), o = sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20;
    float s[5] = {0, 0, 0, 0, 0};
    int from = 0;
    for (int z = 0; z < 4; ++z) {   // each neighbourhood contains the one before
        const int to = sb61_lr_radius(z);
        for (int a = from; a <= to; ++a)
            for (int side = a == 0 ? 1 : 0; side < 2; ++side) {
                const int i = L + sb61_lr_at(p, side ? x + a : x - a, y) * 4;
                const float gx = work[i], gy = work[i + 1], w = work[i + 2], d = work[i + 3];
                s[0] += gx * gx * w;
                s[1] += gy * gy * w;
                s[2] += gx * gy * w;
                s[3] += gx * d * w;
                s[4] += gy * d * w;
            }
        from = to + 1;
        for (int c = 0; c < 5; ++c) work[o + z * 5 + c] = s[c];
    }
}
inline void sb61_lr_lv(SB61_LR_CP p, int x, int y, SB61_DEV float *work, SB61_DEV sb61_u16 *out) {
    const int i = y * p.w + x, L = sb61_lr_g(p, SB61_LR_L) + i * 4, U = sb61_lr_g(p, SB61_LR_U) + i * 8, H = sb61_lr_g(p, SB61_LR_H);
    const float gx = work[L], gy = work[L + 1], e = 0.3f * work[sb61_lr_g(p, SB61_LR_S) + i * 4 + 3] * work[L + 2];
    const float gn = sb61_lr_sqrt(gx * gx + gy * gy + 1e-12f);
    for (int z = 0; z < 4; ++z) {
        const int r = sb61_lr_radius(z);
        float s[5] = {0, 0, 0, 0, 0}, u, v;
        for (int d = -r; d <= r; ++d) {
            const int j = H + sb61_lr_at(p, x, y + d) * 20 + z * 5;
            for (int c = 0; c < 5; ++c) s[c] += work[j + c];
        }
        sb61_lr_solve(s, (float)(2 * r + 1), e, u, v);
        work[U + z * 2] = u;
        work[U + z * 2 + 1] = v;
        const float across = 2.0f * (u * gx + v * gy) / gn;
        sb61_lr_put(p, out, 11 + z * 4, x, y, across * 4.0f);
        sb61_lr_put(p, out, 12 + z * 4, x, y, sb61_fabs(across) * 4.0f);
        sb61_lr_put(p, out, 13 + z * 4, x, y, 4.0f * sb61_lr_sqrt(u * u + v * v + 1e-12f));
    }
}
inline void sb61_lr_rh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    const int L = sb61_lr_g(p, SB61_LR_L), U = sb61_lr_g(p, SB61_LR_U);
    float s[4] = {0, 0, 0, 0};
    for (int d = -12; d <= 12; ++d) {
        const int a = d < 0 ? -d : d, j = sb61_lr_at(p, x + d, y), i = L + j * 4;
        for (int z = a <= 2 ? 0 : (a <= 4 ? 1 : (a <= 8 ? 2 : 3)); z < 4; ++z) {
            const float q = work[i + 3] - work[U + j * 8 + z * 2] * work[i] - work[U + j * 8 + z * 2 + 1] * work[i + 1];
            s[z] += q * q * work[i + 2];
        }
    }
    for (int z = 0; z < 4; ++z) work[sb61_lr_g(p, SB61_LR_R) + (y * p.w + x) * 4 + z] = s[z];
}
inline void sb61_lr_rv(SB61_LR_CP p, int x, int y, SB61_DEV const float *work, SB61_DEV sb61_u16 *out) {
    float s[4] = {0, 0, 0, 0};
    for (int d = -12; d <= 12; ++d) {
        const int a = d < 0 ? -d : d, i = sb61_lr_g(p, SB61_LR_R) + sb61_lr_at(p, x, y + d) * 4;
        for (int z = a <= 2 ? 0 : (a <= 4 ? 1 : (a <= 8 ? 2 : 3)); z < 4; ++z) s[z] += work[i + z];
    }
    for (int z = 0; z < 4; ++z) {
        const float n = (float)(2 * sb61_lr_radius(z) + 1);
        sb61_lr_put(p, out, 14 + z * 4, x, y, sb61_lr_l1p(sb61_lr_sqrt(s[z]) / n));
    }
}

// ------------------------------------------------------------------ the same per colour
inline void sb61_lr_ph(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    float s[20];
    for (int c = 0; c < 20; ++c) s[c] = 0.0f;
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_P) + sb61_lr_at(p, x + d, y) * 16;
        for (int c = 0; c < 4; ++c) {
            const float gx = work[i + c], gy = work[i + 4 + c], w = work[i + 8 + c], q = work[i + 12 + c];
            s[c * 5] += gx * gx * w;
            s[c * 5 + 1] += gy * gy * w;
            s[c * 5 + 2] += gx * gy * w;
            s[c * 5 + 3] += gx * q * w;
            s[c * 5 + 4] += gy * q * w;
        }
    }
    for (int c = 0; c < 20; ++c) work[sb61_lr_g(p, SB61_LR_H) + (y * p.w + x) * 20 + c] = s[c];
}
inline void sb61_lr_pv(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, int x, int y, SB61_DEV float *work, SB61_DEV sb61_u16 *out) {
    float s[20];
    for (int c = 0; c < 20; ++c) s[c] = 0.0f;
    const int r = p.k / 2, i = y * p.w + x, P = sb61_lr_g(p, SB61_LR_P) + i * 16;
    for (int d = -r; d <= r; ++d) {
        const int j = sb61_lr_g(p, SB61_LR_H) + sb61_lr_at(p, x, y + d) * 20;
        for (int c = 0; c < 20; ++c) s[c] += work[j + c];
    }
    for (int c = 0; c < 4; ++c) {
        const float vv = sb61_lr_var(p, c, sb61_lr_r(rc, i, c)) + sb61_lr_var(p, c, work[sb61_lr_g(p, SB61_LR_C) + i * 4 + c]);
        const float gx = work[P + c], gy = work[P + 4 + c];
        float q[5], u, v;
        for (int a = 0; a < 5; ++a) q[a] = s[c * 5 + a];
        sb61_lr_solve(q, (float)p.k, 0.3f * vv * work[P + 8 + c], u, v);
        work[sb61_lr_g(p, SB61_LR_U) + i * 8 + c * 2] = u;
        work[sb61_lr_g(p, SB61_LR_U) + i * 8 + c * 2 + 1] = v;
        sb61_lr_put(p, out, (p.k == 5 ? 27 : 35) + c, x, y, 6.0f * (u * gx + v * gy) / sb61_lr_sqrt(gx * gx + gy * gy + 1e-12f));
    }
}
inline void sb61_lr_qh(SB61_LR_CP p, int x, int y, SB61_DEV float *work) {
    float s[4] = {0, 0, 0, 0};
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int j = sb61_lr_at(p, x + d, y), i = sb61_lr_g(p, SB61_LR_P) + j * 16, U = sb61_lr_g(p, SB61_LR_U) + j * 8;
        for (int c = 0; c < 4; ++c) {
            const float q = work[i + 12 + c] - work[U + c * 2] * work[i + c] - work[U + c * 2 + 1] * work[i + 4 + c];
            s[c] += q * q * work[i + 8 + c];
        }
    }
    for (int c = 0; c < 4; ++c) work[sb61_lr_g(p, SB61_LR_R) + (y * p.w + x) * 4 + c] = s[c];
}
inline void sb61_lr_qv(SB61_LR_CP p, int x, int y, SB61_DEV const float *work, SB61_DEV sb61_u16 *out) {
    float s[4] = {0, 0, 0, 0};
    const int r = p.k / 2;
    for (int d = -r; d <= r; ++d) {
        const int i = sb61_lr_g(p, SB61_LR_R) + sb61_lr_at(p, x, y + d) * 4;
        for (int c = 0; c < 4; ++c) s[c] += work[i + c];
    }
    for (int c = 0; c < 4; ++c) sb61_lr_put(p, out, (p.k == 5 ? 31 : 39) + c, x, y, sb61_lr_l1p(sb61_lr_sqrt(s[c]) / (float)p.k));
}

// ------------------------------------------------------------------ small neighbourhoods
// tv: per flow tile how far the motion of the 3 x 3 tiles around it spreads, raw px
inline void sb61_lr_point(SB61_LR_CP p, SB61_DEV const sb61_u16 *rc, SB61_DEV const float *work, SB61_DEV const sb61_u16 *flow,
                          SB61_DEV const float *tv, SB61_DEV const float *tcx, SB61_DEV const float *tcy, int x, int y,
                          SB61_DEV sb61_u16 *out) {
    if (x < p.m || y < p.m || x >= p.m + p.ow || y >= p.m + p.oh) return;
    const int i = y * p.w + x, C = sb61_lr_g(p, SB61_LR_C), S = sb61_lr_g(p, SB61_LR_S);
    const float mr = work[S + i * 4 + 1], mc = work[S + i * 4 + 2], nl = work[S + i * 4 + 3], sn = sb61_lr_sqrt(nl);
    float r[4], c[4], vr[4], vc[4];
    for (int q = 0; q < 4; ++q) {
        r[q] = sb61_lr_r(rc, i, q);
        c[q] = work[C + i * 4 + q];
        vr[q] = sb61_lr_var(p, q, r[q]);
        vc[q] = sb61_lr_var(p, q, c[q]);
        sb61_lr_put(p, out, q, x, y, sb61_lr_asinh((r[q] - c[q]) / sb61_lr_sqrt(vr[q] + vc[q])));
        sb61_lr_put(p, out, 52 + q, x, y, (sb61_lr_sqrt(sb61_max(r[q], 0.0f) + 1e-4f) - sb61_lr_sqrt(sb61_max(c[q], 0.0f) + 1e-4f)) * 20.0f);
    }
    sb61_lr_put(p, out, 4, x, y, sb61_lr_asinh((mr - mc) / sn));
    // means and squares over 3 x 3 and 5 x 5; per colour (R, G, B) over 3 x 3
    float d[2] = {0, 0}, a[2] = {0, 0}, a2[2] = {0, 0}, b[2] = {0, 0}, b2[2] = {0, 0};
    float cr[3] = {0, 0, 0}, cr2[3] = {0, 0, 0}, cc[3] = {0, 0, 0}, cc2[3] = {0, 0, 0}, cd[3] = {0, 0, 0}, cd2[3] = {0, 0, 0};
    float t[2] = {0, 0}, t2[2] = {0, 0};
    const float r0 = mr, c0 = mc;   // deviations around the pixel's own value: the same variance, without cancellation
    const float R0[3] = {r[0], (r[1] + r[2]) * 0.5f, r[3]}, C0[3] = {c[0], (c[1] + c[2]) * 0.5f, c[3]};
    const float T0[2] = {R0[0] - R0[1] - C0[0] + C0[1], R0[2] - R0[1] - C0[2] + C0[1]};
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const int j = sb61_lr_at(p, x + dx, y + dy);
            const bool in3 = dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1;
            const float e = work[S + j * 4], u = work[S + j * 4 + 1] - r0, v = work[S + j * 4 + 2] - c0;
            for (int z = in3 ? 0 : 1; z < 2; ++z) {
                d[z] += e;
                a[z] += u;
                a2[z] += u * u;
                b[z] += v;
                b2[z] += v * v;
            }
            if (!in3) continue;
            const float R[3] = {sb61_lr_r(rc, j, 0), (sb61_lr_r(rc, j, 1) + sb61_lr_r(rc, j, 2)) * 0.5f, sb61_lr_r(rc, j, 3)};
            const float K[3] = {work[C + j * 4], (work[C + j * 4 + 1] + work[C + j * 4 + 2]) * 0.5f, work[C + j * 4 + 3]};
            for (int q = 0; q < 3; ++q) {
                const float ur = R[q] - R0[q], uc = K[q] - C0[q], ud = ur - uc;
                cr[q] += ur;
                cr2[q] += ur * ur;
                cc[q] += uc;
                cc2[q] += uc * uc;
                cd[q] += ud;
                cd2[q] += ud * ud;
            }
            const float w0 = R[0] - R[1] - K[0] + K[1] - T0[0], w1 = R[2] - R[1] - K[2] + K[1] - T0[1];
            t[0] += w0;
            t2[0] += w0 * w0;
            t[1] += w1;
            t2[1] += w1 * w1;
        }
    for (int z = 0; z < 2; ++z) {
        const float q = z == 0 ? 1.0f / 9.0f : 1.0f / 25.0f, keep = nl * 0.5f * (1.0f - q);
        sb61_lr_put(p, out, 5 + z, x, y, sb61_lr_asinh(d[z] * q - 1.0f));
        sb61_lr_put(p, out, 7 + z * 2, x, y, sb61_lr_l1p(sb61_lr_sqrt(sb61_max(a2[z] * q - a[z] * q * a[z] * q - keep, 0.0f)) / sn));
        sb61_lr_put(p, out, 8 + z * 2, x, y, sb61_lr_l1p(sb61_lr_sqrt(sb61_max(b2[z] * q - b[z] * q * b[z] * q - keep, 0.0f)) / sn));
    }
    const float q9 = 1.0f / 9.0f, k9 = 8.0f / 9.0f;
    const float V1[3] = {vr[0], (vr[1] + vr[2]) * 0.25f, vr[3]}, V2[3] = {vc[0], (vc[1] + vc[2]) * 0.25f, vc[3]};
    for (int q = 0; q < 3; ++q) {
        const float V = V1[q] + V2[q];
        const float sr = sb61_max(cr2[q] * q9 - cr[q] * q9 * cr[q] * q9 - V1[q] * k9, 0.0f);
        const float sc = sb61_max(cc2[q] * q9 - cc[q] * q9 * cc[q] * q9 - V2[q] * k9, 0.0f);
        const float sd = sb61_max(cd2[q] * q9 - cd[q] * q9 * cd[q] * q9 - V * k9, 0.0f);
        sb61_lr_put(p, out, 58 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(sc / V + 1e-6f) - sb61_lr_sqrt(sr / V + 1e-6f)));
        sb61_lr_put(p, out, 61 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(sd / V + 1e-6f)));
    }
    for (int q = 0; q < 2; ++q) {
        const float V = V1[q * 2] + V2[q * 2] + V1[1] + V2[1];
        const float st = sb61_max(t2[q] * q9 - t[q] * q9 * t[q] * q9 - V * k9, 0.0f);
        sb61_lr_put(p, out, 64 + q, x, y, sb61_lr_asinh((t[q] * q9 + T0[q]) * 3.0f / sb61_lr_sqrt(V)));
        sb61_lr_put(p, out, 66 + q, x, y, sb61_lr_asinh(sb61_lr_sqrt(st / V + 1e-6f)));
    }
    // the two greens, edge strength, where between the pixels the flow points, how uneven it is, brightness
    const float gg = (r[1] - r[2]) - (c[1] - c[2]);
    sb61_lr_put(p, out, 43, x, y, sb61_lr_asinh(gg / sb61_lr_sqrt(vr[1] + vc[1] + vr[2] + vc[2])));
    sb61_lr_put(p, out, 44, x, y, sb61_lr_l1p(sb61_fabs(r[1] - r[2]) / sb61_lr_sqrt(vr[1] + vr[2])));
    const float gx = work[sb61_lr_g(p, SB61_LR_L) + i * 4], gy = work[sb61_lr_g(p, SB61_LR_L) + i * 4 + 1];
    sb61_lr_put(p, out, 45, x, y, sb61_lr_l1p(sb61_lr_sqrt(gx * gx + gy * gy) / sn));
    const int ax = sb61_clampi(p.x0 + x, 0, p.GW - 1), ay = sb61_clampi(p.y0 + y, 0, p.GH - 1);
    float f0, f1, lfv;
    sb61_flow_at(flow, tcx[ax], tcy[ay], p.fso, p.tw, p.th, p.GW, p.GH, p.rg, f0, f1, lfv);
    // the phase repeats every whole quad: only the fraction, for full precision
    const float h0 = f0 * (float)p.GW, h1 = f1 * (float)p.GH, w0 = (h0 - sb61_floor(h0)) * 6.2831853f, w1 = (h1 - sb61_floor(h1)) * 6.2831853f;
    sb61_lr_put(p, out, 46, x, y, sb61_lr_sin(w0));
    sb61_lr_put(p, out, 47, x, y, sb61_lr_sin(w1));
    sb61_lr_put(p, out, 48, x, y, sb61_lr_cos(w0));
    sb61_lr_put(p, out, 49, x, y, sb61_lr_cos(w1));
    const int fx = sb61_nearest_index(sb61_mad(tcx[ax], p.fso[0], p.fso[2]), p.tw), fy = sb61_nearest_index(sb61_mad(tcy[ay], p.fso[1], p.fso[3]), p.th);
    const float uneven = tv[fy * p.tw + fx];
    sb61_lr_put(p, out, 50, x, y, sb61_lr_clamp(uneven, 0.0f, 6.0f) / 3.0f);
    sb61_lr_put(p, out, 51, x, y, sb61_lr_clamp(uneven - 0.8f, 0.0f, 5.0f) * 0.5f);
    sb61_lr_put(p, out, 56, x, y, sb61_lr_sqrt(sb61_max(mr, 0.0f)));
    sb61_lr_put(p, out, 57, x, y, sb61_lr_log(sn / (sb61_max(mr, 0.0f) + 0.01f)) / 3.0f);
}
