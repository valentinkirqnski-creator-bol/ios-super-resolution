// mfm61_srmerge.h - "SR Merge" inside the RCam 6.1 MFM engine (EngineOptions::sr_merge): a multi-frame raw merge by weighted
// least squares on the 2x grid (own code, no trained numbers). Alignment and robustness stay the 6.1 engine's.
//
// It starts from the base frame alone, demosaiced along its edges and enlarged 2x (y), and corrects it so that, moved and
// sampled like each raw frame, it reproduces that frame:
//     E(y) = sum over frames k, raw samples p of  w_k(p) x (y(place of p, colour of p) - raw_k(p))^2
//     g = A^T W (A y - raw)     s = T g     y = y - a s,  a = <g, s> / <s, A^T W A s>      (two steps)
//   A: bilinear read of the 2x picture at the place the 6.1 flow gives the sample; W: the 6.1 frame weight; T: a tent of
//   +- 2 output pixels. A raw sample reaches 4 of the 2x picture's pixels only: without T the sensor's colour pattern would
//   be painted into areas where few frames were merged.
// Where every other frame is rejected the picture stays the (nearly unchanged) demosaiced base frame.
//
// Gathered, not scattered: output pixel u takes from frame k the raw sample nearest to u's place in it (at 2x the only one
// whose bilinear spot can cover u), with u's own flow and weight -- the lookups of the Wronski merge.
// The step lengths a are the whole image's: measured beforehand on strips of rows (the engine: 64 of every 512).
//
// Domain, values, encoding: mfm61_wronski.h's. Buffers of a window of output rows [w.y0, w.y0 + w.rows): float ow x rows x 3
// (y, g, s ..); of raw rows [ra, ra + nr): green float W x nr, colour float W x nr x 3. Rows near a window's rim that is not
// the image's are wrong and must not be used: 6 output rows after both steps (the engine keeps 16), 2 raw rows.
#pragma once
#include "mfm61_wronski.h"

struct Sb61SrP {
    Sb61WrP w;       // y0, rows: the window; scale 2
    int ra, nr;      // raw rows of the starting picture's window
    int raw;         // sb61_sr_gradient: 1 = A^T W (A y - raw), 0 = A^T W A y
    int out0, outn;  // encoding / sums: the window's rows used
    float a;         // step length
    int pad0, pad1;
};

inline int sb61_sr_reflect(int a, int n) { return a < 0 ? -a : (a >= n ? 2 * n - 2 - a : a); }
// base-frame value at raw (x, y), mirrored at the borders
inline float sb61_sr_raw(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int x, int y) {
    return sb61_wr_raw(dn, dnl, p.w.W, sb61_sr_reflect(x, p.w.W), sb61_sr_reflect(y, p.w.H));
}

// ------------------------------------------------------------------ starting picture 1: green at every raw pixel
// red / blue sites: the four directions' estimates (neighbour + half the site colour's change) weighted by 1 / gradient^2,
// limited to a little beyond the four green neighbours
inline float sb61_sr_green(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int x, int ly) {
    const int y = p.ra + ly;
    const float C = sb61_sr_raw(p, dn, dnl, x, y);
    if (sb61_wr_channel(p.w, ((y & 1) << 1) | (x & 1)) == 1) return C;
    float nu = 0.0f, de = 0.0f, lo = 1e9f, hi = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int dx = i == 0 ? -1 : (i == 1 ? 1 : 0), dy = i == 2 ? -1 : (i == 3 ? 1 : 0);
        const float g1 = sb61_sr_raw(p, dn, dnl, x + dx, y + dy), c2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx, y + 2 * dy);
        const float g3 = sb61_sr_raw(p, dn, dnl, x + 3 * dx, y + 3 * dy), gm = sb61_sr_raw(p, dn, dnl, x - dx, y - dy);
        const float n0 = sb61_sr_raw(p, dn, dnl, x + dy, y + dx), n2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx + dy, y + 2 * dy + dx);
        const float m0 = sb61_sr_raw(p, dn, dnl, x - dy, y - dx), m2 = sb61_sr_raw(p, dn, dnl, x + 2 * dx - dy, y + 2 * dy - dx);
        const float gr = sb61_fabs(C - c2) + sb61_fabs(gm - g1) + 0.5f * sb61_fabs(g1 - g3) +
                         0.5f * (sb61_fabs(n0 - n2) + sb61_fabs(m0 - m2));
        const float w = 1.0f / (1e-4f + gr * gr);
        nu += w * (g1 + 0.5f * (C - c2));
        de += w;
        lo = sb61_min(lo, g1);
        hi = sb61_max(hi, g1);
    }
    return sb61_min(hi * 1.25f + 0.002f, sb61_max(lo * 0.8f - 0.002f, nu / de));
}

// ------------------------------------------------------------------ starting picture 2: red and blue from colour differences
inline float sb61_sr_diff(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, SB61_DEV const float *gr, int x, int y) {
    const int rx = sb61_sr_reflect(x, p.w.W), ry = sb61_sr_reflect(y, p.w.H);
    const int l = sb61_clampi(ry - p.ra, 0, p.nr - 1);
    return sb61_wr_raw(dn, dnl, p.w.W, rx, ry) - gr[l * p.w.W + rx];
}
inline void sb61_sr_colour(Sb61SrP p, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, SB61_DEV const float *gr, int x, int ly,
                           SB61_DEV float *out) {
    const int y = p.ra + ly;
    const float g = gr[ly * p.w.W + x];
    const int c = sb61_wr_channel(p.w, ((y & 1) << 1) | (x & 1));
    float r, b;
    if (c == 1) {
        const float h = g + 0.5f * (sb61_sr_diff(p, dn, dnl, gr, x - 1, y) + sb61_sr_diff(p, dn, dnl, gr, x + 1, y));
        const float v = g + 0.5f * (sb61_sr_diff(p, dn, dnl, gr, x, y - 1) + sb61_sr_diff(p, dn, dnl, gr, x, y + 1));
        const bool hr = sb61_wr_channel(p.w, ((y & 1) << 1) | ((x + 1) & 1)) == 0;   // red beside it in the row
        r = hr ? h : v;
        b = hr ? v : h;
    } else {
        const float own = sb61_wr_raw(dn, dnl, p.w.W, x, y);
        const float a1 = sb61_sr_diff(p, dn, dnl, gr, x - 1, y - 1), b1 = sb61_sr_diff(p, dn, dnl, gr, x + 1, y + 1);
        const float a2 = sb61_sr_diff(p, dn, dnl, gr, x + 1, y - 1), b2 = sb61_sr_diff(p, dn, dnl, gr, x - 1, y + 1);
        const float w1 = 1.0f / (1e-3f + sb61_fabs(a1 - b1)), w2 = 1.0f / (1e-3f + sb61_fabs(a2 - b2));
        const float o = g + 0.5f * (w1 * (a1 + b1) + w2 * (a2 + b2)) / (w1 + w2);
        r = c == 0 ? own : o;
        b = c == 0 ? o : own;
    }
    const int i = (ly * p.w.W + x) * 3;
    out[i] = sb61_max(0.0f, r);
    out[i + 1] = sb61_max(0.0f, g);
    out[i + 2] = sb61_max(0.0f, b);
}

// ------------------------------------------------------------------ starting picture 3: 2x (cubic, pixel centres)
inline void sb61_sr_enlarge(Sb61SrP p, SB61_DEV const float *rgb, int x, int ly, SB61_DEV float *out) {
    const float X = ((float)x + 0.5f) * 0.5f - 0.5f, Y = ((float)(p.w.y0 + ly) + 0.5f) * 0.5f - 0.5f;
    const float fx = sb61_floor(X), fy = sb61_floor(Y);
    const float t = X - fx, u = Y - fy;
    const int ix = (int)fx, iy = (int)fy;
    const float a0 = 0.5f * (-t + 2.0f * t * t - t * t * t), a1 = 0.5f * (2.0f - 5.0f * t * t + 3.0f * t * t * t);
    const float a2 = 0.5f * (t + 4.0f * t * t - 3.0f * t * t * t), a3 = 0.5f * (-t * t + t * t * t);
    const float b0 = 0.5f * (-u + 2.0f * u * u - u * u * u), b1 = 0.5f * (2.0f - 5.0f * u * u + 3.0f * u * u * u);
    const float b2 = 0.5f * (u + 4.0f * u * u - 3.0f * u * u * u), b3 = 0.5f * (-u * u + u * u * u);
    const int x0 = sb61_sr_reflect(ix - 1, p.w.W) * 3, x1 = sb61_sr_reflect(ix, p.w.W) * 3;
    const int x2 = sb61_sr_reflect(ix + 1, p.w.W) * 3, x3 = sb61_sr_reflect(ix + 2, p.w.W) * 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float b = j == 0 ? b0 : (j == 1 ? b1 : (j == 2 ? b2 : b3));
        const int l = sb61_clampi(sb61_sr_reflect(iy + j - 1, p.w.H) - p.ra, 0, p.nr - 1);
        SB61_DEV const float *q = rgb + l * p.w.W * 3;
        s0 += b * (a0 * q[x0] + a1 * q[x1] + a2 * q[x2] + a3 * q[x3]);
        s1 += b * (a0 * q[x0 + 1] + a1 * q[x1 + 1] + a2 * q[x2 + 1] + a3 * q[x3 + 1]);
        s2 += b * (a0 * q[x0 + 2] + a1 * q[x1 + 2] + a2 * q[x2 + 2] + a3 * q[x3 + 2]);
    }
    const int i = (ly * p.w.ow + x) * 3;
    out[i] = sb61_max(0.0f, s0);
    out[i + 1] = sb61_max(0.0f, s1);
    out[i + 2] = sb61_max(0.0f, s2);
}

// ------------------------------------------------------------------ gradient: one frame's share at window pixel (x, ly)
// w: the frame's band parameters (sb61_wr_frame, is_ref set). e: the share, c: its channel; false: none
inline bool sb61_sr_gradient(sb61_alu_t alu, Sb61SrP p, Sb61WrP w, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl,
                             SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *mask, SB61_DEV const float *y, float tcx,
                             float tcy, int x, int ly, SB61_THREAD float *e, SB61_THREAD int *c) {
    float r = 1.0f;
    float px = ((float)x + 0.5f) * 0.5f - 0.5f, py = ((float)(w.y0 + ly) + 0.5f) * 0.5f - 0.5f;
    if (w.is_ref == 0) {
        const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
        r = sb61_sample_u8(alu, mask, w.GW, w.GH, zx, zy);
        if (r == 0.0f) return false;
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, w.fso, w.tw, w.th, w.GW, w.GH, w.rg, f0, f1, lfv);
        if (sb61_fabs(zx + f0 - 0.5f) > 0.5f || sb61_fabs(zy + f1 - 0.5f) > 0.5f) return false;
        px += f0 * (float)w.W;
        py += f1 * (float)w.H;
    }
    if (!(px >= -0.5f && px < (float)w.W - 0.5f && py >= -0.5f && py < (float)w.H - 0.5f)) return false;
    const int j = sb61_clampi(sb61_wr_lround(px), 0, w.W - 1), i = sb61_clampi(sb61_wr_lround(py), 0, w.H - 1);
    const float dx = 2.0f * ((float)j - px), dy = 2.0f * ((float)i - py);   // the sample's place from here, output pixels
    const float ax = sb61_fabs(dx), ay = sb61_fabs(dy);
    const float t = (1.0f - ax) * (1.0f - ay) * r;
    if (!(t > 0.0f)) return false;
    const int ch = sb61_wr_channel(w, ((i & 1) << 1) | (j & 1));
    const int x1 = sb61_clampi(dx < 0.0f ? x - 1 : x + 1, 0, w.ow - 1), y1 = sb61_clampi(dy < 0.0f ? ly - 1 : ly + 1, 0, w.rows - 1);
    const int o0 = ly * w.ow, o1 = y1 * w.ow;
    float v = (1.0f - ay) * ((1.0f - ax) * y[(o0 + x) * 3 + ch] + ax * y[(o0 + x1) * 3 + ch]) +
              ay * ((1.0f - ax) * y[(o1 + x) * 3 + ch] + ax * y[(o1 + x1) * 3 + ch]);
    if (p.raw != 0) v -= sb61_wr_raw(dn, dnl, w.W, j, i);
    *e = t * v;
    *c = ch;
    return true;
}

// ------------------------------------------------------------------ the tent, one direction (step: 3 along the row, ow x 3 down)
inline void sb61_sr_tent(Sb61SrP p, SB61_DEV const float *in, int x, int ly, bool down, SB61_DEV float *out) {
    const int n = down ? p.w.rows : p.w.ow, a = down ? ly : x;
    const int step = down ? p.w.ow * 3 : 3, base = down ? x * 3 : ly * p.w.ow * 3;
    const int m2 = base + sb61_clampi(a - 2, 0, n - 1) * step, m1 = base + sb61_clampi(a - 1, 0, n - 1) * step;
    const int o = base + a * step;
    const int p1 = base + sb61_clampi(a + 1, 0, n - 1) * step, p2 = base + sb61_clampi(a + 2, 0, n - 1) * step;
    const int i = (ly * p.w.ow + x) * 3;
    for (int c = 0; c < 3; ++c)
        out[i + c] = (in[m2 + c] + in[p2 + c] + 2.0f * (in[m1 + c] + in[p1 + c]) + 3.0f * in[o + c]) * (1.0f / 9.0f);
}

// ------------------------------------------------------------------ encoding: window row out0 + ly -> out row ly
inline void sb61_sr_encode(Sb61SrP p, SB61_DEV const float *y, int x, int ly, SB61_THREAD sb61_u32 *v) {
    const int i = ((p.out0 + ly) * p.w.ow + x) * 3;
    const float num[3] = {y[i], y[i + 1], y[i + 2]}, den[3] = {1.0f, 1.0f, 1.0f};
    sb61_wr_resolve_pixel(p.w, num, den, v);
}
