// rigid61.h - Rigid Flow (EngineOptions::rigid_flow; not part of the reference): the last alignment stage refines every
// tile of the final flow grid with a rigid motion (dx, dy, theta) instead of a translation. Block matching, the pyramid
// and the upsampling stay translation only: over one tile a hand-held roll of a few degrees moves the corners by less
// than a pixel, so they still find the right place and theta can start at 0 here (at the frame's roll when Global
// Pre-Alignment, prealign61.h, found one).
//
// Tile i covers T x T gray px with the centre c. Warp of a base position x, with r = x - c:
//     W(x; d, t) = c + d + R(t) r,   R(t) = [cos t, -sin t; sin t, cos t].
// Inverse compositional ICA: gradients and the 3x3 matrix A come from the base tile once; per iteration, with
// e = alt(W(x)) - base(x) and J = [gx, gy, (gy rx - gx ry) / rho],
//     (A + k I) X = B,   A = mean J^T J,   B = mean J^T e,   X = (ax, ay, at rho),
// and the warp is composed with the INVERSE of the increment. Unlike for a translation that is not a subtraction:
//     W o W(X)^-1:   t' = t - at,   d' = d - R(t') (ax, ay).
// rho = the tile's RMS radius: the third unknown is then in pixels like the other two, and one k damps all three.
// Stability: k I keeps the system positive definite (flat tiles and edges give a small step, never a wild one); the total
// change of the translation is clipped to +-1 px per axis and theta to +-max_theta around its start; an
// iteration that does not lower the squared error is dropped and ends the tile; a step below min_step ends it too.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "align63core.h"
#include "par61.h"

namespace a61 {

struct RigidParams {
    int iters = 3;
    float k = 10.0f;            // damping, (gray DN / px)^2 (gray: 12 bit)
    float min_step = 0.02f;     // converged: |X| below this (gray px)
    float max_shift = 1.0f;     // total change of dx, dy against the translation flow (gray px)
    float max_theta = 0.15f;    // total change of theta (rad; 8.6 deg)
};

#if defined(__GNUC__) || defined(__clang__)
#define RIGID61_R __restrict
#else
#define RIGID61_R
#endif

// the warped positions (ox, oy) + R r, clamped to the alt image [ax0, ax1] x [ay0, ay1]: fraction and pixel index of the
// upper left of the four neighbours. Plain arrays that do not overlap, so the loop runs on several pixels at once
inline void rigid_coords(const float *RIGID61_R rx, const float *RIGID61_R ry, int n, float ox, float oy, float c, float s,
                         int ax0, int ay0, int ax1, int ay1, int aw, float *RIGID61_R fx, float *RIGID61_R fy, int *RIGID61_R at0) {
    const float lx = (float)ax0, hx = (float)ax1, ly = (float)ay0, hy = (float)ay1;
    for (int i = 0; i < n; ++i) {
        float X = ox + c * rx[i] - s * ry[i], Y = oy + s * rx[i] + c * ry[i];
        X = std::min(std::max(X, lx), hx);
        Y = std::min(std::max(Y, ly), hy);
        const int tx0 = (int)X, ty0 = (int)Y;                       // floor: truncated, minus 1 when that is above
        const int ix = std::min(tx0 - ((float)tx0 > X ? 1 : 0), ax1 - 1);
        const int iy = std::min(ty0 - ((float)ty0 > Y ? 1 : 0), ay1 - 1);
        fx[i] = X - (float)ix;
        fy[i] = Y - (float)iy;
        at0[i] = (iy - ay0) * aw + (ix - ax0);
    }
}

// e = alt(W(x)) - base(x) at those positions; returns the sum of e^2 and leaves the sums of gradient x e of the same warp
// in B (the next iteration's right-hand side), so all four run through the pixels once
inline double rigid_residual(const uint16_t *ap, int aw, const int *RIGID61_R at0, const float *RIGID61_R fx, const float *RIGID61_R fy,
                             const float *RIGID61_R b, const float *RIGID61_R gx, const float *RIGID61_R gy, const float *RIGID61_R gt,
                             int n, uint32_t *RIGID61_R top2, uint32_t *RIGID61_R bot2, float *RIGID61_R w4, double B[3]) {
    for (int i = 0; i < n; ++i) {   // two neighbours per read (little-endian: the left one in the low half)
        std::memcpy(&top2[i], ap + at0[i], 4);
        std::memcpy(&bot2[i], ap + at0[i] + aw, 4);
    }
    for (int i = 0; i < n; ++i) {
        const float v00 = (float)(int)(top2[i] & 0xffffu), v01 = (float)(int)(top2[i] >> 16);
        const float v10 = (float)(int)(bot2[i] & 0xffffu), v11 = (float)(int)(bot2[i] >> 16);
        const float top = v00 + fx[i] * (v01 - v00);
        const float bot = v10 + fx[i] * (v11 - v10);
        const float e = top + fy[i] * (bot - top) - b[i];
        w4[4 * i] = e * e;
        w4[4 * i + 1] = gx[i] * e;
        w4[4 * i + 2] = gy[i] * e;
        w4[4 * i + 3] = gt[i] * e;
    }
    // four running sums, each strictly in pixel order (their rounding depends on it), two per register
#if defined(__GNUC__) || defined(__clang__)
    typedef float F2 __attribute__((vector_size(8)));
    typedef double D2 __attribute__((vector_size(16)));
    D2 s0 = {0.0, 0.0}, s1 = {0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        F2 p, q;
        std::memcpy(&p, &w4[4 * i], 8);
        std::memcpy(&q, &w4[4 * i + 2], 8);
        s0 += __builtin_convertvector(p, D2);
        s1 += __builtin_convertvector(q, D2);
    }
    const double sum = s0[0];
    B[0] = s0[1]; B[1] = s1[0]; B[2] = s1[1];
#else
    double sum = 0;
    B[0] = B[1] = B[2] = 0;
    for (int i = 0; i < n; ++i) {
        sum += w4[4 * i];
        B[0] += w4[4 * i + 1];
        B[1] += w4[4 * i + 2];
        B[2] += w4[4 * i + 3];
    }
#endif
    return sum;
}

// f: the final translation flow (gray px, plane 0 dx, 1 dy); refined in place. theta: rad, one per tile, the start in, the result out. Tile (tx, ty)
// covers gray x in [S tx - gox, + T), y in [S ty - goy, + T) (align_frame's windows); the part inside the image is used
inline void rigid_refine(const ra63::Gray16 &I, const ra63::Grad16 &g, const ra63::Gray16 &alt, int S, int T, int gox,
                         int goy, const RigidParams &rp, ra63::TileField &f, std::vector<float> &theta) {
    theta.resize((size_t)f.w * f.h, 0.0f);
    const float half = 0.5f * (float)(T - 1);                       // the centre, from the tile's first pixel
    const float rho = std::sqrt((float)(T * T - 1) / 6.0f);
    const float max_t = rp.max_theta;
    const size_t cap = (size_t)T * T;
    const int ax0 = alt.x0, ay0 = alt.y0, ax1 = alt.x0 + alt.w - 1, ay1 = alt.y0 + alt.h - 1;
    // The per-pixel arithmetic runs over whole arrays; the sums are taken one term after another in pixel order, as their
    // rounding depends on it.
    par61::rows(f.h, 4, [&](int ja, int jb) {
    std::vector<float> buf(cap * 12);
    std::vector<int> ibuf(cap);
    std::vector<uint32_t> pbuf(cap * 2);
    float *pp = buf.data();
    auto take = [&]() { float *q = pp; pp += cap; return q; };
    float *gx = take(), *gy = take(), *gt = take(), *rx = take(), *ry = take(), *b = take(), *fx = take(), *fy = take(), *w4 = pp;
    uint32_t *top2 = pbuf.data(), *bot2 = top2 + cap;
    int *at0 = ibuf.data();
    for (int ty = ja; ty < jb; ++ty)
        for (int tx = 0; tx < f.w; ++tx) {
            const int wx = S * (f.x0 + tx) - gox, wy = S * (f.y0 + ty) - goy;
            const int x0 = std::max(wx, I.x0), y0 = std::max(wy, I.y0);
            const int x1 = std::min(wx + T, I.x0 + I.w), y1 = std::min(wy + T, I.y0 + I.h);
            if (x1 - x0 < T / 2 || y1 - y0 < T / 2) continue;      // less than half a tile left: keeps its start
            const float cx = (float)wx + half, cy = (float)wy + half;
            const int m = x1 - x0, n = m * (y1 - y0);
            for (int y = y0, o = 0; y < y1; ++y, o += m) {
                const int16_t *pu = &g.gx[(size_t)(y - g.y0) * g.w + (x0 - g.x0)], *pv = &g.gy[(size_t)(y - g.y0) * g.w + (x0 - g.x0)];
                const uint16_t *pi = &I.px[(size_t)(y - I.y0) * I.w + (x0 - I.x0)];
                const float py = (float)y - cy;
                for (int i = 0; i < m; ++i) {
                    const float px = (float)(x0 + i) - cx;
                    const float u = 0.125f * (float)pu[i], v = 0.125f * (float)pv[i];   // stored x 8
                    rx[o + i] = px; ry[o + i] = py; gx[o + i] = u; gy[o + i] = v;
                    gt[o + i] = (v * px - u * py) / rho;
                    b[o + i] = (float)pi[i];
                }
            }
            double A00 = 0, A01 = 0, A02 = 0, A11 = 0, A12 = 0, A22 = 0;
            for (int i = 0; i < n; ++i) {
                const float u = gx[i], v = gy[i], w = gt[i];
                A00 += u * u; A01 += u * v; A02 += u * w; A11 += v * v; A12 += v * w; A22 += w * w;
            }
            const double inv = 1.0 / n;
            A00 = A00 * inv + rp.k; A11 = A11 * inv + rp.k; A22 = A22 * inv + rp.k;
            A01 *= inv; A02 *= inv; A12 *= inv;
            // (A + k I)^-1 by cofactors; det >= k^3 > 0
            const double c00 = A11 * A22 - A12 * A12, c01 = A02 * A12 - A01 * A22, c02 = A01 * A12 - A02 * A11;
            const double c11 = A00 * A22 - A02 * A02, c12 = A01 * A02 - A00 * A12, c22 = A00 * A11 - A01 * A01;
            const double rdet = inv / (A00 * c00 + A01 * c01 + A02 * c02);
            auto residual = [&](float dx, float dy, float t, double B[3]) {
                rigid_coords(rx, ry, n, cx + dx, cy + dy, std::cos(t), std::sin(t), ax0, ay0, ax1, ay1, alt.w, fx, fy, at0);
                return rigid_residual(alt.px.data(), alt.w, at0, fx, fy, b, gx, gy, gt, n, top2, bot2, w4, B);
            };
            const float d0x = f.p[0][(size_t)ty * f.w + tx], d0y = f.p[1][(size_t)ty * f.w + tx];
            if (!std::isfinite(d0x) || !std::isfinite(d0y)) continue;
            const float t0 = theta[(size_t)ty * f.w + tx];
            float dx = d0x, dy = d0y, t = t0;
            double B[3], Bn[3];
            double best = residual(dx, dy, t, B);
            for (int it = 0; it < rp.iters; ++it) {
                const double B0 = B[0], B1 = B[1], B2 = B[2];
                const float ax = (float)((c00 * B0 + c01 * B1 + c02 * B2) * rdet);
                const float ay = (float)((c01 * B0 + c11 * B1 + c12 * B2) * rdet);
                const float at = (float)((c02 * B0 + c12 * B1 + c22 * B2) * rdet) / rho;
                if (ax * ax + ay * ay + at * at * rho * rho < rp.min_step * rp.min_step) break;
                const float nt = std::min(std::max(t - at, t0 - max_t), t0 + max_t);
                const float c = std::cos(nt), s = std::sin(nt);
                const float nx = std::min(std::max(dx - (c * ax - s * ay), d0x - rp.max_shift), d0x + rp.max_shift);
                const float ny = std::min(std::max(dy - (s * ax + c * ay), d0y - rp.max_shift), d0y + rp.max_shift);
                const double cost = residual(nx, ny, nt, Bn);
                if (!(cost < best)) break;
                best = cost;
                B[0] = Bn[0]; B[1] = Bn[1]; B[2] = Bn[2];
                dx = nx; dy = ny; t = nt;
            }
            f.p[0][(size_t)ty * f.w + tx] = dx;
            f.p[1][(size_t)ty * f.w + tx] = dy;
            theta[(size_t)ty * f.w + tx] = t;
        }
    });
}

}  // namespace a61
