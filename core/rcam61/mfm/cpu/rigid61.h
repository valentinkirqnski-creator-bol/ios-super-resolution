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
#include <vector>

#include "align63core.h"

namespace a61 {

struct RigidParams {
    int iters = 3;
    float k = 10.0f;            // damping, (gray DN / px)^2 (gray: 12 bit)
    float min_step = 0.02f;     // converged: |X| below this (gray px)
    float max_shift = 1.0f;     // total change of dx, dy against the translation flow (gray px)
    float max_theta = 0.15f;    // total change of theta (rad; 8.6 deg)
};

// f: the final translation flow (gray px, plane 0 dx, 1 dy); refined in place. theta: rad, one per tile, the start in, the result out. Tile (tx, ty)
// covers gray x in [S tx - gox, + T), y in [S ty - goy, + T) (align_frame's windows); the part inside the image is used
inline void rigid_refine(const ra63::Gray16 &I, const ra63::Grad16 &g, const ra63::Gray16 &alt, int S, int T, int gox,
                         int goy, const RigidParams &rp, ra63::TileField &f, std::vector<float> &theta) {
    theta.resize((size_t)f.w * f.h, 0.0f);
    const float half = 0.5f * (float)(T - 1);                       // the centre, from the tile's first pixel
    const float rho = std::sqrt((float)(T * T - 1) / 6.0f);
    const float max_t = rp.max_theta;
    const size_t cap = (size_t)T * T;
    std::vector<float> gx(cap), gy(cap), gt(cap), rx(cap), ry(cap), b(cap), e(cap);
    const int ax0 = alt.x0, ay0 = alt.y0, ax1 = alt.x0 + alt.w - 1, ay1 = alt.y0 + alt.h - 1;
    for (int ty = 0; ty < f.h; ++ty)
        for (int tx = 0; tx < f.w; ++tx) {
            const int wx = S * (f.x0 + tx) - gox, wy = S * (f.y0 + ty) - goy;
            const int x0 = std::max(wx, I.x0), y0 = std::max(wy, I.y0);
            const int x1 = std::min(wx + T, I.x0 + I.w), y1 = std::min(wy + T, I.y0 + I.h);
            if (x1 - x0 < T / 2 || y1 - y0 < T / 2) continue;      // less than half a tile left: keeps its start
            const float cx = (float)wx + half, cy = (float)wy + half;
            int n = 0;
            double A00 = 0, A01 = 0, A02 = 0, A11 = 0, A12 = 0, A22 = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x, ++n) {
                    const float px = (float)x - cx, py = (float)y - cy;
                    const float u = 0.125f * (float)g.ax(x, y), v = 0.125f * (float)g.ay(x, y);   // stored x 8
                    const float w = (v * px - u * py) / rho;
                    rx[n] = px; ry[n] = py; gx[n] = u; gy[n] = v; gt[n] = w;
                    b[n] = (float)I.at(x, y);
                    A00 += u * u; A01 += u * v; A02 += u * w; A11 += v * v; A12 += v * w; A22 += w * w;
                }
            const double inv = 1.0 / n;
            A00 = A00 * inv + rp.k; A11 = A11 * inv + rp.k; A22 = A22 * inv + rp.k;
            A01 *= inv; A02 *= inv; A12 *= inv;
            // (A + k I)^-1 by cofactors; det >= k^3 > 0
            const double c00 = A11 * A22 - A12 * A12, c01 = A02 * A12 - A01 * A22, c02 = A01 * A12 - A02 * A11;
            const double c11 = A00 * A22 - A02 * A02, c12 = A01 * A02 - A00 * A12, c22 = A00 * A11 - A01 * A01;
            const double rdet = inv / (A00 * c00 + A01 * c01 + A02 * c02);
            auto residual = [&](float dx, float dy, float t) {
                const float c = std::cos(t), s = std::sin(t);
                double sum = 0;
                for (int i = 0; i < n; ++i) {
                    float X = cx + dx + c * rx[i] - s * ry[i], Y = cy + dy + s * rx[i] + c * ry[i];
                    X = std::min(std::max(X, (float)ax0), (float)ax1);
                    Y = std::min(std::max(Y, (float)ay0), (float)ay1);
                    const int ix = std::min((int)std::floor(X), ax1 - 1), iy = std::min((int)std::floor(Y), ay1 - 1);
                    const float fx = X - (float)ix, fy = Y - (float)iy;
                    const uint16_t *p = &alt.px[(size_t)(iy - ay0) * alt.w + (ix - ax0)], *q = p + alt.w;
                    const float top = (float)p[0] + fx * ((float)p[1] - (float)p[0]);
                    const float bot = (float)q[0] + fx * ((float)q[1] - (float)q[0]);
                    e[i] = top + fy * (bot - top) - b[i];
                    sum += e[i] * e[i];
                }
                return sum;
            };
            const float d0x = f.p[0][(size_t)ty * f.w + tx], d0y = f.p[1][(size_t)ty * f.w + tx];
            if (!std::isfinite(d0x) || !std::isfinite(d0y)) continue;
            const float t0 = theta[(size_t)ty * f.w + tx];
            float dx = d0x, dy = d0y, t = t0;
            double best = residual(dx, dy, t);
            for (int it = 0; it < rp.iters; ++it) {
                double B0 = 0, B1 = 0, B2 = 0;
                for (int i = 0; i < n; ++i) { B0 += gx[i] * e[i]; B1 += gy[i] * e[i]; B2 += gt[i] * e[i]; }
                const float ax = (float)((c00 * B0 + c01 * B1 + c02 * B2) * rdet);
                const float ay = (float)((c01 * B0 + c11 * B1 + c12 * B2) * rdet);
                const float at = (float)((c02 * B0 + c12 * B1 + c22 * B2) * rdet) / rho;
                if (ax * ax + ay * ay + at * at * rho * rho < rp.min_step * rp.min_step) break;
                const float nt = std::min(std::max(t - at, t0 - max_t), t0 + max_t);
                const float c = std::cos(nt), s = std::sin(nt);
                const float nx = std::min(std::max(dx - (c * ax - s * ay), d0x - rp.max_shift), d0x + rp.max_shift);
                const float ny = std::min(std::max(dy - (s * ax + c * ay), d0y - rp.max_shift), d0y + rp.max_shift);
                const double cost = residual(nx, ny, nt);
                if (!(cost < best)) break;
                best = cost;
                dx = nx; dy = ny; t = nt;
            }
            f.p[0][(size_t)ty * f.w + tx] = dx;
            f.p[1][(size_t)ty * f.w + tx] = dy;
            theta[(size_t)ty * f.w + tx] = t;
        }
}

}  // namespace a61
