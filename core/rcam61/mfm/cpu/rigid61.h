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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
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

#define RIGID61_INL __attribute__((always_inline))
#define RIGID61_R __restrict   // GCC / Clang (their vector types are used below)

// Four tiles are refined side by side, one per vector lane. Every sum below runs strictly in pixel order (its rounding
// depends on it), so an addition has to wait for the one before it: with four tiles per addition nothing else has to.
constexpr int kRigidLanes = 4;
typedef float RigidF4 __attribute__((vector_size(16), aligned(4)));
typedef double RigidD4 __attribute__((vector_size(32)));
typedef int32_t RigidI4 __attribute__((vector_size(16)));
typedef uint32_t RigidU4 __attribute__((vector_size(16)));
typedef int64_t RigidL2 __attribute__((vector_size(16)));
typedef uint16_t RigidH4 __attribute__((vector_size(8), aligned(2)));
inline RigidF4 rigid_load4(const uint16_t *p) { return __builtin_convertvector(__builtin_convertvector(*(const RigidH4 *)p, RigidI4), RigidF4); }

// w[l][i] (lane l, pixel i) -> o[4 i + l]; n: a multiple of 4
inline void rigid_interleave(const float *const w[kRigidLanes], int n, float *RIGID61_R o) {
    for (int i = 0; i < n; i += 4) {
        const RigidF4 a = *(const RigidF4 *)(w[0] + i), b = *(const RigidF4 *)(w[1] + i), c = *(const RigidF4 *)(w[2] + i),
                      d = *(const RigidF4 *)(w[3] + i);
        const RigidF4 p = __builtin_shufflevector(a, b, 0, 4, 1, 5), q = __builtin_shufflevector(a, b, 2, 6, 3, 7);
        const RigidF4 r = __builtin_shufflevector(c, d, 0, 4, 1, 5), s = __builtin_shufflevector(c, d, 2, 6, 3, 7);
        *(RigidF4 *)(o + 4 * i) = __builtin_shufflevector(p, r, 0, 1, 4, 5);
        *(RigidF4 *)(o + 4 * i + 4) = __builtin_shufflevector(p, r, 2, 3, 6, 7);
        *(RigidF4 *)(o + 4 * i + 8) = __builtin_shufflevector(q, s, 0, 1, 4, 5);
        *(RigidF4 *)(o + 4 * i + 12) = __builtin_shufflevector(q, s, 2, 3, 6, 7);
    }
}

// one tile's residuals e = alt(W(x)) - base(x), W(x) = (ox, oy) + R r clamped to the alt image. The tile is stored as
// rows of tp floats; its pixels inside the base image are columns [c0, c1), rows [r0, r1), the others keep e = 0.
// rel: the pixel positions relative to the centre (the same along x and y)
struct RigidAlt {
    const uint16_t *px;
    int w, x0, y0, x1, y1;            // x1, y1: the last column / row
};
inline void rigid_residual(const RigidAlt &A, const float *RIGID61_R rel, const float *RIGID61_R b, int tp, int c0, int c1, int r0,
                           int r1, float ox, float oy, float c, float s, float *RIGID61_R e) {
    // x + c rx - s ry, y + s rx + c ry: the first two terms depend on the column alone
    float colx[128], coly[128];
    for (int i = c0; i < c1; ++i) { colx[i] = ox + c * rel[i]; coly[i] = oy + s * rel[i]; }
    // positions grow or fall steadily along rows and columns (also rounded), so the corners bound the tile
    float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f;
    for (int k = 0; k < 4; ++k) {
        const int i = k & 1 ? c1 - 1 : c0, j = k & 2 ? r1 - 1 : r0;
        const float X = colx[i] - s * rel[j], Y = coly[i] + c * rel[j];
        lox = std::min(lox, X); hix = std::max(hix, X);
        loy = std::min(loy, Y); hiy = std::max(hiy, Y);
    }
    const bool inside = lox >= (float)std::max(A.x0, 0) && hix < (float)A.x1 && loy >= (float)std::max(A.y0, 0) && hiy < (float)A.y1;
    const float lx = (float)A.x0, hx = (float)A.x1, ly = (float)A.y0, hy = (float)A.y1;
    auto pixel = [&](float X, float Y, int o) {
        X = std::min(std::max(X, lx), hx);
        Y = std::min(std::max(Y, ly), hy);
        const int ix = std::min((int)std::floor(X), A.x1 - 1), iy = std::min((int)std::floor(Y), A.y1 - 1);
        const float fx = X - (float)ix, fy = Y - (float)iy;
        const uint16_t *p = A.px + (ptrdiff_t)(iy - A.y0) * A.w + (ix - A.x0), *q = p + A.w;
        const float v00 = (float)p[0], v01 = (float)p[1], v10 = (float)q[0], v11 = (float)q[1];
        const float top = v00 + fx * (v01 - v00), bot = v10 + fx * (v11 - v10);
        e[o] = top + fy * (bot - top) - b[o];
    };
    for (int r = r0; r < r1; ++r) {
        const float srx = s * rel[r], cry = c * rel[r];
        const int o = r * tp;
        int i = c0;
        if (inside)
            for (; i + 4 <= c1; i += 4) {
                const RigidF4 X = *(const RigidF4 *)(colx + i) - srx, Y = *(const RigidF4 *)(coly + i) + cry;
                const RigidI4 ix = __builtin_convertvector(X, RigidI4), iy = __builtin_convertvector(Y, RigidI4);   // not negative: the floor
                const RigidF4 fx = X - __builtin_convertvector(ix, RigidF4), fy = Y - __builtin_convertvector(iy, RigidF4);
                const int kx = ix[0], ky = iy[0];
                const uint16_t *p = A.px + (ptrdiff_t)(ky - A.y0) * A.w + (kx - A.x0), *q = p + A.w;
                const RigidL2 away = (RigidL2)((ix - (kx + RigidI4{0, 1, 2, 3})) | (iy - ky));
                RigidF4 v00, v01, v10, v11;
                if ((away[0] | away[1]) == 0) {                    // four neighbours of one row
                    v00 = rigid_load4(p); v01 = rigid_load4(p + 1);
                    v10 = rigid_load4(q); v11 = rigid_load4(q + 1);
                } else {                                           // two neighbours per read, the left one in the low half
                    RigidU4 t, u;
                    for (int j = 0; j < 4; ++j) {
                        const uint16_t *pj = A.px + (ptrdiff_t)(iy[j] - A.y0) * A.w + (ix[j] - A.x0);
                        uint32_t v;
                        std::memcpy(&v, pj, 4); t[j] = v;
                        std::memcpy(&v, pj + A.w, 4); u[j] = v;
                    }
                    v00 = __builtin_convertvector((RigidI4)(t & 0xffffu), RigidF4); v01 = __builtin_convertvector((RigidI4)(t >> 16), RigidF4);
                    v10 = __builtin_convertvector((RigidI4)(u & 0xffffu), RigidF4); v11 = __builtin_convertvector((RigidI4)(u >> 16), RigidF4);
                }
                const RigidF4 top = v00 + fx * (v01 - v00), bot = v10 + fx * (v11 - v10);
                *(RigidF4 *)(e + o + i) = top + fy * (bot - top) - *(const RigidF4 *)(b + o + i);
            }
        for (; i < c1; ++i) pixel(colx[i] - srx, coly[i] + cry, o + i);
    }
}

// f: the final translation flow (gray px, plane 0 dx, 1 dy); refined in place. theta: rad, one per tile, the start in, the result out. Tile (tx, ty)
// covers gray x in [S tx - gox, + T), y in [S ty - goy, + T) (align_frame's windows); the part inside the image is used
inline void rigid_refine(const ra63::Gray16 &I, const ra63::Grad16 &g, const ra63::Gray16 &alt, int S, int T, int gox,
                         int goy, const RigidParams &rp, ra63::TileField &f, std::vector<float> &theta) {
    theta.resize((size_t)f.w * f.h, 0.0f);
    if (T > 128) throw std::runtime_error("rigid flow: unsupported tile size");
    const float half = 0.5f * (float)(T - 1);                       // the centre, from the tile's first pixel
    const float rho = std::sqrt((float)(T * T - 1) / 6.0f);
    const float max_t = rp.max_theta;
    const int tp = (T + 3) & ~3, cap = tp * T;                      // a tile's stored row length and size
    const RigidAlt A{alt.px.data(), alt.w, alt.x0, alt.y0, alt.x0 + alt.w - 1, alt.y0 + alt.h - 1};
    std::vector<float> rel((size_t)tp, 0.0f);
    for (int i = 0; i < T; ++i) rel[(size_t)i] = (float)i - half;
    struct Tile {
        float *gx, *gy, *gt, *b, *e;  // tp x T; pixels outside the base image are 0 everywhere and add nothing
        size_t at;                    // index in the field
        int c0, c1, r0, r1, n;
        float cx, cy, d0x, d0y, t0, dx, dy, t, nx, ny, nt;
        double c00, c01, c02, c11, c12, c22, rdet, best, B[3];
    };
    par61::rows(f.h, 4, [&](int ja, int jb) {
    std::vector<float> buf((size_t)cap * (5 * kRigidLanes + 4 * kRigidLanes));
    float *pp = buf.data();
    auto take = [&](int k) { float *q = pp; pp += (size_t)cap * k; return q; };
    Tile L[kRigidLanes];
    for (Tile &q : L) { q.gx = take(1); q.gy = take(1); q.gt = take(1); q.b = take(1); q.e = take(1); }
    float *GX = take(4), *GY = take(4), *GT = take(4), *E = take(4);   // the lanes side by side
    int nl = 0;
    auto run = [&]() {                // refines the nl tiles collected in L (the unused lanes hold an older tile)
        const float *w[kRigidLanes];
        for (int l = 0; l < kRigidLanes; ++l) w[l] = L[l].gx;
        rigid_interleave(w, cap, GX);
        for (int l = 0; l < kRigidLanes; ++l) w[l] = L[l].gy;
        rigid_interleave(w, cap, GY);
        for (int l = 0; l < kRigidLanes; ++l) w[l] = L[l].gt;
        rigid_interleave(w, cap, GT);
        for (int l = 0; l < kRigidLanes; ++l) w[l] = L[l].e;
        {
            RigidD4 a00{}, a01{}, a02{}, a11{}, a12{}, a22{};
            for (int i = 0; i < cap; ++i) {
                const RigidF4 u = *(const RigidF4 *)(GX + 4 * i), v = *(const RigidF4 *)(GY + 4 * i), z = *(const RigidF4 *)(GT + 4 * i);
                a00 += __builtin_convertvector(u * u, RigidD4);
                a01 += __builtin_convertvector(u * v, RigidD4);
                a02 += __builtin_convertvector(u * z, RigidD4);
                a11 += __builtin_convertvector(v * v, RigidD4);
                a12 += __builtin_convertvector(v * z, RigidD4);
                a22 += __builtin_convertvector(z * z, RigidD4);
            }
            for (int l = 0; l < nl; ++l) {
                Tile &q = L[l];
                const double inv = 1.0 / q.n;
                const double A00 = a00[l] * inv + rp.k, A11 = a11[l] * inv + rp.k, A22 = a22[l] * inv + rp.k;
                const double A01 = a01[l] * inv, A02 = a02[l] * inv, A12 = a12[l] * inv;
                // (A + k I)^-1 by cofactors; det >= k^3 > 0
                q.c00 = A11 * A22 - A12 * A12; q.c01 = A02 * A12 - A01 * A22; q.c02 = A01 * A12 - A02 * A11;
                q.c11 = A00 * A22 - A02 * A02; q.c12 = A01 * A02 - A00 * A12; q.c22 = A00 * A11 - A01 * A01;
                q.rdet = inv / (A00 * q.c00 + A01 * q.c01 + A02 * q.c02);
                q.dx = q.nx = q.d0x; q.dy = q.ny = q.d0y; q.t = q.nt = q.t0;
            }
        }
        // the tiles in act at their proposed motion (nx, ny, nt): sums of e^2 and gradient x e
        int act[kRigidLanes], na = 0;
        RigidD4 S[4];
        auto residuals = [&]() {
            for (int a = 0; a < na; ++a) {
                Tile &q = L[act[a]];
                rigid_residual(A, rel.data(), q.b, tp, q.c0, q.c1, q.r0, q.r1, q.cx + q.nx, q.cy + q.ny, std::cos(q.nt), std::sin(q.nt), q.e);
            }
            rigid_interleave(w, cap, E);
            RigidD4 s0{}, s1{}, s2{}, s3{};
            for (int i = 0; i < cap; ++i) {
                const RigidF4 e = *(const RigidF4 *)(E + 4 * i);
                s0 += __builtin_convertvector(e * e, RigidD4);
                s1 += __builtin_convertvector(*(const RigidF4 *)(GX + 4 * i) * e, RigidD4);
                s2 += __builtin_convertvector(*(const RigidF4 *)(GY + 4 * i) * e, RigidD4);
                s3 += __builtin_convertvector(*(const RigidF4 *)(GT + 4 * i) * e, RigidD4);
            }
            S[0] = s0; S[1] = s1; S[2] = s2; S[3] = s3;
        };
        for (int l = 0; l < nl; ++l) act[na++] = l;
        residuals();
        for (int l = 0; l < nl; ++l) {
            Tile &q = L[l];
            q.best = S[0][l];
            for (int k = 0; k < 3; ++k) q.B[k] = S[k + 1][l];
        }
        for (int it = 0; it < rp.iters; ++it) {
            int m = 0;
            for (int a = 0; a < na; ++a) {
                Tile &q = L[act[a]];
                const double B0 = q.B[0], B1 = q.B[1], B2 = q.B[2];
                const float ax = (float)((q.c00 * B0 + q.c01 * B1 + q.c02 * B2) * q.rdet);
                const float ay = (float)((q.c01 * B0 + q.c11 * B1 + q.c12 * B2) * q.rdet);
                const float at = (float)((q.c02 * B0 + q.c12 * B1 + q.c22 * B2) * q.rdet) / rho;
                if (ax * ax + ay * ay + at * at * rho * rho < rp.min_step * rp.min_step) continue;   // converged
                q.nt = std::min(std::max(q.t - at, q.t0 - max_t), q.t0 + max_t);
                const float c = std::cos(q.nt), s = std::sin(q.nt);
                q.nx = std::min(std::max(q.dx - (c * ax - s * ay), q.d0x - rp.max_shift), q.d0x + rp.max_shift);
                q.ny = std::min(std::max(q.dy - (s * ax + c * ay), q.d0y - rp.max_shift), q.d0y + rp.max_shift);
                act[m++] = act[a];
            }
            na = m;
            if (na == 0) break;
            residuals();
            m = 0;
            for (int a = 0; a < na; ++a) {
                const int l = act[a];
                Tile &q = L[l];
                if (!(S[0][l] < q.best)) continue;   // no better: the step is dropped, the tile is done
                q.best = S[0][l];
                for (int k = 0; k < 3; ++k) q.B[k] = S[k + 1][l];
                q.dx = q.nx; q.dy = q.ny; q.t = q.nt;
                act[m++] = l;
            }
            na = m;
        }
        for (int l = 0; l < nl; ++l) {
            f.p[0][L[l].at] = L[l].dx;
            f.p[1][L[l].at] = L[l].dy;
            theta[L[l].at] = L[l].t;
        }
        nl = 0;
    };
    for (int ty = ja; ty < jb; ++ty)
        for (int tx = 0; tx < f.w; ++tx) {
            const int wx = S * (f.x0 + tx) - gox, wy = S * (f.y0 + ty) - goy;
            const int x0 = std::max(wx, I.x0), y0 = std::max(wy, I.y0);
            const int x1 = std::min(wx + T, I.x0 + I.w), y1 = std::min(wy + T, I.y0 + I.h);
            if (x1 - x0 < T / 2 || y1 - y0 < T / 2) continue;      // less than half a tile left: keeps its start
            const size_t at = (size_t)ty * f.w + tx;
            if (!std::isfinite(f.p[0][at]) || !std::isfinite(f.p[1][at])) continue;
            Tile &q = L[nl];
            q.at = at;
            q.cx = (float)wx + half; q.cy = (float)wy + half;
            q.d0x = f.p[0][at]; q.d0y = f.p[1][at]; q.t0 = theta[at];
            q.c0 = x0 - wx; q.c1 = x1 - wx; q.r0 = y0 - wy; q.r1 = y1 - wy;
            q.n = (x1 - x0) * (y1 - y0);
            if (q.n != cap)
                for (float *z : {q.gx, q.gy, q.gt, q.b, q.e}) std::memset(z, 0, (size_t)cap * 4);
            for (int r = q.r0; r < q.r1; ++r) {
                const size_t o = (size_t)(wy + r - g.y0) * g.w - g.x0 + wx, oi = (size_t)(wy + r - I.y0) * I.w - I.x0 + wx;
                const float py = rel[(size_t)r], *RIGID61_R pr = rel.data();
                const int16_t *RIGID61_R gu = g.gx.data() + o, *RIGID61_R gv = g.gy.data() + o;
                const uint16_t *RIGID61_R im = I.px.data() + oi;
                float *RIGID61_R gx = q.gx + r * tp, *RIGID61_R gy = q.gy + r * tp, *RIGID61_R gt = q.gt + r * tp, *RIGID61_R b = q.b + r * tp;
                auto fill = [&](int a, int e) RIGID61_INL {
                    for (int i = a; i < e; ++i) {
                        const float u = 0.125f * (float)gu[i], v = 0.125f * (float)gv[i];   // stored x 8
                        gx[i] = u; gy[i] = v;
                        gt[i] = (v * pr[i] - u * py) / rho;
                        b[i] = (float)im[i];
                    }
                };
                if (q.c0 == 0 && q.c1 == 16) fill(0, 16);          // the usual tile: a constant count
                else fill(q.c0, q.c1);
            }
            if (++nl == kRigidLanes) run();
        }
    if (nl > 0) run();
    });
}

}  // namespace a61
