// prealign61.h - Global Pre-Alignment (EngineOptions::prealign; not part of the reference): one rigid motion per frame
// (3 DoF: shift + roll) found before the tile aligner. The aligner then runs on the frame resampled by it, so its
// translation-only block matching no longer sees the roll; align_frame composes the motion back into every tile.
//
// Motion of a base position x (gray px, C = the image centre):  G(x) = C + R(phi) (x - C) + t.
//   1. box pyramid of the gray images: 1/4, 1/8, ... until the short side is at most 64 px;
//   2. smallest level: every angle within +-12 deg (1 deg steps) and every shift within +-8 px (of that level), scored by
//      the mean truncated difference over the overlap; the best angles go on;
//   3. those are refined there and one level up, the best one down to 1/4: inverse compositional Gauss-Newton with robust
//      weights (moving objects and parallax count little), damped like rigid61.h, (A + k I) X = B.
// The result is used only when it beats "no motion" on the 1/4 image; otherwise the frame is aligned as without it.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "align63core.h"
#include "par61.h"

namespace a61 {

struct GlobalRigid {
    bool used = false;
    float phi = 0, tx = 0, ty = 0;   // rad, gray px
    float cx = 0, cy = 0;            // C (absolute gray px, pixel centres at integers)
    void map(float x, float y, float &ox, float &oy) const {
        const float c = std::cos(phi), s = std::sin(phi), rx = x - cx, ry = y - cy;
        ox = cx + c * rx - s * ry + tx;
        oy = cy + s * rx + c * ry + ty;
    }
};

struct PreLevel {
    int s = 1, w = 0, h = 0;         // gray px per level px
    float ox = 0, oy = 0;            // position of level px (0, 0) relative to C (gray px)
    std::vector<float> px;
};
using PrePyramid = std::vector<PreLevel>;   // finest (1/4) first

inline PrePyramid pre_pyramid(const ra63::Gray16 &g) {
    PrePyramid p;
    for (int s = 4;; s *= 2) {
        PreLevel l;
        l.s = s; l.w = g.w / s; l.h = g.h / s;
        if (std::min(l.w, l.h) < 24) break;
        l.ox = 0.5f * (float)(s - g.w);
        l.oy = 0.5f * (float)(s - g.h);
        l.px.resize((size_t)l.w * l.h);
        const int f = p.empty() ? 4 : 2;
        const float inv = 1.0f / (float)(f * f);
        for (int y = 0; y < l.h; ++y)
            for (int x = 0; x < l.w; ++x) {
                float a = 0;
                for (int j = 0; j < f; ++j)
                    for (int i = 0; i < f; ++i)
                        a += p.empty() ? (float)g.px[(size_t)(y * f + j) * g.w + x * f + i]
                                       : p.back().px[(size_t)(y * f + j) * p.back().w + x * f + i];
                l.px[(size_t)y * l.w + x] = a * inv;
            }
        p.push_back(std::move(l));
        if (std::min(p.back().w, p.back().h) <= 64) break;
    }
    return p;
}

// bilinear sample at level position (X, Y); false outside
inline bool pre_sample(const PreLevel &l, float X, float Y, float &v) {
    if (!(X >= 0.0f && Y >= 0.0f && X < (float)(l.w - 1) && Y < (float)(l.h - 1))) return false;
    const int ix = (int)X, iy = (int)Y;
    const float fx = X - (float)ix, fy = Y - (float)iy;
    const float *p = &l.px[(size_t)iy * l.w + ix], *q = p + l.w;
    const float a = p[0] + fx * (p[1] - p[0]), b = q[0] + fx * (q[1] - q[0]);
    v = a + fy * (b - a);
    return true;
}

// mean truncated difference over the overlap; huge when less than half of the frame overlaps
inline float pre_cost(const PreLevel &B, const PreLevel &A, const GlobalRigid &g, float cap) {
    const float c = std::cos(g.phi), s = std::sin(g.phi), inv = 1.0f / (float)B.s;
    double sum = 0;
    size_t n = 0;
    for (int y = 0; y < B.h; ++y)
        for (int x = 0; x < B.w; ++x) {
            const float rx = B.ox + (float)(x * B.s), ry = B.oy + (float)(y * B.s);
            float v;
            if (!pre_sample(A, (c * rx - s * ry + g.tx - A.ox) * inv, (s * rx + c * ry + g.ty - A.oy) * inv, v)) continue;
            sum += std::min(std::fabs(v - B.px[(size_t)y * B.w + x]), cap);
            ++n;
        }
    return n * 2 < (size_t)B.w * B.h ? 1e30f : (float)(sum / (double)n);
}

inline void pre_refine(const PreLevel &B, const PreLevel &A, GlobalRigid &g, int iters) {
    const float inv = 1.0f / (float)B.s, rho = std::sqrt(((float)B.w * B.w + (float)B.h * B.h) / 12.0f) * (float)B.s;
    std::vector<float> ab;
    float scale = 0;
    // the residual scale comes from the textured pixels: a large flat sky would set it so low that every edge that is
    // still off counts as an outlier
    double ge = 0;
    auto grad2 = [&](const float *p) {
        const float u = p[1] - p[-1], v = p[B.w] - p[-B.w];
        return u * u + v * v;
    };
    for (int y = 1; y < B.h - 1; ++y)
        for (int x = 1; x < B.w - 1; ++x) ge += grad2(&B.px[(size_t)y * B.w + x]);
    const float gmin = (float)(ge / ((double)(B.w - 2) * (B.h - 2)));
    for (int it = 0; it < iters; ++it) {
        const float c = std::cos(g.phi), s = std::sin(g.phi);
        double H[6] = {0}, b[3] = {0}, W = 0;
        ab.clear();
        for (int y = 1; y < B.h - 1; ++y)
            for (int x = 1; x < B.w - 1; ++x) {
                const float rx = B.ox + (float)(x * B.s), ry = B.oy + (float)(y * B.s);
                float v;
                if (!pre_sample(A, (c * rx - s * ry + g.tx - A.ox) * inv, (s * rx + c * ry + g.ty - A.oy) * inv, v)) continue;
                const float *p = &B.px[(size_t)y * B.w + x];
                const float e = v - p[0];
                if (grad2(p) >= gmin) ab.push_back(std::fabs(e));
                if (it == 0) continue;                          // the first pass only measures the residual scale
                const float u = e / scale, w = 1.0f / ((1.0f + u * u) * (1.0f + u * u));
                const float gx = 0.5f * inv * (p[1] - p[-1]), gy = 0.5f * inv * (p[B.w] - p[-B.w]);
                const float gt = (gy * rx - gx * ry) / rho;
                H[0] += w * gx * gx; H[1] += w * gx * gy; H[2] += w * gx * gt;
                H[3] += w * gy * gy; H[4] += w * gy * gt; H[5] += w * gt * gt;
                b[0] += w * gx * e; b[1] += w * gy * e; b[2] += w * gt * e;
                W += w;
            }
        if (ab.size() < 32) return;
        std::nth_element(ab.begin(), ab.begin() + (long)(ab.size() / 2), ab.end());
        scale = std::max(3.0f * ab[ab.size() / 2], 1.0f);
        if (it == 0) continue;
        const double k = 1e-3 * (H[0] + H[3] + H[5]) + 1e-6 * W;   // damping relative to the image's own gradients
        const double a00 = H[0] + k, a01 = H[1], a02 = H[2], a11 = H[3] + k, a12 = H[4], a22 = H[5] + k;
        const double c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
        const double c11 = a00 * a22 - a02 * a02, c12 = a01 * a02 - a00 * a12, c22 = a00 * a11 - a01 * a01;
        const double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (!(det > 0)) return;
        const float ax = (float)((c00 * b[0] + c01 * b[1] + c02 * b[2]) / det);
        const float ay = (float)((c01 * b[0] + c11 * b[1] + c12 * b[2]) / det);
        const float at = (float)((c02 * b[0] + c12 * b[1] + c22 * b[2]) / det) / rho;
        g.phi -= at;                                            // G o G(X)^-1, as in rigid61.h
        const float cn = std::cos(g.phi), sn = std::sin(g.phi);
        g.tx -= cn * ax - sn * ay;
        g.ty -= sn * ax + cn * ay;
        if (ax * ax + ay * ay + at * at * rho * rho < 1e-4f * (float)(B.s * B.s)) return;
    }
}

inline GlobalRigid global_prealign(const PrePyramid &B, const PrePyramid &A, const ra63::Gray16 &g0) {
    GlobalRigid id;
    id.cx = (float)g0.x0 + 0.5f * (float)(g0.w - 1);
    id.cy = (float)g0.y0 + 0.5f * (float)(g0.h - 1);
    if (B.empty() || B.size() != A.size()) return id;
    const size_t top = B.size() - 1;
    const PreLevel &b = B[top], &a = A[top];
    // truncation: a quarter of the image's mean level
    double m = 0;
    for (float v : b.px) m += v;
    const float cap = std::max(16.0f, 0.25f * (float)(m / (double)b.px.size()));
    const int kDeg = 12, R = 8, NC = 3;
    struct Cand { float cost; GlobalRigid g; };
    std::vector<Cand> cand;
    const int m2 = 2 * R + 1;
    std::vector<Cand> per((size_t)(2 * kDeg + 1), Cand{1e30f, id});   // the best shift of every angle
    par61::rows(2 * kDeg + 1, 1, [&](int da, int db) {
    std::vector<float> rot(b.px.size());
    for (int di = da; di < db; ++di) {
        const int d = di - kDeg;
        // the frame turned by the angle once, then whole-pixel shifts of it: r' = R r + R q s, q = the shift
        const float phi = (float)d * 0.01745329252f, c = std::cos(phi), s = std::sin(phi), inv = 1.0f / (float)b.s;
        for (int y = 0; y < b.h; ++y)
            for (int x = 0; x < b.w; ++x) {
                const float rx = b.ox + (float)(x * b.s), ry = b.oy + (float)(y * b.s);
                float v;
                rot[(size_t)y * b.w + x] =
                    pre_sample(a, (c * rx - s * ry - a.ox) * inv, (s * rx + c * ry - a.oy) * inv, v) ? v : -1.0f;
            }
        Cand best{1e30f, id};
        for (int q = 0; q < m2 * m2; ++q) {
            const int qx = q % m2 - R, qy = q / m2 - R;
            float sum = 0;
            int n = 0;
            for (int y = std::max(0, -qy); y < std::min(b.h, b.h - qy); ++y)
                for (int x = std::max(0, -qx); x < std::min(b.w, b.w - qx); ++x) {
                    const float v = rot[(size_t)(y + qy) * b.w + x + qx];
                    if (v < 0.0f) continue;
                    sum += std::min(std::fabs(v - b.px[(size_t)y * b.w + x]), cap);
                    ++n;
                }
            if (n * 2 < b.w * b.h) continue;
            const float cost = sum / (float)n;
            if (cost < best.cost) {
                best.cost = cost;
                best.g.phi = phi;
                best.g.tx = (c * (float)qx - s * (float)qy) * (float)b.s;
                best.g.ty = (s * (float)qx + c * (float)qy) * (float)b.s;
            }
        }
        per[(size_t)di] = best;
    }
    });
    for (const Cand &x : per)
        if (x.cost < 1e30f) cand.push_back(x);
    if (cand.empty()) return id;
    std::sort(cand.begin(), cand.end(), [](const Cand &p, const Cand &q) { return p.cost < q.cost; });
    if (cand.size() > (size_t)NC) cand.resize((size_t)NC);
    cand.push_back({0.0f, id});                                 // "no motion" is always a start as well
    const size_t mid = top > 0 ? top - 1 : 0;
    par61::rows((int)cand.size(), 1, [&](int ca, int cb) {
    for (int ci = ca; ci < cb; ++ci) {
        Cand &x = cand[(size_t)ci];
        pre_refine(b, a, x.g, 10);
        if (mid != top) pre_refine(B[mid], A[mid], x.g, 10);
        x.cost = pre_cost(B[mid], A[mid], x.g, cap);
    }
    });
    GlobalRigid g = std::min_element(cand.begin(), cand.end(), [](const Cand &p, const Cand &q) { return p.cost < q.cost; })->g;
    for (size_t l = mid; l-- > 0;) pre_refine(B[l], A[l], g, 6);
    if (!std::isfinite(g.phi) || !std::isfinite(g.tx) || !std::isfinite(g.ty) || std::fabs(g.phi) > 0.27f) return id;
    if (!(pre_cost(B[0], A[0], g, cap) < pre_cost(B[0], A[0], id, cap))) return id;
    g.used = true;
    return g;
}

// the frame resampled onto the base's geometry: out(x) = alt(G(x)), bilinear, edges repeated
inline ra63::Gray16 warp_global(const ra63::Gray16 &alt, const GlobalRigid &g) {
    ra63::Gray16 o;
    o.x0 = alt.x0; o.y0 = alt.y0; o.w = alt.w; o.h = alt.h;
    o.px.resize(alt.px.size());
    const float c = std::cos(g.phi), s = std::sin(g.phi);
    const float mx = (float)(alt.w - 1), my = (float)(alt.h - 1);
    par61::rows(alt.h, 16, [&](int ya, int yb) {
    for (int y = ya; y < yb; ++y) {
        float bx, by;
        g.map((float)alt.x0, (float)(alt.y0 + y), bx, by);
        bx -= (float)alt.x0; by -= (float)alt.y0;
        uint16_t *d = &o.px[(size_t)y * alt.w];
        for (int x = 0; x < alt.w; ++x) {
            const float X = std::min(std::max(bx + c * (float)x, 0.0f), mx), Y = std::min(std::max(by + s * (float)x, 0.0f), my);
            const int ix = std::min((int)X, alt.w - 2), iy = std::min((int)Y, alt.h - 2);
            const float fx = X - (float)ix, fy = Y - (float)iy;
            const uint16_t *p = &alt.px[(size_t)iy * alt.w + ix], *q = p + alt.w;
            const float a = (float)p[0] + fx * ((float)p[1] - (float)p[0]), b = (float)q[0] + fx * ((float)q[1] - (float)q[0]);
            d[x] = (uint16_t)(a + fy * (b - a) + 0.5f);
        }
    }
    });
    return o;
}

}  // namespace a61
