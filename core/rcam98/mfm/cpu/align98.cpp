// Own clean-room C++ of the RCam 9.8 MFM merge (started from core/rcam84/mfm; the 9.8 changes are noted inline).
// rcam98_align.cpp - see rcam98_align.h.
#include "align98.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace rcam98 {

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int16_t sat16(int v) { return (int16_t)clampi(v, -32768, 32767); }
inline float fmaf_(float a, float b, float c) { return std::fma(a, b, c); }

// IEEE round-half-to-even of a float to int (ARM frintn / frinti default mode).
inline int round_even(float v) { return (int)std::nearbyint(v); }
// round half away from zero (ARM fcvtas)
inline long round_away(double v) { return std::lround(v); }

// ------------------------------------------------------------ schedule ---
struct Entry {
    bool lk;        // LKPyramidLevel (true) or L1PyramidLevel (false)
    int T;          // tile stride == tile size
    int n;          // LK iterations or L1 radius
    float reach;    // max displacement this entry resolves (level px)
    int factor;     // downsample factor to the next entry
};

int add_factor(float reach) { return 1 << (int)std::floor(std::log2(2.0f * reach)); }

float max_resolvable(const std::vector<Entry> &e) {
    float best = 0.f, cum = 1.f;
    for (const auto &x : e) {
        best = std::max(best, x.reach * cum);
        cum *= (float)x.factor;
    }
    return best;
}

std::vector<Entry> make_schedule(const AlignParams &p) {
    std::vector<Entry> e;
    auto add = [&](bool lk, int T, int n, float reach) {
        e.push_back({lk, T, n, reach, add_factor(reach)});
    };
    int tile = p.tile_size;
    if (p.lk_iters_finest > 0) add(true, tile, p.lk_iters_finest, p.use_l1 ? 0.5f : 1.0f);
    if (p.use_l1) add(false, tile, 1, 1.0f);
    const float maxd = (float)p.max_displacement;
    if (max_resolvable(e) < maxd) {
        int cap = 64;
        do {
            int t = std::max(std::min(cap, tile), 8);
            int radius = (maxd <= 2.0f * max_resolvable(e)) ? 1 : 3;
            if (p.lk_iters_coarser > 0)
                add(true, t, p.lk_iters_coarser, p.use_l1 ? 0.5f : (float)radius);
            if (p.use_l1) add(false, t, radius, (float)radius);
            cap = cap / (radius + 1);
            tile = t;
        } while (max_resolvable(e) < maxd);
    }
    return e;
}

void entry_box(const Entry &e, int x0, int y0, int x1, int y1, int box[4]) {
    const int r = (int)std::ceil(e.reach);
    const double s = (double)e.T;
    const int span = e.T - e.T + 1;  // stride - size + 1 (stride == size here)
    box[0] = (int)std::ceil((double)(x0 + r) / s);
    box[1] = (int)std::ceil((double)(y0 + r) / s);
    box[2] = (int)std::floor((double)(span + x1 - r) / s) - 1;
    box[3] = (int)std::floor((double)(span + y1 - r) / s) - 1;
}

bool box_empty(const int b[4]) { return b[2] < b[0] || b[3] < b[1]; }

// gradients with the kernel's edge replication and int16 saturation
[[maybe_unused]] void gradients(const Gray16 &b, std::vector<int16_t> &gx, std::vector<int16_t> &gy) {
    gx.resize((size_t)b.w * b.h);
    gy.resize((size_t)b.w * b.h);
    for (int y = 0; y < b.h; ++y) {
        const int ym = std::max(y - 1, 0), yp = std::min(y + 1, b.h - 1);
        for (int x = 0; x < b.w; ++x) {
            const int xm = std::max(x - 1, 0), xp = std::min(x + 1, b.w - 1);
            gx[(size_t)y * b.w + x] = sat16(b.px[(size_t)y * b.w + xp] - b.px[(size_t)y * b.w + xm]);
            gy[(size_t)y * b.w + x] = sat16(b.px[(size_t)yp * b.w + x] - b.px[(size_t)ym * b.w + x]);
        }
    }
}

// 2x tent [2,4,2] at input centre (2*ox, 2*oy), input clamped; raw weighted sum
inline int tent_sum(const Gray16 &in, int cx, int cy) {
    static const int w[3] = {2, 4, 2};
    if (cx - 1 >= in.x0 && cy - 1 >= in.y0 && cx + 1 < in.x0 + in.w && cy + 1 < in.y0 + in.h) {   // interior: no clamping
        const int16_t *r1 = &in.px[(size_t)(cy - in.y0) * in.w + (cx - in.x0)], *r0 = r1 - in.w, *r2 = r1 + in.w;
        return 4 * r0[-1] + 8 * r0[0] + 4 * r0[1] + 8 * r1[-1] + 16 * r1[0] + 8 * r1[1] + 4 * r2[-1] + 8 * r2[0] + 4 * r2[1];
    }
    int s = 0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) s += w[a + 1] * w[b + 1] * in.clamped(cx + b, cy + a);
    return s;
}

}  // namespace

// ------------------------------------------------------------ raw -> gray ---
Gray16 raw_to_gray(const RawFrame &f, float scale, int gx0, int gy0, int gw, int gh) {
    const int stride = f.stride ? f.stride : f.width;
    const int qx0 = f.x0 / 2, qy0 = f.y0 / 2;           // quad grid of the raw buffer
    const int qx1 = qx0 + f.width / 2 - 1, qy1 = qy0 + f.height / 2 - 1;
    auto quad = [&](int qx, int qy) -> int {   // 2x2 sum, kept as uint16 like the pipeline
        qx = clampi(qx, qx0, qx1);
        qy = clampi(qy, qy0, qy1);
        const int rx = 2 * qx - f.x0, ry = 2 * qy - f.y0;
        const uint16_t *r0 = f.data + (size_t)ry * stride + rx;
        const uint16_t *r1 = r0 + stride;
        return (int)(uint16_t)((int)r0[0] + r0[1] + r1[0] + r1[1]);
    };
    // 9.8: [1 2 1] as two rounding averages per direction, vertical then horizontal
    auto uh = [](int a, int b) { return (a + b) >> 1; };
    auto urh = [](int a, int b) { return (a + b + 1) >> 1; };
    float bsum = 0.f;
    for (int i = 0; i < 4; ++i) bsum = bsum + f.black[i];
    const float c = scale * 0.25f;
    const float k = fmaf_(-c, bsum, 0.5f);
    Gray16 g;
    g.x0 = gx0; g.y0 = gy0; g.w = gw; g.h = gh;
    g.px.resize((size_t)gw * gh);
    std::vector<int> V((size_t)gw + 2);
    for (int y = 0; y < gh; ++y) {
        const int qy = gy0 + y;
        for (int x = -1; x <= gw; ++x) {
            const int qx = gx0 + x;
            V[(size_t)(x + 1)] = urh(uh(quad(qx, qy - 1), quad(qx, qy + 1)), quad(qx, qy));
        }
        for (int x = 0; x < gw; ++x) {
            const int t = uh(urh(V[(size_t)x], V[(size_t)x + 2]), V[(size_t)x + 1]);
            float v = fmaf_((float)t, c, k);
            v = std::min(std::max(v, -16383.f), 16383.f);
            g.px[(size_t)y * gw + x] = (int16_t)(int)v;   // truncation toward zero
        }
    }
    return g;
}

// ------------------------------------------------------- gray pyramid ---
Gray16 downsample(const Gray16 &in, int factor, int ox0, int oy0, int ow, int oh) {
    Gray16 o;
    o.x0 = ox0; o.y0 = oy0; o.w = ow; o.h = oh;
    o.px.resize((size_t)ow * oh);
    if (factor == 2) {
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x)
                o.px[(size_t)y * ow + x] = (int16_t)((tent_sum(in, 2 * (ox0 + x), 2 * (oy0 + y)) + 32) >> 6);
    } else if (factor == 4) {
        // intermediate (half-res) samples j = 2*o-1 .. 2*o+1, evaluated against
        // the ORIGINAL input (clamped there), never clamped themselves
        Gray16 mid;
        mid.x0 = 2 * ox0 - 1; mid.y0 = 2 * oy0 - 1; mid.w = 2 * ow + 1; mid.h = 2 * oh + 1;
        mid.px.resize((size_t)mid.w * mid.h);
        for (int y = 0; y < mid.h; ++y)
            for (int x = 0; x < mid.w; ++x)
                mid.px[(size_t)y * mid.w + x] =
                    (int16_t)((tent_sum(in, 2 * (mid.x0 + x), 2 * (mid.y0 + y)) + 32) >> 6);
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x)
                o.px[(size_t)y * ow + x] = (int16_t)((tent_sum(mid, 2 * (ox0 + x), 2 * (oy0 + y)) + 32) >> 6);
    } else {
        throw std::runtime_error("unsupported pyramid factor");
    }
    return o;
}

// ---------------------------------------------- structure tensor (base) ---
// 5 planes per tile of the LK box: XX/D, YY/D, XY/D, XI/(D/2), YI/(D/2), D = 4T^2.
// Float summation order reproduces the shipped vector code exactly: 4 row
// slots x 4 column lanes, (row group, column group) order, then
// ((s0+s1)+s2)+s3 and ((l0+l1)+l2)+l3.
void products(const Gray16 &b, int T, const int box[4], std::vector<float> &out) {
    const int nx = box[2] - box[0] + 1, ny = box[3] - box[1] + 1;
    out.assign((size_t)5 * std::max(nx, 0) * std::max(ny, 0), 0.f);
    if (nx <= 0 || ny <= 0) return;
    const float inv[5] = {1.f / (4.f * T * T), 1.f / (4.f * T * T), 1.f / (4.f * T * T),
                          1.f / (2.f * T * T), 1.f / (2.f * T * T)};
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            float acc[5][4][4];
            std::memset(acc, 0, sizeof(acc));
            const int ox = T * tx, oy = T * ty;
            for (int r = 0; r < T; ++r) {
                const int y = oy + r, s = r & 3;
                for (int c = 0; c < T; ++c) {
                    const int x = ox + c, l = c & 3;
                    const int I = b.clamped(x, y);
                    const int gx = sat16(b.clamped(x + 1, y) - b.clamped(x - 1, y));
                    const int gy = sat16(b.clamped(x, y + 1) - b.clamped(x, y - 1));
                    acc[0][s][l] = acc[0][s][l] + (float)(gx * gx);
                    acc[1][s][l] = acc[1][s][l] + (float)(gy * gy);
                    acc[2][s][l] = acc[2][s][l] + (float)(gx * gy);
                    acc[3][s][l] = fmaf_((float)I, (float)gx, acc[3][s][l]);
                    acc[4][s][l] = fmaf_((float)I, (float)gy, acc[4][s][l]);
                }
            }
            // NOTE: within one slot/lane the terms are visited in (row group,
            // column group) order, which is the r/c loop order above.
            const size_t ti = (size_t)(ty - box[1]) * nx + (tx - box[0]);
            for (int k = 0; k < 5; ++k) {
                float v[4];
                // 9.8 reduction: row slots pairwise, then lanes pairwise from the top
                for (int l = 0; l < 4; ++l) v[l] = (acc[k][0][l] + acc[k][1][l]) + (acc[k][2][l] + acc[k][3][l]);
                const float h = (v[3] + v[2]) + (v[1] + v[0]);
                out[(size_t)k * nx * ny + ti] = h * inv[k];
            }
        }
}

// ------------------------------------------------------------ L1 search ---
void l1_search(const Gray16 &base, const Gray16 &alt, const TileField &init, int T, int radius,
               const int box[4], TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int n = 2 * radius + 1;
    std::vector<uint32_t> cost((size_t)n * n);
    const float inv_area = 1.f / (float)(T * T);
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const int ix = round_even(init.clamped(0, tx, ty));
            const int iy = round_even(init.clamped(1, tx, ty));
            const int ox = T * tx, oy = T * ty;
            // speed: every candidate window inside alt -> plain row pointers (the same integer sum)
            const bool inside = ox + ix - radius >= alt.x0 && oy + iy - radius >= alt.y0 &&
                                ox + ix + radius + T <= alt.x0 + alt.w && oy + iy + radius + T <= alt.y0 + alt.h;
            if (inside) {
                const int16_t *bp0 = &base.px[(size_t)(oy - base.y0) * base.w + (ox - base.x0)];
                for (int a = 0; a < n; ++a)
                    for (int b2 = 0; b2 < n; ++b2) {
                        const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
                        const int16_t *ap0 = &alt.px[(size_t)(sy - alt.y0) * alt.w + (sx - alt.x0)];
                        uint32_t s = 0;
                        for (int r = 0; r < T; ++r) {
                            const int16_t *br = bp0 + (size_t)r * base.w, *ar = ap0 + (size_t)r * alt.w;
                            for (int c = 0; c < T; ++c) s += (uint32_t)std::abs((int)br[c] - (int)ar[c]);
                        }
                        cost[(size_t)a * n + b2] = s;
                    }
            } else
            for (int a = 0; a < n; ++a)
                for (int b2 = 0; b2 < n; ++b2) {
                    const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
                    uint32_t s = 0;
                    for (int r = 0; r < T; ++r)
                        for (int c = 0; c < T; ++c)
                            s += (uint32_t)std::abs(base.at(ox + c, oy + r) - alt.clamped(sx + c, sy + r));
                    cost[(size_t)a * n + b2] = s;
                }
            // 9.8: the centre (no extra offset) wins ties; otherwise the first minimum in raster order
            int best = radius * n + radius;
            for (int k = 0; k < n * n; ++k)
                if (cost[k] < cost[best]) best = k;
            const int ky = best / n, kx = best % n;
            const uint32_t c0 = cost[best];
            auto vertex = [&](bool interior, uint32_t cm, uint32_t cp) -> float {
                if (!interior) return 0.f;
                const float den = (float)(uint32_t)(cm + cp) - ((float)c0 + (float)c0);
                const float half = den * 0.5f;
                float v = 0.f;
                if (std::fabs(half) > 1e-6f) v = (half - (float)(uint32_t)(cp - c0)) / den;
                return std::max(std::min(v, 0.5f), -0.5f);
            };
            const float sxp = vertex(kx > 0 && kx < n - 1, kx > 0 ? cost[(size_t)ky * n + kx - 1] : 0,
                                     kx < n - 1 ? cost[(size_t)ky * n + kx + 1] : 0);
            const float syp = vertex(ky > 0 && ky < n - 1, ky > 0 ? cost[(size_t)(ky - 1) * n + kx] : 0,
                                     ky < n - 1 ? cost[(size_t)(ky + 1) * n + kx] : 0);
            out.at(0, tx, ty) = sxp + (float)(ix + kx - radius);
            out.at(1, tx, ty) = syp + (float)(iy + ky - radius);
            out.at(2, tx, ty) = (float)c0 * inv_area;
        }
}

// ------------------------------------------------- Lucas-Kanade refine ---
// One BlockLucasKanade call per iteration; every tile is independent.
void lk_iterate(const Gray16 &base, const std::vector<float> &prod, const int box[4],
                const Gray16 &alt, int T, TileField &field) {
    const int nx = box[2] - box[0] + 1, ny = box[3] - box[1] + 1;
    if (nx <= 0 || ny <= 0) return;
    const float D2 = (float)(2 * T * T);
    std::vector<int16_t> aw((size_t)T * T);
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const float vx = field.at(0, tx, ty), vy = field.at(1, tx, ty);
            // Q15 bilinear warp of the alt tile
            const float flx = std::floor(vx), fly = std::floor(vy);
            const float fx = vx - flx, fy = vy - fly;
            const float omx = (flx - vx) + 1.f, omy = (fly - vy) + 1.f;
            auto wq = [](float w) -> int {
                float v = w * 32768.f;
                v = std::min(std::max(v, -32768.f), 32767.f);
                return (int)v;
            };
            const int W11 = wq(fx * fy), W10 = wq(fy * omx), W01 = wq(fx * omy), W00 = wq(omx * omy);
            const int ix = (int)std::min(std::max(flx, -32768.f), 32767.f);
            const int iy = (int)std::min(std::max(fly, -32768.f), 32767.f);
            const int ox = T * tx, oy = T * ty;
            // speed: the warped window and the base tile's gradient stencil inside their images -> row pointers
            const bool alt_in = ox + ix >= alt.x0 && oy + iy >= alt.y0 && ox + ix + T < alt.x0 + alt.w && oy + iy + T < alt.y0 + alt.h;
            const bool base_in = ox - 1 >= base.x0 && oy - 1 >= base.y0 && ox + T < base.x0 + base.w && oy + T < base.y0 + base.h;
            if (alt_in) {
                for (int r = 0; r < T; ++r) {
                    const int16_t *a0 = &alt.px[(size_t)(oy + r + iy - alt.y0) * alt.w + (ox + ix - alt.x0)], *a1 = a0 + alt.w;
                    for (int c = 0; c < T; ++c) {
                        const int64_t s = (int64_t)a0[c] * W00 + (int64_t)a0[c + 1] * W01 + (int64_t)a1[c] * W10 + (int64_t)a1[c + 1] * W11;
                        aw[(size_t)r * T + c] = sat16((int)((s + 16384) >> 15));
                    }
                }
            } else
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < T; ++c) {
                    const int x = ox + c + ix, y = oy + r + iy;
                    const int64_t s = (int64_t)alt.clamped(x, y) * W00 + (int64_t)alt.clamped(x + 1, y) * W01 +
                                      (int64_t)alt.clamped(x, y + 1) * W10 + (int64_t)alt.clamped(x + 1, y + 1) * W11;
                    aw[(size_t)r * T + c] = sat16((int)((s + 16384) >> 15));
                }
            // dot products: even rows -> accumulator A, odd rows -> B, 4 lanes
            float ax[4] = {0, 0, 0, 0}, ay[4] = {0, 0, 0, 0}, bx[4] = {0, 0, 0, 0}, by[4] = {0, 0, 0, 0};
            for (int r = 0; r < T; r += 2)
                for (int c4 = 0; c4 < T; c4 += 4)
                    for (int l = 0; l < 4; ++l) {
                        const int c = c4 + l;
                        const int x = ox + c;
                        for (int odd = 0; odd < 2; ++odd) {
                            const int y = oy + r + odd;
                            const float a = (float)aw[(size_t)(r + odd) * T + c];
                            float gxv, gyv;
                            if (base_in) {
                                const int16_t *bc = &base.px[(size_t)(y - base.y0) * base.w + (x - base.x0)];
                                gxv = (float)sat16(bc[1] - bc[-1]);
                                gyv = (float)sat16(bc[base.w] - bc[-base.w]);
                            } else {
                                gxv = (float)sat16(base.clamped(x + 1, y) - base.clamped(x - 1, y));
                                gyv = (float)sat16(base.clamped(x, y + 1) - base.clamped(x, y - 1));
                            }
                            float *X = odd ? bx : ax, *Y = odd ? by : ay;
                            X[l] = fmaf_(a, gxv, X[l]);
                            Y[l] = fmaf_(a, gyv, Y[l]);
                        }
                    }
            // 9.8: even + odd row lanes, then (l0+l1)+(l2+l3); 1/(2T^2) as a multiply (exact power of two)
            float X[4], Y[4];
            for (int l = 0; l < 4; ++l) { X[l] = ax[l] + bx[l]; Y[l] = ay[l] + by[l]; }
            const float sx = (X[0] + X[1]) + (X[2] + X[3]);
            const float sy = (Y[0] + Y[1]) + (Y[2] + Y[3]);
            const size_t ti = (size_t)(ty - box[1]) * nx + (tx - box[0]);
            const size_t np = (size_t)nx * ny;
            const float P0 = prod[ti], P1 = prod[np + ti], P2 = prod[2 * np + ti];
            const float P3 = prod[3 * np + ti], P4 = prod[4 * np + ti];
            const float s3 = sx * (1.f / D2) - P3;      // = -b_x
            const float s2 = sy * (1.f / D2) - P4;      // = -b_y
            // 9.8 solve: den = 1 + P0*P1 - P2^2 (two fused steps), reciprocal then multiply
            const float den = fmaf_(-P2, P2, fmaf_(P1, P0, 1.f));
            const float rc = 1.f / den;
            float dx = rc * fmaf_(-P1, s3, P2 * s2);
            float dy = rc * fmaf_(-P0, s2, P2 * s3);
            dx = std::fmin(std::fmax(dx, -1.f), 1.f);
            dy = std::fmin(std::fmax(dy, -1.f), 1.f);
            field.at(0, tx, ty) = vx + dx;
            field.at(1, tx, ty) = vy + dy;
        }
}

// ------------------------------------------ "EstimateGlobalAlignment" ---
void global_estimate(const TileField &coarse, float &gx, float &gy) {
    const int R = 64, N = 2 * R + 1;
    std::vector<float> hist((size_t)N * N, 0.f);
    for (int ty = coarse.y0; ty < coarse.y0 + coarse.h; ++ty)
        for (int tx = coarse.x0; tx < coarse.x0 + coarse.w; ++tx) {
            const int vx = clampi((int)round_away(coarse.at(0, tx, ty)), -R, R);
            const int vy = clampi((int)round_away(coarse.at(1, tx, ty)), -R, R);
            float &h = hist[(size_t)(vy + R) * N + (vx + R)];
            h = h + 1.f;
        }
    float peak = 0.f, mx = 0.f, my = 0.f, sumx = 0.f, sumy = 0.f;
    for (int y = -R; y <= R; ++y)
        for (int x = -R; x <= R; ++x) {
            const float h = hist[(size_t)(y + R) * N + (x + R)];
            if (h > peak) { peak = h; mx = (float)x; my = (float)y; }
            sumx = sumx + (float)x * h;
            sumy = sumy + h * (float)y;
        }
    if (peak >= 10.f) {
        gx = mx; gy = my;
    } else {
        const float n = (float)(coarse.w * coarse.h);
        gx = sumx / n; gy = sumy / n;
    }
}

// ---------------------------------------------------- UpsampleAlignment ---
// base/alt are read through a translation (base_dx, base_dy): the shipped
// code moves the buffers' mins, so absolute coordinate X maps to X - d.
void upsample_select(const TileField &coarse, int rate, const Gray16 &base, const Gray16 &alt,
                     int bdx, int bdy, int stride, int T, float ext_x, float ext_y, float scale,
                     float bias, const int box[4], TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int lox = base.x0 + bdx, loy = base.y0 + bdy;
    const int mxx = lox + base.w - T - 1, mxy = loy + base.h - T - 1;
    const float area = (float)(T * T);
    for (int fy = box[1]; fy <= box[3]; ++fy)
        for (int fx = box[0]; fx <= box[2]; ++fx) {
            const int ox = clampi(stride * fx, lox, mxx), oy = clampi(stride * fy, loy, mxy);
            auto mad = [&](float vx, float vy) -> float {
                const int ax = clampi(ox + round_even(vx), lox, mxx);
                const int ay = clampi(oy + round_even(vy), loy, mxy);
                uint32_t s = 0;
                const int16_t *b0 = &base.px[(size_t)(oy - bdy - base.y0) * base.w + (ox - bdx - base.x0)];
                const int16_t *a0 = &alt.px[(size_t)(ay - bdy - alt.y0) * alt.w + (ax - bdx - alt.x0)];
                for (int r = 0; r < T; ++r) {
                    const int16_t *br = b0 + (size_t)r * base.w, *ar = a0 + (size_t)r * alt.w;
                    for (int c = 0; c < T; ++c) s += (uint32_t)std::abs((int)br[c] - (int)ar[c]);
                }
                return (float)s / area;
            };
            const int py = fy / rate, px = fx / rate;   // fy, fx >= 0 here
            const float cy = py * rate + (rate - 1) / 2.0f, cx = px * rate + (rate - 1) / 2.0f;
            const int ny = (float)fy < cy ? py - 1 : py + 1;
            const int nxx = (float)fx < cx ? px - 1 : px + 1;
            const int cand[3][2] = {{px, py}, {nxx, py}, {px, ny}};
            float bc = 0.f, bx = 0.f, by = 0.f;
            for (int k = 0; k < 3; ++k) {
                const float vx = scale * coarse.clamped(0, cand[k][0], cand[k][1]);
                const float vy = scale * coarse.clamped(1, cand[k][0], cand[k][1]);
                const float c = mad(vx, vy);
                if (k == 0 || c < bc) { bc = c; bx = vx; by = vy; }
            }
            const float ec = mad(ext_x, ext_y);
            if (ec < bc / bias) { bc = ec * bias; bx = ext_x; by = ext_y; }
            out.at(0, fx, fy) = bx;
            out.at(1, fx, fy) = by;
            out.at(2, fx, fy) = bc;
        }
}

// --------------------------------------------------------- MedianFilter3x3 ---
void median3x3(const TileField &in, int ox0, int oy0, int ow, int oh, TileField &out) {
    out.reset(ox0, oy0, ow, oh);
    float v[9];
    for (int c = 0; c < 3; ++c)
        for (int y = oy0; y < oy0 + oh; ++y)
            for (int x = ox0; x < ox0 + ow; ++x) {
                int k = 0;
                for (int a = -1; a <= 1; ++a)
                    for (int b = -1; b <= 1; ++b) v[k++] = in.clamped(c, x + b, y + a);
                std::nth_element(v, v + 4, v + 9);
                out.at(c, x, y) = v[4];
            }
}

// --------------------------------------------------------------- pyramid ---
BasePyramid build_base(const RawFrame &base, const AlignParams &prm) {
    BasePyramid bp;
    const std::vector<Entry> ent = make_schedule(prm);
    // pair entries into levels: [LK_k?, L1_k?]
    std::vector<LevelPlan> plan;
    for (size_t i = 0; i < ent.size();) {
        LevelPlan L;
        L.has_lk = L.has_l1 = false;
        L.T = ent[i].T;
        L.lk_iters = 0;
        L.factor = 1;
        if (ent[i].lk) { L.has_lk = true; L.lk_iters = ent[i].n; L.factor = ent[i].factor; L.lk_reach = ent[i].reach; L.factor_lk = ent[i].factor; ++i; }
        if (i < ent.size() && !ent[i].lk) {
            L.has_l1 = true; L.radius = ent[i].n; L.factor = ent[i].factor; L.factor_l1 = ent[i].factor; ++i;
        }
        plan.push_back(L);
    }
    // ROI chain and boxes (AlignPyramid::PrepareBase)
    const int gx0 = base.x0 / 2, gy0 = base.y0 / 2, gw = base.width / 2, gh = base.height / 2;
    int x0 = gx0, y0 = gy0, x1 = gx0 + gw - 1, y1 = gy0 + gh - 1;
    for (size_t k = 0; k < plan.size(); ++k) {
        LevelPlan &L = plan[k];
        if (k > 0 && plan[k - 1].factor > 1) {
            const double f = plan[k - 1].factor;
            x0 = (int)round_away(x0 / f); y0 = (int)round_away(y0 / f);
            x1 = (int)round_away(x1 / f); y1 = (int)round_away(y1 / f);
        }
        L.roi_x0 = x0; L.roi_y0 = y0; L.roi_x1 = x1; L.roi_y1 = y1;
        Entry e{true, L.T, 0, L.lk_reach, 1};
        if (L.has_lk) entry_box(e, x0, y0, x1, y1, L.lk_box);
        Entry e1{false, L.T, L.radius, (float)L.radius, 1};
        if (L.has_l1) entry_box(e1, x0, y0, x1, y1, L.l1_box);
    }
    bp.plan = plan;
    bp.gray_scale = (base.gain * 16384.0f) / (float)(prm.white_level + 1);
    // gray pyramid, finest first, as far as the first empty box
    bp.gray.push_back(raw_to_gray(base, bp.gray_scale, gx0, gy0, gw, gh));
    for (size_t k = 1; k < plan.size(); ++k) {
        const LevelPlan &L = plan[k];
        const Gray16 &prev = bp.gray.back();
        bp.gray.push_back(downsample(prev, plan[k - 1].factor, L.roi_x0, L.roi_y0,
                                     L.roi_x1 - L.roi_x0 + 1, L.roi_y1 - L.roi_y0 + 1));
    }
    bp.prod.resize(plan.size());
    for (size_t k = 0; k < plan.size(); ++k) {
        const LevelPlan &L = plan[k];
        if (L.has_lk && !box_empty(L.lk_box)) products(bp.gray[k], L.T, L.lk_box, bp.prod[k]);
    }
    return bp;
}

// -------------------------------------------------------------- AlignAlt ---
Flow align_frame(const BasePyramid &bp, const RawFrame &alt, const AlignParams &prm, const double *prewarp) {
    const auto &plan = bp.plan;
    const Gray16 &g0 = bp.gray[0];
    // alt gray over the BASE ROI, with the alt frame's own black levels and gain
    const float scale = (alt.gain * 16384.0f) / (float)(prm.white_level + 1);
    std::vector<Gray16> ag;
    ag.push_back(raw_to_gray(alt, scale, g0.x0, g0.y0, g0.w, g0.h));
    if (prewarp) {   // FuzeFrame's global pre-alignment (not RCam): resample the GRAY image through the map
        const Gray16 src = ag[0];
        Gray16 &dst = ag[0];
        const double *w = prewarp;
        for (int y = 0; y < dst.h; ++y)
            for (int x = 0; x < dst.w; ++x) {
                const double X = (double)(x + dst.x0), Y = (double)(y + dst.y0);
                double sx = w[0] * X + w[1] * Y + w[2] - src.x0, sy = w[3] * X + w[4] * Y + w[5] - src.y0;
                sx = sx < 0 ? 0 : (sx > src.w - 1 ? src.w - 1 : sx);
                sy = sy < 0 ? 0 : (sy > src.h - 1 ? src.h - 1 : sy);
                const int ix = std::min((int)sx, src.w - 2 < 0 ? 0 : src.w - 2), iy = std::min((int)sy, src.h - 2 < 0 ? 0 : src.h - 2);
                const double fx = sx - ix, fy = sy - iy;
                const int ix1 = std::min(ix + 1, src.w - 1), iy1 = std::min(iy + 1, src.h - 1);
                auto P = [&](int xx, int yy) { return (double)src.px[(size_t)yy * src.w + xx]; };
                const double v = (1 - fy) * ((1 - fx) * P(ix, iy) + fx * P(ix1, iy)) + fy * ((1 - fx) * P(ix, iy1) + fx * P(ix1, iy1));
                const double r = std::floor(v + 0.5);
                dst.px[(size_t)y * dst.w + x] = (int16_t)(r < -32768 ? -32768 : (r > 32767 ? 32767 : r));
            }
    }
    // levels that take part: a level is used when its first entry has a box
    auto level_used = [&](size_t k) {
        const LevelPlan &L = plan[k];
        if (L.has_lk) return !box_empty(L.lk_box);
        return L.has_l1 && !box_empty(L.l1_box);
    };
    size_t used = 0;
    while (used < plan.size() && level_used(used)) ++used;
    if (used == 0) throw std::runtime_error("image too small for the align pyramid");
    for (size_t k = 1; k < used; ++k) {
        const LevelPlan &L = plan[k];
        ag.push_back(downsample(ag.back(), plan[k - 1].factor, L.roi_x0, L.roi_y0,
                                L.roi_x1 - L.roi_x0 + 1, L.roi_y1 - L.roi_y0 + 1));
    }
    // ---- coarse-to-fine over the level OBJECTS (finest-first list walked from
    // the end: L1_k then LK_k for every level k).  Between two processed
    // entries P -> E the field is carried by one of two rules:
    //   * E.T == E.factor * P.T : the tile grids coincide -> copy the field and
    //     multiply planes 0,1 by E.factor (when it is not 1);
    //   * otherwise             : EstimateGlobalAlignment on the field, then
    //     UpsampleAlignment onto E's tile box (rate = factor*P.T/E.T,
    //     scale = factor, bias = 1, external = global*factor).
    struct Ent { bool lk; int T; int n; int factor; int level; const int *box; };
    std::vector<Ent> ents;
    for (size_t k = 0; k < plan.size(); ++k) {
        const LevelPlan &L = plan[k];
        if (L.has_lk) ents.push_back({true, L.T, L.lk_iters, L.factor_lk, (int)k, L.lk_box});
        if (L.has_l1) ents.push_back({false, L.T, L.radius, L.factor_l1, (int)k, L.l1_box});
    }
    TileField cur;
    cur.reset(0, 0, 1, 1);             // the 1x1x3 zero buffer the coarsest entry starts from
    int prevT = 0;
    bool first = true;
    for (int i = (int)ents.size() - 1; i >= 0; --i) {
        const Ent &E = ents[i];
        if (box_empty(E.box) || E.level >= (int)used) continue;
        const Gray16 &B = bp.gray[E.level], &A = ag[E.level];
        TileField init;
        if (first) {
            init = cur;
        } else if (E.T != E.factor * prevT) {
            float gxe, gye;
            global_estimate(cur, gxe, gye);
            const float f = (float)E.factor;
            const int rate = E.T ? (E.factor * prevT) / E.T : 0;
            upsample_select(cur, rate, B, A, 0, 0, E.T, E.T, f * gxe, f * gye, f, 1.0f, E.box, init);
        } else {
            init = cur;
            const float f = (float)E.factor;
            if (f != 1.0f)
                for (int c = 0; c < 2; ++c)
                    for (auto &v : init.p[c]) v = f * v;
        }
        if (!E.lk) {
            l1_search(B, A, init, E.T, E.n, E.box, cur);
        } else {
            // LK runs on its own box: zeros, overwritten by the incoming field
            cur.reset(E.box[0], E.box[1], E.box[2] - E.box[0] + 1, E.box[3] - E.box[1] + 1);
            for (int ty = init.y0; ty < init.y0 + init.h; ++ty)
                for (int tx = init.x0; tx < init.x0 + init.w; ++tx)
                    if (tx >= cur.x0 && tx < cur.x0 + cur.w && ty >= cur.y0 && ty < cur.y0 + cur.h)
                        for (int c = 0; c < 3; ++c) cur.at(c, tx, ty) = init.at(c, tx, ty);
            for (int it = 0; it < E.n; ++it) lk_iterate(B, bp.prod[E.level], E.box, A, E.T, cur);
        }
        prevT = E.T;
        first = false;
    }
    // ---- final regrid onto the flow grid (second UpsampleAlignment call)
    const LevelPlan &L0 = plan[0];
    const int *b0 = L0.has_lk ? L0.lk_box : L0.l1_box;
    const int S = prm.flow_stride, cap = prm.tile_size;
    const int T0 = L0.T;
    const int tile = std::min(2 * S, cap);
    const int shift = (cap - tile) / 2;
    const int tdx = alt.grid_offset_x - shift, tdy = alt.grid_offset_y - shift;
    int ow = prm.out_w, oh = prm.out_h;
    if (ow <= 0 || oh <= 0) { ow = (g0.w + S - 1) / S; oh = (g0.h + S - 1) / S; }
    const int ox0 = prm.out_x0, oy0 = prm.out_y0;
    int box[4];
    box[0] = std::max(ox0, (int)std::ceil((double)(T0 * b0[0]) / S));
    box[1] = std::max(oy0, (int)std::ceil((double)(T0 * b0[1]) / S));
    box[2] = std::min(ox0 + ow - 1, (int)std::floor((double)(T0 * b0[2] + T0 + S - cap) / S) - 1);
    box[3] = std::min(oy0 + oh - 1, (int)std::floor((double)(T0 * b0[3] + T0 + S - cap) / S) - 1);
    TileField up;
    upsample_select(cur, T0 / S, g0, ag[0], tdx, tdy, S, tile, 0.f, 0.f, 1.0f, -1.0f, box, up);
    Flow out;
    // 9.8 runs the 3x3 median twice: the selected tiles onto the flow grid, then the whole grid again
    TileField med1;
    median3x3(up, ox0, oy0, ow, oh, med1);
    median3x3(med1, ox0, oy0, ow, oh, out.field);
    // plane 2 normalisation by the finest entry's type (LK -> x(-1), L1 -> 1/scale)
    const float k2 = L0.has_lk ? -1.0f : 1.0f / scale;
    if (std::fabs(k2 - 1.0f) > 1e-6f)
        for (auto &v : out.field.p[2]) v = k2 * v;
    out.stride = S;
    out.gray_w = g0.w; out.gray_h = g0.h; out.gray_x0 = g0.x0; out.gray_y0 = g0.y0;
    out.offset_x = alt.grid_offset_x; out.offset_y = alt.grid_offset_y;
    return out;
}

// ------------------------------------------------------ ConvertAlignment ---
uint16_t float_to_half_trunc(float v) {
    // truncation toward zero, subnormals flushed to zero (ConvertAlignmentHalide)
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xff);
    const uint32_t man = u & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
    const int e = exp - 127 + 15;
    if (e <= 0) return 0;                         // |v| < 2^-14 -> +0 (never -0)
    if (e >= 31) return (uint16_t)(sign | 0x7bffu);   // truncation saturates to max finite
    return (uint16_t)(sign | ((uint32_t)e << 10) | (man >> 13));
}

std::vector<uint16_t> to_flow_texture(const Flow &f, float scale_x, float scale_y, bool use_median) {
    const TileField &F = f.field;
    const int W = F.w, H = F.h;
    // median field (or the raw field) on the grid expanded by one tile
    const int EW = W + 2, EH = H + 2;
    std::vector<float> Mx((size_t)EW * EH), My((size_t)EW * EH);
    auto src = [&](int c, int x, int y) {  // clamp-to-edge read, tile-local coords
        x = clampi(x, 0, W - 1); y = clampi(y, 0, H - 1);
        return F.p[c][(size_t)y * W + x];
    };
    float v[9];
    for (int y = -1; y <= H; ++y)
        for (int x = -1; x <= W; ++x) {
            for (int c = 0; c < 2; ++c) {
                float m;
                if (use_median) {
                    int k = 0;
                    for (int a = -1; a <= 1; ++a)
                        for (int b = -1; b <= 1; ++b) v[k++] = src(c, x + b, y + a);
                    std::nth_element(v, v + 4, v + 9);
                    m = v[4];
                } else {
                    m = src(c, x, y);
                }
                (c ? My : Mx)[(size_t)(y + 1) * EW + (x + 1)] = m * (c ? scale_y : scale_x);
            }
        }
    std::vector<uint16_t> tex((size_t)W * H * 4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const float mx = Mx[(size_t)(y + a) * EW + (x + b)];
                    const float my = My[(size_t)(y + a) * EW + (x + b)];
                    lox = std::min(lox, mx); hix = std::max(hix, mx);
                    loy = std::min(loy, my); hiy = std::max(hiy, my);
                }
            const float ex = hix - lox, ey = hiy - loy;
            const float z = std::sqrt(ex * ex + ey * ey);
            uint16_t *t = &tex[((size_t)y * W + x) * 4];
            t[0] = float_to_half_trunc(Mx[(size_t)(y + 1) * EW + (x + 1)]);
            t[1] = float_to_half_trunc(My[(size_t)(y + 1) * EW + (x + 1)]);
            t[2] = float_to_half_trunc(z);
            t[3] = 0;
        }
    return tex;
}

}  // namespace rcam98

namespace rcam98 {
// tx / ty: the two 10-entry jitter tables (cpu/tuning98.h)
void default_grid_offset(int i, int stride, const float tx[10], const float ty[10], int &ox, int &oy) {
    if (i <= 0) { ox = oy = 0; return; }
    const float s = (float)stride;
    const int j = (i - 1) % 10;
    ox = (int)std::round(tx[j] * s);   // frinta + fcvtzs
    oy = (int)std::round(ty[j] * s);
}
float exposure_gain(float bt, float bga, float bgd, float t, float ga, float gd) {
    return ((bt * bga) * bgd) / ((t * ga) * gd);
}
}  // namespace rcam98
