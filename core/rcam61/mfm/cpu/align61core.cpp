// ra61_align.cpp - see align61core.h and SPEC.md.
#include "align61core.h"

#include "par61.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ra61 {

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int16_t sat16(int v) { return (int16_t)clampi(v, -32768, 32767); }
inline float fmaf_(float a, float b, float c) { return std::fma(a, b, c); }
inline float bits2f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t f2bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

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
    auto quad = [&](int qx, int qy) -> int {
        qx = clampi(qx, qx0, qx1);
        qy = clampi(qy, qy0, qy1);
        const int rx = 2 * qx - f.x0, ry = 2 * qy - f.y0;
        const uint16_t *r0 = f.data + (size_t)ry * stride + rx;
        const uint16_t *r1 = r0 + stride;
        return (int)r0[0] + r0[1] + r1[0] + r1[1];
    };
    float bsum = 0.f;
    for (int i = 0; i < 4; ++i) bsum = bsum + f.black[i];
    const float c = scale * 0.015625f;
    const float k = fmaf_(bsum * scale, -0.25f, 0.5f);
    Gray16 g;
    g.x0 = gx0; g.y0 = gy0; g.w = gw; g.h = gh;
    g.px.resize((size_t)gw * gh);
    std::vector<int> row_q[3];
    for (int y = 0; y < gh; ++y) {
        const int qy = gy0 + y;
        for (int x = 0; x < gw; ++x) {
            const int qx = gx0 + x;
            int s = 0;
            static const int w[3] = {1, 2, 1};
            for (int a = -1; a <= 1; ++a)
                for (int b = -1; b <= 1; ++b) s += w[a + 1] * w[b + 1] * quad(qx + b, qy + a);
            float v = fmaf_((float)s, c, k);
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
                for (int l = 0; l < 4; ++l) v[l] = ((acc[k][0][l] + acc[k][1][l]) + acc[k][2][l]) + acc[k][3][l];
                const float h = ((v[0] + v[1]) + v[2]) + v[3];
                out[(size_t)k * nx * ny + ti] = h * inv[k];
            }
        }
}

// ------------------------------------------------------------ L1 search ---
// ARM FRECPE (8-bit estimate) followed by one FRECPS Newton step
float recip_estimate_nr(float x) {
    const uint32_t b = f2bits(x);
    const uint32_t sign = b >> 31, exp = (b >> 23) & 0xff, frac = b & 0x7fffff;
    if (exp == 0 || exp >= 253) throw std::runtime_error("recip_estimate_nr: operand out of range");
    const uint32_t scaled = 256u | (frac >> 15);
    const uint32_t a = scaled * 2 + 1;
    const uint32_t bb = (1u << 19) / a;
    const uint32_t r = (bb + 1) >> 1;
    const uint32_t rexp = 253 - exp;
    const float r0 = bits2f((sign << 31) | (rexp << 23) | ((r & 0xff) << 15));
    const float step = fmaf_(-r0, x, 2.0f);
    return r0 * step;
}

void l1_search(const Gray16 &base, const Gray16 &alt, const TileField &init, int T, int radius,
               const int box[4], TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int n = 2 * radius + 1;
    std::vector<uint32_t> cost((size_t)n * n);
    const float inv_area = recip_estimate_nr((float)(T * T));   // 6.1: FRECPE + one FRECPS step
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const int ix = round_even(init.clamped(0, tx, ty));
            const int iy = round_even(init.clamped(1, tx, ty));
            const int ox = T * tx, oy = T * ty;
            for (int a = 0; a < n; ++a)
                for (int b2 = 0; b2 < n; ++b2) {
                    const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
                    uint32_t s = 0;
                    for (int r = 0; r < T; ++r)
                        for (int c = 0; c < T; ++c)
                            s += (uint32_t)std::abs(base.at(ox + c, oy + r) - alt.clamped(sx + c, sy + r));
                    cost[(size_t)a * n + b2] = s;
                }
            int best = 0;
            for (int k = 1; k < n * n; ++k)
                if (cost[k] < cost[best]) best = k;
            const int ky = best / n, kx = best % n;
            const uint32_t c0 = cost[best];
            auto vertex = [&](bool interior, uint32_t cm, uint32_t cp) -> float {
                if (!interior) return 0.f;
                const float den = (float)(uint32_t)(cm + cp) - ((float)c0 + (float)c0);
                const float half = den * 0.5f;
                float v = 0.f;
                if (std::fabs(half) > 1e-6f) v = (half - (float)(uint32_t)(cp - c0)) * (1.0f / den);   // 6.1: times the IEEE reciprocal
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
                            const float gxv = (float)sat16(base.clamped(x + 1, y) - base.clamped(x - 1, y));
                            const float gyv = (float)sat16(base.clamped(x, y + 1) - base.clamped(x, y - 1));
                            float *X = odd ? bx : ax, *Y = odd ? by : ay;
                            X[l] = fmaf_(a, gxv, X[l]);
                            Y[l] = fmaf_(a, gyv, Y[l]);
                        }
                    }
            float sx = 0.f, sy = 0.f;
            for (int l = 0; l < 4; ++l) { sx = sx + ax[l]; sy = sy + ay[l]; }
            for (int l = 0; l < 4; ++l) { sx = sx + bx[l]; sy = sy + by[l]; }
            const size_t ti = (size_t)(ty - box[1]) * nx + (tx - box[0]);
            const size_t np = (size_t)nx * ny;
            const float P0 = prod[ti], P1 = prod[np + ti], P2 = prod[2 * np + ti];
            const float P3 = prod[3 * np + ti], P4 = prod[4 * np + ti];
            const float s3 = sx / D2 - P3;      // = -b_x
            const float s2 = sy / D2 - P4;      // = -b_y
            const float den = fmaf_(P1, P0, -(P2 * P2)) + 1.f;
            float dx = fmaf_(P2, s2, -(P1 * s3)) / den;
            float dy = fmaf_(P2, s3, -(P0 * s2)) / den;
            dx = std::max(std::min(dx, 1.f), -1.f);
            dy = std::max(std::min(dy, 1.f), -1.f);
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
                for (int r = 0; r < T; ++r)
                    for (int c = 0; c < T; ++c)
                        s += (uint32_t)std::abs(base.at(ox + c - bdx, oy + r - bdy) - alt.at(ax + c - bdx, ay + r - bdy));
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
Flow align_frame(const BasePyramid &bp, const RawFrame &alt, const AlignParams &prm) {
    const auto &plan = bp.plan;
    const Gray16 &g0 = bp.gray[0];
    // alt gray over the BASE ROI, with the alt frame's own black levels and gain
    const float scale = (alt.gain * 16384.0f) / (float)(prm.white_level + 1);
    std::vector<Gray16> ag;
    ag.push_back(raw_to_gray(alt, scale, g0.x0, g0.y0, g0.w, g0.h));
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
    // entries P -> E the field is carried by one of two rules (0x29151fc):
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
    median3x3(up, ox0, oy0, ow, oh, out.field);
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

}  // namespace ra61

namespace ra61 {
void default_grid_offset(int i, int stride, int &ox, int &oy) {
    static const float tx[10] = {-0.45f, -0.05f, 0.35f, -0.15f, 0.25f, -0.25f, 0.15f, -0.35f, 0.05f, 0.45f};
    static const float ty[10] = {-0.4811529517173767f, -0.00901698973029852f, 0.4631189703941345f,
                                 0.3729490339756012f, -0.15491503477096558f, -0.2450849711894989f,
                                 0.22705097496509552f, 0.1368810385465622f, -0.3909830152988434f,
                                 0.08115295320749283f};
    if (i <= 0) { ox = oy = 0; return; }
    const float s = (float)stride;
    const int j = (i - 1) % 10;
    ox = (int)std::round(tx[j] * s);   // frinta + fcvtzs
    oy = (int)std::round(ty[j] * s);
}
float exposure_gain(float bt, float bga, float bgd, float t, float ga, float gd) {
    return ((bt * bga) * bgd) / ((t * ga) * gd);
}
}  // namespace ra61

namespace ra61 {
namespace {
inline float fmin61(float a, float b) {   // min(-0, +0) = -0, max = +0; equal values: the sign bit decides, without a branch
    const float e = bits2f(f2bits(a) | f2bits(b)), m = a < b ? a : b;
    return a == b ? e : m;
}
inline float fmax61(float a, float b) {
    const float e = bits2f(f2bits(a) & f2bits(b)), m = a > b ? a : b;
    return a == b ? e : m;
}
inline float median9_61(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, float v8) {
    const float t0 = fmax61(v0, v1), t1 = fmax61(v2, v3), t2 = fmin61(t0, t1);
    const float t3 = fmin61(v0, v1), t4 = fmin61(v2, v3), t5 = fmax61(t3, t4);
    const float t6 = fmin61(t2, t5);
    const float t7 = fmax61(v6, v7), t8 = fmax61(v4, v5), t9 = fmin61(t7, t8);
    const float t10 = fmin61(v4, v5), t11 = fmin61(v6, v7), t12 = fmax61(t10, t11);
    const float t13 = fmin61(t9, t12), t14 = fmax61(t6, t13);
    const float t15 = fmax61(t0, t1), t16 = fmax61(t7, t8), t17 = fmin61(t15, t16);
    const float t18 = fmin61(t14, t17);
    const float t19 = fmin61(t3, t4), t20 = fmin61(t10, t11), t21 = fmax61(t19, t20);
    const float t22 = fmax61(t2, t5), t23 = fmax61(t9, t12), t24 = fmin61(t22, t23);
    const float t25 = fmax61(t21, t24);
    const float t26 = fmax61(t18, t25), t27 = fmin61(t18, t25);
    const float t28 = fmax61(v8, t27);
    return fmin61(t26, t28);
}
}  // namespace

// float -> half: exponent rebias with truncated mantissa; below 2^-14 a half denormal
// (variant 0: truncated, 1: round-to-nearest-even)
uint16_t float_to_half61(float v, int variant) {
    uint32_t u; std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e2 = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e2 > 0) return (uint16_t)(sign | ((((u & 0x7fffffffu) >> 13) - (112u << 10)) & 0x7fffu));
    if (((u >> 23) & 0xff) == 0) return (uint16_t)sign;
    const uint32_t m = (u & 0x7fffffu) | 0x800000u;
    const int sh = 14 - e2;
    if (sh >= 32) return (uint16_t)sign;
    uint32_t q = m >> sh;
    if (variant == 1) {
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
    }
    return (uint16_t)(sign | q);
}

// 6.1 flow texture (mfm_input.cc 0x1c4ecc): dx / W and dy / H (IEEE division) first, then a 3x3 median
// (edge clamped), then z = sqrt((max-min)^2 + (max-min)^2) over the 3x3 window of the medians (unfused),
// all three converted by the truncating float->half (denormals kept, truncated).
std::vector<uint16_t> flow_texture61(const TileField &F, float gray_w, float gray_h, int variant,
                                     const std::vector<float> *theta, int stride) {
    const int W = F.w, H = F.h;
    const int EW = W + 2, EH = H + 2;
    std::vector<float> Mx((size_t)EW * EH), My((size_t)EW * EH);
    // dx / W, dy / H on the grid padded by two clamped tiles per side, then the medians on the grid padded by one
    const int PW = W + 4, PH = H + 4;
    std::vector<float> Px((size_t)PW * PH), Py((size_t)PW * PH);
    for (int y = 0; y < PH; ++y)
        for (int x = 0; x < PW; ++x) {
            const size_t i = (size_t)clampi(y - 2, 0, H - 1) * W + clampi(x - 2, 0, W - 1);
            Px[(size_t)y * PW + x] = F.p[0][i] / gray_w;
            Py[(size_t)y * PW + x] = F.p[1][i] / gray_h;
        }
    par61::rows(EH, 8, [&](int ya, int yb) {
        for (int y = ya; y < yb; ++y)
            for (int c = 0; c < 2; ++c) {
                const float *r0 = &(c ? Py : Px)[(size_t)y * PW], *r1 = r0 + PW, *r2 = r1 + PW;
                float *d = &(c ? My : Mx)[(size_t)y * EW];
                for (int x = 0; x < EW; ++x) {
                    d[x] = median9_61(r0[x], r0[x + 1], r0[x + 2], r1[x], r1[x + 1], r1[x + 2], r2[x], r2[x + 1], r2[x + 2]);
                }
            }
    });
    std::vector<uint16_t> tex((size_t)W * H * 4);
    par61::rows(H, 8, [&](int ya, int yb) {
    float v[9];
    for (int y = ya; y < yb; ++y)
        for (int x = 0; x < W; ++x) {
            float lox = 0, hix = 0, loy = 0, hiy = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const float mx = Mx[(size_t)(y + a) * EW + (x + b)];
                    const float my = My[(size_t)(y + a) * EW + (x + b)];
                    if (a == 0 && b == 0) { lox = hix = mx; loy = hiy = my; continue; }
                    lox = mx < lox ? mx : lox; hix = hix < mx ? mx : hix;
                    loy = my < loy ? my : loy; hiy = hiy < my ? my : hiy;
                }
            float sn = 0.0f;
            if (theta) {   // the same ranges, each neighbour minus what this tile's rotation (R - I) r predicts there
                int k = 0;
                for (int a = -1; a <= 1; ++a)
                    for (int b = -1; b <= 1; ++b)
                        v[k++] = (*theta)[(size_t)clampi(y + a, 0, H - 1) * W + clampi(x + b, 0, W - 1)];
                sn = std::sin(median9_61(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]));
                const float c1 = sn * sn * (0.5f + 0.125f * sn * sn);   // 1 - cos(theta), as the shaders take it
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        const float rx = (float)((b - 1) * stride), ry = (float)((a - 1) * stride);
                        const float mx = Mx[(size_t)(y + a) * EW + (x + b)] + (c1 * rx + sn * ry) / gray_w;
                        const float my = My[(size_t)(y + a) * EW + (x + b)] - (sn * rx - c1 * ry) / gray_h;
                        if (a == 0 && b == 0) { lox = hix = mx; loy = hiy = my; continue; }
                        lox = std::min(lox, mx); hix = std::max(hix, mx);
                        loy = std::min(loy, my); hiy = std::max(hiy, my);
                    }
            }
            const float ex = hix - lox, ey = hiy - loy;
            const float z = std::sqrt(ex * ex + ey * ey);
            uint16_t *t = &tex[((size_t)y * W + x) * 4];
            t[0] = float_to_half61(Mx[(size_t)(y + 1) * EW + (x + 1)], variant);
            t[1] = float_to_half61(My[(size_t)(y + 1) * EW + (x + 1)], variant);
            t[2] = float_to_half61(z, variant);
            t[3] = theta ? float_to_half61(sn, variant) : (uint16_t)0;
        }
    });
    return tex;
}
}  // namespace ra61
