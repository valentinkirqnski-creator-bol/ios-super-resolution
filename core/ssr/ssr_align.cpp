// ssr_align.cpp - the SSR merge's alignment (the reference's Halide routines in alignment/*.cpp, run on the CPU as
// the reference does), value for value: same float operations in the same order, Halide's round = ties to even,
// repeated edges. The reference's AOT Halide build (x86-64 AVX2+FMA host, Halide 22) lets LLVM reassociate and contract
// floating-point maths; the operation order and fused multiply-adds below are the ones in that build's machine code
// (read from the same generators compiled with the same Halide / target), every other operation is rounded on its own.
#include "ssr_internal.h"

#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../parallel.h"

namespace hhsr {
namespace ssr {
namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float rd(const Plane& p, int x, int y) { return p.v[(size_t)clampi(y, 0, p.h - 1) * p.w + clampi(x, 0, p.w - 1)]; }
// Halide::round: nearest, ties to even
inline float round_even(float x) { return std::nearbyint(x); }


// One /2 stage of the downsample generator ([1 2 1]/4 horizontally then vertically on the clamped previous level).
// The reference's x86 build (LLVM reassociation on, see the file comment) evaluates the 3x3 sum as
//   ((Lm + Rm) + 2 Cm) / 8 + (2 (Ct + Cb) + ((Lt + Rt) + (Lb + Rb))) / 16
// (rows t / m / b = 2y-1, 2y, 2y+1; columns L / C / R = 2x-1, 2x, 2x+1); the scalings are exact.
Plane half(const Plane& in) {
    const int ow = in.w / 2 + in.w % 2, oh = in.h / 2 + in.h % 2;
    Plane out(ow, oh);
    parallel_rows(oh, 0, [&](int y) {
        for (int x = 0; x < ow; ++x) {
            const float lt = rd(in, 2 * x - 1, 2 * y - 1), ct = rd(in, 2 * x, 2 * y - 1), rt = rd(in, 2 * x + 1, 2 * y - 1);
            const float lm = rd(in, 2 * x - 1, 2 * y), cm = rd(in, 2 * x, 2 * y), rm = rd(in, 2 * x + 1, 2 * y);
            const float lb = rd(in, 2 * x - 1, 2 * y + 1), cb = rd(in, 2 * x, 2 * y + 1), rb = rd(in, 2 * x + 1, 2 * y + 1);
            const float mid = (lm + rm) + cm * 2.0f;
            const float corners = (lt + rt) + (lb + rb);
            const float vert = (ct + cb) * 2.0f + corners;
            out.v[(size_t)y * ow + x] = mid * 0.125f + vert * 0.0625f;
        }
    });
    return out;
}

std::vector<Plane> precompute(const Plane& im, int ts) {
    Plane gx(im.w, im.h), gy(im.w, im.h);
    parallel_rows(im.h, 0, [&](int y) {
        for (int x = 0; x < im.w; ++x) {
            gx.v[(size_t)y * im.w + x] = 0.5f * (rd(im, x + 1, y) - rd(im, x - 1, y));
            gy.v[(size_t)y * im.w + x] = 0.5f * (rd(im, x, y + 1) - rd(im, x, y - 1));
        }
    });
    const int tx = im.w / ts, ty = im.h / ts;
    Plane sxx(tx, ty), sxy(tx, ty), syy(tx, ty);
    parallel_rows(ty, 0, [&](int j) {
        for (int i = 0; i < tx; ++i) {
            float a = 0.f, b = 0.f, c = 0.f;
            for (int ry = 0; ry < ts; ++ry)
                for (int rx = 0; rx < ts; ++rx) {
                    const float u = gx.at(i * ts + rx, j * ts + ry), v = gy.at(i * ts + rx, j * ts + ry);
                    a = std::fma(u, u, a);
                    b = std::fma(u, v, b);
                    c = std::fma(v, v, c);
                }
            sxx.at(i, j) = a;
            sxy.at(i, j) = b;
            syy.at(i, j) = c;
        }
    });
    std::vector<Plane> r;
    r.push_back(std::move(gx));
    r.push_back(std::move(gy));
    r.push_back(std::move(sxx));
    r.push_back(std::move(sxy));
    r.push_back(std::move(syy));
    return r;
}

Flow block_matching(const Plane& ref, const Plane& mov, const Flow& init, int ts, int radius) {
    const int cols = ref.w / ts, rows = ref.h / ts;
    if (init.dx.w != cols || init.dx.h != rows) throw std::invalid_argument("ssr: block matching flow grid mismatch");
    Flow out;
    out.dx = Plane(cols, rows);
    out.dy = Plane(cols, rows);
    out.tile = ts;
    out.stride = ts;
    parallel_rows(rows, 0, [&](int ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const int cx = (int)round_even(init.dx.at(tx, ty)), cy = (int)round_even(init.dy.at(tx, ty));
            int bx = 0, by = 0;
            float best = std::numeric_limits<float>::infinity();
            for (int sy = -radius; sy <= radius; ++sy)
                for (int sx = -radius; sx <= radius; ++sx) {
                    float cost = 0.f;
                    for (int py = 0; py < ts; ++py) {
                        const int y = ty * ts + py;
                        for (int px = 0; px < ts; ++px) {
                            const int x = tx * ts + px;
                            cost += std::fabs(ref.at(x, y) - rd(mov, x + cx + sx, y + cy + sy));
                        }
                    }
                    if (cost < best) { bx = sx; by = sy; }
                    best = std::min(cost, best);
                }
            out.dx.at(tx, ty) = (float)(cx + bx);
            out.dy.at(tx, ty) = (float)(cy + by);
        }
    });
    return out;
}

Flow ica(const Plane& ref, const std::vector<Plane>& pre, const Plane& mov, const Flow& init, int iterations) {
    const int ts = init.tile, cols = ref.w / ts, rows = ref.h / ts;
    Flow cur = init;
    const Plane &gx = pre[0], &gy = pre[1], &hxx = pre[2], &hxy = pre[3], &hyy = pre[4];
    for (int it = 0; it < iterations; ++it) {
        Flow nxt = cur;
        parallel_rows(rows, 0, [&](int ty) {
            for (int tx = 0; tx < cols; ++tx) {
                const float dx = cur.dx.at(tx, ty), dy = cur.dy.at(tx, ty);
                float r0 = 0.f, r1 = 0.f;
                for (int py = 0; py < ts; ++py) {
                    const int y = ty * ts + py;
                    for (int px = 0; px < ts; ++px) {
                        const int x = tx * ts + px;
                        const float wx = (float)x + dx, wy = (float)y + dy;
                        const int ix = (int)std::floor(wx), iy = (int)std::floor(wy);
                        const float fx = wx - (float)ix;
                        const float b00 = rd(mov, ix, iy), b10 = rd(mov, ix + 1, iy);
                        const float b01 = rd(mov, ix, iy + 1), b11 = rd(mov, ix + 1, iy + 1);
                        // reference x86 build: residual = (ref - top) + (iy - wy) * ((b01 - top) + fx (b11 - b01))
                        const float top = std::fma(fx, b10 - b00, b00);
                        const float d = std::fma(fx, b11 - b01, b01 - top);
                        const float res = std::fma((float)iy - wy, d, ref.at(x, y) - top);
                        r0 = std::fma(res, gx.at(x, y), r0);
                        r1 = std::fma(res, gy.at(x, y), r1);
                    }
                }
                const float a = hxx.at(tx, ty), b = hxy.at(tx, ty), c = hyy.at(tx, ty);
                // reference x86 build (sign-flipped forms, identical values): det = a c + (eps - b b), each fused
                const float det = std::fma(a, c, std::fma(-b, b, std::numeric_limits<float>::epsilon()));
                const float ux = std::fma(c, r0, -(b * r1)) / det;
                const float uy = std::fma(a, r1, -(b * r0)) / det;
                nxt.dx.at(tx, ty) = dx + std::min(1.0f, std::max(-1.0f, ux));
                nxt.dy.at(tx, ty) = dy + std::min(1.0f, std::max(-1.0f, uy));
            }
        });
        cur = std::move(nxt);
    }
    return cur;
}

Flow transfer(const Flow& src, const Plane& ref, const Plane& mov, int tts, int stride, float ratio, float scale,
              float offx, float offy) {
    const int cols = (ref.w - tts) / stride + 1, rows = (ref.h - tts) / stride + 1;
    Flow out;
    out.dx = Plane(cols, rows);
    out.dy = Plane(cols, rows);
    out.tile = tts;
    out.stride = stride;
    const float spacing = ratio * (float)stride;
    parallel_rows(rows, 0, [&](int ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const float u = ((float)(tx * stride) - offx) / spacing;
            const float v = ((float)(ty * stride) - offy) / spacing;
            const int left = (int)std::floor(u), top = (int)std::floor(v);
            const int nx = (int)std::floor(u + 0.5f), ny = (int)std::floor(v + 0.5f);
            const int ox = nx == left ? left + 1 : left, oy = ny == top ? top + 1 : top;
            float cdx[3], cdy[3];
            int best = 0;
            float bc = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 3; ++c) {
                const int cx = c == 1 ? ox : nx, cy = c == 2 ? oy : ny;
                cdx[c] = rd(src.dx, cx, cy) * scale;
                cdy[c] = rd(src.dy, cx, cy) * scale;
                const int sdx = (int)round_even(cdx[c]), sdy = (int)round_even(cdy[c]);
                float cost = 0.f;
                for (int py = 0; py < tts; ++py) {
                    const int y = ty * stride + py;
                    for (int px = 0; px < tts; ++px) {
                        const int x = tx * stride + px;
                        cost += std::fabs(rd(ref, x, y) - rd(mov, x + sdx, y + sdy));
                    }
                }
                if (cost < bc) best = c;
                bc = std::min(cost, bc);
            }
            out.dx.at(tx, ty) = cdx[best];
            out.dy.at(tx, ty) = cdy[best];
        }
    });
    return out;
}

Plane median3(const Plane& s) {
    Plane o(s.w, s.h);
    for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x) {
            float v[9];
            int k = 0;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) v[k++] = rd(s, x + i, y + j);
            for (int i = 1; i < 9; ++i)
                for (int j = i; j > 0; --j) {
                    const float lo = std::min(v[j - 1], v[j]), hi = std::max(v[j - 1], v[j]);
                    v[j - 1] = lo;
                    v[j] = hi;
                }
            o.at(x, y) = v[4];
        }
    return o;
}

}  // namespace

Plane downsample(const Plane& in, int factor) {
    Plane cur = in;
    for (int f = factor; f > 1; f >>= 1) cur = half(cur);
    return cur;
}

Pyramid build_pyramid(const Plane& g, const Resolved& r, bool reference) {
    Pyramid p;
    p.lv.push_back(g);
    for (int i = 1; i < kLevels; ++i) p.lv.push_back(downsample(p.lv.back(), kFactors[i - 1]));
    if (reference) precompute_reference(p, r);
    return p;
}

void precompute_reference(Pyramid& p, const Resolved& r) {
    p.pre.clear();
    for (int i = 0; i < kLevels; ++i) p.pre.push_back(precompute(p.lv[i], r.tiles[i]));
}

Flow align(const Pyramid& ref, const Pyramid& mov, const Resolved& r) {
    const int top = kLevels - 1;
    const int ts0 = r.tiles[top];
    const int tx = ref.lv[top].w / ts0, ty = ref.lv[top].h / ts0;
    if (tx == 0 || ty == 0) throw std::invalid_argument("ssr: coarsest level holds no complete tile");
    Flow flow;
    flow.dx = Plane(tx, ty);
    flow.dy = Plane(tx, ty);
    flow.tile = ts0;
    flow.stride = ts0;
    for (int level = top;; --level) {
        const int ts = r.tiles[level];
        flow = block_matching(ref.lv[level], mov.lv[level], flow, ts, kRadii[level]);
        flow = ica(ref.lv[level], ref.pre[level], mov.lv[level], flow, kIcaIter);
        if (level == 0) break;
        const int target = level - 1;
        const int tts = r.tiles[target];
        const float pixel_scale = (float)kFactors[target];
        const float ratio = pixel_scale * (float)flow.stride / (float)tts;
        const float src_c = (float)flow.tile * pixel_scale / 2.0f;
        const float tgt_c = (float)tts / 2.0f;
        const float off = src_c - tgt_c;
        flow = transfer(flow, ref.lv[target], mov.lv[target], tts, tts, ratio, pixel_scale, off, off);
    }
    const float ratio = (float)flow.stride / 8.0f;
    const float off = (float)flow.tile / 2.0f - 16.0f / 2.0f;
    flow = transfer(flow, ref.lv[0], mov.lv[0], 16, 8, ratio, 1.0f, off, off);
    Flow out;
    out.dx = median3(flow.dx);
    out.dy = median3(flow.dy);
    out.tile = 16;
    out.stride = 8;
    return out;
}

}  // namespace ssr
}  // namespace hhsr
