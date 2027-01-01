// align61.h - the whole RCam 6.1 aligner (BuildAlignPyramidForBurst 0x274340 + AlignAlt level loop
// 0x277770), our own code. Schedule: LK(T, 2) and L1(T, r1) on level 0, then per coarser level
// LK(t, 3) + L2(t) (FFT SSD search, reach 4, level factor 4) until max_resolvable >= 256.
// Hand-over between entries, global estimate, UpsampleAlignment, the final regrid and the
// median are the 6.3 code (same algorithm in both libraries).
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../prof61.h"
#include "align63core.h"
#include "l2align61.h"
#include "par61.h"
#include "prealign61.h"
#include "rigid61.h"

namespace a61 {

using ra63::Gray16;
using ra63::TileField;
using ra63::RawFrame;

enum Kind { LK = 0, L1 = 1, L2 = 2 };

struct Ent {
    Kind k;
    int T, n;
    float reach;
    int factor;
    int level = 0;
    int box[4] = {0, 0, -1, -1};
    bool active = false;
};

struct Params {
    int max_displacement = 256;
    int flow_stride = 8;
    int tile_size = 16;
    int lk_iters_finest = 2;
    int lk_iters_coarser = 3;
    int white_level = 1023;
    int out_x0 = 0, out_y0 = 0, out_w = 0, out_h = 0;
    int cap0 = 64;                  // 0x40 (0x80 with the "large" option)
    bool prealign = false;          // Global Pre-Alignment (prealign61.h)
    RigidParams rigid;              // Rigid Flow only (align_frame's theta)
};

inline float max_resolvable(const std::vector<Ent> &e) {
    float best = 0.f, cum = 1.f;
    for (const auto &x : e) {
        const float v = cum * x.reach;
        if (!(v <= best)) best = v;
        cum = cum * (float)x.factor;
    }
    return best;
}

inline Ent mk(Kind k, int T, int n) {
    Ent e;
    e.k = k; e.T = T; e.n = n;
    if (k == LK) { e.reach = 0.5f; e.factor = 1; }
    else if (k == L1) { e.reach = (float)n; e.factor = 1 << ((int)std::log2(2.0f * n) & 31); }
    else { e.reach = 4.0f; e.factor = 4; }
    return e;
}

inline std::vector<Ent> make_schedule(const Params &p) {
    std::vector<Ent> e;
    int tile = p.tile_size;
    if (p.lk_iters_finest > 0) e.push_back(mk(LK, tile, p.lk_iters_finest));
    e.push_back(mk(L1, tile, 1));
    int cap = p.cap0;
    const float maxd = (float)p.max_displacement;
    while (max_resolvable(e) < maxd) {
        int t = tile <= cap ? tile : cap;
        if (t < 9) t = 8;
        if (p.lk_iters_finest > 0) e.push_back(mk(LK, t, p.lk_iters_coarser));
        e.push_back(mk(L2, t, 4));
        cap >>= 2;
        tile = t;
    }
    return e;
}

inline void entry_box(const Ent &e, int x0, int y0, int x1, int y1, int box[4]) {
    const int r = (int)std::ceil(e.reach);
    const double s = (double)e.T;
    box[0] = (int)std::ceil((double)(x0 + r) / s);
    box[1] = (int)std::ceil((double)(y0 + r) / s);
    box[2] = (int)std::floor((double)(1 + x1 - r) / s) - 1;
    box[3] = (int)std::floor((double)(1 + y1 - r) / s) - 1;
}

// alt pixels [x, x + w) x [y, y + h) (absolute): a pointer into the image, or a clamped copy in buf when it sticks out
inline const uint16_t *patch61(const Gray16 &alt, int x, int y, int w, int h, std::vector<uint16_t> &buf, int &stride) {
    const int lx = x - alt.x0, ly = y - alt.y0;
    if (lx >= 0 && ly >= 0 && lx + w <= alt.w && ly + h <= alt.h) {
        stride = alt.w;
        return &alt.px[(size_t)ly * alt.w + lx];
    }
    buf.resize((size_t)w * h);
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c) buf[(size_t)r * w + c] = (uint16_t)alt.clamped(x + c, y + r);
    stride = w;
    return buf.data();
}

// one tile of BlockLucasKanadeHalide: the 8 T^2-scaled sums Sx, Sy of gradient x warped alt. N = T when known at compile time
template <int N>
inline void lk_sums61(int Tn, const uint16_t *a0, int as, const int16_t *gx, const int16_t *gy, int gs, const float w[4],
                      float *cx, float *cy, float *aw, float &Sx, float &Sy) {
    const int T = N ? N : Tn;
    const float w_x1y0 = w[0], w_x1y1 = w[1], w_x0y1 = w[2], w_x0y0 = w[3];
    for (int c = 0; c < T; ++c) cx[c] = cy[c] = 0.f;
    for (int rr = 0; rr < T; ++rr) {
        const int r = T == 16 && rr < 2 ? 1 - rr : rr;   // closure 0x292774 (T = 16): row 1 first (plain product), then rows 0, 2..15
        const uint16_t *p = a0 + (size_t)r * as, *q = p + as;
        const int16_t *u = gx + (size_t)r * gs, *v = gy + (size_t)r * gs;
        for (int c = 0; c < T; ++c) {
            float a = w_x1y0 * (float)p[c + 1];
            a = std::fma(w_x1y1, (float)q[c + 1], a);
            a = std::fma(w_x0y1, (float)q[c], a);
            a = std::fma(w_x0y0, (float)p[c], a);
            aw[c] = (float)(int16_t)(int32_t)a;
        }
        if (T == 16 && rr == 0)
            for (int c = 0; c < T; ++c) { cx[c] = (float)u[c] * aw[c]; cy[c] = (float)v[c] * aw[c]; }
        else
            for (int c = 0; c < T; ++c) {
                cx[c] = std::fma((float)u[c], aw[c], cx[c]);
                cy[c] = std::fma((float)v[c], aw[c], cy[c]);
            }
    }
    Sx = Sy = 0.f;
    if (T == 16) {              // c0 + (((c1 + c2) + c3) + ... + c15)
        float tx_ = cx[1] + cx[2], ty_ = cy[1] + cy[2];
        for (int c = 3; c < T; ++c) { tx_ = tx_ + cx[c]; ty_ = ty_ + cy[c]; }
        Sx = cx[0] + tx_; Sy = cy[0] + ty_;
    } else {
        for (int c = 0; c < T; ++c) { Sx = Sx + cx[c]; Sy = Sy + cy[c]; }
    }
}

// BlockLucasKanadeHalide 0x291174 (generic closure 0x294494; T == 16 closure 0x292774): one iteration
// over the box. Float bilinear warp of the alt tile (truncated to int16), per-column fused sums of
// gradient x warped over rows, columns summed in order, then the 2x2 solve with a reciprocal.
inline void lk_iterate61(const ra63::Grad16 &g, const std::vector<float> &prod, const int box[4], const Gray16 &alt,
                         int T, TileField &field) {
    const int nx = box[2] - box[0] + 1, ny = box[3] - box[1] + 1;
    if (nx <= 0 || ny <= 0) return;
    const float inv = 1.0f / (float)(T * T * 8);
    const size_t np = (size_t)nx * ny;
    par61::rows(ny, 4, [&](int ja, int jb) {
        std::vector<float> tmp((size_t)T * 3);
        std::vector<uint16_t> pbuf;
        for (int ty = box[1] + ja; ty < box[1] + jb; ++ty)
            for (int tx = box[0]; tx <= box[2]; ++tx) {
                const float vx = field.at(0, tx, ty), vy = field.at(1, tx, ty);
                const float flx = std::floor(vx), fly = std::floor(vy);
                const int ix = (int)flx, iy = (int)fly;
                const float fx = vx - flx, fy = vy - fly;
                const float omy = (fly - vy) + 1.0f, omx = (flx - vx) + 1.0f;
                const float w[4] = {fx * omy, fx * fy, omx * fy, omx * omy};
                const int ox = T * tx, oy = T * ty;
                int as;
                const uint16_t *a0 = patch61(alt, ox + ix, oy + iy, T + 1, T + 1, pbuf, as);
                const size_t go = (size_t)(oy - g.y0) * g.w + (ox - g.x0);
                float Sx, Sy;
                if (T == 16) lk_sums61<16>(T, a0, as, &g.gx[go], &g.gy[go], g.w, w, &tmp[0], &tmp[(size_t)T], &tmp[(size_t)T * 2], Sx, Sy);
                else if (T == 8) lk_sums61<8>(T, a0, as, &g.gx[go], &g.gy[go], g.w, w, &tmp[0], &tmp[(size_t)T], &tmp[(size_t)T * 2], Sx, Sy);
                else lk_sums61<0>(T, a0, as, &g.gx[go], &g.gy[go], g.w, w, &tmp[0], &tmp[(size_t)T], &tmp[(size_t)T * 2], Sx, Sy);
                const size_t ti = (size_t)(ty - box[1]) * nx + (tx - box[0]);
                const float P0 = prod[ti], P1 = prod[np + ti], P2 = prod[2 * np + ti];
                const float P3 = prod[3 * np + ti], P4 = prod[4 * np + ti];
                const float s3 = std::fma(inv, Sx, -P3);
                const float s4 = std::fma(inv, Sy, -P4);
                const float den = std::fma(P1, P0, -(P2 * P2)) + 1.0f;
                const float rd = 1.0f / den;
                const float nxm = std::fma(P2, s4, -(P1 * s3));
                const float nym = std::fma(P2, s3, -(P0 * s4));
                field.at(0, tx, ty) = std::fma(nxm, rd, vx);
                field.at(1, tx, ty) = std::fma(nym, rd, vy);
            }
    });
}

template <int N>
inline uint32_t sad61(const uint16_t *a, int sa, const uint16_t *b, int sb, int Tn) {
    const int T = N ? N : Tn;
    uint32_t s = 0;
    for (int r = 0; r < T; ++r, a += sa, b += sb)
        for (int c = 0; c < T; ++c) s += (uint32_t)std::abs((int)a[c] - (int)b[c]);
    return s;
}

// L1 search (ra61::l1_search, the same steps) on the finest level: (2 radius + 1)^2 sums of absolute differences around
// the rounded start, the first minimum, a parabola per axis times the reciprocal
inline void l1_search61(const Gray16 &base, const Gray16 &alt, const TileField &init, int T, int radius, const int box[4],
                        TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int n = 2 * radius + 1;
    const float inv_area = ra61::recip_estimate_nr((float)(T * T));   // FRECPE + one FRECPS step
    par61::rows(out.h, 4, [&](int ja, int jb) {
        std::vector<uint32_t> cost((size_t)n * n);
        std::vector<uint16_t> pbuf;
        for (int ty = box[1] + ja; ty < box[1] + jb; ++ty)
            for (int tx = box[0]; tx <= box[2]; ++tx) {
                const int ix = (int)std::nearbyint(init.clamped(0, tx, ty));
                const int iy = (int)std::nearbyint(init.clamped(1, tx, ty));
                const int ox = T * tx, oy = T * ty;
                int as;
                const uint16_t *a0 = patch61(alt, ox + ix - radius, oy + iy - radius, T + 2 * radius, T + 2 * radius, pbuf, as);
                const uint16_t *b0 = &base.px[(size_t)(oy - base.y0) * base.w + (ox - base.x0)];
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b) {
                        const uint16_t *pa = a0 + (size_t)a * as + b;
                        cost[(size_t)a * n + b] = T == 16 ? sad61<16>(b0, base.w, pa, as, T) : sad61<0>(b0, base.w, pa, as, T);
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
                    if (std::fabs(half) > 1e-6f) v = (half - (float)(uint32_t)(cp - c0)) * (1.0f / den);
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
    });
}

struct Base {
    std::vector<Ent> ent;
    std::vector<Gray16> gray;
    std::vector<ra63::Grad16> grad;
    std::vector<std::vector<float>> prod;      // LK entries
    std::vector<ra61::U32Img> acorr;         // L2 entries: base windowed autocorrelation
    std::vector<ra61::DftTiles> dft;         // L2 entries: base tiled DFT
    PrePyramid pre;                          // Global Pre-Alignment only
};

inline Base build_base(const RawFrame &base, const Params &prm) {
    Base bp;
    bp.ent = make_schedule(prm);
    const int gx0 = base.x0 / 2, gy0 = base.y0 / 2, gw = base.width / 2, gh = base.height / 2;
    bp.gray.push_back(ra63::raw_to_gray(base, base.gain, prm.white_level, gx0, gy0, gw, gh));
    bp.grad.push_back(ra63::Grad16());
    if (prm.prealign) bp.pre = pre_pyramid(bp.gray[0]);
    int x0 = gx0, y0 = gy0, x1 = gx0 + gw - 1, y1 = gy0 + gh - 1;
    int level = 0;
    const size_t n = bp.ent.size();
    bp.prod.resize(n); bp.acorr.resize(n); bp.dft.resize(n);
    for (size_t u = 0; u < n; ++u) {
        Ent &E = bp.ent[u];
        if (u > 0 && bp.ent[u - 1].factor > 1) {
            const double f = bp.ent[u - 1].factor;
            x0 = (int)std::lround(x0 / f); y0 = (int)std::lround(y0 / f);
            x1 = (int)std::lround(x1 / f); y1 = (int)std::lround(y1 / f);
            bp.gray.push_back(ra63::downsample(bp.gray.back(), bp.ent[u - 1].factor, x0, y0, x1 - x0 + 1, y1 - y0 + 1));
            bp.grad.push_back(ra63::Grad16());
            ++level;
        }
        E.level = level;
        entry_box(E, x0, y0, x1, y1, E.box);
        if (E.box[2] < E.box[0] || E.box[3] < E.box[1]) break;
        E.active = true;
        const Gray16 &G = bp.gray[level];
        if (E.k == LK) {
            if (bp.grad[level].gx.empty()) bp.grad[level] = ra63::image_gradient(G);
            ra63::products(G, bp.grad[level], E.T, E.box, bp.prod[u]);
        } else if (E.k == L2) {
            const int f = E.T / 8, nx = E.box[2] - E.box[0] + 1, ny = E.box[3] - E.box[1] + 1;
            bp.acorr[u] = ra61::autocorr61(G, 8 * f * E.box[0], 8 * f * E.box[1], 8 * f * nx, 8 * f * ny);
            bp.dft[u] = ra61::tiled_dft61(G, f * E.box[0], f * E.box[1], f * nx, f * ny);
        }
    }
    return bp;
}

struct Dump {                       // per processed entry (coarse -> fine)
    std::vector<int> idx;
    std::vector<TileField> init, result;
    std::vector<float> gx, gy;      // global estimate used for the next hand-over (NaN if copied)
    TileField regrid, median;
};

// (gox, goy): the frame's tile-grid offset of the final flow grid in gray px (0 = the reference): flow texel i is
// measured over gray x in [stride i - gox + shift, ... + tile), the reference's own convention for a per-frame grid jitter
// theta (Rigid Flow): non-null adds the rigid refinement of rigid61.h after the median and receives each tile's rotation
// global (Global Pre-Alignment, prm.prealign): receives the frame's global motion
// prof: non-null adds the time of each step (debug log)
inline ra63::Flow align_frame(const Base &bp, const RawFrame &alt, const Params &prm, Dump *dump = nullptr, int gox = 0,
                              int goy = 0, std::vector<float> *theta = nullptr, GlobalRigid *global = nullptr,
                              mfm61::Prof61 *prof = nullptr) {
    mfm61::Steps61 T(prof);
    const auto &ent = bp.ent;
    const Gray16 &g0 = bp.gray[0];
    ra63::Flow out;
    out.stride = prm.flow_stride;
    out.gray_x0 = g0.x0; out.gray_y0 = g0.y0; out.gray_w = g0.w; out.gray_h = g0.h;
    const int S = prm.flow_stride, cap = prm.tile_size;
    int ow = prm.out_w, oh = prm.out_h;
    if (ow <= 0 || oh <= 0) { ow = (g0.w + S - 1) / S; oh = (g0.h + S - 1) / S; }
    const int ox0 = prm.out_x0, oy0 = prm.out_y0;
    size_t n = 0;
    while (n < ent.size() && ent[n].active) ++n;
    if (theta) theta->assign((size_t)ow * oh, 0.0f);
    if (n == 0) { out.field.reset(ox0, oy0, ow, oh); return out; }
    std::vector<Gray16> ag;
    ag.push_back(ra63::raw_to_gray(alt, alt.gain, prm.white_level, g0.x0, g0.y0, g0.w, g0.h));
    T.step("gray image");
    GlobalRigid G;
    Gray16 unwarped;                // the frame itself when ag[0] is the pre-aligned one
    if (prm.prealign) {
        G = global_prealign(bp.pre, pre_pyramid(ag[0]), g0);
        if (G.used) {
            Gray16 w = warp_global(ag[0], G);
            unwarped = std::move(ag[0]);
            ag[0] = std::move(w);
        }
        if (global) *global = G;
        T.step("global pre-alignment");
    }
    for (size_t u = 1; u < n; ++u)
        if (ent[u].level != ent[u - 1].level) {
            const Gray16 &B = bp.gray[ent[u].level];
            ag.push_back(ra63::downsample(ag.back(), ent[u - 1].factor, B.x0, B.y0, B.w, B.h));
        }
    T.step("pyramid");
    std::vector<ra61::U32Img> aac(ag.size());
    std::vector<bool> aac_ok(ag.size(), false);
    TileField cur, init;
    init.reset(0, 0, 1, 1);
    for (int i = (int)n - 1; i >= 0; --i) {
        const Ent &E = ent[i];
        const Gray16 &B = bp.gray[E.level], &A = ag[E.level];
        if (E.k == L1) {
            l1_search61(B, A, init, E.T, E.n, E.box, cur);
        } else if (E.k == L2) {
            if (!aac_ok[E.level]) {
                aac[E.level] = ra61::autocorr61(A, A.x0, A.y0, A.w - 7, A.h - 7);
                aac_ok[E.level] = true;
            }
            ra61::l2_min61(bp.acorr[i], bp.dft[i], A, aac[E.level], init, E.T / 8, E.box, cur);
        } else {
            cur.reset(E.box[0], E.box[1], E.box[2] - E.box[0] + 1, E.box[3] - E.box[1] + 1);
            for (int ty = init.y0; ty < init.y0 + init.h; ++ty)
                for (int tx = init.x0; tx < init.x0 + init.w; ++tx)
                    if (tx >= cur.x0 && tx < cur.x0 + cur.w && ty >= cur.y0 && ty < cur.y0 + cur.h)
                        for (int c = 0; c < 3; ++c) cur.at(c, tx, ty) = init.at(c, tx, ty);
            for (int it = 0; it < E.n; ++it) lk_iterate61(bp.grad[E.level], bp.prod[i], E.box, A, E.T, cur);
        }
        T.step(E.k == LK ? "Lucas-Kanade refinement" : E.k == L1 ? "block matching, finest level (L1)"
                                                                   : "block matching, coarse levels (L2)");
        if (dump) { dump->idx.push_back(i); dump->init.push_back(init); dump->result.push_back(cur); }
        if (i == 0) break;
        const Ent &F = ent[i - 1];
        const float f = (float)F.factor;
        if (F.T == F.factor * E.T) {
            init = cur;
            if (f != 1.0f)
                for (int c = 0; c < 2; ++c)
                    for (auto &v : init.p[c]) v = f * v;
            if (dump) { dump->gx.push_back(NAN); dump->gy.push_back(NAN); }
        } else {
            float gxe, gye;
            ra63::global_estimate(cur, gxe, gye);
            if (dump) { dump->gx.push_back(gxe); dump->gy.push_back(gye); }
            const int rate = F.T ? (F.factor * E.T) / F.T : 0;
            ra63::upsample_select(cur, rate, bp.gray[F.level], ag[F.level], 0, 0, F.T, F.T, f * gxe, f * gye, f, 1.0f,
                                    F.box, init);
        }
        T.step("upsampling between levels");
    }
    const Ent &E0 = ent[0];
    const int T0 = E0.T;
    const int tile = std::min(2 * S, cap);
    const int shift = (cap - tile) / 2;
    int box[4];
    box[0] = std::max(ox0, (int)std::ceil((double)(T0 * E0.box[0]) / S));
    box[1] = std::max(oy0, (int)std::ceil((double)(T0 * E0.box[1]) / S));
    box[2] = std::min(ox0 + ow - 1, (int)std::floor((double)(T0 + (S - cap) + E0.box[2] * T0) / S) - 1);
    box[3] = std::min(oy0 + oh - 1, (int)std::floor((double)(T0 + (S - cap) + E0.box[3] * T0) / S) - 1);
    if (box[2] < box[0] || box[3] < box[1]) throw std::runtime_error("flow grid does not overlap the aligned area");
    TileField up;
    ra63::upsample_select(cur, S ? T0 / S : 0, g0, ag[0], gox - shift, goy - shift, S, tile, 0.f, 0.f, 1.0f, -1.0f, box, up);
    if (dump) dump->regrid = up;
    ra63::median3x3(up, ox0, oy0, ow, oh, out.field);
    if (dump) dump->median = out.field;
    T.step("flow grid + median");
    if (G.used) {                   // tile centre c, flow d on the pre-aligned frame -> G(c + d) - c on the frame itself
        const float half = 0.5f * (float)(tile - 1);
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                const size_t i = (size_t)y * ow + x;
                const float cx = (float)(S * (ox0 + x) - (gox - shift)) + half, cy = (float)(S * (oy0 + y) - (goy - shift)) + half;
                float mx, my;
                G.map(cx + out.field.p[0][i], cy + out.field.p[1][i], mx, my);
                out.field.p[0][i] = mx - cx;
                out.field.p[1][i] = my - cy;
            }
        if (theta) std::fill(theta->begin(), theta->end(), G.phi);
    }
    if (theta) {
        ra63::Grad16 own;
        const ra63::Grad16 *g = &bp.grad[0];
        if (g->gx.empty()) { own = ra63::image_gradient(g0); g = &own; }
        rigid_refine(g0, *g, G.used ? unwarped : ag[0], S, tile, gox - shift, goy - shift, prm.rigid, out.field, *theta);
        T.step("rigid refinement");
    }
    const float s = (alt.gain * 4096.0f) / (float)(prm.white_level + 1);
    const float k2 = E0.k == LK ? -1.0f : 1.0f / s;
    if (std::fabs(k2 + -1.0f) > 1e-6f)
        for (auto &v : out.field.p[2]) v = k2 * v;
    return out;
}

}  // namespace a61
