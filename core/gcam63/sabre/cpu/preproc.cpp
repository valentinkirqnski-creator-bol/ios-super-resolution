// COPIED from scratchpad/sabre63_repro/src/preproc.cpp (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// preproc.cpp - see preproc.h
#include "preproc.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>

#include "libdata.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre63 {

float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white) {
    (void)H;
    const int x0 = rect[0], w = rect[1] - rect[0], y0 = rect[2], h = rect[3] - rect[2];
    // central window: [x0 + w/8, x0 + 7w/8) rounded down to multiples of 4, rows to multiples of 2
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
    // column phase of the sampled green: 1 for RGGB / BGGR, 0 for GRBG / GBRG (green on row 0)
    const int phase = (bayer == 1 || bayer == 2) ? 1 : 0;
    const float blk = black[phase];
    const int wl = white < 0x400 ? 0x3ff : white;
    int shift = 0;
    if (wl > 0x7ff) { int t = (wl >> 10) - 1; do { t >>= 1; ++shift; } while (t != 0); }
    std::vector<long long> hist(0x800, 0);
    const int tasks = rows >> 3;
    for (int i = 0; i < tasks; ++i) {
        const uint16_t *row = raw + (size_t)(ys + i * 8) * W + xs;
        for (int x = phase; x < cols; x += 2) {
            int v = row[x];
            if (v > 0x3ff) v = ((v - 0x400) >> shift) + 0x400;
            if (v < 0x800) hist[v]++;   // values above the white level are outside the histogram (undefined in GCam)
        }
    }
    const int n = tasks * (cols >> 1);
    long long s = 0;
    for (int b = 0; b < 0x800; ++b) s += hist[b] * (long long)b;
    double m = (double)s / (double)n;
    double r = (m - (double)blk) / (double)((float)white - blk);
    if (r < 0.0) r = 0.0;      // fmax(r, 0): a NaN (no sampled rows) propagates
    if (std::isnan(r)) { const uint32_t qn = 0x7fc00000u; float f; std::memcpy(&f, &qn, 4); return f; }   // AArch64 default NaN
    return (float)r;
}

float estimate_snr(float msl, const float S[4], const float O[4], int bayer) {
    int a = 1, b = 2;                    // green CFA sites (row-major 2x2) per GCam bayer enum
    if (bayer == 3 || bayer == 4) { a = 0; b = 3; }
    const float scale = (S[a] + S[b]) * 0.5f, offset = (O[a] + O[b]) * 0.5f;
    float s = msl;
    if (s < 0.0f) s = LIB.f32(0x170700);   // missing mean signal level, no unapplied gain
    const float var = offset + scale * s;
    return s / std::sqrt(var);
}

namespace {
struct Curve { std::vector<std::pair<float, float>> pts; };
// piecewise-linear lookup with the clamping and the upper_bound search of the tuning code
float interp(const Curve &c, float x) {
    if (c.pts.empty()) return 0.0f;
    if (x <= c.pts.front().first) return c.pts.front().second;
    if (c.pts.back().first <= x) return c.pts.back().second;
    size_t i = 0;
    while (i < c.pts.size() && c.pts[i].first <= x) ++i;
    const float x0 = c.pts[i - 1].first, y0 = c.pts[i - 1].second, x1 = c.pts[i].first, y1 = c.pts[i].second;
    const float t = (x - x0) / (x1 - x0);
    return y1 * t + y0 * (1.0f - t);
}
std::pair<float, float> pair_at(uint32_t vaddr) { return {LIB.f32(vaddr), LIB.f32(vaddr + 4)}; }
// a float built by the tuning code as an immediate: movz wN, #imm16, lsl #16 at vaddr
float movz_f32(uint32_t vaddr) {
    const uint32_t ins = (uint32_t)LIB.i32(vaddr);
    const uint32_t imm16 = (ins >> 5) & 0xffff, hw = (ins >> 21) & 3;
    uint32_t bits = imm16 << (16 * hw);
    float f; std::memcpy(&f, &bits, 4); return f;
}
// "sub wD, wN, #imm12, lsl #12" applied to the movz value at vaddr_movz
float movz_sub_f32(uint32_t vaddr_movz, uint32_t vaddr_sub) {
    const uint32_t ins = (uint32_t)LIB.i32(vaddr_movz);
    uint32_t bits = ((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3));
    const uint32_t sub = (uint32_t)LIB.i32(vaddr_sub);
    const uint32_t imm12 = (sub >> 10) & 0xfff, sh = (sub >> 22) & 1;
    bits -= imm12 << (sh ? 12 : 0);
    float f; std::memcpy(&f, &bits, 4); return f;
}
// a pair of floats built as a 64-bit immediate by a movz / movk instruction sequence at the given addresses
std::pair<float, float> movk_pair(std::initializer_list<uint32_t> addrs) {
    uint64_t v = 0;
    for (uint32_t a : addrs) {
        const uint32_t ins = (uint32_t)LIB.i32(a);
        const uint64_t imm = (uint64_t)((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3));
        const bool keep = ((ins >> 29) & 3) == 3;              // movk keeps the other bits
        v = keep ? ((v & ~((uint64_t)0xffff << (16 * ((ins >> 21) & 3)))) | imm) : imm;
    }
    const uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    float x, y; std::memcpy(&x, &lo, 4); std::memcpy(&y, &hi, 4); return {x, y};
}
}  // namespace

RenderParams sabre_render_params(float snr, int frames) {
    // defaults (14 floats) and curves of the SABRE tuning builder (vaddr 0x148f1b4)
    RenderParams r;
    const uint32_t def_addr[6] = {0x16ca80, 0x16ca88, 0x16c7c0, 0x16c7c8, 0x16ed90, 0x16ed98};
    for (int k = 0; k < 6; ++k) { auto pr = pair_at(def_addr[k]); r.p[2 * k] = pr.first; r.p[2 * k + 1] = pr.second; }
    { auto pr = movk_pair({0x148f1e4, 0x148f1e8, 0x148f1ec, 0x148f1f4}); r.p[12] = pr.first; r.p[13] = pr.second; }
    Curve c0, c1, c2, c3, c4, c5;
    c0.pts = {pair_at(0x16d4d0), pair_at(0x16d4d8)};
    c1.pts = {pair_at(0x16f610), pair_at(0x16f618), {movz_f32(0x148f278), movz_sub_f32(0x148f274, 0x148f27c)}};
    c2.pts = {pair_at(0x16c7d0), pair_at(0x16c7d8), pair_at(0x16d8e0), pair_at(0x16d8e8)};
    c3.pts = {pair_at(0x16f3f0), pair_at(0x16f3f8), pair_at(0x16f850), pair_at(0x16f858)};
    c4.pts = {movk_pair({0x148f4dc, 0x148f4e0})};
    c5.pts = {movk_pair({0x148f52c, 0x148f530})};
    const float x = std::sqrt((float)frames / 12.0f) * snr;
    r.p[0] = interp(c0, x);
    r.p[4] = interp(c4, x);
    r.p[5] = interp(c5, x);
    r.p[1] = interp(c1, x);
    r.p[2] = interp(c2, x);
    r.p[3] = interp(c3, x);
    return r;
}

namespace {
// C-style division and arithmetic halving helpers (round toward zero, then floor for the halving)
inline int half_floor(int v) { return (v < 0 ? v + 1 : v) >> 1; }
inline int div0(int a, int b) { return b ? a / b : 0; }
// centred offsets of a tile grid of tw x th tiles over a gray image of gw x gh
void centre_offsets(TileLayout &t, int gw, int gh) {
    const int ovl = t.stride - t.tile;   // negative overlap
    t.ox = half_floor(gw + ovl - t.tw * t.stride);
    t.oy = half_floor(gh + ovl - t.th * t.stride);
}
// round the offsets to multiples of (ax, ay), away from the grid centre half a step
void align_offsets(TileLayout &t, int ax, int ay) {
    const int sx = t.ox < 0 ? -1 : 1, sy = t.oy < 0 ? -1 : 1;
    t.ox = div0(t.ox + half_floor(sx * ax), ax) * ax;
    t.oy = div0(t.oy + half_floor(sy * ay), ay) * ay;
}
}  // namespace

TileLayout make_tile_layout(int gw, int gh, int tile, int stride) {
    TileLayout t{0, 0, tile, stride, 0, 0};
    const int ovl = stride - tile;
    const int pad = tile - ((ovl == 0 || stride < tile) ? 1 : 0);
    t.tw = std::max(1, div0(gw + pad + 3, stride));
    t.th = std::max(1, div0(gh + pad + 1, stride));
    centre_offsets(t, gw, gh);
    // first-pass alignment (x to 4 with a +-2 bias, y to 2 with a +-1 bias)
    {
        const int dx = gw + ovl - t.tw * stride, dy = gh + ovl - t.th * stride;
        const int bx = dx > -2 ? 2 : -2, by = dy > -2 ? 1 : -1;
        int ux = bx + half_floor(dx), uy = by + half_floor(dy);
        ux = (ux < 0 ? ux + 3 : ux) & ~3;
        uy = (uy < 0 ? uy + 1 : uy) & ~1;
        t.ox = ux; t.oy = uy;
    }
    if (t.th & 1) {   // SABRE needs an even number of tile rows
        t.th += 1;
        centre_offsets(t, gw, gh);
        align_offsets(t, 4, 2);
    }
    return t;
}

// --------------------------------------------------------------------------- alignment tile size
int sabre_align_tile_size(float snr) {
    using namespace libaddr;
    struct Pt { float x; int32_t y; };
    std::vector<Pt> c = {
        {std::nextafterf(LIB.fmov_imm_f32(kTileX0Fmov), 0.0f), LIB.i32(kTileY0X1)},
        {LIB.f32(kTileY0X1 + 4), LIB.movz_i32(kTileY1Mov)},
        {std::nextafterf(LIB.f32(kTileX2), 0.0f), LIB.i32(kTileY2X3)},
        {LIB.f32(kTileY2X3 + 4), LIB.movz_i32(kTileY3Mov)},
    };
    std::sort(c.begin(), c.end(), [](const Pt &a, const Pt &b) { return a.x < b.x; });
    int32_t v;
    if (c.front().x >= snr) v = c.front().y;
    else if (c.back().x <= snr) v = c.back().y;
    else {
        size_t p = 0;
        while (p < c.size() && !(c[p].x > snr)) ++p;          // first point with x > snr
        const float t = (snr - c[p - 1].x) / (c[p].x - c[p - 1].x);
        const float a = (1.0f - t) * (float)c[p - 1].y, b = t * (float)c[p].y;
        v = (int32_t)std::lroundf(a + b);
    }
    const int sh = (int)std::floor(std::log2((double)v));
    return 1 << sh;
}

}  // namespace sabre63
