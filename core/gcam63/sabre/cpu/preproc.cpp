// preproc.cpp - see preproc.h. VENDORED from git f2b29a7 core/gcam63/sabre/cpu/preproc.cpp: mean_signal_level,
// estimate_snr, make_tile_layout and sabre_align_tile_size unchanged except the library reads -> sabre63_consts.h
// (LIB.f32(0x170700) -> kMissingSignalLevel; the tile-size curve points -> kAlignTile*, the values read from it).
#include "preproc.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "../sabre63_consts.h"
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
    if (s < 0.0f) s = consts::kMissingSignalLevel;   // missing mean signal level, no unapplied gain (LIB 0x170700)
    const float var = offset + scale * s;
    return s / std::sqrt(var);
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

int sabre_align_tile_size(float snr) {
    struct Pt { float x; int32_t y; };
    std::vector<Pt> c = {
        {consts::kAlignTileX0, consts::kAlignTileY0},
        {consts::kAlignTileX1, consts::kAlignTileY1},
        {consts::kAlignTileX2, consts::kAlignTileY2},
        {consts::kAlignTileX3, consts::kAlignTileY3},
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
