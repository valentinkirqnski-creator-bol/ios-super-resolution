// l2align61.h - the "L2" pyramid levels of the RCam 6.1 aligner (L2PyramidLevel): base tiled DFT
// (TiledDftHalide), windowed autocorrelation (WindowedAutocorrelationHalide) and the FFT
// sum-of-squared-differences search with a quadratic fit (AlignL2Min, 9x9 displacements).
// Our own code; algorithm and float operation order recovered from the reference library 6.1.009.
// Build with -ffp-contract=off and real FMA (-mfma): every fused operation is explicit.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "fft61.h"
#include "align61core.h"
#include "par61.h"

namespace ra61 {

struct U32Img {                     // uint32 image with an absolute origin
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<uint32_t> px;
    uint32_t at(int x, int y) const { return px[(size_t)(y - y0) * w + (x - x0)]; }
};

// Windowed autocorrelation: S(x, y) = sum_{i,j<8} I(x+j, y+i)^2 (edge-clamped reads), uint32 wrap.
// Exact integers mod 2^32, so the window is summed as rows of 8 first, then as a running sum over the rows
template <class G>
inline U32Img autocorr61(const G &g, int x0, int y0, int w, int h) {
    constexpr int win = 8;
    U32Img o;
    o.x0 = x0; o.y0 = y0; o.w = w; o.h = h;
    o.px.assign((size_t)w * h, 0);
    par61::rows(h, 32, [&](int ya, int yb) {
        std::vector<uint32_t> hs((size_t)w * win), sq((size_t)w + win), s2((size_t)w + win), s4((size_t)w + win), acc((size_t)w, 0u);
        const int nx = w + win - 1;
        const int in0 = std::min(std::max(g.x0 - x0, 0), nx), in1 = std::max(in0, std::min(nx, g.x0 + g.w - x0));
        auto row = [&](int y, uint32_t *d) {   // d[x] = sum of the squares of row y0 + y, columns x .. x + 7
            const int yy = std::min(std::max(y0 + y, g.y0), g.y0 + g.h - 1);
            const auto *p = &g.px[(size_t)(yy - g.y0) * g.w];
            uint32_t *q = sq.data(), *a = s2.data(), *b = s4.data();
            const uint32_t l = (uint32_t)(uint16_t)p[0], r = (uint32_t)(uint16_t)p[g.w - 1];
            for (int x = 0; x < in0; ++x) q[x] = l * l;
            const auto *pi = p + (x0 - g.x0);
            for (int x = in0; x < in1; ++x) q[x] = (uint32_t)(uint16_t)pi[x] * (uint32_t)(uint16_t)pi[x];
            for (int x = in1; x < nx; ++x) q[x] = x0 + x < g.x0 ? l * l : r * r;
            for (int x = 0; x < w + 6; ++x) a[x] = q[x] + q[x + 1];
            for (int x = 0; x < w + 4; ++x) b[x] = a[x] + a[x + 2];
            for (int x = 0; x < w; ++x) d[x] = b[x] + b[x + 4];
        };
        uint32_t *ac = acc.data();
        for (int i = 0; i < win - 1; ++i) {
            uint32_t *d = &hs[(size_t)((ya + i) % win) * w];
            row(ya + i, d);
            for (int x = 0; x < w; ++x) ac[x] += d[x];
        }
        for (int y = ya; y < yb; ++y) {
            uint32_t *d = &hs[(size_t)((y + win - 1) % win) * w];   // the slot of row y - 1, already taken out
            row(y + win - 1, d);
            uint32_t *out = &o.px[(size_t)y * w];
            for (int x = 0; x < w; ++x) { ac[x] += d[x]; out[x] = ac[x]; }
            const uint32_t *old = &hs[(size_t)(y % win) * w];
            for (int x = 0; x < w; ++x) ac[x] -= old[x];
        }
    });
    return o;
}

// Base tiled DFT: tile (tx, ty) = the 8x8 block at (8 tx, 8 ty) zero-padded to 16x16, Halide r2c
// (zip width 4, gain 1/2 folded = unscaled result), out[ky 0..8][kx 0..15].
struct DftTiles {
    int tx0 = 0, ty0 = 0, ntx = 0, nty = 0;
    std::vector<fft61::Cx> v;       // [ty][tx][9][16]
    const fft61::Cx *tile(int tx, int ty) const { return &v[(((size_t)(ty - ty0) * ntx) + (tx - tx0)) * 144]; }
};

template <class G>
inline DftTiles tiled_dft61(const G &g, int tx0, int ty0, int ntx, int nty) {
    DftTiles d;
    d.tx0 = tx0; d.ty0 = ty0; d.ntx = ntx; d.nty = nty;
    d.v.resize((size_t)ntx * nty * 144);
    par61::rows(nty, 4, [&](int ja, int jb) {
    for (int ty = ty0 + ja; ty < ty0 + jb; ++ty)
        for (int tx = tx0; tx < tx0 + ntx; ++tx) {
            float in[16][16] = {};
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) in[y][x] = (float)g.clamped(8 * tx + x, 8 * ty + y);
            fft61::Cx out[9][16];
            fft61::r2c16(in, out, 0, 0, 0.5f, 4, 2);
            std::memcpy((void *)d.tile(tx, ty), out, sizeof out);
        }
    });
    return d;
}

struct L2Var {                      // float-order variants (search knobs; defaults = binary)
    int fv1 = 0, fv2 = 0, fv2r = 2; // alt r2c contraction shapes
    int prod = 0;                   // 0: A conj(B) fma form; 1: conj(A) B
    int cv1 = 2, cv2 = 0;           // c2r contraction shapes
    int asum = 0;                   // order of the per-subtile autocorrelation sum
    int azw = 8;                    // alt r2c zip width
    int cv2b = -1;                  // c2r pass-2 shape for zipped columns 4..7
    int cv1r0 = 0;                  // c2r pass-1 shape for the zipped DC/Nyquist row
};

// AlignL2Min for one level.  f = tile size / 8 (sub-tiles per side); out box = tile indices.
// alt_lo/alt_hi: clamp range of the alt region origin (x, y).
template <class G, class TF>
inline void l2_min61(const U32Img &abase, const DftTiles &dbase, const G &alt, const U32Img &aalt,
                     const TF &init, int f, const int box[4], TF &out, const L2Var &V = L2Var()) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const float cgain = -1.0f / 128.0f;
    static const fft61::Twiddle16 Wg = [] { fft61::Twiddle16 w; w.make(+1, -1.0f / 128.0f, true); return w; }();
    const int R = 8 * f + 9;                       // origin clamp: alt.min + extent - 8 f - 9 (0x2b2b1c local_1a8)
    const int lox = alt.x0, hix = alt.x0 + alt.w - R, loy = alt.y0, hiy = alt.y0 + alt.h - R;
    const float scale = 1.0f / (float)(8 * f * 8 * f);
    static const float M[9][5] = {
        {-0.125f, -0.125f, 0.25f, 0.25f, 0.25f}, {0.f, -0.25f, -0.5f, 0.f, 0.5f}, {0.125f, -0.125f, 0.25f, -0.25f, 0.25f},
        {-0.25f, 0.f, 0.5f, 0.f, -0.5f},          {0.f, 0.f, -1.f, 0.f, -1.f},     {0.25f, 0.f, 0.5f, 0.f, -0.5f},
        {-0.125f, 0.125f, 0.25f, -0.25f, 0.25f},  {0.f, 0.25f, -0.5f, 0.f, 0.5f},  {0.125f, 0.125f, 0.25f, 0.25f, 0.25f}};
    const float eps = 9.99999997e-07f;
    par61::rows(out.h, 2, [&](int ja, int jb) {
    for (int ty = box[1] + ja; ty < box[1] + jb; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const float ix = init.clamped(0, tx, ty), iy = init.clamped(1, tx, ty);
            int sx = 8 * f * tx + (int)std::nearbyint(ix) - 4, sy = 8 * f * ty + (int)std::nearbyint(iy) - 4;
            sx = sx > hix ? hix : sx; sx = sx < lox ? lox : sx;
            sy = sy > hiy ? hiy : sy; sy = sy < loy ? loy : sy;
            fft61::Cx acc[9][16];
            std::memset(acc, 0, sizeof acc);
            float abs_sum = 0.0f;
            for (int si = 0; si < f; ++si)
                for (int sj = 0; sj < f; ++sj) {
                    float in[16][16];
                    for (int y = 0; y < 16; ++y)
                        for (int x = 0; x < 16; ++x) in[y][x] = (float)alt.at(sx + 8 * sj + x, sy + 8 * si + y);
                    fft61::Cx A[9][16];
                    fft61::r2c16(in, A, V.fv1, V.fv2, 0.5f, V.azw, V.fv2r);
                    const fft61::Cx *B = dbase.tile(f * tx + sj, f * ty + si);
                    for (int k = 0; k < 144; ++k) {
                        const fft61::Cx a = (&A[0][0])[k], b = B[k];
                        float re, im;
                        if (V.prod == 0) {
                            re = std::fmaf(b.re, a.re, a.im * b.im);
                            im = std::fmaf(-a.re, b.im, b.re * a.im);
                        } else {
                            re = std::fmaf(b.im, a.im, a.re * b.re);
                            im = std::fmaf(-a.im, b.re, b.im * a.re);
                        }
                        (&acc[0][0])[k].re += re;
                        (&acc[0][0])[k].im += im;
                    }
                }
            for (int si = 0; si < f; ++si)
                for (int sj = 0; sj < f; ++sj) abs_sum += (float)abase.at(8 * (f * tx + sj), 8 * (f * ty + si));
            acc[0][0].re = std::fmaf(-128.0f, abs_sum, acc[0][0].re);
            float cc[16][16];
            fft61::c2r16(acc, cc, Wg, cgain, V.cv1, V.cv2, V.cv2b, true, V.cv1r0);
            float C[9][9];
            for (int j = 0; j < 9; ++j)
                for (int i = 0; i < 9; ++i) {
                    float s;
                    auto av = [&](int a, int b) { return (float)aalt.at(sx + 8 * b + i, sy + 8 * a + j); };
                    if (f == 1) s = av(0, 0);
                    else if (f == 2) s = av(0, 0) + ((av(0, 1) + av(1, 0)) + av(1, 1));   // binary's order
                    else {                                                                  // f = 4: not seen in 6.1
                        s = 0.0f;
                        for (int a = 0; a < f; ++a)
                            for (int b = 0; b < f; ++b) s += av(a, b);
                    }
                    C[j][i] = s + cc[j][i];
                }
            // argmin: per column x the first (lowest y) minimum, then the first column
            float cm[9]; int cy[9];
            for (int x = 0; x < 9; ++x) {
                float m = C[0][x]; int by = 0;
                for (int y = 1; y < 9; ++y) if (C[y][x] < m) { m = C[y][x]; by = y; }
                cm[x] = m; cy[x] = by;
            }
            int bx = 0; float bm = cm[0];
            for (int x = 1; x < 9; ++x) if (cm[x] < bm) { bm = cm[x]; bx = x; }
            const int by = cy[bx];
            auto mir = [](int v) { return v < 0 ? -v : (v > 8 ? 16 - v : v); };
            float tap[9];
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) tap[(dy + 1) * 3 + dx + 1] = C[mir(by + dy)][mir(bx + dx)];
            float c[5];
            for (int j = 0; j < 5; ++j) {
                float s = M[1][j] * tap[1] + M[0][j] * tap[0];
                for (int k = 2; k < 9; ++k) s = std::fmaf(M[k][j], tap[k], s);
                c[j] = s;
            }
            const float A = std::fmax(c[2], eps), Bq = std::fmax(c[4], eps);
            const float AB = A * Bq;
            const float det = std::fmaf(-c[3], c[3], AB);
            const bool ok = det > eps;
            const float gx = ok ? c[0] : 0.0f, gy = ok ? c[1] : 0.0f, Cq = ok ? c[3] : 0.0f;
            const float nx = std::fmaf(Cq, gy, -(gx * Bq));
            const float ny = std::fmaf(Cq, gx, -(gy * A));
            const float inv = 1.0f / std::fmax(std::fmaf(-Cq, Cq, AB), eps);
            float ox = inv * nx, oy = inv * ny;
            ox = std::fabs(ox) > 1.0f ? 0.0f : ox;
            oy = std::fabs(oy) > 1.0f ? 0.0f : oy;
            const float py = oy + (float)by, px = ox + (float)bx;
            const float second = std::fmaf(Cq, px, py * Bq);     // B py + C px
            const float first = std::fmaf(px, A, Cq * py);       // A px + C py
            const float inv2 = 1.0f / std::fmax(std::fmaf(-Cq, Cq, AB), eps);
            const float qx = std::fmaf(-Cq, second, first * Bq);
            const float qy = std::fmaf(-Cq, first, second * A);
            out.at(0, tx, ty) = std::fmaf(inv2, qx, (float)(sx - 8 * f * tx));
            out.at(1, tx, ty) = std::fmaf(inv2, qy, (float)(sy - 8 * f * ty));
            out.at(2, tx, ty) = std::fmax(scale * C[by][bx], 0.0f);
        }
    });
}

}  // namespace ra61
