// Per-pixel / per-tile code of the alignment (Downloads/wronskietal alignment/ Halide generators) and of
// the Python preparation steps (grey, flow texture, output resolve), written once for two compilers like
// wr_shaders_shared.h:
//  - C++: wr_align.cpp / wr_prep.cpp / wr_pipeline.cpp call these on Plane data (the PC parity path);
//  - Metal: WronskiKernels.metal runs the same functions on device buffers (wr_metal.mm), so the CPU
//    path and the CPU run of the .metal (tools/wronski msl_shim) are bit-identical by construction.
// Planes are row-major float arrays (x fastest); WR_GP is the address space of buffer pointers.
// Reductions keep the reference's order: every tile sum is a serial loop, pixel x fastest; min / max
// follow std::min / std::max (comparison selects, NaN-propagating like the C++ code), round = half to
// even, Halide repeat-edge boundaries.
#pragma once

#include "wr_shaders_shared.h"

// Initial "best cost" of the searches: FLT_MAX instead of the reference's infinity (Metal fast math
// assumes no infinities); identical results, the costs are bounded far below it.
#define WR_BIG_COST 3.40282346638528859812e+38f
#ifdef __METAL_VERSION__
#define WR_GP device
#define WR_NOCONTRACT
#else
#define WR_GP
#if defined(__clang__)
// a*b+c must not become an FMA in the C++ build (iOS clang contracts by default): the PC parity path
// and the iOS CPU fallback then compute the same values.
#define WR_NOCONTRACT _Pragma("clang fp contract(off)")
#else
#define WR_NOCONTRACT
#endif
#endif

struct WrF2 {
    float x, y;
};

// ---------------------------------------------------------------- kernel parameter blocks (4-byte scalars)
struct WrUnpackParams {      // CFA raw buffer -> RGGB texture: flip + per-site multiplier (by SOURCE site)
    int w, h, fx, fy;
    float m0, m1, m2, m3;    // site (y & 1) * 2 + (x & 1) of the source (burst CFA orientation)
    float gain, cap;         // exposure match (wr_expo_gain); gain 1 = none
};
struct WrPlaneParams {       // generic plane pass: source w x h, destination ow x oh, flag
    int w, h, ow, oh, flag;
};
struct WrTileParams {        // per-tile alignment pass on a w x h level
    int w, h, ts, radius, l2, cols, rows;
};
struct WrTransferParams {    // flow_transfer.cpp
    int w, h, ts, stride, cols, rows, src_cols, src_rows;
    float spacing, flow_scale, offx, offy;
};
struct WrMedianParams {      // 3x3 median of a (w x h) flow grid, values divided by (fw, fh)
    int w, h;
    float fw, fh;
};
struct WrFillParams {
    int w, h;
    float value;
};
struct WrResolveParams {     // output rows of one chunk: num / den band -> CFA-oriented rows
    int ow, oh, band_row0, src_row0, h, fx, fy;
};
struct WrFlipParams {
    int w, h, fx, fy;
};

// ---------------------------------------------------------------- helpers
inline float wr_smax_(float a, float b) { return (a < b) ? b : a; }
// Exposure match of a comparison frame (the app's apply_raw_gain): v * g, a brightened sample capped at the
// saturation level cap unless it was already above it.
inline float wr_expo_gain(float v, float g, float cap) {
    const float q = v * g;
    return (g > 1.0f && cap > 0.f && q > cap) ? wr_smax_(v, cap) : q;
}
inline float wr_smin(float a, float b) { return (b < a) ? b : a; }   // std::min(a, b)
inline float wr_smax(float a, float b) { return (a < b) ? b : a; }   // std::max(a, b)
inline int wr_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float wr_ld(WR_GP const float* p, int w, int h, int x, int y) {   // repeat_edge
    return p[wr_clampi(y, 0, h - 1) * w + wr_clampi(x, 0, w - 1)];
}

// ---------------------------------------------------------------- utils_image.decimate_2x2 / grey
// numpy: ((a + b) + c) + d, then * 0.25 (float32)
inline float wr_quad(float a, float b, float c, float d) { return (((a + b) + c) + d) * 0.25f; }

// scipy convolve1d([0.25, 0.5, 0.25], mode nearest) on float32: NI_Correlate1D's symmetric branch in
// double, tmp = c * 0.5; tmp += (l + r) * 0.25; -> float. For float inputs that double sum is exact (spans
// < 53 bits), i.e. the result is c/2 + (l + r)/4 rounded once to float. Computed here without double
// (Metal has none) with two error-free TwoSums: exact whenever the inputs span <= 48 bits (always for
// normalized raw data). NOTE: Metal fast math may fold the error terms (then ~1 ulp off on device).
inline float wr_conv121(float l, float c, float r) {
    const float s = l + r;
    const float sb = s - l;
    const float se = (l - (s - sb)) + (r - sb);
    const float A = c * 0.5f, B = s * 0.25f;
    const float h = A + B;
    const float hb = h - A;
    const float he = (A - (h - hb)) + (B - hb);
    const float tail = he + se * 0.25f;
    return h + tail;
}
inline float wr_clip01(float v) { return wr_smin(wr_smax(v, 0.0f), 1.0f); }

// ---------------------------------------------------------------- downsample_generator.cpp
// One [1,2,1]/4 halving step (horizontal then vertical, repeat-edge), output (w/2 + w%2) x (h/2 + h%2).
inline float wr_halve_hor(WR_GP const float* p, int w, int h, int x, int y) {
    return ((wr_ld(p, w, h, 2 * x - 1, y) + wr_ld(p, w, h, 2 * x + 1, y)) + 2.0f * wr_ld(p, w, h, 2 * x, y)) * 0.25f;
}
inline float wr_halve(WR_GP const float* p, int w, int h, int x, int y) {
    const int y0 = wr_clampi(2 * y - 1, 0, h - 1), y1 = wr_clampi(2 * y, 0, h - 1), y2 = wr_clampi(2 * y + 1, 0, h - 1);
    return ((wr_halve_hor(p, w, h, x, y0) + wr_halve_hor(p, w, h, x, y2)) + 2.0f * wr_halve_hor(p, w, h, x, y1)) * 0.25f;
}

// ---------------------------------------------------------------- gradients.cpp
// Halide's simplifier evaluates (a - 8b + 8c - d) / 12 as ((a - d) + 8 (c - b)) * (1/12).
inline WrF2 wr_grad(WR_GP const float* im, int w, int h, int x, int y) {
    WrF2 g;
    g.x = ((wr_ld(im, w, h, x - 2, y) - wr_ld(im, w, h, x + 2, y)) +
           8.0f * (wr_ld(im, w, h, x + 1, y) - wr_ld(im, w, h, x - 1, y))) * (1.0f / 12.0f);
    g.y = ((wr_ld(im, w, h, x, y - 2) - wr_ld(im, w, h, x, y + 2)) +
           8.0f * (wr_ld(im, w, h, x, y + 1) - wr_ld(im, w, h, x, y - 1))) * (1.0f / 12.0f);
    return g;
}
// sum over the complete tile (i, j) of gx^2, gx gy, gy^2 (serial, x fastest)
inline WrV4 wr_tile_tensor(WR_GP const float* gx, WR_GP const float* gy, int w, int ts, int i, int j) {
    WR_NOCONTRACT
    float a = 0.f, b = 0.f, c = 0.f;
    for (int ry = 0; ry < ts; ++ry)
        for (int rx = 0; rx < ts; ++rx) {
            const int k = (j * ts + ry) * w + i * ts + rx;
            const float x = gx[k], y = gy[k];
            a += x * x;
            b += x * y;
            c += y * y;
        }
    WrV4 o = {a, b, c, 0.f};
    return o;
}

// ---------------------------------------------------------------- block_matching.cpp
inline WrF2 wr_bm_tile(WR_GP const float* ref, WR_GP const float* mov, int w, int h, int tx, int ty, int ts,
                       int radius, int l2, float init_dx, float init_dy) {
    WR_NOCONTRACT
    const int cx = (int)WR_RINT(init_dx), cy = (int)WR_RINT(init_dy);
    int bx = 0, by = 0;
    float bc = WR_BIG_COST;
    for (int sy = -radius; sy <= radius; ++sy)
        for (int sx = -radius; sx <= radius; ++sx) {
            float cost = 0.f;
            for (int py = 0; py < ts; ++py)
                for (int px = 0; px < ts; ++px) {
                    const int x = tx * ts + px, y = ty * ts + py;
                    const float d = ref[y * w + x] - wr_ld(mov, w, h, x + cx + sx, y + cy + sy);
                    cost += l2 != 0 ? d * d : WR_FABS(d);
                }
            const bool better = cost < bc;
            if (better) { bx = sx; by = sy; }
            bc = wr_smin(cost, bc);
        }
    WrF2 o = {(float)(cx + bx), (float)(cy + by)};
    return o;
}

// ---------------------------------------------------------------- ica.cpp (one iteration)
inline WrF2 wr_ica_tile(WR_GP const float* ref, WR_GP const float* gx, WR_GP const float* gy, WR_GP const float* mov,
                        int w, int h, int tx, int ty, int ts, float a, float b, float c, float idx, float idy) {
    WR_NOCONTRACT
    float r0 = 0.f, r1 = 0.f;
    for (int py = 0; py < ts; ++py)
        for (int px = 0; px < ts; ++px) {
            const int x = tx * ts + px, y = ty * ts + py;
            const float wx = (float)x + idx, wy = (float)y + idy;
            const int ix = (int)WR_FLOOR(wx), iy = (int)WR_FLOOR(wy);
            const float fx = wx - (float)ix, fy = wy - (float)iy;
            const float m00 = wr_ld(mov, w, h, ix, iy), m10 = wr_ld(mov, w, h, ix + 1, iy);
            const float m01 = wr_ld(mov, w, h, ix, iy + 1), m11 = wr_ld(mov, w, h, ix + 1, iy + 1);
            const float top = m00 + fx * (m10 - m00);
            const float bottom = m01 + fx * (m11 - m01);
            const float warped = top + fy * (bottom - top);
            const float residual = ref[y * w + x] - warped;
            r0 = r0 + gx[y * w + x] * residual;
            r1 = r1 + gy[y * w + x] * residual;
        }
    const float det = a * c - b * b + 1.1920928955078125e-7f;   // numeric_limits<float>::epsilon()
    const float ux = (c * r0 - b * r1) / det;
    const float uy = (a * r1 - b * r0) / det;
    WrF2 o = {idx + wr_smin(wr_smax(ux, -1.0f), 1.0f), idy + wr_smin(wr_smax(uy, -1.0f), 1.0f)};
    return o;
}

// ---------------------------------------------------------------- flow_transfer.cpp
// Best of 3 candidates (nearest, x-other, y-other source tiles) by the integer-shift L1 cost.
inline WrF2 wr_transfer_tile(WR_GP const float* sdx, WR_GP const float* sdy, int sw, int sh, WR_GP const float* ref,
                             WR_GP const float* mov, int w, int h, int tx, int ty, int ts, int stride, float spacing,
                             float flow_scale, float offx, float offy) {
    WR_NOCONTRACT
    const float u = ((float)(tx * stride) - offx) / spacing;
    const float v = ((float)(ty * stride) - offy) / spacing;
    const int left = (int)WR_FLOOR(u), top = (int)WR_FLOOR(v);
    const int nx = (int)WR_FLOOR(u + 0.5f), ny = (int)WR_FLOOR(v + 0.5f);
    const int ox = nx == left ? left + 1 : left;
    const int oy = ny == top ? top + 1 : top;
    float cdx[3], cdy[3];
    for (int c = 0; c < 3; ++c) {
        const int cx = c == 1 ? ox : nx;
        const int cy = c == 2 ? oy : ny;
        cdx[c] = wr_ld(sdx, sw, sh, cx, cy) * flow_scale;
        cdy[c] = wr_ld(sdy, sw, sh, cx, cy) * flow_scale;
    }
    int best = 0;
    float bc = WR_BIG_COST;
    for (int c = 0; c < 3; ++c) {
        const int sdx_ = (int)WR_RINT(cdx[c]), sdy_ = (int)WR_RINT(cdy[c]);
        float cost = 0.f;
        for (int py = 0; py < ts; ++py)
            for (int px = 0; px < ts; ++px) {
                const int x = tx * stride + px, y = ty * stride + py;
                cost += WR_FABS(wr_ld(ref, w, h, x, y) - wr_ld(mov, w, h, x + sdx_, y + sdy_));
            }
        if (cost < bc) best = c;
        bc = wr_smin(cost, bc);
    }
    WrF2 o = {cdx[best], cdy[best]};
    return o;
}

// ---------------------------------------------------------------- flow_median.cpp / prepare_flow
// 3x3 (repeat-edge) median by the insertion compare-exchange network (j outer, i inner) of
// flow_median.cpp, of the values divided by div (1 = plain: x / 1 is exact). prepare_flow's scipy
// median_filter is the exact median of the same 9 values.
inline float wr_median9(WR_GP const float* p, int w, int h, int x, int y, float div) {
    float v[9];
    int k = 0;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) v[k++] = wr_ld(p, w, h, x + i, y + j) / div;
    for (int i = 1; i < 9; ++i)
        for (int j = i; j > 0; --j) {
            const float lo = wr_smin(v[j - 1], v[j]), hi = wr_smax(v[j - 1], v[j]);
            v[j - 1] = lo;
            v[j] = hi;
        }
    return v[4];
}
// max - min over the 3x3 (repeat-edge)
inline float wr_spread3(WR_GP const float* p, int w, int h, int x, int y) {
    float lo = wr_ld(p, w, h, x, y), hi = lo;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            const float q = wr_ld(p, w, h, x + i, y + j);
            lo = wr_smin(lo, q);
            hi = wr_smax(hi, q);
        }
    return hi - lo;
}
// np.hypot of the spreads, as sqrt(a^2 + b^2) in float (the flow texture's z only meets thresholds)
inline float wr_hypot(float a, float b) {
    WR_NOCONTRACT
    const float aa = a * a, bb = b * b;
    return WR_SQRT(aa + bb);
}

// ---------------------------------------------------------------- output: num / den, NaN -> 0, clip [0, 1]
inline float wr_resolve(float n, float d) {
    float v = n / d;
    if (v != v) v = 0.f;
    return wr_clip01(v);
}
