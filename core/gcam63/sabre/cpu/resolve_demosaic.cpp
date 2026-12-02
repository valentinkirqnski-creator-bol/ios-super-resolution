// COPIED from scratchpad/sabre63_repro/demosaic/resolve_demosaic.cpp (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// resolve_demosaic.cpp - see resolve_demosaic.h and SPEC.md.
//
// All arithmetic follows the integer semantics of Google's compiled pipeline: 16-bit lanes wrap,
// a few adds saturate, products are 32-bit, and the "log" weights come from count-leading-zeros.
// Helper names describe the operation, not the instruction that implements it in the library.
#include "resolve_demosaic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre63 {

namespace {

// ---------------------------------------------------------------- integer helpers
inline int16_t wrap16(int32_t v) { return (int16_t)(uint16_t)(uint32_t)v; }
inline int16_t sat16(int32_t v) { return (int16_t)std::min(32767, std::max(-32768, v)); }
inline int16_t clamp16(int16_t v, int16_t lo, int16_t hi) { return std::max(std::min(v, hi), lo); }
inline int16_t avg_round_up(int16_t a, int16_t b) { return (int16_t)(((int32_t)a + b + 1) >> 1); }
inline uint16_t absdiff(int16_t a, int16_t b) { return (uint16_t)std::abs((int32_t)a - (int32_t)b); }

// signed shift where a negative amount shifts right (arithmetic); the amount is the low byte of a
// 16-bit lane, as Google's code computes it.
inline int16_t shift_signed(int16_t x, int16_t amount16) {
    int s = (int8_t)(uint8_t)(uint16_t)amount16;
    if (s >= 0) return s >= 16 ? (int16_t)0 : wrap16((int32_t)((uint32_t)(uint16_t)x << s));
    s = -s;
    return s >= 16 ? (int16_t)(x < 0 ? -1 : 0) : (int16_t)(x >> s);
}
// x / 5 rounded toward minus infinity, by the 16-bit multiply-shift Google uses.
inline int16_t floor_div5(int16_t s) {
    uint16_t sign = (uint16_t)(s >> 15);
    uint16_t mag = (uint16_t)s ^ sign;
    uint16_t q = (uint16_t)(((uint32_t)mag * 0x6667u) >> 17);
    return (int16_t)(q ^ sign);
}
// correctly rounded single-precision fused multiply-add, independent of the C library: the float product is
// exact in double, the double sum is made round-to-odd, and the final rounding to float is then correct.
inline float fma_f32(float a, float b, float c) {
    double p = (double)a * (double)b, cd = c;
    double s = p + cd;
    if (!std::isfinite(s)) return (float)s;
    double bp = s - p;
    double err = (p - (s - bp)) + (cd - bp);
    if (err != 0.0) {
        uint64_t bits;
        std::memcpy(&bits, &s, 8);
        if ((bits & 1) == 0) s = std::nextafter(s, err > 0 ? INFINITY : -INFINITY);
    }
    return (float)s;
}
inline int clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
// floor(log2 v) for v > 0, -1 otherwise (v read as signed / unsigned 32-bit).
inline int16_t ilog2_pos(int32_t v) { return v > 0 ? (int16_t)(31 - clz32((uint32_t)v)) : (int16_t)-1; }
inline int16_t ilog2_nz(uint32_t v) { return v ? (int16_t)(31 - clz32(v)) : (int16_t)-1; }
// log2 in half steps: 2*floor(log2 v) + (bit just below the leading one); -1 for v <= 0.
inline int16_t half_log2(int32_t v) {
    if (v <= 0) return -1;
    int c = clz32((uint32_t)v);
    int sh = 30 - c;
    uint32_t top = sh >= 0 ? ((uint32_t)v >> sh) : ((uint32_t)v << (-sh));
    return (int16_t)((62 - 2 * c) | (int)(top & 1u));
}

// half-float bits -> float as Google's code converts them: sign, exponent and mantissa are moved
// into place and the exponent is rebiased, with no special case for zero, subnormals, inf or NaN.
inline float half_bits_to_float(uint16_t h) {
    uint32_t bits = (((uint32_t)h << 16) & 0x80000000u) | (((uint32_t)h << 13) & 0x0fffe000u);
    bits += 0x38000000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline int16_t float_to_dn(float f) {
    float r = std::nearbyint(f);  // round to nearest even (default rounding mode)
    if (std::isnan(r)) return 0;  // only reachable with a non-finite scale; Google's conversion gives 0
    r = std::min(r, 32767.0f);
    r = std::max(r, -32768.0f);
    return (int16_t)r;
}

// input pixel on which output pixel (0, 0) is centred, from the GCam bayer code (R position in the input)
inline void cfa_offset(int bayer, int& oy, int& ox) {
    switch (bayer) {
        case 2: oy = 1; ox = 1; break;
        case 3: oy = 0; ox = 1; break;
        case 4: oy = 1; ox = 0; break;
        default: oy = 0; ox = 0;
    }
}

// ---------------------------------------------------------------- the strip worker
struct Plane {
    int rows = 0, cols = 0, y0 = 0, x0 = 0;  // plane covers image coords [y0, y0+rows) x [x0, x0+cols)
    std::vector<int16_t> v;
    void init(int r, int c, int yy, int xx) { rows = r; cols = c; y0 = yy; x0 = xx; v.assign((size_t)r * c, 0); }
    int16_t& at(int y, int x) { return v[(size_t)(y - y0) * cols + (x - x0)]; }
    // reads outside the plane clamp (those values only feed pixels that are never output)
    int16_t get(int y, int x) const {
        int r = std::min(std::max(y - y0, 0), rows - 1), c = std::min(std::max(x - x0, 0), cols - 1);
        return v[(size_t)r * cols + c];
    }
};

enum Site { SITE_R, SITE_G, SITE_B };
inline Site site_of(int y, int x) {
    bool ye = (y & 1) == 0, xe = (x & 1) == 0;
    return (ye && xe) ? SITE_R : ((!ye && !xe) ? SITE_B : SITE_G);
}

struct Ctx {
    const uint16_t* img;
    int W, H;
    int img_y0 = 0;   // APP CHANGE: first image row held in img (band processing)
    int out_y0 = 0;   // APP CHANGE: image row of out's first row
    ptrdiff_t ps, rs;
    int oy, ox;
    float scale;
    int16_t white, neg_white, thr, neg_thr;
};

// colour interpolation along one direction from the two same-colour neighbours csum = c1 + c2,
// the clamped full-resolution green at those neighbours gsum and at the centre gc: the green
// curvature is added, attenuated by the ratio of colour to green signal (powers of two).
inline int16_t directional_colour(int16_t csum, int16_t gsum, int16_t gc) {
    int16_t lap = wrap16(2 * gc - gsum);
    int32_t big = std::max<int32_t>(std::max(csum, gsum), 0);
    int32_t col = std::max<int32_t>(csum, 0);
    int16_t att = (int16_t)(wrap16(ilog2_pos(big * big) - ilog2_pos(col * col)) >> 1);
    return (int16_t)(sat16((int32_t)csum + shift_signed(lap, wrap16(-att))) >> 1);
}

// blend of two directional estimates by their squared gradients: start from the estimate of the
// smoother direction and add the difference scaled by about g_smooth^2 / (g1^2 + g2^2).
inline int16_t gradient_blend(int16_t est1, uint16_t grad1, int16_t est2, uint16_t grad2, bool cap15) {
    uint32_t q1 = (uint32_t)grad1 * grad1, q2 = (uint32_t)grad2 * grad2;
    uint32_t ss = q1 + q2;  // wraps like Google's 32-bit sum
    int16_t lss = ilog2_nz(ss);
    if (q1 > q2) {
        int16_t s = wrap16(lss - ilog2_nz(q2));
        if (cap15) s = std::min<int16_t>(s, 15);
        return wrap16(est2 + shift_signed(wrap16(est1 - est2), wrap16(-s)));
    }
    int16_t s = wrap16(lss - ilog2_nz(q1));
    if (cap15) s = std::min<int16_t>(s, 15);
    return wrap16(est1 + shift_signed(wrap16(est2 - est1), wrap16(-s)));
}

void process_strip(const Ctx& k, int ys, int ye, int16_t* out, ptrdiff_t ops, ptrdiff_t ors) {
    const int P = 8;
    const int R0 = ys - P, NR = (ye - ys) + 2 * P, C0 = -P, NC = k.W + 2 * P;
    Plane M, G, F, T;  // mosaic, green (corrected at G sites, interpolated at R/B), full green, clamped green
    M.init(NR, NC, R0, C0);
    G.init(NR, NC, R0, C0);
    F.init(NR, NC, R0, C0);
    T.init(NR, NC, R0, C0);
    // 1. mosaic in DN: each pixel keeps its own CFA colour; input reads clamp to the image
    for (int y = R0; y < R0 + NR; ++y) {
        int yi = std::min(std::max(y + k.oy, 0), k.H - 1);
        for (int x = C0; x < C0 + NC; ++x) {
            int xi = std::min(std::max(x + k.ox, 0), k.W - 1);
            Site s = site_of(y, x);
            uint16_t h = k.img[(ptrdiff_t)(yi - k.img_y0) * k.rs + xi * k.ps + (s == SITE_R ? 0 : (s == SITE_G ? 1 : 2))];
            M.at(y, x) = float_to_dn(half_bits_to_float(h) * k.scale);
        }
    }
    // 2. green imbalance: move each green toward the other green phase, at most +-thr
    for (int y = R0; y < R0 + NR; ++y)
        for (int x = C0; x < C0 + NC; ++x) {
            if (site_of(y, x) != SITE_G) continue;
            int16_t c = M.get(y, x);
            int16_t own = wrap16(c + M.get(y, x - 2) + M.get(y, x + 2) + M.get(y + 2, x) + M.get(y - 2, x));
            int16_t other = wrap16(M.get(y - 1, x - 1) + M.get(y - 1, x + 1) + M.get(y + 1, x - 1) + M.get(y + 1, x + 1));
            int16_t d = (int16_t)(wrap16((other >> 2) - floor_div5(own)) >> 1);
            d = clamp16(d, k.neg_thr, k.thr);
            G.at(y, x) = clamp16(wrap16(c + d), k.neg_white, k.white);
        }
    // 3. green at R and B sites: horizontal and vertical estimates, blended by squared gradients
    for (int y = R0; y < R0 + NR; ++y)
        for (int x = C0; x < C0 + NC; ++x) {
            if (site_of(y, x) == SITE_G) { F.at(y, x) = G.get(y, x); continue; }
            int16_t c = M.get(y, x);
            int16_t n = G.get(y - 1, x), s = G.get(y + 1, x), w = G.get(y, x - 1), e = G.get(y, x + 1);
            int16_t cn = M.get(y - 2, x), cs = M.get(y + 2, x), cw = M.get(y, x - 2), ce = M.get(y, x + 2);
            int16_t xnw = M.get(y - 1, x - 1), xne = M.get(y - 1, x + 1), xsw = M.get(y + 1, x - 1), xse = M.get(y + 1, x + 1);
            int16_t sum_v = wrap16(n + s), sum_h = wrap16(w + e);
            int16_t c2 = wrap16(2 * c);
            int16_t top = wrap16(xnw + 2 * n + xne), bottom = wrap16(xsw + 2 * s + xse);
            int16_t left = wrap16(xnw + xsw + 2 * w), right = wrap16(xne + xse + 2 * e);
            uint16_t grad_v = (uint16_t)(absdiff(c2, sum_v) + absdiff(c2, wrap16(cn + cs)) + absdiff(top, bottom));
            uint16_t grad_h = (uint16_t)(absdiff(c2, sum_h) + absdiff(c2, wrap16(cw + ce)) + absdiff(left, right));
            // colour curvature, each outer colour sample capped by the green beside it
            int16_t side_h = wrap16(std::min(ce, avg_round_up(G.get(y - 1, x + 2), G.get(y + 1, x + 2))) +
                                    std::min(cw, avg_round_up(G.get(y - 1, x - 2), G.get(y + 1, x - 2))));
            int16_t side_v = wrap16(std::min(cn, avg_round_up(G.get(y - 2, x - 1), G.get(y - 2, x + 1))) +
                                    std::min(cs, avg_round_up(G.get(y + 2, x - 1), G.get(y + 2, x + 1))));
            int16_t curv_h = wrap16(2 * std::min(c, avg_round_up(n, s)) - side_h);
            int16_t curv_v = wrap16(2 * std::min(c, avg_round_up(w, e)) - side_v);
            // curvature attenuation: half-step log2 ratio of the colour-side and green-side energies
            uint32_t gsum = (uint16_t)(grad_h + grad_v);
            int32_t e_h = (int32_t)((uint32_t)std::max<int16_t>(sum_h, 0) * grad_h);
            int32_t e_v = (int32_t)((uint32_t)std::max<int16_t>(sum_v, 0) * grad_v);
            int32_t a_h = std::max((int32_t)(2u * (uint32_t)std::max<int16_t>(side_h, 0) * gsum), e_h);
            int32_t a_v = std::max((int32_t)(2u * (uint32_t)std::max<int16_t>(side_v, 0) * gsum), e_v);
            int16_t sh_h = std::min<int16_t>((int16_t)(wrap16(half_log2(a_h) - half_log2(e_h)) >> 1), 15);
            int16_t sh_v = std::min<int16_t>((int16_t)(wrap16(half_log2(a_v) - half_log2(e_v)) >> 1), 15);
            int16_t est_h = (int16_t)(sat16((int32_t)sum_h + shift_signed(curv_h, wrap16(-sh_h))) >> 1);
            est_h = clamp16(est_h, std::min(w, e), std::max(w, e));
            int16_t est_v = (int16_t)(sat16((int32_t)sum_v + shift_signed(curv_v, wrap16(-sh_v))) >> 1);
            est_v = clamp16(est_v, std::min(n, s), std::max(n, s));
            F.at(y, x) = gradient_blend(est_h, grad_h, est_v, grad_v, true);
        }
    // 4. full-resolution green clamped to the range of its 8 neighbours
    for (int y = R0; y < R0 + NR; ++y)
        for (int x = C0; x < C0 + NC; ++x) {
            int16_t lo = 32767, hi = -32768;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dy && !dx) continue;
                    int16_t v = F.get(y + dy, x + dx);
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            T.at(y, x) = clamp16(F.get(y, x), lo, hi);
        }
    // 5. output: G = clamped green; R and B: own sites raw, others interpolated along the pair of
    //    same-colour neighbours (horizontal, vertical, or the two diagonals blended by gradients)
    for (int y = ys; y < ye; ++y)
        for (int x = 0; x < k.W; ++x) {
            int16_t gc = T.get(y, x);
            Site st = site_of(y, x);
            int16_t horiz = directional_colour(wrap16(M.get(y, x - 1) + M.get(y, x + 1)),
                                               wrap16(T.get(y, x - 1) + T.get(y, x + 1)), gc);
            int16_t vert = directional_colour(wrap16(M.get(y - 1, x) + M.get(y + 1, x)),
                                              wrap16(T.get(y - 1, x) + T.get(y + 1, x)), gc);
            int16_t diag = 0;
            if (st != SITE_G) {
                int16_t c2 = wrap16(2 * M.get(y, x));
                int16_t ne = M.get(y - 1, x + 1), sw = M.get(y + 1, x - 1), nw = M.get(y - 1, x - 1), se = M.get(y + 1, x + 1);
                int16_t gn = G.get(y - 1, x), gs = G.get(y + 1, x), gw = G.get(y, x - 1), ge = G.get(y, x + 1);
                int16_t sum_a = wrap16(ne + sw), sum_b = wrap16(nw + se);  // a: NE-SW, b: NW-SE
                int16_t est_a = directional_colour(sum_a, wrap16(T.get(y - 1, x + 1) + T.get(y + 1, x - 1)), gc);
                int16_t est_b = directional_colour(sum_b, wrap16(T.get(y - 1, x - 1) + T.get(y + 1, x + 1)), gc);
                uint16_t grad_a = (uint16_t)(absdiff(c2, sum_a) + absdiff(c2, wrap16(M.get(y - 2, x + 2) + M.get(y + 2, x - 2))) +
                                             absdiff(wrap16(gw + 2 * sw + gs), wrap16(gn + 2 * ne + ge)));
                uint16_t grad_b = (uint16_t)(absdiff(c2, sum_b) + absdiff(c2, wrap16(M.get(y - 2, x - 2) + M.get(y + 2, x + 2))) +
                                             absdiff(wrap16(gw + 2 * nw + gn), wrap16(gs + 2 * se + ge)));
                diag = gradient_blend(est_a, grad_a, est_b, grad_b, true);
            }
            int16_t r, b;
            bool even_row = (y & 1) == 0;
            switch (st) {
                case SITE_R: r = M.get(y, x); b = diag; break;
                case SITE_B: r = diag; b = M.get(y, x); break;
                default:
                    r = even_row ? horiz : vert;  // G on an R row: R left/right; on a B row: R above/below
                    b = even_row ? vert : horiz;
            }
            int16_t* o = out + (ptrdiff_t)(y - k.out_y0) * ors + (ptrdiff_t)x * ops;
            o[0] = r;
            o[1] = gc;
            o[2] = b;
        }
}

}  // namespace

int16_t resolve_demosaic_green_threshold(const ResolveDemosaicParams& p) {
    float wd = (float)(int16_t)(uint16_t)(uint32_t)p.demosaic_white;
    float level = wd * 0.18f;
    float sg = p.safe_gain;
    float g1 = (p.shot_noise_factor[1] * sg) * level;
    float g2 = (p.shot_noise_factor[2] * sg) * level;
    float sg2 = sg * sg;
    g1 = fma_f32(sg2, p.read_noise_var[1], g1);
    g2 = fma_f32(sg2, p.read_noise_var[2], g2);
    float t = std::sqrt(g1 + g2) * 0.353f;
    t = fma_f32(wd, p.green_imbalance, t);
    t = std::nearbyint(t);
    if (std::isnan(t)) return 0;
    t = std::min(std::max(t, -32768.0f), 32767.0f);
    return (int16_t)t;
}

float resolve_demosaic_inv_scale(const ResolveDemosaicParams& p) {
    float wd = (float)(int16_t)(uint16_t)(uint32_t)p.demosaic_white;
    return 1.0f / (wd * p.safe_gain);
}

void resolve_demosaic(const uint16_t* img, int width, int height, ptrdiff_t px_stride, ptrdiff_t row_stride,
                      const ResolveDemosaicParams& p, int16_t* out, ptrdiff_t out_px_stride,
                      ptrdiff_t out_row_stride, int threads) {
    resolve_demosaic_rows(img, 0, width, height, px_stride, row_stride, p, 0, height, out, out_px_stride, out_row_stride,
                          threads);
}

// APP CHANGE: rows [y0, y1) only. img holds image rows from img_y0 (at least [y0 - 8, y1 + 9) clamped to the image);
// out row 0 is image row y0. Strips of 64 rows from y0 (the result does not depend on the strip partition).
void resolve_demosaic_rows(const uint16_t* img, int img_y0, int width, int height, ptrdiff_t px_stride,
                           ptrdiff_t row_stride, const ResolveDemosaicParams& p, int y0, int y1, int16_t* out,
                           ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads) {
    if (width <= 0 || height <= 0 || y1 <= y0) return;
    Ctx k;
    k.img = img;
    k.img_y0 = img_y0;
    k.out_y0 = y0;
    k.W = width;
    k.H = height;
    k.ps = px_stride;
    k.rs = row_stride;
    cfa_offset(p.bayer, k.oy, k.ox);
    int16_t w16 = (int16_t)(uint16_t)(uint32_t)p.demosaic_white;
    k.scale = (float)w16 * p.safe_gain;
    k.white = w16;
    k.neg_white = wrap16(-(int32_t)(uint16_t)w16);
    k.thr = resolve_demosaic_green_threshold(p);
    k.neg_thr = wrap16(-(int32_t)k.thr);
    const int strip = 64;
    int nstrips = (y1 - y0 + strip - 1) / strip;
    unsigned nt = threads > 0 ? (unsigned)threads : std::max(1u, std::thread::hardware_concurrency());
    nt = std::min<unsigned>(nt, (unsigned)nstrips);
    auto run = [&](unsigned t0) {
        for (int s = (int)t0; s < nstrips; s += (int)nt)
            process_strip(k, y0 + s * strip, std::min(y1, y0 + (s + 1) * strip), out, out_px_stride, out_row_stride);
    };
    if (nt <= 1) {
        run(0);
        return;
    }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) pool.emplace_back(run, t);
    for (auto& th : pool) th.join();
}

// ---------------------------------------------------------------- resolve output (blend + u16)
void resolve_sabre_output(const uint16_t* img, int width, int height, ptrdiff_t px_stride, ptrdiff_t row_stride,
                          const int16_t* dem, ptrdiff_t dem_px_stride, ptrdiff_t dem_row_stride,
                          const ResolveOutputParams& q, uint16_t* out, ptrdiff_t out_px_stride,
                          ptrdiff_t out_row_stride) {
    resolve_sabre_output_rows(img, 0, width, height, px_stride, row_stride, dem, dem_px_stride, dem_row_stride, q, 0,
                              height, out, out_px_stride, out_row_stride);
}

// APP CHANGE: rows [y0, y1) only; img holds image rows from img_y0 (at least [y0, y1 + 1) clamped); dem and out
// row 0 are image row y0. The code-path choice still uses the whole image height, as Google's strips do.
void resolve_sabre_output_rows(const uint16_t* img, int img_y0, int width, int height, ptrdiff_t px_stride,
                               ptrdiff_t row_stride, const int16_t* dem, ptrdiff_t dem_px_stride,
                               ptrdiff_t dem_row_stride, const ResolveOutputParams& q, int y0, int y1, uint16_t* out,
                               ptrdiff_t out_px_stride, ptrdiff_t out_row_stride) {
    const float inv = resolve_demosaic_inv_scale(q.dem);
    const float range = (float)(int16_t)(uint16_t)(uint32_t)((uint32_t)(q.white & 0xffff) - (uint32_t)q.black);
    const float black = (float)(int16_t)(uint16_t)(uint32_t)q.black;
    const int full_strips_end = (height / 64) * 64;  // rows of whole 64-row strips take the first code path
    const int vec_end = (width / 8) * 8;
    int oy, ox;
    cfa_offset(q.dem.bayer, oy, ox);  // the merged colour is read at the same input pixel the demosaic centres on
    for (int y = y0; y < y1; ++y) {
        const bool strip_path = y < full_strips_end;
        const int ys = std::min(std::max(y + oy, 0), height - 1);
        for (int x = 0; x < width; ++x) {
            const int xs = std::min(std::max(x + ox, 0), width - 1);
            const uint16_t* px = img + (ptrdiff_t)(ys - img_y0) * row_stride + (ptrdiff_t)xs * px_stride;
            float b = fma_f32(q.blend_scale, half_bits_to_float(px[3]), q.blend_bias);
            b = std::max(std::min(b, 1.0f), 0.0f);
            const float nb = 1.0f - b;
            // which of the two operation orders Google's compiled code uses here (see SPEC.md)
            // kind: 0 scalar tail, 1 main vector body, 2 last vector of a strip row whose width is a multiple
            // of 8 when the merged read is shifted right by one pixel (it needs the edge clamp)
            int kind;
            if (strip_path) {
                if (width % 8 == 0 && ox == 1) kind = x < width - 8 ? 1 : 2;
                else kind = x < vec_end ? 1 : 0;
            } else {
                kind = x < vec_end ? 1 : 0;
            }
            for (int c = 0; c < 3; ++c) {
                const float m = half_bits_to_float(px[c]);
                const float d = (float)dem[(ptrdiff_t)(y - y0) * dem_row_stride + (ptrdiff_t)x * dem_px_stride + c] * inv;
                bool demosaic_first;  // true: fma(1-b, m, b*d); false: fma(b, d, m*(1-b))
                if (kind == 0) demosaic_first = false;
                else if (strip_path && kind == 1) demosaic_first = c != 0;
                else demosaic_first = c == 0;  // last vector of the strip path, and the main body of the other path
                const float v = demosaic_first ? fma_f32(nb, m, b * d) : fma_f32(b, d, m * nb);
                float u = std::nearbyint(fma_f32(v * q.final_gain[c], range, black));
                if (std::isnan(u)) u = 0.0f;
                u = std::max(std::min(u, 65535.0f), 0.0f);
                out[(ptrdiff_t)(y - y0) * out_row_stride + (ptrdiff_t)x * out_px_stride + c] = (uint16_t)u;
            }
        }
    }
}

}  // namespace sabre63
