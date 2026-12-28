// Stage BayerRawToYuv1x: RCam 7.1.015 the 7.1 library, Halide pipeline at 0x118e990 (task body 0x119074c).
// Used by ProcessRaw instead of RgbRawToYuv when the finishing input is a 4-channel Bayer image (merge method 0).
//
// the reference's signature (x0 is the user context):
//   x1  raw     halide_buffer_t  u16 [4][LH][LW]  CFA sites (y&1)*2 + (x&1), any mins; reads clamp to the extent
//   w2  cfa     int              2 BGGR, 3 GRBG, 4 GBRG, anything else RGGB
//   x3  black   halide_buffer_t  f32 [4]   RGGB colour order (R, G in R row, G in B row, B)
//   x4  gains   halide_buffer_t  f32 [4]   RGGB colour order
//   x5  shot    halide_buffer_t  f32 [4]   shot_noise_factor, RGGB colour order
//   x6  read    halide_buffer_t  f32 [4]   read_noise_var, RGGB colour order
//   x7  output  halide_buffer_t  i16 [3][OH][OW]  Y, U, V ("clamped"); OW % 128 == 0, OH % 16 == 0
//   s0  float   weight of the centre pixel in the green noise filter
//
// Frame.  Output pixel (X, Y) is the CFA pixel (X + ox, Y + oy) of the full-resolution mosaic, where (ox, oy)
// puts an R site at (0, 0): RGGB (0, 0), BGGR (1, 1), GRBG (1, 0), GBRG (0, 1).  Mosaic pixel (x, y) is
// raw[site][clamp((y >> 1) - min_y)][clamp((x >> 1) - min_x)] with site = (y & 1) * 2 + (x & 1).  Colour index
// c = (Y & 1) * 2 + (X & 1): 0 R, 1 G in an R row, 2 G in a B row, 3 B.
//
// Parameters (float32, from the wrapper):
//   linearization shift/mant/bint/resid per colour: as RgbRawToYuv (st71_rgb2yuv.cpp)
//   shotf[c] = fcvtzs(clamp(rint(max(shot[c] * g[c], 0) * 1024), -32768, 32767))
//   readv[c] = rint(max(g[c] * (g[c] * read[c]), 0) * 4) to int32 (saturating at 2^31)
//   w        = fcvtzs(clamp(s0 * 65536, 0, 65535))
//
// Per pixel (all values int16 unless stated; "u16" values wrap modulo 2^16):
//   1. M = linearized mosaic (RgbRawToYuv's linearization, per colour).
//   2. Green noise filter at G sites: s = (4c + sum of the 4 diagonal greens + 4) >> 3 (wrapped to 16 bits);
//      m = 16-bit fixed-point blend of c (weight w) and s (weight 65535 - w); var = sqadd((max(m,0) * shotf) >> 8,
//      readv); d = c - m; n = min((hlog(sqadd(d*d, var)) - hlog(d*d)) >> 1, 15); Gf = m + (d >> n), where
//      hlog(x) is 2 floor(log2 x) plus the next bit, -1 for x <= 0.
//   3. Green at R and B sites: two directional estimates (horizontal, vertical).  Each works on L = (G + C) / 2
//      images, picks the side with the smaller L difference, interpolates with a power-of-two weight
//      (lg = floor(log2), -1 for 0), and adds the centre's L residual scaled by ~G/max.  The two are blended by
//      directional activities H, V (power-of-two weight again).
//   4. R and B: at G sites one directional interpolation guided by G (along the row where that colour lies,
//      across otherwise); at the opposite colour, two diagonal interpolations blended by the activities
//      |C - X| summed along each diagonal.  Same interpolation primitive as step 3.
//   5. YUV as RgbRawToYuv (no median): Y, U, V with U = V = 0 where !(Y > 0).
#include "f71_par.h"
#include "f71_common.h"
#include "st71_bayer.h"

#include <vector>

namespace f71 {
using namespace fc;

namespace {
struct ChanParams { int shift, mant, bint, resid; };

ChanParams chan_params(float black, float g) {
    ChanParams p;
    float s = std::floor(halide_fast_log(g) * bits2f(0x3fb8aa3b));
    p.shift = fcvtzs(a_fmax(a_fmin(s, 16.0f), 0.0f));
    float m = frinti((g * 32768.0f) / (float)(1 << p.shift));
    p.mant = fcvtzs(a_fmax(a_fmin(m, 65535.0f), 0.0f));
    float b = std::ceil(black - bits2f(0x46fffe00) / g);   // 32767 / g
    p.bint = fcvtzs(a_fmax(a_fmin(b, 65535.0f), 0.0f));
    float r = frinti(g * (black - (float)p.bint));
    p.resid = fcvtzs(a_fmax(a_fmin(r, 32767.0f), -32768.0f));
    return p;
}

inline int32_t w16(int32_t v) { return (int16_t)(uint16_t)(uint32_t)v; }   // wrap to int16
inline int32_t u16v(int32_t v) { return (int32_t)(uint16_t)(uint32_t)v; }   // wrap to uint16
inline int32_t s16sat(int64_t v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : (int32_t)v; }
inline int32_t ravg(int32_t a, int32_t b) { return (a + b + 1) >> 1; }
inline int32_t avg3(int32_t a, int32_t b, int32_t c) { return (ravg(a, b) + c + 1) >> 1; }
inline int32_t absd(int32_t a, int32_t b) { return u16v(a > b ? a - b : b - a); }
inline int32_t lg(uint32_t v) { return v ? 31 - __builtin_clz(v) : -1; }
// sshl(x, -k) on 16-bit lanes: shift right by k (left for negative k); the shift is the low byte of -k, signed
inline int32_t shr16(int32_t x, int32_t k) {
    int sh = (int8_t)(uint8_t)(uint32_t)(-w16(k));
    x = w16(x);
    if (sh >= 0) return sh >= 16 ? 0 : w16(x * (1 << sh));
    sh = -sh;
    if (sh >= 16) return x < 0 ? -1 : 0;
    return x >> sh;
}
// half-log used by the green noise filter
inline int32_t hlog(int32_t x) {
    if (x <= 0) return -1;
    int z = __builtin_clz((uint32_t)x);
    int sh = 30 - z;
    uint32_t t = sh >= 0 ? ((uint32_t)x >> sh) : ((uint32_t)x << -sh);
    return w16((int32_t)(t & 1) - 2 * z + 62);
}
int32_t green_filter(int32_t c, int32_t a, int32_t b, int32_t l, int32_t r, int32_t w, int32_t shotf, int32_t readv) {
    const int32_t s = w16((4 * c + a + b + l + r + 4) >> 3);
    const uint32_t cu = (uint32_t)(c ^ 0x8000) & 0xffff, su = (uint32_t)(s ^ 0x8000) & 0xffff;
    const uint32_t t = cu * (uint32_t)w + su * (uint32_t)(0xffff - w) + 0x8000u;
    const uint32_t mm = (uint32_t)((t + (t >> 16)) >> 16) & 0xffff;
    const int32_t m = w16((int32_t)(mm ^ 0x8000));
    const int64_t var = std::min<int64_t>(INT32_MAX, (int64_t)((std::max(m, 0) * shotf) >> 8) + readv);
    const int32_t d = w16(c - m);
    const int64_t d2 = (int64_t)d * d;
    const int32_t tot = (int32_t)std::min<int64_t>(INT32_MAX, d2 + var);
    int32_t n = w16(hlog(tot) - hlog((int32_t)d2)) >> 1;
    n = std::min(n, 15);
    return w16(m + shr16(d, n));
}
// "sel ? a + (b - a) * da / s : b + (a - b) * db / s" with power-of-two ratios
inline int32_t lerp_pick(bool sel, int32_t a, int32_t b, int32_t da, int32_t db, int32_t s) {
    const int32_t ls = lg((uint32_t)s);
    return sel ? w16(a + shr16(w16(b - a), w16(ls - lg((uint32_t)da))))
               : w16(b + shr16(w16(a - b), w16(ls - lg((uint32_t)db))));
}
// Directional interpolation of v at a site whose guide value is gc, from sides 1 and 2 (guides g1, g2, values
// v1, v2).  The guide residual gc - g_interp is added, scaled by ~v/max(gc, g, v).
int32_t interp(int32_t gc, int32_t g1, int32_t g2, int32_t v1, int32_t v2) {
    const int32_t d2 = absd(gc, g2) >> 1, d1 = absd(gc, g1) >> 1;
    const bool sel = d1 > d2;
    const int32_t s = u16v(d1 + d2);
    const int32_t gi = lerp_pick(sel, g2, g1, d2, d1, s);
    const int32_t vi = lerp_pick(sel, v2, v1, d2, d1, s);
    const int32_t D = s16sat((int64_t)gc - gi);
    const int32_t M = std::max(std::max(std::max(gi, gc), vi), 0);
    const int32_t vp = std::max(vi, 0);
    const int32_t k = w16(lg((uint32_t)(M * M)) - lg((uint32_t)(vp * vp))) >> 1;
    return s16sat((int64_t)vi + shr16(D, k));
}
// directional activity (u16)
inline int32_t activity(int32_t Lc, int32_t Lm1, int32_t Lp1, int32_t Lm2, int32_t Lp2) {
    const int32_t Lsm = ravg(Lm1, Lp1);
    const int32_t a = absd(Lm1, Lp1) >> 1;
    const int32_t b = absd(Lc, ravg(Lm2, Lp2));
    const int32_t t1 = ravg(ravg(ravg(Lm2, Lc), Lm1), ravg(ravg(Lc, Lp2), Lp1));
    const int32_t c = u16v(absd(ravg(Lsm, Lc), t1) + absd(Lc, Lsm));
    return u16v(u16v(a + (b >> 2)) + (c >> 3));
}
// blend two estimates by activities (u16): the one along the calmer direction dominates
inline int32_t blend(int32_t eh, int32_t ev, int32_t H, int32_t V) {
    const uint32_t H2 = ((uint32_t)H * (uint32_t)H) >> 1, V2 = ((uint32_t)V * (uint32_t)V) >> 1;
    const int32_t ls = lg(H2 + V2);
    if (H2 > V2) return w16(ev + shr16(w16(eh - ev), std::min(w16(ls - lg(V2)), 15)));
    return w16(eh + shr16(w16(ev - eh), std::min(w16(ls - lg(H2)), 15)));
}
inline int floordiv2(int v) { return v >= 0 ? v / 2 : -((-v + 1) / 2); }
}  // namespace

int bayer_raw_to_yuv_1x(const uint16_t* raw, int LW, int LH, int min_x, int min_y, int cfa, const float black[4],
                        const float gains[4], const float shot[4], const float read[4], float s0, int16_t* out,
                        int OW, int OH) {
    if (LW < 1 || LH < 1 || OW < 1 || OH < 1) return -1;
    if (OW % 128 != 0 || OH % 16 != 0) return -8;
    const int ox = (cfa == 2 || cfa == 3) ? 1 : 0, oy = (cfa == 2 || cfa == 4) ? 1 : 0;
    ChanParams cp[4];
    int32_t shotf[4], readv[4];
    for (int c = 0; c < 4; ++c) {
        cp[c] = chan_params(black[c], gains[c]);
        const float g = gains[c];
        shotf[c] = sat16_float(frinti(a_fmax(shot[c] * g, 0.0f) * 1024.0f));
        readv[c] = sat32_rounded(frinti(a_fmax(g * (g * read[c]), 0.0f) * 4.0f));
    }
    const int32_t w = fcvtzs(a_fmax(a_fmin(s0 * 65536.0f, 65535.0f), 0.0f));

    // normalized-frame window [-P, OW + P) x [-P, OH + P)
    const int P = 4, EW = OW + 2 * P, EH = OH + 2 * P;
    const size_t N = (size_t)EW * EH, plane = (size_t)LW * LH;
    std::vector<int16_t> M(N), G(N), R(N), B(N);
    auto at = [&](int y, int x) { return (size_t)y * EW + x; };
    auto colour = [](int Y, int X) { return ((Y & 1) << 1) | (X & 1); };
    // 1. linearized mosaic
    par_rows(EH, [&](int j0, int j1) {     // rows independent in every step (app speed; same arithmetic)
    for (int j = j0; j < j1; ++j) {
        const int my = j - P + oy;
        const int sy = my & 1, py = std::min(std::max(floordiv2(my) - min_y, 0), LH - 1);
        for (int i = 0; i < EW; ++i) {
            const int mx = i - P + ox;
            const int sx = mx & 1, px = std::min(std::max(floordiv2(mx) - min_x, 0), LW - 1);
            const ChanParams& p = cp[colour(j - P, i - P)];
            int64_t v = (int64_t)raw[(size_t)(sy * 2 + sx) * plane + (size_t)py * LW + px] - p.bint;
            if (v < 0) v = 0;
            v = std::min<int64_t>(v << p.shift, 65535);
            M[at(j, i)] = (int16_t)sat16(((v * p.mant + 0x4000) >> 15) - p.resid);
        }
    }
    });
    // 2. green noise filter (window shrinks by 1)
    std::vector<int16_t> Gf(M);
    par_rows(EH - 2, [&](int r0, int r1) {
    for (int j = r0 + 1; j < r1 + 1; ++j)
        for (int i = 1; i < EW - 1; ++i) {
            const int c = colour(j - P, i - P);
            if (c != 1 && c != 2) continue;
            Gf[at(j, i)] = (int16_t)green_filter(M[at(j, i)], M[at(j - 1, i - 1)], M[at(j - 1, i + 1)],
                                                 M[at(j + 1, i - 1)], M[at(j + 1, i + 1)], w, shotf[c], readv[c]);
        }
    });
    // 3. green at R and B (window shrinks by 3)
    G = Gf;
    par_rows(EH - 6, [&](int r0, int r1) {
    for (int j = r0 + 3; j < r1 + 3; ++j)
        for (int i = 3; i < EW - 3; ++i) {
            const int c = colour(j - P, i - P);
            if (c == 1 || c == 2) continue;
            auto Cv = [&](int dy, int dx) -> int32_t { return M[at(j + dy, i + dx)]; };
            auto Gv = [&](int dy, int dx) -> int32_t { return Gf[at(j + dy, i + dx)]; };
            const int32_t C0 = Cv(0, 0);
            // L = mean(G, colour) at the centre (two ways), along the row and the column, and at the
            // neighbouring sites of the other non-green colour (X) and two pixels away
            const int32_t Lc_h = avg3(Gv(0, -1), Gv(0, 1), C0), Lc_v = avg3(Gv(-1, 0), Gv(1, 0), C0);
            const int32_t Lw = avg3(Cv(0, -2), C0, Gv(0, -1)), Le = avg3(C0, Cv(0, 2), Gv(0, 1));
            const int32_t Ln = avg3(Cv(-2, 0), C0, Gv(-1, 0)), Ls = avg3(C0, Cv(2, 0), Gv(1, 0));
            const int32_t Xn = avg3(Cv(-1, -1), Cv(-1, 1), Gv(-1, 0)), Xs = avg3(Cv(1, -1), Cv(1, 1), Gv(1, 0));
            const int32_t Xw = avg3(Cv(-1, -1), Cv(1, -1), Gv(0, -1)), Xe = avg3(Cv(-1, 1), Cv(1, 1), Gv(0, 1));
            const int32_t L2n = avg3(Gv(-2, -1), Gv(-2, 1), Cv(-2, 0)), L2s = avg3(Gv(2, -1), Gv(2, 1), Cv(2, 0));
            const int32_t L2w = avg3(Gv(-1, -2), Gv(1, -2), Cv(0, -2)), L2e = avg3(Gv(-1, 2), Gv(1, 2), Cv(0, 2));
            const int32_t V = activity(Lc_h, Xn, Xs, L2n, L2s);
            const int32_t H = activity(Lc_v, Xw, Xe, L2w, L2e);
            const int32_t GH = interp(Lc_h, Lw, Le, Gv(0, -1), Gv(0, 1));
            const int32_t GV = interp(Lc_v, Ln, Ls, Gv(-1, 0), Gv(1, 0));
            G[at(j, i)] = (int16_t)blend(GH, GV, H, V);
        }
    });
    // 4. R and B (window shrinks by 4 = the output)
    par_rows(EH - 2 * P, [&](int r0, int r1) {
    for (int j = r0 + P; j < r1 + P; ++j)
        for (int i = P; i < EW - P; ++i) {
            const int c = colour(j - P, i - P);
            auto Mv = [&](int dy, int dx) -> int32_t { return M[at(j + dy, i + dx)]; };
            auto Gv = [&](int dy, int dx) -> int32_t { return G[at(j + dy, i + dx)]; };
            const int32_t g = Gv(0, 0);
            const int32_t hor = interp(g, Gv(0, -1), Gv(0, 1), Mv(0, -1), Mv(0, 1));
            const int32_t ver = interp(g, Gv(-1, 0), Gv(1, 0), Mv(-1, 0), Mv(1, 0));
            int32_t r, b;
            if (c == 1) { r = hor; b = ver; }              // G in an R row
            else if (c == 2) { r = ver; b = hor; }         // G in a B row
            else {
                const int32_t ca = interp(g, Gv(1, -1), Gv(-1, 1), Mv(1, -1), Mv(-1, 1));
                const int32_t cb = interp(g, Gv(-1, -1), Gv(1, 1), Mv(-1, -1), Mv(1, 1));
                const int32_t m0 = Mv(0, 0);
                const int32_t actA = u16v((std::abs(m0 - Mv(-1, 1)) + std::abs(m0 - Mv(1, -1)) + 1) >> 1);
                const int32_t actB = u16v((std::abs(m0 - Mv(-1, -1)) + std::abs(m0 - Mv(1, 1)) + 1) >> 1);
                const int32_t d = blend(ca, cb, actA, actB);
                if (c == 0) { r = m0; b = d; } else { r = d; b = m0; }
            }
            R[at(j, i)] = (int16_t)r;
            B[at(j, i)] = (int16_t)b;
        }
    });
    // 5. YUV
    const size_t op = (size_t)OW * OH;
    par_rows(OH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y)
        for (int x = 0; x < OW; ++x) {
            const size_t k = at(y + P, x + P), o = (size_t)y * OW + x;
            const int32_t r = R[k], gg = G[k], b = B[k];
            const int16_t yy = sat16((591 * b + 5859 * gg + 1742 * r + 4096) >> 13);
            int16_t uu = sat16((5808 * b - 1331 * r - 4477 * gg + 4096) >> 13);
            int16_t vv = sat16((r * 8192 + 4096 - 7441 * gg - 751 * b) >> 13);
            if (!(yy > 0)) { uu = 0; vv = 0; }
            out[o] = yy; out[op + o] = uu; out[2 * op + o] = vv;
        }
    });
    return 0;
}

}  // namespace f71
