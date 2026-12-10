// RCam 8.4 finishing reproduction: GuidedUpsampleTo8BitHalide (0x2038b68), our own re-implementation.
//
// Inputs: the full-resolution luma guide (i16, GW x GH, may be larger than the output; reads clamp to it), the
// low-resolution luma (dsg, w x h, BoxDownsample output channel 0), the processed low-resolution YUV
// (dsyuv [3][h][w], Y in 0..4095, U/V signed), sharpening curves [2][3][4] (knot x / knot y of the three detail
// bands) and the downsample factor (4).  Output: interleaved u8 RGB, OW x OH (= 4w x 4h).
//
// Algorithm (factor 4; output pixel = 1/4 low-res pixel):
//  1. sqrt domain: q(v) = trunc(sqrt(max(v, 0)) * 128) for both the guide and dsg.
//  2. Local affine luma models on a coarse grid with a stride of 2 low-res pixels (8 output pixels).  Node (j, i)
//     uses the 4x4 low-res window rows 2j-5..2j-2, cols 2i-5..2i-2 (clamped).  With mn = window min - 1,
//     mx = window max + 1 of q(dsg) and t = (mx - g) / (mx - mn), two weighted least-squares fits Y ~ a*g + b are
//     solved: one weighted K*t (dark manifold), one K*(1 - t) (bright manifold); K = separable tent
//     (0.625, 0.875, 0.875, 0.625); ridge 1e-4 on both diagonal terms of the 2x2 normal equations.
//  3. The six node planes (mn, mx, a0, b0, a1, b1) are bilinearly upsampled to output resolution (x first, then y);
//     node i sits at output coordinate 8i - 12.
//  4. Per output pixel with G = q(guide): t = clamp((G - mn) / (mx - mn), 0, 1),
//     Y = round_half_even((1 - t) * (a0*G + b0) + t * (a1*G + b1)), saturated to i16.
//  5. Detail sharpening: three integer averaging blurs (radius 1, 2, 4; vertical then horizontal); the band
//     differences L0-L1, L1-L2, L2-L3 are each re-shaped by an odd 3-segment piecewise-linear curve (Q8 slope +
//     intercept derived from the curve knots), added back onto L3 and clamped to 0..4095.
//  6. Chroma: U, V bilinearly upsampled x4 in 16-bit fixed point (low-res sample j sits at output 4j + 2);
//     Q12 YUV->RGB, saturate to i16, max(0), + ordered dither (16 x 128 table), >> 4 to u8.
// All float arithmetic is plain single precision without fused multiply-add (build with -ffp-contract=off).
#include "f84_back.h"
#include "f84_par.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace f84 {

namespace {

constexpr int kMargin = 7;        // sharpening support (1 + 2 + 4)
constexpr int kNodeShift = 12;    // node i <-> output 8i - 12
constexpr float kSqrtScale = 128.f;
constexpr float kRidge = 1e-4f;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int sat16(long long v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : (int)v); }
inline int wrap16(int v) { return (int)(int16_t)(uint16_t)(unsigned)v; }
inline int floor_div4(int s) { return s >= 0 ? s / 4 : -((3 - s) / 4); }

inline int sqrt_q(int v) {
    const float f = std::sqrt(std::max((float)v, 0.f)) * kSqrtScale;
    return (int)std::min(f, 32767.f);   // non-negative: truncation
}

inline int sat_round_even(float v) {   // round to nearest even, saturate to i16 (NaN -> 0)
    if (std::isnan(v)) return 0;
    const float r = std::nearbyint(v);
    return (int)std::max(-32768.f, std::min(32767.f, r));
}

enum { P_MN, P_MX, P_A0, P_B0, P_A1, P_B1, NP };

struct Band {          // one detail band's shaping curve
    int x1 = 0, x2 = 0;            // segment thresholds on |d|
    int slope[3] = {0}, icpt[3] = {0};
    inline int apply(int d) const {
        const int a = d < 0 ? -d : d;
        const int s = a < x2 ? (a < x1 ? 0 : 1) : 2;
        const int v = sat16(((long long)slope[s] * d) >> 8);
        return wrap16(v + (d < 0 ? -icpt[s] : icpt[s]));
    }
};

// curves [2][3][4]: [0][c][k] knot x, [1][c][k] knot y, both in 0..1 of the 12-bit range
void make_bands(const float* cv, Band out[3]) {
    for (int c = 0; c < 3; ++c) {
        int X[4], Y[4];
        for (int k = 0; k < 4; ++k) {
            X[k] = sat_round_even(cv[c * 4 + k] * 4095.f);
            Y[k] = sat_round_even(cv[12 + c * 4 + k] * 4095.f);
        }
        out[c].x1 = X[1];
        out[c].x2 = X[2];
        for (int k = 0; k < 3; ++k) {
            int dx = wrap16(X[k + 1] - X[k]);
            if (dx <= 1) dx = 1;
            const int dy = wrap16(Y[k + 1] - Y[k]);
            const float m = (float)dy / (float)dx;
            out[c].slope[k] = sat_round_even(m * 256.f);
            const float mx = m * (float)X[k];
            out[c].icpt[k] = sat_round_even((float)Y[k] - mx);
        }
    }
}

// averaging blur of radius s: vertical rh(hh(up, down), centre), then horizontal hh(rh(left, right), centre),
// with hh(a, b) = (a + b) >> 1 and rh(a, b) = (a + b + 1) >> 1.  Pixels within s of the margin-extended border
// keep their input value; they never reach the output.
void blur(const std::vector<int16_t>& P, std::vector<int16_t>& V, std::vector<int16_t>& H, int EW, int EH, int s) {
    V = P;
    for (int y = s; y < EH - s; ++y) {
        const int16_t* u = &P[(size_t)(y - s) * EW];
        const int16_t* c = &P[(size_t)y * EW];
        const int16_t* d = &P[(size_t)(y + s) * EW];
        int16_t* o = &V[(size_t)y * EW];
        for (int x = 0; x < EW; ++x) o[x] = (int16_t)((((u[x] + d[x]) >> 1) + c[x] + 1) >> 1);
    }
    H = V;
    for (int y = 0; y < EH; ++y) {
        const int16_t* r = &V[(size_t)y * EW];
        int16_t* o = &H[(size_t)y * EW];
        for (int x = s; x < EW - s; ++x) o[x] = (int16_t)((((r[x - s] + r[x + s] + 1) >> 1) + r[x]) >> 1);
    }
}

}  // namespace

int guided_upsample_8bit(const BackConsts& k, const int16_t* guide, int GW, int GH, const int16_t* dsg,
                         const int16_t* dsyuv, int w, int h, int factor, const float* sharpen_curves,
                         uint8_t* out, int OW, int OH) {
    if (factor != 4) return -2;                       // the shipped pipeline is specialised for 4x
    if (k.dither.size() != 2048 || w < 1 || h < 1 || GW < 1 || GH < 1 || OW < 1 || OH < 1) return -3;
    const int EW = OW + 2 * kMargin, EH = OH + 2 * kMargin;

    // ---- 1+2: coarse-grid local affine models
    const int ni = (OW + kMargin + kNodeShift) / 8 + 2, nj = (OH + kMargin + kNodeShift) / 8 + 2;
    std::vector<int> qd((size_t)w * h);
    for (size_t i = 0; i < qd.size(); ++i) qd[i] = sqrt_q(dsg[i]);
    const int16_t* Yl = dsyuv;
    const float kv[4] = {0.625f, 0.875f, 0.875f, 0.625f};
    std::vector<float> node((size_t)NP * nj * ni);
    auto NODE = [&](int p, int j, int i) -> float& { return node[((size_t)p * nj + j) * ni + i]; };
    for (int j = 0; j < nj; ++j) {
        int rows[4];
        for (int r = 0; r < 4; ++r) rows[r] = clampi(2 * j - 5 + r, 0, h - 1);
        for (int i = 0; i < ni; ++i) {
            int g[16], yv[16];
            int gmin = 1 << 30, gmax = -(1 << 30);
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) {
                    const size_t o = (size_t)rows[r] * w + clampi(2 * i - 5 + c, 0, w - 1);
                    g[r * 4 + c] = qd[o];
                    yv[r * 4 + c] = Yl[o];
                    gmin = std::min(gmin, qd[o]);
                    gmax = std::max(gmax, qd[o]);
                }
            const float mn = (float)gmin + -1.f, mx = (float)gmax + 1.f;
            const float inv = 1.f / (mx - mn);
            NODE(P_MN, j, i) = mn;
            NODE(P_MX, j, i) = mx;
            for (int m = 0; m < 2; ++m) {
                float Sw = 0, S1 = 0, S2 = 0, Sy = 0, Sgy = 0;
                for (int n = 0; n < 16; ++n) {          // row-major window order
                    const float K = kv[n >> 2] * kv[n & 3];
                    const float t = (mx - (float)g[n]) * inv;
                    const float wgt = m == 0 ? K * t : K * (1.f - t);
                    Sw = Sw + wgt;
                    S1 = S1 + wgt * (float)g[n];
                    S2 = S2 + wgt * (float)(g[n] * g[n]);
                    Sy = Sy + wgt * (float)yv[n];
                    Sgy = Sgy + wgt * (float)(g[n] * yv[n]);
                }
                const float S2e = S2 + kRidge, Swe = Sw + kRidge;
                const float det = Swe * S2e - S1 * S1;
                const float nS1 = 0.f - S1;
                const float bn = S2e * Sy + nS1 * Sgy;
                const float an = nS1 * Sy + Swe * Sgy;
                const float invd = 1.f / det;
                NODE(m ? P_B1 : P_B0, j, i) = invd * bn;
                NODE(m ? P_A1 : P_A0, j, i) = invd * an;
            }
        }
    }

    // ---- 3a: x-upsample every node row to the margin-extended output width
    std::vector<int> xi0(EW), xi1(EW);
    std::vector<float> xf(EW), xg(EW);
    for (int e = 0; e < EW; ++e) {
        const int q = e - kMargin + kNodeShift;       // >= 0
        xi0[e] = std::min(q >> 3, ni - 1);
        xi1[e] = std::min((q >> 3) + 1, ni - 1);
        xf[e] = (float)(q & 7) / 8.f;
        xg[e] = 1.f - xf[e];
    }
    std::vector<float> XU((size_t)NP * nj * EW);
    for (int p = 0; p < NP; ++p)
        for (int j = 0; j < nj; ++j) {
            float* o = &XU[((size_t)p * nj + j) * EW];
            const float* nr = &node[((size_t)p * nj + j) * ni];
            for (int e = 0; e < EW; ++e) o[e] = xg[e] * nr[xi0[e]] + xf[e] * nr[xi1[e]];
        }
    node.clear();
    node.shrink_to_fit();

    // ---- 3b+4: y-upsample and evaluate the luma per pixel (margin-extended)
    std::vector<int16_t> L0((size_t)EW * EH);
    std::vector<int> gx(EW);
    for (int e = 0; e < EW; ++e) gx[e] = clampi(e - kMargin, 0, GW - 1);
    for (int ey = 0; ey < EH; ++ey) {
        const int q = ey - kMargin + kNodeShift;
        const int j0 = std::min(q >> 3, nj - 1), j1 = std::min((q >> 3) + 1, nj - 1);
        const float f = (float)(q & 7) / 8.f, g = 1.f - f;
        const int16_t* grow = guide + (size_t)clampi(ey - kMargin, 0, GH - 1) * GW;
        const float* r0[NP];
        const float* r1[NP];
        for (int p = 0; p < NP; ++p) {
            r0[p] = &XU[((size_t)p * nj + j0) * EW];
            r1[p] = &XU[((size_t)p * nj + j1) * EW];
        }
        int16_t* o = &L0[(size_t)ey * EW];
        for (int e = 0; e < EW; ++e) {
            float v[NP];
            for (int p = 0; p < NP; ++p) v[p] = g * r0[p][e] + f * r1[p][e];
            const float G = (float)sqrt_q(grow[gx[e]]);
            float t = (G - v[P_MN]) / (v[P_MX] - v[P_MN]);
            t = std::min(std::max(t, 0.f), 1.f);
            const float y0 = v[P_A0] * G + v[P_B0];
            const float y1 = v[P_A1] * G + v[P_B1];
            const float Y = (1.f - t) * y0 + t * y1;
            o[e] = (int16_t)sat_round_even(Y);
        }
    }
    XU.clear();
    XU.shrink_to_fit();

    // ---- 5: detail-band pyramid
    std::vector<int16_t> L1, L2, L3, V;
    blur(L0, V, L1, EW, EH, 1);
    blur(L1, V, L2, EW, EH, 2);
    blur(L2, V, L3, EW, EH, 4);
    V.clear();
    V.shrink_to_fit();
    Band bands[3];
    make_bands(sharpen_curves, bands);

    // ---- 6: sharpen, chroma upsample, YUV->RGB, dither
    const int16_t* Ul = dsyuv + (size_t)w * h;
    const int16_t* Vl = dsyuv + (size_t)2 * w * h;
    std::vector<int> cx0(OW), cx1(OW), ckx(OW);
    for (int x = 0; x < OW; ++x) {
        const int s = x - 2, jx = floor_div4(s);
        cx0[x] = clampi(jx, 0, w - 1);
        cx1[x] = clampi(jx + 1, 0, w - 1);
        ckx[x] = s - 4 * jx;
    }
    auto xup = [&](const int16_t* row, int x) {
        const int a = row[cx0[x]], b = row[cx1[x]];
        return wrap16(a + ((wrap16(b - a) * ckx[x]) >> 2));
    };
    const int c0 = k.yuv2rgb[0], c1 = k.yuv2rgb[1], c2 = k.yuv2rgb[2], c3 = k.yuv2rgb[3];
    auto to8 = [](int acc, int dith) {
        int v = sat16(acc);
        if (v < 0) v = 0;
        v = wrap16(v + dith) >> 4;
        return (uint8_t)clampi(v, 0, 255);
    };
    parallel_rows(OH, [&](int y) {
        const int s = y - 2, jy = floor_div4(s);
        const int ky64 = (s - 4 * jy) * 64;
        const int16_t* ua = Ul + (size_t)clampi(jy, 0, h - 1) * w;
        const int16_t* ub = Ul + (size_t)clampi(jy + 1, 0, h - 1) * w;
        const int16_t* va = Vl + (size_t)clampi(jy, 0, h - 1) * w;
        const int16_t* vb = Vl + (size_t)clampi(jy + 1, 0, h - 1) * w;
        const uint8_t* drow = &k.dither[(size_t)(y & 15) * 128];
        const size_t ey = (size_t)(y + kMargin) * EW + kMargin;
        uint8_t* o = out + (size_t)y * OW * 3;
        for (int x = 0; x < OW; ++x) {
            const int Ua = xup(ua, x), Ub = xup(ub, x);
            const int Va = xup(va, x), Vb = xup(vb, x);
            const int U = wrap16(Ua + ((wrap16(Ub - Ua) * ky64) >> 8));
            const int Vc = wrap16(Va + ((wrap16(Vb - Va) * ky64) >> 8));
            const size_t e = ey + x;
            const int l0 = L0[e], l1 = L1[e], l2 = L2[e], l3 = L3[e];
            int Y = wrap16(l3 + bands[2].apply(l2 - l3) + bands[1].apply(l1 - l2) + bands[0].apply(l0 - l1));
            Y = clampi(Y, 0, 4095);
            const int d = drow[x & 127];
            o[3 * x + 0] = to8(Y + ((Vc * c0 + 2048) >> 12), d);
            o[3 * x + 1] = to8(Y + ((U * c1 + Vc * c2 + 2048) >> 12), d);
            o[3 * x + 2] = to8(Y + ((U * c3 + 2048) >> 12), d);
        }
    });
    return 0;
}

}  // namespace f84
