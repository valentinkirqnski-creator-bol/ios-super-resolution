// GuidedUpsampleTo8Bit of RCam 7.1.015 (the 7.1 library: pipeline 0x11bfa98, parallel worker 0x11c2e9c, one task
// per 128 output rows).  Our own C++ re-statement of the arithmetic recovered from the disassembly.
//
// the reference's signature (Halide argument order; x0 = user_context):
//   x1 guide_luma               int16 (GW, GH)     full-res denoised luma (GW: multiple of 128 in RCam's call)
//   x2 downsampled_guide_luma   int16 (w, h)       the same luma box-downsampled by `factor`
//   x3 downsampled_output_yuv   int16 (w, h, 3)    tone-mapped low-res Y (12 bit), U, V (signed)
//   w4 factor                   int F              4 in the burst12 call (run-time value; the pipeline has
//                                                  specialised F = 2, F = 4 and generic branches, all reproduced)
//   x5 sharpen_curves           float (4, 3, 2)    [xy][band][knot]: knots X (xy = 0) and Y (xy = 1) of 3 curves
//   x6 output                   uint8 (OW, OH, 3)  interleaved RGB (stride 3, 1 for the channel)
// Static buffer b0 (halide_buffer_t 0x1f8f7b0): uint8 128x16 ordered-dither table, read from the library.
// Caller: wrapper 0x117d418 (called from 0x1182c60, RCam's finishing after the tone-mapping stages on the low-res
// YUV); it calls this pipeline only for factor >= 2 (factor < 2 goes to 0x11dbd38).  OW = F w, OH = F h.
// Verified factors: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16.  factor < 1 is not reproduced (returns -2).
//
// Algorithm (written for F = 4, the general-F form is given in brackets; every a*b+c below is one fused
// multiply-add exactly as in the code):
//  * sqrt guides: q(v) = int16(fcvtzs(clamp(sqrt(max(v, 0)) * 128, -32768, 32767))), on the low-res guide gl(y, x)
//    and the full-res guide gf(y, x), coordinates clamped to the buffer.
//  * "manifolds": a grid at half low-res resolution, point (i, j) regresses the low-res Y on gl over the 4x4 window
//    of low-res rows 2i-1..2i+2, columns 2j-1..2j+2 (clamped), with spatial weights K = outer(k, k)/64,
//    k = (5, 7, 7, 5) (two float rows read from the library's rodata), and two envelope weightings:
//      mn = min(g) - 1, mx = max(g) + 1, r = frecpe(mx-mn) * frecps(frecpe(mx-mn), mx-mn), t = r * (mx - g)
//      w_lo = K * t, w_hi = fma(-t, K, K)
//      per window row: S_g = fma(w, g, S_g), S_gg = fma(w, g*g, S_gg), S_y = fma(w, y, S_y), S_gy = fma(w, g*y, S_gy)
//      (g*g, g*y integer products), S_w += ((w0 + w1) + w2) + w3
//      A = S_w + eps, B = S_gg + eps (eps = 1e-4), det = fma(-S_g, S_g, A*B)
//      b = fma(-S_g, S_gy, B*S_y) / det, a = fma(-S_g, S_y, A*S_gy) / det
//    giving planes (b_lo, b_hi, a_lo, a_hi) and the stats (mn, mx).
//  * x8 [x2F] upsample of the grid, knot j at full-res x = 8j + 4 [2Fj + F]:
//      u = x - 4 [x - F], j = floor(u/8) [floor(u/2F)], f = (u - 8j) * 0.125 [(u - 2Fj) * (1.0f/(float)(2F))]
//      along x (all six planes): fma(1 - f, P[j], f * P[j+1])
//      along y, manifolds:      fma(1 - e, A, e * B) ;  stats: fma(e, B, A * (1 - e))
//  * full-res luma: G = gf(y, x), Ylo = fma(a_lo, G, b_lo), Yhi = fma(a_hi, G, b_hi),
//      d = mx - mn, r0 = frecpe(d), t = clamp(r0 * (frecps(r0, d) * (G - mn)), 0, 1)
//      L0 = int16(fcvtzs(clamp(rint(fma(t, Yhi - Ylo, Ylo)), -32768, 32767)))     on [y0-7, y1+7) x [-7, OW+7)
//  * a-trous pyramid in int16 with rounding halving adds rh(a, b) = (a + b + 1) >> 1:
//      L(k+1)(y, x) = h(rh(rh(v(x-s), v(x+s)), v(x))), v(y) = rh(rh(L(k)(y-s), L(k)(y+s)), L(k)(y)), s = 1, 2, 4
//  * sharpening with three piecewise-linear curves c_b (knots *4095, slope = dy*256/dx, intercept, as in 6.3):
//      Y = clamp(L3 + c2(L2 - L3) + c1(L1 - L2) + c0(L0 - L1), 0, 4095)        (int16 wrap-around adds)
//      c(d) = sign(d) * (sat16((slope_s * |d|) >> 8) + icpt_s), s = |d| < X2 ? (|d| < X1 ? 0 : 1) : 2
//  * chroma (U = plane 1, V = plane 2), bilinear x4 [xF] in int16 (wrap-around), W = 256/4 = 64 [256/F, integer]:
//      along x at low-res rows: x' = x - 2 [x - F/2], j = floor(x'/4) [floor(x'/F)], v = A + (((B-A) * (x'-4j)*W) >> 8)
//      along y: y' = y - 2 [y - F/2], i = floor(y'/4) [floor(y'/F)], v = A + (((B - A) * (y' - 4i)*W) >> 8)
//  * YUV -> RGB in 12-bit fixed point (coefficients read from the code):
//      R = sat16(Y + ((V*3225 + 2048) >> 12)), G = sat16(((Y << 12) + 2048 - U*541 - V*959) >> 12),
//      B = sat16(Y + ((U*5360 + 2048) >> 12))
//  * out = clamp(int16(max(C, 0) + dither[y & 15][x & 127]) >> 4, 0, 255)
//  (F/2 is the integer F >> 1.)  The F = 4 / F = 2 specialisations compute the same values as the generic form.
#include "st71_back.h"
#include "f71_back_common.h"
#include "f71_lib.h"
#include "f71_par.h"
#include <vector>

namespace f71 {

namespace {
// constant sites (entry 0x11bfa98 and worker 0x11c2e9c)
const uint64_t kKrowA[2] = {0x11c1020, 0x11c1028};   // ADRP + LDR q: k(0) * k / 64 (window rows 0, 3)
const uint64_t kKrowB[2] = {0x11c1024, 0x11c103c};   // ADRP + LDR q: k(1) * k / 64 (window rows 1, 2)
const uint64_t kEpsSite[2] = {0x11c7268, 0x11c726c};          // regression epsilon
const uint64_t kQMaxSite[2] = {0x11c6548, 0x11c6554};         // sqrt-guide clamp 32767
const uint64_t kYMaxSite[2] = {0x11d1bc4, 0x11d1bcc};         // luma clamp 32767
const uint64_t kKnotSite[2] = {0x11c0f54, 0x11c0f58};         // knot scale 4095
const uint64_t kKnotMaxSite[2] = {0x11c0f5c, 0x11c0f70};      // 32767
const uint64_t kSlopeSite = 0x11c0fcc;                        // slope scale 256 (single MOVZ)
const uint64_t kVrSite = 0x11d2140, kUgSite = 0x11d2144, kVgSite = 0x11d2148, kUbSite = 0x11d214c;
const uint64_t kDitherBuf = 0x1f8f7b0;                        // static halide_buffer_t "b0"

bool mov32(const Lib& lib, const uint64_t* a, int n, uint32_t& v, std::string& err) {
    for (int i = 0; i < n; i++) {
        const uint32_t w = lib.insn(a[i]);
        const bool movz = (w & 0xff800000u) == 0x52800000u, movk = (w & 0xff800000u) == 0x72800000u;
        if (!(i == 0 ? movz : movk) || (w & 31) != (lib.insn(a[0]) & 31)) {
            err = "unexpected instruction at constant site";
            return false;
        }
    }
    v = (uint32_t)lib.mov_seq(std::vector<uint64_t>(a, a + n));
    return true;
}
bool movf(const Lib& lib, const uint64_t* a, int n, float& f, std::string& err) {
    uint32_t v;
    if (!mov32(lib, a, n, v, err)) return false;
    f = bits2f(v);
    return true;
}
// ADRP x, page ; LDR q, [x, #imm] -> 4 floats
bool ldr_q(const Lib& lib, const uint64_t* a, float* out, std::string& err) {
    const uint32_t w = lib.insn(a[0]), y = lib.insn(a[1]);
    if ((w & 0x9f000000u) != 0x90000000u || (y & 0xffc00000u) != 0x3dc00000u || ((y >> 5) & 31) != (w & 31)) {
        err = "unexpected instruction at table site";
        return false;
    }
    int64_t imm = (int64_t)((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    const uint64_t addr = (a[0] & ~0xFFFull) + (uint64_t)(imm << 12) + (((y >> 10) & 0xFFF) << 4);
    return lib.read(addr, out, 16) || (err = "table read failed", false);
}

inline int fdiv(int a, int b) { int q = a / b; if ((a % b) != 0 && ((a < 0) != (b < 0))) q--; return q; }
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int16_t w16(int32_t v) { return (int16_t)(uint16_t)(uint32_t)v; }          // int16 wrap-around
inline int16_t rh(int16_t a, int16_t b) { return (int16_t)(((int32_t)a + b + 1) >> 1); }   // srhadd

struct Curve { int16_t X[4], slope[3], icpt[3]; };
}  // namespace

struct GuidedConsts {
    float K[4][4];
    float eps, qmax, ymax, knot_scale, knot_max, slope_scale;
    int32_t vr, ug, vg, ub;
    uint8_t dither[16 * 128];
};

void guided_consts_free(GuidedConsts* k) { delete k; }

bool guided_consts_load(const Lib& lib, GuidedConsts*& out, std::string& err) {
    auto* k = new GuidedConsts();
    float ka[4], kb[4];
    uint32_t v;
    bool ok = ldr_q(lib, kKrowA, ka, err) && ldr_q(lib, kKrowB, kb, err) && movf(lib, kEpsSite, 2, k->eps, err) &&
              movf(lib, kQMaxSite, 2, k->qmax, err) && movf(lib, kYMaxSite, 2, k->ymax, err) &&
              movf(lib, kKnotSite, 2, k->knot_scale, err) && movf(lib, kKnotMaxSite, 2, k->knot_max, err) &&
              movf(lib, &kSlopeSite, 1, k->slope_scale, err);
    if (ok) {
        const uint64_t c[4] = {kVrSite, kUgSite, kVgSite, kUbSite};
        int32_t* dst[4] = {&k->vr, &k->ug, &k->vg, &k->ub};
        for (int i = 0; i < 4 && ok; i++) { ok = mov32(lib, &c[i], 1, v, err); *dst[i] = (int32_t)v; }
    }
    if (ok) {
        const uint64_t host = lib.reloc_ptr(kDitherBuf + 0x10);
        const uint8_t code = lib.at<uint8_t>(kDitherBuf + 0x20), bits = lib.at<uint8_t>(kDitherBuf + 0x21);
        const int32_t nd = lib.at<int32_t>(kDitherBuf + 0x24);
        const uint64_t dims = lib.reloc_ptr(kDitherBuf + 0x28);
        const int32_t e0 = lib.at<int32_t>(dims + 4), s1 = lib.at<int32_t>(dims + 24), e1 = lib.at<int32_t>(dims + 20);
        if (code != 1 || bits != 8 || nd != 2 || !host || e0 != 128 || e1 != 16 || s1 != 128) {
            err = "unexpected dither buffer";
            ok = false;
        } else {
            ok = lib.read(host, k->dither, sizeof k->dither) || (err = "dither read failed", false);
        }
    }
    if (!ok) { delete k; return false; }
    for (int c = 0; c < 4; c++) {
        k->K[0][c] = ka[c]; k->K[3][c] = ka[c];
        k->K[1][c] = kb[c]; k->K[2][c] = kb[c];
    }
    out = k;
    return true;
}

namespace {
void sharpen_params(const float* curves, const GuidedConsts& k, Curve sc[3]) {
    auto rnd16 = [&](float v) { return (int16_t)fcvtzs(a_fmax(a_fmin(frinti(v), k.knot_max), -32768.0f)); };
    for (int c = 0; c < 3; c++) {
        int16_t X[4], Y[4];
        for (int i = 0; i < 4; i++) {
            X[i] = rnd16(curves[c * 4 + i] * k.knot_scale);
            Y[i] = rnd16(curves[12 + c * 4 + i] * k.knot_scale);
        }
        for (int i = 0; i < 4; i++) sc[c].X[i] = X[i];
        for (int i = 0; i < 3; i++) {
            int16_t dx = w16(X[i + 1] - X[i]);
            if (dx <= 1) dx = 1;
            const float fdx = (float)dx;
            const float dy = (float)w16(Y[i + 1] - Y[i]);
            sc[c].slope[i] = rnd16((dy * k.slope_scale) / fdx);
            sc[c].icpt[i] = rnd16((float)Y[i] - (dy * (float)X[i]) / fdx);
        }
    }
}
inline int16_t curve(const Curve& c, int16_t d) {
    const int16_t a = w16(d < 0 ? -(int32_t)d : d);   // abs, wraps at -32768
    const int s = a < c.X[2] ? (a < c.X[1] ? 0 : 1) : 2;   // as the select nest in the code (knots may be unsorted)
    const int16_t v = w16(sat16(((int32_t)c.slope[s] * a) >> 8) + c.icpt[s]);
    return d >= 0 ? v : w16(-(int32_t)v);
}
}  // namespace

int guided_upsample_to_8bit(const int16_t* guide, int GW, int GH, const int16_t* dsg, const int16_t* dsy, int w,
                            int h, int factor, const float* curves, uint8_t* out, int OW, int OH, ptrdiff_t osx,
                            ptrdiff_t osy, ptrdiff_t osc, const GuidedConsts& k) {
    if (factor < 1) return -2;
    const int F = factor;
    const float invS = 1.0f / (float)(2 * F);   // 0.125 for F = 4 (an fmov immediate in that branch)
    const int32_t WC = 256 / F;                 // chroma weight unit
    if (GW < 1 || GH < 1 || w < 1 || h < 1 || OW < 1 || OH < 1) return -1;
    auto q = [&](int16_t v) -> int16_t {
        const float s = std::sqrt(a_fmax((float)v, 0.0f)) * 128.0f;
        return (int16_t)fcvtzs(a_fmax(a_fmin(s, k.qmax), -32768.0f));
    };
    // ---- manifold grid: i in [I0, I1), j in [J0, J1) (full-res knots 8i + 4, 8j + 4)
    const int M = 7;
    const int I0 = fdiv(-M - F, 2 * F), I1 = fdiv(OH + M - 1 - F, 2 * F) + 2;
    const int J0 = fdiv(-M - F, 2 * F), J1 = fdiv(OW + M - 1 - F, 2 * F) + 2;
    const int NI = I1 - I0, NJ = J1 - J0;
    std::vector<float> P[6];   // b_lo, b_hi, a_lo, a_hi, mn, mx
    for (auto& p : P) p.resize((size_t)NI * NJ);
    {
        std::vector<int16_t> gl((size_t)w * h);
        for (size_t n = 0; n < gl.size(); n++) gl[n] = q(dsg[n]);
        par_rows(I1 - I0, [&](int r0_, int r1_) {   // grid nodes are independent (app speed; same arithmetic)
        for (int i = I0 + r0_; i < I0 + r1_; i++)
            for (int j = J0; j < J1; j++) {
                int g[4][4], y[4][4];
                int mn = 1 << 30, mx = -(1 << 30);
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++) {
                        const int yy = clampi(2 * i - 1 + dy, 0, h - 1), xx = clampi(2 * j - 1 + dx, 0, w - 1);
                        g[dy][dx] = gl[(size_t)yy * w + xx];
                        y[dy][dx] = dsy[(size_t)yy * w + xx];
                        mn = std::min(mn, g[dy][dx]);
                        mx = std::max(mx, g[dy][dx]);
                    }
                const float fmn = (float)mn - 1.0f, fmx = (float)mx + 1.0f;
                const float dd = fmx - fmn;
                const float r0 = a_frecpe(dd), r = r0 * a_frecps(r0, dd);
                const size_t o = (size_t)(i - I0) * NJ + (j - J0);
                for (int m = 0; m < 2; m++) {
                    float Sw = 0.0f, Sg = 0.0f, Sgg = 0.0f, Sy = 0.0f, Sgy = 0.0f;
                    for (int dy = 0; dy < 4; dy++) {
                        float wr[4];
                        for (int dx = 0; dx < 4; dx++) {
                            const float t = r * (fmx - (float)g[dy][dx]);
                            const float kk = k.K[dy][dx];
                            wr[dx] = m == 0 ? kk * t : fma_(-t, kk, kk);
                            Sg = fma_(wr[dx], (float)g[dy][dx], Sg);
                            Sgg = fma_(wr[dx], (float)(g[dy][dx] * g[dy][dx]), Sgg);
                            Sy = fma_(wr[dx], (float)y[dy][dx], Sy);
                            Sgy = fma_(wr[dx], (float)(g[dy][dx] * y[dy][dx]), Sgy);
                        }
                        Sw = Sw + (((wr[0] + wr[1]) + wr[2]) + wr[3]);
                    }
                    const float A = Sw + k.eps, B = Sgg + k.eps;
                    const float det = fma_(-Sg, Sg, A * B);
                    P[m][o] = fma_(-Sg, Sgy, B * Sy) / det;
                    P[2 + m][o] = fma_(-Sg, Sy, A * Sgy) / det;
                }
                P[4][o] = fmn;
                P[5][o] = fmx;
            }
        }, 4);
    }
    // ---- x8 upsample along x for every grid row: x in [-M, OW + M)
    const int FW = OW + 2 * M;
    std::vector<float> UX[6];
    {
        std::vector<int> jx(FW);
        std::vector<float> fx(FW);
        for (int ix = 0; ix < FW; ix++) {
            const int u = ix - M - F, j = fdiv(u, 2 * F);
            jx[ix] = j - J0;
            fx[ix] = (float)(u - 2 * F * j) * invS;
        }
        for (int p = 0; p < 6; p++) {
            UX[p].resize((size_t)NI * FW);
            for (int i = 0; i < NI; i++) {
                const float* row = &P[p][(size_t)i * NJ];
                float* dst = &UX[p][(size_t)i * FW];
                for (int ix = 0; ix < FW; ix++)
                    dst[ix] = fma_(1.0f - fx[ix], row[jx[ix]], fx[ix] * row[jx[ix] + 1]);
            }
            P[p].clear();
            P[p].shrink_to_fit();
        }
    }
    Curve sc[3];
    sharpen_params(curves, k, sc);
    const int16_t* U = dsy + (size_t)w * h;
    const int16_t* V = dsy + (size_t)2 * w * h;
    // chroma x-phase tables (x' = x - F/2)
    std::vector<int> cxa(OW), cxb(OW), cxf(OW);
    for (int x = 0; x < OW; x++) {
        const int xp = x - (F >> 1), j = fdiv(xp, F);
        cxa[x] = clampi(j, 0, w - 1);
        cxb[x] = clampi(j + 1, 0, w - 1);
        cxf[x] = (xp - F * j) * WC;
    }
    auto upx = [&](const int16_t* pl, int r, int x) -> int16_t {
        const int16_t* row = pl + (size_t)clampi(r, 0, h - 1) * w;
        const int16_t a = row[cxa[x]], b = row[cxb[x]];
        return w16(a + w16(((int32_t)w16(b - a) * cxf[x]) >> 8));
    };

    // ---- per 128-row tile: luma, pyramid, sharpening, chroma, output (tiles are independent: run in parallel)
    par_rows((OH + 127) / 128, [&](int t0_, int t1_) {
    for (int ty0 = t0_ * 128; ty0 < OH && ty0 < t1_ * 128; ty0 += 128) {
        const int th = std::min(128, OH - ty0);
        const int FH = th + 2 * M;
        std::vector<int16_t> L0((size_t)FW * FH);
        for (int iy = 0; iy < FH; iy++) {
            const int y = ty0 + iy - M;
            const int u = y - F, i = fdiv(u, 2 * F);
            const float e = (float)(u - 2 * F * i) * invS, el = 1.0f - e;
            const size_t r0 = (size_t)(i - I0) * FW, r1 = (size_t)(i + 1 - I0) * FW;
            const int16_t* grow = guide + (size_t)clampi(y, 0, GH - 1) * GW;
            for (int ix = 0; ix < FW; ix++) {
                float v[4];
                for (int p = 0; p < 4; p++) v[p] = fma_(el, UX[p][r0 + ix], e * UX[p][r1 + ix]);
                const float mn = fma_(e, UX[4][r1 + ix], UX[4][r0 + ix] * el);
                const float mx = fma_(e, UX[5][r1 + ix], UX[5][r0 + ix] * el);
                const float G = (float)q(grow[clampi(ix - M, 0, GW - 1)]);
                const float ylo = fma_(v[2], G, v[0]);
                const float yhi = fma_(v[3], G, v[1]);
                const float d = mx - mn;
                const float re = a_frecpe(d);
                float t = re * (a_frecps(re, d) * (G - mn));
                t = a_fmax(a_fmin(t, 1.0f), 0.0f);
                const float Y = fma_(t, yhi - ylo, ylo);
                L0[(size_t)iy * FW + ix] = (int16_t)fcvtzs(a_fmax(a_fmin(frinti(Y), k.ymax), -32768.0f));
            }
        }
        // pyramid: level k lives on rows [-m_k, th + m_k), cols [-m_k, OW + m_k) (tile-relative), m = 7, 6, 4, 0
        auto blur = [](const std::vector<int16_t>& in, int W, int H, int s, int& Wo, int& Ho) {
            std::vector<int16_t> v((size_t)W * (H - 2 * s));
            for (int y = 0; y < H - 2 * s; y++) {
                const int16_t *a = &in[(size_t)y * W], *b = &in[(size_t)(y + 2 * s) * W], *c = &in[(size_t)(y + s) * W];
                int16_t* o = &v[(size_t)y * W];
                for (int x = 0; x < W; x++) o[x] = rh(rh(a[x], b[x]), c[x]);
            }
            Wo = W - 2 * s;
            Ho = H - 2 * s;
            std::vector<int16_t> o((size_t)Wo * Ho);
            for (int y = 0; y < Ho; y++) {
                const int16_t* r = &v[(size_t)y * W];
                int16_t* d = &o[(size_t)y * Wo];
                for (int x = 0; x < Wo; x++) d[x] = rh(rh(r[x], r[x + 2 * s]), r[x + s]);
            }
            return o;
        };
        int W1, H1, W2, H2, W3, H3;
        std::vector<int16_t> L1 = blur(L0, FW, FH, 1, W1, H1);
        std::vector<int16_t> L2 = blur(L1, W1, H1, 2, W2, H2);
        std::vector<int16_t> L3 = blur(L2, W2, H2, 4, W3, H3);
        for (int yy = 0; yy < th; yy++) {
            const int y = ty0 + yy;
            const int yp = y - (F >> 1), ci = fdiv(yp, F);
            const int32_t fy = (yp - F * ci) * WC;
            const uint8_t* drow = k.dither + (size_t)(y & 15) * 128;
            for (int x = 0; x < OW; x++) {
                const int16_t l0 = L0[(size_t)(yy + 7) * FW + x + 7], l1 = L1[(size_t)(yy + 6) * W1 + x + 6];
                const int16_t l2 = L2[(size_t)(yy + 4) * W2 + x + 4], l3 = L3[(size_t)yy * W3 + x];
                int16_t acc = l3;
                acc = w16(acc + curve(sc[2], w16(l2 - l3)));
                acc = w16(acc + curve(sc[1], w16(l1 - l2)));
                acc = w16(acc + curve(sc[0], w16(l0 - l1)));
                const int32_t Yv = std::min(4095, std::max(0, (int)acc));
                auto upy = [&](const int16_t* pl) -> int32_t {
                    const int16_t a = upx(pl, ci, x), b = upx(pl, ci + 1, x);
                    return w16(a + w16(((int32_t)w16(b - a) * fy) >> 8));
                };
                const int32_t u = upy(U), v = upy(V);
                const int32_t R = sat16(Yv + ((v * k.vr + 2048) >> 12));
                const int32_t Gc = sat16(((Yv << 12) + 2048 - u * k.ug - v * k.vg) >> 12);
                const int32_t B = sat16(Yv + ((u * k.ub + 2048) >> 12));
                const int dt = drow[x & 127];
                auto o8 = [&](int32_t c) -> uint8_t {
                    const int16_t s = w16(std::max(c, 0) + dt);
                    return (uint8_t)std::min(255, std::max(0, (int)s >> 4));
                };
                uint8_t* px = out + (ptrdiff_t)y * osy + (ptrdiff_t)x * osx;
                px[0] = o8(R);
                px[osc] = o8(Gc);
                px[2 * osc] = o8(B);
            }
        }
    }
    }, 1);
    return 0;
}

}  // namespace f71
