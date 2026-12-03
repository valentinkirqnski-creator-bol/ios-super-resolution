// GCam 8.4 AE: LDR statistics of the SplitHdrImage rendered at a trial TET, our re-implementation.
//   * AE LDR sum pipeline (Halide, 0x299705c): per pixel chroma-penalised max(R,G,B), squared, mask-weighted sums
//   * TetToAvgLdrValue (split_hdr_image.cc, 0x2987af8), purposes 0 (AE target) and 1 (average LDR value)
//   * AvgLdrValueToTet (ae.cc, 0x2983420): regula falsi in log TET
//   * the dark-pixel scores of FinalizeAe (0x29875e0) and their static LUT (0x298aba4, smoothing 0x299c608)
// Constants are decoded from the instruction immediates of the shipped code (addresses at each use).  Float
// arithmetic in the order of the shipped code, no FMA (checked: none of these functions uses fmadd/fmla).
#include "f84_ae_internal.h"
#include "f84_ae_ldr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace f84 {
namespace ae {

namespace {
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
float movf(const Lib& lib, uint64_t movz, uint64_t movk) { return bits_f((uint32_t)lib.mov_seq({movz, movk})); }
float mov1(const Lib& lib, uint64_t movz) { return bits_f((uint32_t)lib.mov_seq({movz})); }
float fmovf(const Lib& lib, uint64_t a) {
    float f = NAN;
    Lib::fmov_imm(lib.insn(a), f);
    return f;
}
// imm12 of "mov wN, #imm" (MOVZ, hw 0)
int movw(const Lib& lib, uint64_t a) { return (int)lib.mov_seq({a}); }
inline float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a < b ? a : b;
}
inline float fmaxnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a > b ? a : b;
}
inline float m_logf(float x) { return (float)std::log((double)x); }
inline float m_expf(float x) { return (float)std::exp((double)x); }
}  // namespace

// ------------------------------------------------------------------------------------------------------------
bool LdrConsts::load(const Lib& lib) {
    // AE LDR sum pipeline 0x299705c (Halide): chroma weights (movi #0x78 / mvni #0x63), 1/256, 1/255, 255
    chroma_g = 0x78;                                       // movi v5.8h, #0x78      (0x2997ad4)
    chroma_b = -(0x63 + 1);                                // mvni v6.8h, #0x63 = -100 (0x2997ad8)
    chroma_scale = mov1(lib, 0x2997ab4);                   // 1/256                  (mov w0, #0x3b800000)
    inv255_sum = movf(lib, 0x2997aa4, 0x2997ab0);          // 1/255 (float)
    c255_sum = mov1(lib, 0x2997b7c);                       // 255
    // TetToAvgLdrValue 0x2987af8
    s0_long[0] = fmovf(lib, 0x2987c1c);                    // 28 (flag clear)
    s0_long[1] = fmovf(lib, 0x2987c20);                    // 18 (flag set)
    inv255 = movf(lib, 0x2987c48, 0x2987c68);              // 1/255
    clip_w = movf(lib, 0x2987c4c, 0x2987c70);              // 0.001: weight of pixels with max(R,G,B) == 255
    resid_scale = movf(lib, 0x29882ac, 0x29882b0);         // 90.90909
    resid_amp = fmovf(lib, 0x29882f8);                     // 8.5
    c255 = mov1(lib, 0x2988304);                           // 255
    lb_table[0] = lib.at<int32_t>(lib.reloc_ptr(0x2ea18f8));           // log-brightness factor per AE mode
    lb_table[1] = lib.at<int32_t>(lib.reloc_ptr(0x2ea18f8) + 4);
    // AvgLdrValueToTet 0x2983420
    tol[0] = fmovf(lib, 0x2983468);                        // 0.5  (coarse)
    tol[1] = movf(lib, 0x298344c, 0x2983450);              // 0.05 (fine)
    iters[0] = movw(lib, 0x2983470);                       // 32
    iters[1] = movw(lib, 0x2983474);                       // 36
    target_cap = movf(lib, 0x298345c, 0x298346c);          // 254.99
    // dark scores 0x29875e0 and the LUT built by 0x298aba4
    ds_inv255 = movf(lib, 0x29876e8, 0x29876fc);
    ds_255 = mov1(lib, 0x29878b0);
    lut_c_slope = movf(lib, 0x298abb4, 0x298abcc);         // -1/255
    lut_c_off = movf(lib, 0x298abb8, 0x298abd0);           // 0.9607843
    lut_c_div = movf(lib, 0x298abbc, 0x298abd4);           // 0.4517843
    lut_c_scale = movf(lib, 0x298abc0, 0x298abec);         // 65535
    lut_radius = movw(lib, 0x298ac60);                     // 8
    lut_passes = 2;                                        // two calls (0x298ac68, 0x298ac80)
    return chroma_scale > 0 && inv255 > 0 && clip_w > 0 && iters[0] > 0 && lut_c_div > 0;
}

const LdrConsts* ldr_consts(const Lib& lib) {
    static std::once_flag once;
    static LdrConsts K;
    static bool ok = false;
    std::call_once(once, [&] { ok = K.load(lib); });
    return ok ? &K : nullptr;
}

// ------------------------------------------------------------------------------------------------------------
// 0x299705c.  Schedule (as shipped, block-traced in the emulator): rows are processed in pairs (2j, 2j+1); x in
// vectors of 8.  Four 8-lane float accumulators persist over the whole image: S0 (sum w*v^2 of even rows),
// S1 (odd rows), W0 (sum w of even rows), W1 (odd rows); lane = x mod 8.  At the end out[0] = sequential sum of the
// 16 lanes S0[0..7], S1[0..7] (starting from 0), out[1] likewise over W0, W1.
// Per pixel: mx = max(R,G,B); d0 = max(G - max(R,B), 0); d1 = max(B - max((2R) mod 256, G), 0) (the u8 shift wraps);
// d = (int16)(d0*120 - d1*100); v = (d * 1/256 + mx) - s0 * W[1]; v = clamp(v, 0, 255); flip: v = 255 - v;
// m' = mask (view 0) or mask ^ 0xff (view 1); w = (W[0] * 1/255) * m'; S += w * (v*v); W += w.
// Shapes the shipped loop handles through other paths (w % 8 != 0, odd h) follow the same lane rule (tail columns
// into their lanes, a last odd row into the even-row accumulators): fuzzed against GCam on 40x30, 40x23, 36x30,
// 44x27, 40x1, 8x3, 13x7 (scratch/ae/t_sum_fuzz.py), all exact.
void ldr_sum(const LdrConsts& K, const uint8_t* rgb, const uint8_t* mask, const float* wmap2, int w, int h, float s0,
             int view, bool flip, float out[2]) {
    float S[2][8], W[2][8];
    std::memset(S, 0, sizeof S);
    std::memset(W, 0, sizeof W);
    const uint8_t xr = view ? 0xff : 0x00;
    for (int y = 0; y < h; ++y) {
        const int g = y & 1;
        const uint8_t* P = rgb + (size_t)y * w * 3;
        const uint8_t* M = mask + (size_t)y * w;
        const float* Wm = wmap2 + (size_t)y * w * 2;
        for (int x = 0; x < w; ++x) {
            const int R = P[3 * x], G = P[3 * x + 1], B = P[3 * x + 2];
            const int mx = std::max(std::max(B, R), G);
            const int d0 = std::max(G - std::max(B, R), 0);
            const int r2 = (2 * R) & 0xff;
            const int d1 = std::max(B - std::max(r2, G), 0);
            const int16_t d = (int16_t)(d0 * K.chroma_g + d1 * K.chroma_b);
            float v = (float)d * K.chroma_scale + (float)mx;
            v = v - s0 * Wm[2 * x + 1];
            v = v < K.c255_sum ? v : K.c255_sum;       // fmin (operands never NaN here)
            v = v > 0.0f ? v : 0.0f;                   // fmax
            if (flip) v = K.c255_sum - v;
            const float wt = (Wm[2 * x] * K.inv255_sum) * (float)(uint8_t)(M[x] ^ xr);
            const int l = x & 7;
            S[g][l] = S[g][l] + wt * (v * v);
            W[g][l] = W[g][l] + wt;
        }
    }
    float a = 0.0f, b = 0.0f;
    for (int g = 0; g < 2; ++g)
        for (int l = 0; l < 8; ++l) {
            a = S[g][l] + a;
            b = W[g][l] + b;
        }
    out[0] = a;
    out[1] = b;
}

// ------------------------------------------------------------------------------------------------------------
namespace {
// FUN 0x299c608: box filter of a u16 curve with radius r (shrinking symmetric windows at both ends), scale,
// clamp to [0, max_value]; results rounded half away from zero (fcvtas x).  In place via a temporary.
void smooth_curve(float scale, uint16_t* curve, int n, int max_value, int r) {
    std::vector<uint16_t> tmp((size_t)(n > 0 ? n : 0), 0);
    auto store = [&](int i, float f) {
        const double d = (double)f;                      // fcvtas x (|f| far below 2^63 here)
        const int64_t q = (int64_t)(d >= 0 ? std::floor(d + 0.5) : -std::floor(-d + 0.5));
        int v = (int)q;
        if (!(v <= max_value)) v = max_value;
        if (!(v > -1)) v = 0;
        tmp[i] = (uint16_t)v;
    };
    for (int i = 0; i < r; ++i) {
        int s = 0;
        for (int k = 0; k <= 2 * i; ++k) s += curve[k];
        store(i, ((float)s * scale) / (float)(2 * i + 1));
    }
    if (r < n - r) {
        const float k = scale / (float)(2 * r + 1);
        for (int i = r; i < n - r; ++i) {
            int s = 0;
            for (int j = i - r; j <= i + r; ++j) s += curve[j];
            store(i, k * (float)s);
        }
    }
    if (r > 0)
        for (int i = n - r; i < n; ++i) {
            if (i < 0) continue;
            int s = 0;
            for (int j = 2 * i - n + 1; j <= n - 1; ++j) s += curve[j];
            store(i, ((float)s * scale) / (float)(2 * (n - 1 - i) + 1));
        }
    if (n > 0) std::memcpy(curve, tmp.data(), (size_t)n * 2);
}
}  // namespace

void dark_lut(const LdrConsts& K, uint8_t lut[256]) {
    uint16_t t[256];
    for (int i = 0; i < 256; ++i) {
        float v = (float)i * K.lut_c_slope + K.lut_c_off;
        v = v / K.lut_c_div;
        if (v > 1.0f) v = 1.0f;
        if (v < 0.0f) v = 0.0f;
        const float s = v * K.lut_c_scale;
        t[i] = (uint16_t)(int32_t)s;                       // fcvtzs w, strh
    }
    for (int p = 0; p < K.lut_passes; ++p) smooth_curve(1.0f, t, 256, 0xffff, K.lut_radius);
    for (int i = 0; i < 256; ++i) lut[i] = (uint8_t)(t[i] >> 8);
}

// ------------------------------------------------------------------------------------------------------------
namespace {
bool render(const Lib& lib, float tet, const SplitHdr& s, int k, const float saturation[2], std::vector<uint8_t>* out) {
    out->assign((size_t)s.w * s.h * 3, 0);
    return expose_hq(lib, tet / s.tet, s.view[k].data(), s.w, s.h, s.awb_gains, s.awb_ccm, saturation, out->data());
}
}  // namespace

float tet_to_avg_ldr_value(const Lib& lib, float tet, float log_brightness, float resid, const SplitHdr& s, int purpose,
                           int which, const float* wmap2, const float saturation[2], bool s0_flag) {
    const LdrConsts* Kp = ldr_consts(lib);
    if (!Kp) return NAN;
    const LdrConsts& K = *Kp;
    const float s0 = which != 0 ? K.s0_long[s0_flag ? 1 : 0] : 0.0f;
    const bool flip = purpose == 0 && which == 1;
    float S = 0.0f, Wt = 0.0f;
    std::vector<uint8_t> ldr;
    for (int k = 0; k < 2; ++k) {
        render(lib, tet, s, k, saturation, &ldr);
        if (purpose == 0) {
            float o[2];
            ldr_sum(K, ldr.data(), s.mask.data(), wmap2, s.w, s.h, s0, k, flip, o);
            S = S + o[0];
            Wt = Wt + o[1];
        } else if (purpose == 1) {
            for (int y = 0; y < s.h; ++y)
                for (int x = 0; x < s.w; ++x) {
                    const size_t i = (size_t)y * s.w + x;
                    const float mi = (float)s.mask[i] * K.inv255;
                    const float mw = k == 0 ? mi : 1.0f - mi;
                    const uint8_t* p = &ldr[3 * i];
                    const int mx = std::max((int)p[2], std::max((int)p[1], (int)p[0]));
                    float ww = wmap2[2 * i] * mw;
                    if (mx == 255) ww = ww * K.clip_w;
                    Wt = Wt + ww;
                    S = S + ww * (float)mx;
                }
        }
    }
    if (Wt <= 1.0f) Wt = 1.0f;
    float r = S / Wt;
    if (purpose == 0) r = std::sqrt(r);
    if (purpose != 0) return r;
    float T = flip ? K.c255 - r : r;
    float lb = log_brightness < 0.0f ? log_brightness : 0.0f;          // fmin(lb, 0)
    if (std::isnan(log_brightness)) lb = log_brightness;
    float add = lb * (float)(-K.lb_table[which]);
    if (which == 1) {
        float c = resid * K.resid_scale;
        if (c > 1.0f) c = 1.0f;
        if (c < 0.0f) c = 0.0f;
        add = add + ((c + c) + -1.0f) * K.resid_amp;
    }
    T = T + add;
    if (T > K.c255) T = K.c255;
    if (T < 0.0f) T = 0.0f;
    return T;
}

float avg_ldr_value_to_tet(const Lib& lib, float target, float log_brightness, float resid, int which,
                           const SplitHdr& s, const float* wmap2, const float range[2], const float saturation[2],
                           bool fine, bool s0_flag, int* n_evals) {
    const LdrConsts* Kp = ldr_consts(lib);
    if (!Kp) return NAN;
    const LdrConsts& K = *Kp;
    const float tol = fine ? K.tol[1] : K.tol[0];
    int iters = fine ? K.iters[1] : K.iters[0];
    const float t = K.target_cap <= target ? K.target_cap : target;
    int ne = 0;
    auto F = [&](float tet) {
        ++ne;
        return tet_to_avg_ldr_value(lib, tet, log_brightness, resid, s, 0, which, wmap2, saturation, s0_flag);
    };
    // no cached previous result (static cache empty in a fresh process): evaluate both ends of the range
    float xlo = range[0], xhi = range[1];
    float flo = F(xlo);
    float fhi = F(xhi);
    float result = xlo;
    if (flo <= t) {
        if (fhi < t) {
            result = xhi;
        } else {
            float llo = m_logf(xlo);
            float lhi = m_logf(xhi);
            float a = (t - flo) / (fhi - flo);
            float lx = a * lhi + (1.0f - a) * llo;
            float x = m_expf(lx);
            do {
                const float f = F(x);
                if (std::fabs(f - t) < tol) break;
                const bool below = f <= t;
                if (below) flo = f; else fhi = f;
                a = (t - flo) / (fhi - flo);
                if (below) llo = lx; else lhi = lx;
                lx = a * lhi + (1.0f - a) * llo;
                if (below) xlo = x; else xhi = x;
                x = m_expf(lx);
            } while (--iters != 0);
            result = x;
        }
    }
    if (n_evals) *n_evals = ne;
    return result;
}

// ------------------------------------------------------------------------------------------------------------
void dark_scores(const Lib& lib, float tet, const SplitHdr& s, const float* wmap2, const float saturation[2],
                 float* unweighted, float* weighted) {
    const LdrConsts* Kp = ldr_consts(lib);
    if (!Kp) { *unweighted = *weighted = NAN; return; }
    const LdrConsts& K = *Kp;
    static std::once_flag once;
    static uint8_t lut[256];
    std::call_once(once, [&] { dark_lut(K, lut); });
    float s13 = 0.0f, s12 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    std::vector<uint8_t> ldr;
    for (int k = 0; k < 2; ++k) {
        render(lib, tet, s, k, saturation, &ldr);
        for (int y = 0; y < s.h; ++y)
            for (int x = 0; x < s.w; ++x) {
                const size_t i = (size_t)y * s.w + x;
                const float mi = (float)s.mask[i] * K.ds_inv255;
                const float mw = k == 0 ? mi : 1.0f - mi;
                const uint8_t* p = &ldr[3 * i];
                int m = p[0] < p[1] ? p[1] : p[0];
                m = m < p[2] ? p[2] : m;
                const float wt = wmap2[2 * i] * mw;
                s13 = s13 + mw;
                s12 = s12 + wt;
                const float l = (float)lut[m];
                s10 = s10 + mw * l;
                s11 = s11 + wt * l;
            }
    }
    float a = s10 / (fmaxnm(s13, 1.0f) * K.ds_255);
    float b = s11 / (fmaxnm(s12, 1.0f) * K.ds_255);
    auto clamp01 = [](float v) {
        float r = v <= 1.0f ? v : 1.0f;
        return 0.0f <= v ? r : 0.0f;
    };
    *unweighted = clamp01(a);
    *weighted = clamp01(b);
}

}  // namespace ae
}  // namespace f84
