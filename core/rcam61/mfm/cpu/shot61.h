// shot61.h - RCam 6.1 MFM per-shot setup: mean signal level, SNR, tile layout / rects, the SNR tuning curves, per-frame
// gains, the denoiser's YUV noise model, every pass parameter, the noise-estimates LUT (Monte Carlo) and the unblocker.
// Tuning numbers: tuning61.h. Everything works on the engine's RAW10 view of the frames (the reference merges 10-bit
// mosaics: v10 = min((v + half) >> shift, 1023), shift = bits of the white level - 10; black levels likewise).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "../gpu/mfm61_passes.h"
#include "tuning61.h"
#include "unblocker61.h"

namespace mfm61 {

inline float t61(uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return f; }

// one merged frame's metadata on the engine's view (black levels per view CFA site, row-major 2x2, RAW10 units)
struct Frame61 {
    float black10[4] = {0, 0, 0, 0};
    float black_q[4] = {0, 0, 0, 0};   // black / 2^shift (unrounded; the unblocker's frame metadata)
    double exp_s = 0;
    int iso = 0;
    double neutral[3] = {1, 1, 1};
    double noise_s = 0, noise_o = 0;
};

struct Layout61 { int tw, th, tile, stride, ox, oy; };

// mean signal level of the RAW10 view (reference algorithm: 8-row strided histogram of one green phase over the
// central 6/8 x 6/8)
inline float mean_signal_level61(const uint16_t *raw, int W, int H, int bayer, const float black[4], int white) {
    const int x0 = 0, w = W, y0 = 0, h = H;
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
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
            if (v < 0x800) hist[v]++;
        }
    }
    const int n = tasks * (cols >> 1);
    if (n <= 0) return 0.0f;
    long long s = 0;
    for (int b = 0; b < 0x800; ++b) s += hist[b] * (long long)b;
    const double m = (double)s / (double)n;
    double r = (m - (double)blk) / (double)((float)white - blk);
    if (r < 0.0) r = 0.0;
    return (float)r;
}

// SNR: green-site mean of the frame's per-channel noise model
inline float estimate_snr61(float msl, const float S[4], const float O[4], int bayer) {
    int a = 1, b = 2;
    if (bayer == 3 || bayer == 4) { a = 0; b = 3; }
    const float scale = (S[a] + S[b]) * 0.5f, offset = (O[a] + O[b]) * 0.5f;
    const float var = offset + scale * msl;
    return msl / std::sqrt(var);
}

// the merge's tile layout over the GW x GH guide
inline Layout61 make_tile_layout61(int gw, int gh, int tile, int stride) {
    auto half_floor = [](int v) { return (v < 0 ? v + 1 : v) >> 1; };
    auto div0 = [](int a, int b) { return b ? a / b : 0; };
    Layout61 t{0, 0, tile, stride, 0, 0};
    const int ovl = stride - tile;
    const int pad = tile - ((ovl == 0 || stride < tile) ? 1 : 0);
    t.tw = std::max(1, div0(gw + pad + 3, stride));
    t.th = std::max(1, div0(gh + pad + 1, stride));
    {
        const int dx = gw + ovl - t.tw * stride, dy = gh + ovl - t.th * stride;
        const int bx = dx > -2 ? 2 : -2, by = dy > -2 ? 1 : -1;
        int ux = bx + half_floor(dx), uy = by + half_floor(dy);
        ux = (ux < 0 ? ux + 3 : ux) & ~3;
        uy = (uy < 0 ? uy + 1 : uy) & ~1;
        t.ox = ux;
        t.oy = uy;
    }
    if (t.th & 1) {
        t.th += 1;
        t.ox = half_floor(gw + ovl - t.tw * stride);
        t.oy = half_floor(gh + ovl - t.th * stride);
        const int sx = t.ox < 0 ? -1 : 1, sy = t.oy < 0 ? -1 : 1;
        t.ox = div0(t.ox + half_floor(sx * 4), 4) * 4;
        t.oy = div0(t.oy + half_floor(sy * 2), 2) * 2;
    }
    return t;
}

// piecewise-linear tuning curve: clamp, upper bound, y1 t + y0 (1 - t) (unfused)
struct Curve61 { std::vector<std::pair<float, float>> p; };
inline float curve_at61(const Curve61 &c, float x) {
    if (c.p.empty()) return 0.0f;
    if (x <= c.p.front().first) return c.p.front().second;
    if (c.p.back().first <= x) return c.p.back().second;
    size_t i = 0;
    while (i < c.p.size() && !(c.p[i].first > x)) ++i;
    const float x0 = c.p[i - 1].first, y0 = c.p[i - 1].second, x1 = c.p[i].first, y1 = c.p[i].second;
    const float t = (x - x0) / (x1 - x0);
    return y1 * t + y0 * (1.0f - t);
}
inline Curve61 curve_tab61(const uint32_t *xy, int npts, std::vector<std::pair<float, float>> extra = {}) {
    Curve61 c;
    for (int i = 0; i < npts; ++i) c.p.push_back({t61(xy[2 * i]), t61(xy[2 * i + 1])});
    for (auto &e : extra) c.p.push_back(e);
    std::sort(c.p.begin(), c.p.end(), [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    return c;
}
// a single point packed into 64 bits (x in the low word, y in the high word)
inline Curve61 curve_imm61(uint64_t packed) {
    return Curve61{{{t61((uint32_t)packed), t61((uint32_t)(packed >> 32))}}};
}

struct Shot61 {
    int N = 0, W = 0, H = 0, GW = 0, GH = 0, WB = 0, bayer = 2, S = 1;
    bool rggb = false;
    float msl = 0, snr = 0;
    Layout61 lay{};
    int ox = 0, oy = 0, TW = 0, TH = 0;   // rect A inside rect B (raw px) and rect B's size (1x)
    float p[24] = {0};                    // merge parameters (cov / rejection / kernel blurring)
    float dn[5] = {0};                    // denoise: dilation base, denoising factor, outlier sigma, luma revert, grain
    float wb[3] = {1, 1, 1};              // f32(1 / neutral) of the base frame
    float S4[4] = {0, 0, 0, 0}, O4[4] = {0, 0, 0, 0};
    std::vector<std::array<float, 4>> gains, blt;
    float yuv[4] = {0};
    bool centred = false;                 // Centred Flow Lookup (fso61): the nearest tile centre
    bool rigid = false;                   // Rigid Flow (rg61): every tile also carries a rotation
};

inline float x_exposure61(const Frame61 &f, int min_iso) {
    return ((float)(f.exp_s * 1000.0) * (float)((double)f.iso / (double)min_iso)) * 1.0f;
}

// base_v10: the base frame's RAW10 view (W x H); fr: merged frames (fr[0] = base); bayer: 1 RGGB 2 BGGR 3 GRBG 4 GBRG
// of the view; S: output scale
inline Shot61 setup_shot61(const std::vector<Frame61> &fr, const uint16_t *base_v10, int W, int H, int bayer, int S, int tile = 16) {
    Shot61 s;
    s.N = (int)fr.size();
    s.W = W; s.H = H; s.GW = W / 2; s.GH = H / 2; s.WB = W / 4 * 5; s.bayer = bayer; s.S = S;
    s.rggb = bayer == 1;
    const int white10 = 1023;
    s.msl = mean_signal_level61(base_v10, W, H, bayer, fr[0].black10, white10);
    for (int c = 0; c < 4; ++c) { s.S4[c] = (float)fr[0].noise_s; s.O4[c] = (float)fr[0].noise_o; }
    s.snr = estimate_snr61(s.msl, s.S4, s.O4, bayer);
    s.lay = make_tile_layout61(s.GW, s.GH, tile, tile / 2);
    const Layout61 &L = s.lay;
    s.ox = -2 * L.ox;
    s.oy = -2 * L.oy;
    s.TW = 2 * (L.tile - L.stride + L.stride * L.tw);
    s.TH = 2 * (L.tile - L.stride + L.stride * L.th);
    using namespace rcam61t;
    for (int i = 0; i < 20; ++i) s.p[i] = t61(kParamDefaults[i]);
    const Curve61 c0 = curve_tab61(kCurve0, 2), c3 = curve_tab61(kCurve3, 2, {{30.0f, 3.0f}}), c6 = curve_tab61(kCurve6, 4),
                  c9 = curve_tab61(kCurve9, 4), c12 = curve_imm61(0x4080000041800000ull), c15 = curve_imm61(0x400ccccd41800000ull),
                  c18 = curve_imm61(0x3d80000041800000ull), c21 = curve_imm61(0x4100000041800000ull),
                  c24 = curve_imm61(0x3ecccccd41800000ull), c27 = curve_tab61(kCurve27, 2, {{15.0f, 0.8f}});
    s.p[0] = curve_at61(c0, s.snr); s.p[4] = curve_at61(c12, s.snr); s.p[5] = curve_at61(c15, s.snr);
    s.p[1] = curve_at61(c3, s.snr); s.p[2] = curve_at61(c6, s.snr); s.p[3] = curve_at61(c9, s.snr);
    for (int i = 0; i < 4; ++i) s.dn[i] = t61(kDenoiseDefaults[i]);
    s.dn[1] = curve_at61(c18, s.snr); s.dn[2] = curve_at61(c21, s.snr); s.dn[3] = curve_at61(c24, s.snr); s.dn[4] = curve_at61(c27, s.snr);
    // gains: ((X_base * wb_c) / X_k) / (white - black), X = exposure_ms * (iso / min_iso)
    for (int c = 0; c < 3; ++c) s.wb[c] = (float)(1.0 / fr[0].neutral[c]);
    int min_iso = fr[0].iso;
    for (const Frame61 &f : fr) min_iso = std::min(min_iso, f.iso);
    const float wb4[4] = {s.wb[0], s.wb[1], s.wb[1], s.wb[2]};
    int site[4];   // view CFA site (row-major) of R, Gr, Gb, B
    switch (bayer) {
    case 2: site[0] = 3; site[1] = 2; site[2] = 1; site[3] = 0; break;
    case 3: site[0] = 1; site[1] = 0; site[2] = 3; site[3] = 2; break;
    case 4: site[0] = 2; site[1] = 3; site[2] = 0; site[3] = 1; break;
    default: site[0] = 0; site[1] = 1; site[2] = 2; site[3] = 3; break;
    }
    const float whitef = (float)white10;
    s.gains.resize(s.N);
    s.blt.resize(s.N);
    for (int k = 0; k < s.N; ++k)
        for (int c = 0; c < 4; ++c) {
            const float bl = fr[k].black10[site[c]];
            const float g = (x_exposure61(fr[0], min_iso) * wb4[c]) / x_exposure61(fr[k], min_iso);
            s.gains[k][c] = g / (whitef - bl);
            s.blt[k][c] = -(g * bl) / (whitef - bl);
        }
    // denoiser YUV noise model: per-channel shot / read noise through the YUV transform
    {
        const float k[3] = {t61(kYuvK[0]), t61(kYuvK[1]), t61(kYuvK[2])};
        float t[3], sh[3];
        for (int c = 0; c < 3; ++c) { t[c] = s.wb[c] * k[c]; t[c] = t[c] * t[c]; sh[c] = t[c] * s.S4[1]; }
        const float M[3][3] = {{t61(kYuvM0[0]), t61(kYuvM1[0]), t61(kYuvM2[0])},
                               {t61(kYuvM3[0]), t61(kYuvM4[0]), t61(kYuvM5[0])},
                               {0.0f, t61(kYuvM7[0]), -1.0f}};
        for (int r = 0; r < 3; ++r) {
            const float a0 = (M[r][0] / s.wb[0]) * sh[0], a1 = (M[r][1] / s.wb[1]) * sh[1], a2 = (M[r][2] / s.wb[2]) * sh[2];
            s.yuv[r] = ((a0 + 0.0f) + a1) + a2;
        }
        s.yuv[3] = ((t[0] * s.O4[1] + 0.0f) + t[1] * s.O4[1]) + t[2] * s.O4[1];
    }
    return s;
}

// ------------------------------------------------------------------ pass parameters
inline void set4(float *d, float a, float b, float c, float e) { d[0] = a; d[1] = b; d[2] = c; d[3] = e; }
inline void nsb61(float *d) { set4(d, (10.0f + -1.0f) / 10.0f, (2.0f + -1.0f) / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f); }
inline void fpbis61(const Shot61 &s, float *d) { set4(d, (float)s.WB, (float)s.H, (1.0f / (float)s.W) * 0.8f, 1.0f / (float)s.H); }
// flow_scale_offset; (gx, gy): the frame's tile-grid offset in guide px (0 = the reference). The aligner measures flow
// texel i over guide x in [stride i - gx, ...) (align61.h align_frame), so the lookup moves by + gx with it: the
// reference's own lookup relative to its tile windows, for every offset.
// Every lookup is texel floor((tc x fso.x + fso.z) x tw) (y: fso.y, fso.w, th), tc the normalised guide-grid coordinate
// (guide px g + 0.5 = tc x GW, the same tc for the guide-grid and output-grid passes at any scale / crop zoom). Texel i
// is measured over guide x in [stride i + ox - gx, + tile): centre stride i + tile / 2 + ox - gx. The reference's
// lookup (scale GW / (stride (tw + 1))) drifts against those centres, up to +-4 guide px toward the frame edges.
// Shot61::centred (Settings "Centred Flow Lookup"): the texel whose centre is nearest, round((tc GW - ox + gx -
// tile / 2) / stride) = floor((tc GW + gx - ox - tile / 2 + stride / 2) / stride), i.e. fso.x = GW / (stride tw), fso.z =
// (gx - ox - tile / 2 + stride / 2) / (stride tw); the same formula so every lookup (rejection, 6.1 merge, Wronski
// merge, the engine's band windows) moves with it.
inline void fso61(const Shot61 &s, int gx, int gy, float *d) {
    const float GW = (float)s.GW, GH = (float)s.GH;
    const Layout61 &L = s.lay;
    if (s.centred) {
        const double sx = (double)L.stride * L.tw, sy = (double)L.stride * L.th;
        set4(d, (float)(s.GW / sx), (float)(s.GH / sy), (float)((gx - L.ox - L.tile / 2 + L.stride / 2) / sx),
             (float)((gy - L.oy - L.tile / 2 + L.stride / 2) / sy));
        return;
    }
    set4(d, GW / (float)(L.stride * (L.tw + 1)), GH / (float)(L.stride * (L.th + 1)), (float)(-(L.ox - gx)) * (1.0f / GW),
         (float)(-(L.oy - gy)) * (1.0f / GH));
}

// Rigid Flow: {tile stride, centre of tile 0 x, y (guide px, pixel g covering [g, g + 1)), 0}; stride 0 = translation
inline void rg61(const Shot61 &s, int gx, int gy, float *d) {
    const Layout61 &L = s.lay;
    set4(d, s.rigid ? (float)L.stride : 0.0f, (float)L.tile * 0.5f + (float)(L.ox - gx), (float)L.tile * 0.5f + (float)(L.oy - gy),
         0.0f);
}

// fragment texture coordinate of pixel centre x on an axis of n pixels, as the reference GPU interpolates it (per 2x2
// quad, truncating fp32: the measured rule of the PC reference GPU)
inline float rtz61(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
inline float frag_tc61(int x, int n) {
    const double a = (double)rtz61(1.0 / (2.0 * (double)n));
    float i = rtz61(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz61((double)i + a);
    return i * 2.0f;
}

// mode 0: guide only (base frame, first pass), 1: guide + covariance, 2: covariance only (base frame, last pass)
inline Sb61GuideP guide_params61(const Shot61 &s, int k, int mode) {
    Sb61GuideP g;
    std::memset(&g, 0, sizeof g);
    g.W = s.W; g.H = s.H; g.WB = s.WB; g.GW = s.GW; g.GH = s.GH; g.mode = mode; g.rggb = s.rggb ? 1 : 0;
    const float W = (float)s.W, H = (float)s.H;
    set4(g.ts, W, H, 1.0f / W, 1.0f / H);
    for (int c = 0; c < 4; ++c) { g.gains[c] = s.gains[k][c]; g.blt[c] = s.blt[k][c]; }
    fpbis61(s, g.fpbis);
    nsb61(g.nsb);
    const float *p = s.p;
    set4(g.cov1, 1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]);
    set4(g.cov2, 1.0f / (p[0] * p[1]), 1.0f / p[3], 0.0f, 0.0f);
    g.gcp0 = mode == 2 ? 0.0f : p[10];
    return g;
}
inline Sb61RejectP reject_params61(const Shot61 &s, int gx, int gy, int uw, int uh) {
    Sb61RejectP r;
    std::memset(&r, 0, sizeof r);
    r.GW = s.GW; r.GH = s.GH; r.tw = s.lay.tw; r.th = s.lay.th; r.uw = uw; r.uh = uh;
    const float GW = (float)s.GW, GH = (float)s.GH;
    const float ref = t61(rcam61t::kRefWidth[0]) / GW;   // reference width / guide width
    fso61(s, gx, gy, r.fso);
    rg61(s, gx, gy, r.rg);
    r.unb_scale[0] = 1.0f; r.unb_scale[1] = 1.0f;
    r.unb_thr = ref * t61(rcam61t::kUnbReduce[0]);
    nsb61(r.nsb);
    r.boost = s.p[11];
    r.boost_thr = s.p[12];
    r.motion_thr = ref * s.p[13];
    set4(r.rp, s.p[8] * s.p[8], s.p[9], 0.0f, 0.0f);
    set4(r.ts, GW, GH, 1.0f / GW, 1.0f / GH);
    return r;
}
inline Sb61DilateP dilate_params61(const Shot61 &s) {
    Sb61DilateP d;
    d.GW = s.GW; d.GH = s.GH;
    const float GW = (float)s.GW, GH = (float)s.GH;
    set4(d.ts, GW, GH, 1.0f / GW, 1.0f / GH);
    return d;
}
inline Sb61AccumP accum_params61(const Shot61 &s) {
    Sb61AccumP a;
    a.GW = s.GW; a.GH = s.GH; a.aws = 25.0f;
    return a;
}
// frame k (base: k = 0 with base = true); the band fields (y0, rows, r0, rows_buf) are set by the engine
inline Sb61MergeP merge_params61(const Shot61 &s, int k, bool base, int gx, int gy) {
    Sb61MergeP m;
    std::memset(&m, 0, sizeof m);
    m.W = s.W; m.H = s.H; m.WB = s.WB; m.GW = s.GW; m.GH = s.GH; m.tw = s.lay.tw; m.th = s.lay.th;
    m.rggb = s.rggb ? 1 : 0; m.base = base ? 1 : 0;
    m.TWs = s.TW * s.S; m.THs = s.TH * s.S; m.VX = s.ox * s.S; m.VY = s.oy * s.S; m.VW = s.W * s.S; m.VH = s.H * s.S;
    const float W = (float)s.W, H = (float)s.H;
    set4(m.ts, W, H, 1.0f / W, 1.0f / H);
    fso61(s, gx, gy, m.fso);
    rg61(s, gx, gy, m.rg);
    for (int c = 0; c < 4; ++c) { m.gains[c] = s.gains[k][c]; m.blt[c] = s.blt[k][c]; }
    const float bx = 1.5f / W, by = 1.5f / H;
    set4(m.fbp, bx, by, 1.0f - bx, 1.0f - by);
    fpbis61(s, m.fpbis);
    set4(m.kbp, s.p[6], s.p[7], 0.0f, 0.0f);
    const float TWf = (float)m.TWs, THf = (float)m.THs;
    m.ito[0] = (float)m.VX / TWf; m.ito[1] = (float)m.VY / THf;
    m.its[0] = (float)m.VW / TWf; m.its[1] = (float)m.VH / THf;
    m.aws = 25.0f;
    return m;
}
// pass 0 / 1: denoise, pass 2: final
inline Sb61DenoiseP denoise_params61(const Shot61 &s, int pass) {
    Sb61DenoiseP d;
    std::memset(&d, 0, sizeof d);
    d.TWs = s.TW * s.S; d.THs = s.TH * s.S; d.VX = s.ox * s.S; d.VY = s.oy * s.S; d.VW = s.W * s.S; d.VH = s.H * s.S;
    d.GW = s.GW; d.GH = s.GH;
    d.final_out = pass == 2 ? 1 : 0;
    const float fW = (float)d.TWs, fH = (float)d.THs;
    float dx = ((float)s.S * s.dn[0]) / fW, dy = ((float)s.S * s.dn[0]) / fH;
    for (int i = 0; i < pass; ++i) { dx = dx + dx; dy = dy + dy; }
    set4(d.ts, fW, fH, 1.0f / fW, 1.0f / fH);
    set4(d.dil, dx, dy, (float)pass, 0.0f);
    for (int c = 0; c < 4; ++c) d.ynm[c] = s.yuv[c];
    d.denoise = s.dn[1];
    d.grain = s.dn[4];
    d.osm = 1.0f / s.dn[2];
    d.lrf = s.dn[3];
    d.ito[0] = (float)d.VX / fW; d.ito[1] = (float)d.VY / fH;
    d.its[0] = (float)d.VW / fW; d.its[1] = (float)d.VH / fH;
    set4(d.fb, ((float)d.VX + 1.5f) / fW, ((float)d.VY + 1.5f) / fH, ((float)(d.VX + d.VW) + -1.5f) / fW,
         ((float)(d.VY + d.VH) + -1.5f) / fH);
    d.wts = 25.0f;
    d.wtb = 1.0f;
    d.black = t61(rcam61t::kBlackOut[0]);
    d.white = t61(rcam61t::kWhiteOut[0]);
    return d;
}

// ------------------------------------------------------------------ noise estimates LUT (10 x 2 RGBA32F)
// Monte Carlo per column i (s = i / 9): mt19937 seeded 0, one normal distribution (polar method, spare kept) per
// channel, 4096 iterations x 9 taps (3x3 binomial weights).
struct Polar61 {
    float mean = 0, sd = 1, spare = 0;
    bool have = false;
    float operator()(std::mt19937 &g, float k32) {
        float r;
        if (have) { have = false; r = spare; }
        else {
            float x, y, q;
            for (;;) {
                const float u = (float)g() * k32;
                x = (u + u) + -1.0f;
                const float v = (float)g() * k32;
                y = (v + v) + -1.0f;
                q = x * x + y * y;
                if (q > 1.0f || q == 0.0f) continue;
                break;
            }
            const float f = std::sqrt(((float)std::log((double)q) * -2.0f) / q);
            spare = y * f;
            have = true;
            r = x * f;
        }
        return r * sd + mean;
    }
};
inline void noise_mc61(float s, const float O[4], const float S[4], const float g[4], float o[6]) {
    const float k32 = t61(rcam61t::kU32ToUnit[0]);
    float w[9];
    for (int i = 0; i < 8; ++i) w[i] = t61(rcam61t::kBinom9[i]);
    w[8] = 0.0625f;
    std::mt19937 gen(0);
    const float ss = s * s;
    Polar61 N[4];
    for (int c = 0; c < 4; ++c) { N[c].mean = ss / g[c]; N[c].sd = std::sqrt(O[c] + N[c].mean * S[c]); }
    double a_mean2 = 0, a_d = 0, a_var = 0, a_b = 0, a_e = 0, a_t = 0;
    float prev = s;
    for (int it = 0; it < 4096; ++it) {
        double m1 = 0, mw = 0, m2 = 0, t2 = 0, t4 = 0, st = 0;
        for (int t = 0; t < 9; ++t) {
            float v[4];
            for (int c = 0; c < 4; ++c) {
                const float z = N[c](gen, k32) * g[c];
                v[c] = std::sqrt(std::fmax(z, 0.0f));
            }
            const float a = v[0], b = v[1], c = v[2], d = v[3], wt = w[t];
            const float mean = (((a + b) + c) + d) * 0.25f;
            const float sq = (((a * a + b * b) + c * c) + d * d) * 0.25f;
            const float e4 = wt * ((((b - a) + c) - d) * 0.25f);
            const float e2 = wt * (a * 0.5f - d * 0.25f);
            const float e3 = wt * mean;
            const float bc = b - c;
            const float e6 = (bc * bc) * wt;
            const float dm = mean - prev;
            const float e5 = dm * dm;
            prev = mean;
            m1 += (double)mean; mw += (double)e3; m2 += (double)sq; t2 += (double)e2; a_e += (double)e6; t4 += (double)e4;
            st += (double)e5;
        }
        a_b += t2 * t2;
        const double mm = m1 / 9.0, var = m2 / 9.0 - mm * mm;
        const double dmw = mw - (double)s;
        a_mean2 += dmw * dmw;
        a_d += t4 * t4;
        a_t += st / 9.0;
        a_var += std::fmax(var, 0.0);
    }
    const double k = 0.000244140625;
    o[0] = (float)(a_mean2 * k); o[1] = (float)(a_d * k);
    o[2] = (float)(a_b * k);
    o[3] = (float)std::sqrt(a_e * k);
    o[4] = (float)(a_t * k); o[5] = (float)(a_var * k);
}
// the LUT of the base frame fr[0] (10 columns, computed in parallel by the caller if it wants: column i only)
inline void noise_lut_column61(const std::vector<Frame61> &fr, int bayer, int i, float *lut /* 80 floats */) {
    const Frame61 &b = fr[0];
    int min_iso = b.iso;
    for (const Frame61 &f : fr) min_iso = std::min(min_iso, f.iso);
    const float F = x_exposure61(b, min_iso);
    const float wb4[4] = {(float)(1.0 / b.neutral[0]), (float)(1.0 / b.neutral[1]), (float)(1.0 / b.neutral[1]), (float)(1.0 / b.neutral[2])};
    float g[4];
    for (int c = 0; c < 4; ++c) g[c] = (F * wb4[c]) / F;
    float p9[8];
    for (int c = 0; c < 4; ++c) { p9[2 * c] = (float)b.noise_s; p9[2 * c + 1] = (float)b.noise_o; }
    int ord[4];
    switch (bayer) {
    case 4: ord[0] = 2; ord[1] = 3; ord[2] = 0; ord[3] = 1; break;
    case 3: ord[0] = 1; ord[1] = 0; ord[2] = 3; ord[3] = 2; break;
    case 2: ord[0] = 3; ord[1] = 2; ord[2] = 1; ord[3] = 0; break;
    default: ord[0] = 0; ord[1] = 1; ord[2] = 2; ord[3] = 3; break;
    }
    float S[4], O[4];
    for (int c = 0; c < 4; ++c) { S[c] = p9[2 * ord[c]]; O[c] = p9[2 * ord[c] + 1]; }
    float o[6];
    noise_mc61((float)i / (float)(10 - 1), O, S, g, o);
    float *r0 = &lut[(size_t)i * 4], *r1 = &lut[(size_t)(10 + i) * 4];
    r0[0] = o[0]; r0[1] = o[1]; r0[2] = o[2]; r0[3] = std::sqrt(o[5] + o[0]);
    r1[0] = o[3]; r1[1] = o[4]; r1[2] = 0; r1[3] = 0;
}

// unblocker of the base frame over the view: W/8 x H/8 u8
inline std::vector<uint8_t> unblocker_shot61(const Frame61 &b, const uint16_t *v10, int W, int H, int bayer, int &OW, int &OH) {
    ra61u::Unb61 p;
    p.green_on_even = bayer == 3 || bayer == 4;
    p.scale = t61(rcam61t::kUnbScale[0]); p.offset = t61(rcam61t::kUnbOffset[0]);
    p.K = t61(rcam61t::kUnbK[0]); p.k255 = t61(rcam61t::kUnb255[0]);
    const float *bl = b.black_q;
    const float g1 = p.green_on_even ? bl[0] : bl[1], g2 = p.green_on_even ? bl[3] : bl[2];
    const float S = (float)b.noise_s, O = (float)b.noise_o;
    const float bsum8 = (g2 + g1) * 8.0f;
    const float rng = (float)(1023 << 4) - bsum8;
    p.nscale = rng * ((S + S) * 0.5f);
    p.noff = rng * (rng * ((O + O) * 0.5f));
    p.black16 = bsum8;
    std::vector<uint8_t> out;
    ra61u::unblocker61f(v10, W, H, p, out, OW, OH);
    return out;
}

}  // namespace mfm61
