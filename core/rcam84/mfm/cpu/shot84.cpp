// COPIED from C:/Users/valen/rcam84_repro/mfm/src/shot84.cpp (the reference program mfm84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/rcam84/mfm/README.md "Changes to the copied files".
// shot84.cpp - see shot84.h.  Every value is re-derived from the burst; Google's tuning data is read from
// libgcastartup.so at run time (lib84.h).
#include "shot84.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "rcam84_align.h"
#include "lib84.h"
#include "mopt84.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm84 {

void mode_crop84(int SW, int SH, double zoom, int &cx0, int &cy0, int &cw, int &ch) {
    // centred crop, size round(S / zoom / 4) * 4 (round half to even), origin on the 2x2 Bayer grid
    cw = (int)std::nearbyint((double)SW / zoom / 4.0) * 4;
    ch = (int)std::nearbyint((double)SH / zoom / 4.0) * 4;
    cx0 = (SW - cw) / 4 * 2;
    cy0 = (SH - ch) / 4 * 2;
}

int bayer_enum(const RawFrame &f) {
    const int a = f.cfa[0][0], b = f.cfa[0][1];
    if (a == 0) return 1;            // R G / G B
    if (a == 2) return 2;            // B G / G R
    return b == 0 ? 3 : 4;           // G R / B G   or   G B / R G
}

float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white) {
    (void)H;
    const int x0 = rect[0], w = rect[1] - rect[0], y0 = rect[2], h = rect[3] - rect[2];
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
    const int phase = (bayer == 1 || bayer == 2) ? 1 : 0;   // column of the sampled green on even rows
    const float blk = black[phase];
    int shift = 0;   // histogram compression of values >= 1024 so that 2048 bins reach the white level
    if (white > 0x3ff && (unsigned)(white - 1) > 0x7feu) {
        int t = (white - 0x400 >= 0 ? white - 0x400 : white - 1) >> 10;
        do { t >>= 1; ++shift; } while (t != 0);
    }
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
    // 8.4: the mean is taken in the sqrt domain over the bin values (bins >= 1024 stand for the centre of their
    // 2^shift-wide range): float sqrt(max(v - black, 0)) * float(count), summed in double over the 2048 bins, then
    // mean^2 / (white - black) in double, rounded to float
    const int n = tasks * (cols >> 1);
    const int half = (1 << shift) >> 1;
    double acc = 0.0;
    for (int b = 0; b < 0x800; ++b) {
        const int val = b > 0x3ff ? half + 0x400 + ((b - 0x400) << shift) : b;
        float d = (float)val - blk;
        d = std::fmax(d, 0.0f);
        acc += (double)(std::sqrt(d) * (float)hist[b]);
    }
    double m = acc / (double)n;
    m = m * m;
    return (float)(m / (double)((float)white - blk));
}

float estimate_snr(float msl, float scale_g, float offset_g) {
    const float var = offset_g + scale_g * msl;
    return msl / std::sqrt(var);
}

float curve_lookup(const std::vector<std::pair<float, float>> &c, float x) {
    if (c.empty()) return 0.0f;
    size_t ub = 0;
    while (ub < c.size() && !(c[ub].first > x)) ++ub;      // upper_bound
    if (ub == c.size()) return c.back().second;
    if (ub == 0) return c.front().second;
    const float x0 = c[ub - 1].first, y0 = c[ub - 1].second, x1 = c[ub].first, y1 = c[ub].second;
    const float t = (x - x0) / (x1 - x0);
    return y1 * t + y0 * (1.0f - t);
}

namespace {
inline int half_floor(int v) { return (v < 0 ? v + 1 : v) >> 1; }
inline int div0(int a, int b) { return b ? a / b : 0; }
void centre_offsets(TileLayout &t, int gw, int gh) {
    const int ovl = t.stride - t.tile;
    t.ox = half_floor(gw + ovl - t.tw * t.stride);
    t.oy = half_floor(gh + ovl - t.th * t.stride);
}
void align_offsets(TileLayout &t, int ax, int ay) {
    const int sx = t.ox < 0 ? -1 : 1, sy = t.oy < 0 ? -1 : 1;
    t.ox = div0(t.ox + half_floor(sx * ax), ax) * ax;
    t.oy = div0(t.oy + half_floor(sy * ay), ay) * ay;
}
std::vector<std::pair<float, float>> lib_curve(uint32_t va, int n) {
    std::vector<std::pair<float, float>> c;
    for (int i = 0; i < n; ++i) c.push_back({LIB.f32(va + 8 * i), LIB.f32(va + 8 * i + 4)});
    return c;
}
float weight_scale_for(int n) {   // accumulated_weight_scale: smallest 2^k-1 style bound of the 8-bit accumulation
    if (n < 2) return 1.0f;
    if (n < 4) return 3.0f;
    if (n < 6) return 5.0f;
    if (n < 16) return 15.0f;
    if (n < 18) return 17.0f;
    if (n < 52) return 51.0f;
    return n < 86 ? 85.0f : 255.0f;
}
}  // namespace

TileLayout make_tile_layout(int gw, int gh, int tile, int stride) {
    TileLayout t{0, 0, tile, stride, 0, 0};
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
        t.ox = ux; t.oy = uy;
    }
    if (t.th & 1) {
        t.th += 1;
        centre_offsets(t, gw, gh);
        align_offsets(t, 4, 2);
    }
    return t;
}

static int align_tile_size(float snr) {
    using namespace va84;
    struct Pt { float x; int32_t y; };
    std::vector<Pt> c = {
        {std::nextafterf(LIB.fmov_imm_f32(kTileX0Fmov), 0.0f), LIB.i32(kTileY0X1)},
        {LIB.f32(kTileY0X1 + 4), (int32_t)LIB.movz_u32(kTileY1Mov)},
        {std::nextafterf(LIB.movz_movk_f32(kTileX2Movz, kTileX2Movk), 0.0f), LIB.i32(kTileY2X3)},
        {LIB.f32(kTileY2X3 + 4), (int32_t)LIB.movz_u32(kTileY3Mov)},
    };
    std::sort(c.begin(), c.end(), [](const Pt &a, const Pt &b) { return a.x < b.x; });
    int32_t v;
    size_t ub = 0;
    while (ub < c.size() && !(c[ub].x > snr)) ++ub;
    if (ub == c.size()) v = c.back().y;
    else if (ub == 0) v = c.front().y;
    else {
        const float t = (snr - c[ub - 1].x) / (c[ub].x - c[ub - 1].x);
        v = (int32_t)std::lroundf((1.0f - t) * (float)c[ub - 1].y + t * (float)c[ub].y);
    }
    return 1 << (int)std::floor(std::log2((double)v));
}

static DrawUniforms84 U(int prog) { DrawUniforms84 d; d.prog = prog; return d; }
static void set(DrawUniforms84 &d, const char *n, std::initializer_list<float> v) {
    std::vector<double> x; for (float f : v) x.push_back((double)f); d.u[n] = x;
}

// APP CHANGE (FuzeFrame streaming merge, mfm84_stream.h): the per-frame part of setup_shot84 as two functions, so a
// frame that arrives later gets exactly the values setup_shot84 gives it. The arithmetic is the reference's, unchanged.
float shot84_exposure_product(const RawFrame &f, int min_iso) {
    const float ms = (float)(f.exp_s * 1000.0), an = (float)((double)f.iso / (double)min_iso);
    return (ms * an) * 1.0f;
}

void shot84_frame(Shot84 &s, const RawFrame &b, const RawFrame &fk, int k) {
    const float whitef = (float)s.white;
    // AwbInfo gains of the reference frame per CFA site
    float wb_site[4];
    for (int c = 0; c < 4; ++c) wb_site[s.site[c]] = s.wb[c];
    const float xr = s.X[0], xk = s.X[k];
    for (int c = 0; c < 4; ++c) {
        const float bl = fk.black[s.site[c]];
        s.gains[k][c] = ((xr * s.wb[c]) / xk) / (whitef - bl);
        s.blt[k][c] = (((s.wb[c] * -xr) / xk) * bl) / (whitef - bl);
    }
    const float g1 = (xr * s.wb[1]) / xk;
    if (1.0f <= g1) s.clip[k] = 3.4028234663852886e+38f;
    else s.clip[k] = ((g1 + (xr * s.wb[2]) / xk) * 0.5f) * ((float)(s.white - 3) / whitef);
    // reference frame's DNG noise model, scaled per site by the AWB gain (float), then by the exposure ratio
    NoiseModel84 m;
    for (int q = 0; q < 4; ++q) {
        const float g = wb_site[q];
        m.read[q] = (g * g) * site_noise_o(b, q);
        m.shot[q] = g * site_noise_s(b, q);
    }
    s.nm_ref[k] = m;
    const float r = xr / xk, rr = r * r;
    for (int q = 0; q < 4; ++q) { m.read[q] = rr * m.read[q]; m.shot[q] = m.shot[q] * r; }
    s.nm_cur[k] = m;
}

Shot84 setup_shot84(const std::vector<RawFrame> &fr, int SW, int SH, int cx0, int cy0, int bayer, const MergeOptions84 *mo,
                    int out_scale, float snr_scale) {
    Shot84 s;
    s.SW = SW; s.SH = SH; s.cx0 = cx0; s.cy0 = cy0;
    s.W = fr[0].w; s.H = fr[0].h; s.GW = s.W / 2; s.GH = s.H / 2;
    s.S = out_scale; s.OW = s.W * out_scale; s.OH = s.H * out_scale;
    s.bayer = bayer; s.white = fr[0].white; s.N = (int)fr.size();
    switch (bayer) {   // CFA site of R, G in the R row, G in the B row, B
    case 2: s.site[0] = 3; s.site[1] = 2; s.site[2] = 1; s.site[3] = 0; break;
    case 3: s.site[0] = 1; s.site[1] = 0; s.site[2] = 3; s.site[3] = 2; break;
    case 4: s.site[0] = 2; s.site[1] = 3; s.site[2] = 0; s.site[3] = 1; break;
    default: s.site[0] = 0; s.site[1] = 1; s.site[2] = 2; s.site[3] = 3; break;
    }
    const int W = s.W, H = s.H, GW = s.GW, GH = s.GH;
    // ---- mean signal level of the reference frame (whole view), SNR (green noise model, DNG pair)
    const RawFrame &b = fr[0];
    const int rect[4] = {0, W, 0, H};
    s.msl = mean_signal_level(b.px.data(), W, H, rect, bayer, b.black, b.white);
    float gS, gO;
    green_noise(b, gS, gO);   // the DNG pair, or Settings > Noise Model's green sites
    s.snr = estimate_snr(s.msl, gS, gO);
    if (snr_scale > 0.0f && snr_scale != 1.0f) s.snr *= snr_scale;   // APP option (see the header); 1 = exact
    s.snr_merged = s.snr * std::sqrt((float)s.N);
    // ---- TileLayout (MergeRaw: tile from MergeOptions' merge-tile curve at the base SNR, stride = tile / 2), rects
    s.merge_tile = mo ? merge_tile_size84(*mo, s.snr) : 16;
    s.layout = make_tile_layout(GW, GH, s.merge_tile, (s.merge_tile < 0 ? s.merge_tile + 1 : s.merge_tile) >> 1);
    const TileLayout &L = s.layout;
    s.rectA[0] = cx0; s.rectA[1] = cx0 + W; s.rectA[2] = cy0; s.rectA[3] = cy0 + H;
    const int bx0 = cx0 + 2 * L.ox, by0 = cy0 + 2 * L.oy;
    s.rectB[0] = bx0; s.rectB[1] = bx0 + 2 * (L.tile - L.stride + L.stride * L.tw);
    s.rectB[2] = by0; s.rectB[3] = by0 + 2 * (L.tile - L.stride + L.stride * L.th);
    for (int i = 0; i < 4; ++i) { s.rectA[i] *= out_scale; s.rectB[i] *= out_scale; }   // output pixels
    // ---- merge params block: tuning defaults, SNR curves over snr * sqrt(N / 12), driver A constants
    for (int k = 0; k < 7; ++k) { s.p[2 * k] = LIB.f32(va84::kDefaults[k]); s.p[2 * k + 1] = LIB.f32(va84::kDefaults[k] + 4); }
    const float x = std::sqrt((float)s.N / 12.0f) * s.snr;
    static const int pidx[6] = {0, 1, 2, 3, 4, 5};
    for (int k = 0; k < 6; ++k) s.p[pidx[k]] = curve_lookup(lib_curve(va84::kCurve[k], va84::kCurveN[k]), x);
    s.p[14] = LIB.f32(va84::kColorDiff); s.p[15] = LIB.f32(va84::kColorDiff + 4);
    s.p[16] = LIB.f32(va84::kBoostVar); s.p[17] = LIB.f32(va84::kBoostVar + 4);
    s.p[18] = LIB.movz_movk_f32(va84::kMotionMovz, va84::kMotionMovk);
    s.align_tile = align_tile_size(s.snr);
    // force_reference_color_rgb (guide uniform; merge params +0x54): driver A (0x280e100..0x280e120) sets it when the
    // base frame's EstimateSnr (Run's s0) <= 10 (mov w8, #0x41200000 at 0x280e030).  Every daylight test burst has
    // SNR > 10 (false); dark (Low Light) scenes force the RGB reference colour.  Reference fix of 2026-12-09
    // (C:/Users/valen/rcam84_repro/mfm/src/shot84.cpp), applied to this copy for the Low Light mode.
    {
        const uint32_t bits = LIB.movz_u32(0x280e030);
        float thr;
        std::memcpy(&thr, &bits, 4);
        s.force_rgb = s.snr <= thr;
    }
    s.weight_scale = weight_scale_for(s.N);
    s.unb_scale = LIB.movz_movk_f32(va84::kUnbScaleMovz, va84::kUnbScaleMovk);
    s.unb_offset = LIB.movz_movk_f32(va84::kUnbOffsetMovz, va84::kUnbOffsetMovk);
    // ---- per frame: exposure product, gains, black-times-gains, clipping point, jitter, noise models
    int min_iso = fr[0].iso;
    for (auto &f : fr) min_iso = std::min(min_iso, f.iso);
    s.wb[0] = (float)(1.0 / b.neutral[0]); s.wb[1] = s.wb[2] = (float)(1.0 / b.neutral[1]); s.wb[3] = (float)(1.0 / b.neutral[2]);
    float tx[10], ty[10];
    for (int i = 0; i < 10; ++i) { tx[i] = LIB.f32(va84::kJitterX + 4 * i); ty[i] = LIB.f32(va84::kJitterY + 4 * i); }
    const float whitef = (float)s.white;
    s.X.resize(s.N); s.gains.resize(s.N); s.blt.resize(s.N); s.clip.resize(s.N); s.jx.resize(s.N); s.jy.resize(s.N);
    s.nm_ref.resize(s.N); s.nm_cur.resize(s.N);
    (void)whitef;
    for (int k = 0; k < s.N; ++k) s.X[k] = shot84_exposure_product(fr[k], min_iso);
    for (int k = 0; k < s.N; ++k) {
        shot84_frame(s, b, fr[k], k);
        rcam84::default_grid_offset(k, s.flow_stride, tx, ty, s.jx[k], s.jy[k]);
    }
    // ---- uniforms of every draw (RCam's order), for checking against a GL trace
    const float fW = (float)W, fH = (float)H, fGW = (float)GW, fGH = (float)GH;
    const float fOW = (float)s.OW, fOH = (float)s.OH;   // merge framebuffer (= fW, fH unless out_scale 2)
    // APP CHANGE (full2x, the 7th size patch of RCam's full2x run): frame_border_padded from the input size
    const float b25[4] = {2.5f / fW, 2.5f / fH, 1.0f - 2.5f / fW, 1.0f - 2.5f / fH};
    const float b15[4] = {1.5f / fW, 1.5f / fH, 1.0f - 1.5f / fW, 1.0f - 1.5f / fH};
    const float lw = 10.0f, lh = 2.0f;
    const float *p = s.p;
    const float fsx = fGW / (float)(s.flow_stride * L.tw), fsy = fGH / (float)(s.flow_stride * L.th);
    auto extract = [&]() {
        DrawUniforms84 d = U(3);
        set(d, "tex_size", {fW, fH, 1.0f / fW, 1.0f / fH});
        return d;
    };
    auto guide = [&](int k) {
        DrawUniforms84 d = U(5);
        set(d, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b25[0], b25[1], b25[2], b25[3]});
        set(d, "green_clipping_point", {s.clip[k]});
        set(d, "noise_texture_scale_bias", {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh});
        set(d, "covariance_parameters1", {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]});
        set(d, "covariance_parameters2", {1.0f / (p[0] * p[1]), 1.0f / p[3], 0.0f, 0.0f});
        set(d, "force_reference_color_rgb", {s.force_rgb ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f});
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
        set(d, "cov_range_rg_factors", {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])});
        set(d, "cov_range_b_factor", {bb * -p[12], bb});
        return d;
    };
    auto merge = [&](int k) {
        DrawUniforms84 d = U(17);
        set(d, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH});
        set(d, "frame_info", {(float)k, 0.0f, (float)s.N, k ? 1.0f : 0.0f});
        set(d, "flow_scale_offset", {fsx, fsy, (float)s.jx[k] * (1.0f / fGW), (float)s.jy[k] * (1.0f / fGH)});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(d, "cov_range_rg", {p[8], p[9] - p[8], p[10], p[11] - p[10]});
        set(d, "cov_range_b", {p[12], p[13] - p[12]});
        return d;
    };
    const float fr2016 = 2016.0f / fGW;
    s.draws.push_back(extract());
    s.draws.push_back(guide(0));
    { DrawUniforms84 d = U(7); set(d, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH}); s.draws.push_back(d); }
    s.draws.push_back(merge(0));
    for (int k = 1; k < s.N; ++k) {
        s.draws.push_back(extract());
        s.draws.push_back(guide(k));
        DrawUniforms84 r = U(9);
        set(r, "flow_scale_offset", {fsx, fsy, (float)s.jx[k] * (1.0f / fGW), (float)s.jy[k] * (1.0f / fGH)});
        set(r, "unblocker_scale", {1.0f, 1.0f});
        set(r, "unblocker_reduction_threshold", {fr2016 * 0.0001f});
        set(r, "noise_texture_scale_bias", {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh});
        set(r, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(r, "extra_motion_robustness_boost", {p[16]});
        set(r, "motion_robustness_boost_variance_threshold", {p[17]});
        set(r, "extra_motion_robustness_motion_threshold", {fr2016 * p[18]});
        set(r, "color_difference_multiplier", {p[14], p[15], 0.0f, 0.0f});
        set(r, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH});
        s.draws.push_back(r);
        DrawUniforms84 dl = U(11); set(dl, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH}); s.draws.push_back(dl);
        DrawUniforms84 cp = U(13); set(cp, "accumulated_weight_scale", {s.weight_scale}); s.draws.push_back(cp);
        s.draws.push_back(merge(k));
    }
    { DrawUniforms84 d = U(15); set(d, "tex_size", {fOW, fOH, 1.0f / fOW, 1.0f / fOH}); s.draws.push_back(d); }
    { DrawUniforms84 d = U(19); set(d, "alpha_scale", {s.weight_scale / (float)s.N}); set(d, "alpha_bias", {1.0f / (float)s.N}); s.draws.push_back(d); }
    return s;
}

// ------------------------------------------------------------------------------------------------ noise LUT
// 8.4 CreateNoiseEstimates (0x2c9ec0c): per column x = u / 9 (sqrt domain), the variance of sqrt(max(x^2 + sd * z, 0))
// around x over 64 fixed normal samples z, sd = sqrt(read + max(x^2, 0) * shot). The samples are Box-Muller pairs
// of stratified radii u1 = (i + 0.5) / 32 and angles from a binary radical-inverse-like sequence (i = 0..31):
// z[2i] = sqrt(-2 log u1) sin(a), z[2i+1] = sqrt(-2 log u1) cos(a), a = float(double(float(q_i) * 2^-32) * 2 pi).
// logf / sincosf are evaluated as the emulator does: float(log(double)), float(sin / cos(double)).
namespace {
std::vector<float> normal_samples(int n) {
    std::vector<float> z((size_t)n, 0.0f);
    const float half_n = (float)(n >> 1);
    for (int i = 0; i < (n >> 1); ++i) {
        uint32_t q = 0, mask = 0x80000000u;
        for (uint32_t t = (uint32_t)i; t != 0; t >>= 1) {
            if (t & 1) q ^= mask;
            mask |= mask >> 1;
        }
        const float u1 = ((float)i + 0.5f) / half_n;
        const float l = (float)std::log((double)u1);
        const float r = std::sqrt(l * -2.0f);
        const float a2 = (float)q * 2.3283064365386963e-10f;
        const float ang = (float)((double)a2 * 6.283185307179586);
        const float sn = (float)std::sin((double)ang), cs = (float)std::cos((double)ang);
        z[2 * i] = r * sn;
        z[2 * i + 1] = r * cs;
    }
    return z;
}
void lut_row(const float shot[4], const float read[4], float *row) {
    const int cols = 10, samples = 64;
    static const std::vector<float> z = normal_samples(samples);
    for (int i = 0; i < cols; ++i) {
        const float x = (float)i / (float)(cols - 1), lin = x * x;
        float var[4];
        for (int c = 0; c < 4; ++c) {
            const float sd = std::sqrt(read[c] + std::fmax(lin, 0.0f) * shot[c]);
            float acc = 0.0f;
            for (int k = 0; k < samples; ++k) {
                const float v = std::sqrt(std::fmax(lin + sd * z[k], 0.0f));
                const float d = v - x;
                acc = acc + d * d;
            }
            var[c] = acc / (float)samples;
        }
        row[i * 4 + 0] = var[0];
        row[i * 4 + 1] = (var[1] + var[2]) * 0.25f;
        row[i * 4 + 2] = var[3];
        row[i * 4 + 3] = 0.f;
    }
}
}  // namespace

std::vector<float> noise_lut84(const Shot84 &s, int k) {
    std::vector<float> lut(10 * 2 * 4, 0.f);
    for (int r = 0; r < 2; ++r) {
        const NoiseModel84 &m = r == 0 ? s.nm_ref[k] : s.nm_cur[k];
        float sc[4], of[4];
        for (int c = 0; c < 4; ++c) { sc[c] = m.shot[s.site[c]]; of[c] = m.read[s.site[c]]; }   // channel order R G G B
        lut_row(sc, of, &lut[(size_t)r * 40]);
    }
    return lut;
}

}  // namespace mfm84
