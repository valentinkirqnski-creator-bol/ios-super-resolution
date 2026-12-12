// shot71.cpp - see shot71.h.  Every value is re-derived from the burst; Google's tuning data is read from
// libgcastartup.so 7.1.015 at run time (lib71.h).  Started from the 8.4 replica's shot84.cpp.
#include "shot71.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "lib71.h"

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

void mode_crop71(int SW, int SH, double zoom, int &cx0, int &cy0, int &cw, int &ch) {
    // centred crop, size round(S / zoom / 4) * 4 (round half to even), origin on the 2x2 Bayer grid (as the 8.4 tool)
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

// MeasureMeanSignalLevelNormalized (7.1: 0x18aea5c; same as 8.4.167, checked against the emulator on the test crops)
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
    int shift = 0;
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

// RCam's piecewise-linear curve evaluation (as inlined in 0x11324f4 / 0x1132930): x <= first.x -> first.y,
// x >= last.x -> last.y, else binary search for the first point with p.x > x and y1 * t + y0 * (1 - t)
float curve_lookup(const std::vector<std::pair<float, float>> &c, float x) {
    if (c.empty()) return 0.0f;
    if (c.front().first >= x) return c.front().second;
    if (c.back().first <= x) return c.back().second;
    size_t lo = 0, n = c.size();
    while (n > 0) {   // upper_bound
        const size_t h = n >> 1;
        if (c[lo + h].first > x) n = h;
        else { lo = lo + h + 1; n = n - h - 1; }
    }
    const float x0 = c[lo - 1].first, y0 = c[lo - 1].second, x1 = c[lo].first, y1 = c[lo].second;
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
float bits_f32(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
void push_pts(std::vector<std::pair<float, float>> &c, uint32_t va, int n) {
    for (int i = 0; i < n; ++i) c.push_back({LIB.f32(va + 8 * i), LIB.f32(va + 8 * i + 4)});
}
// the six render-param curves of the 7.1 MFM tuning (ctor 0x1131f64), in the point order the ctor builds them
std::vector<std::pair<float, float>> param_curve(int k) {
    using namespace va71;
    std::vector<std::pair<float, float>> c;
    switch (k) {
    case 0: push_pts(c, kP0Pts, 2); break;
    case 1: push_pts(c, kP1Pts, 2);
        c.push_back({LIB.movz_f32(kP1X2Mov), bits_f32(LIB.sub_imm_u32(kP1Y2Sub, LIB.movz_u32(kP1Y2Mov)))}); break;
    case 2: push_pts(c, kP2PtsA, 2); push_pts(c, kP2PtsB, 2);
        c.push_back({LIB.movz_f32(kP1X2Mov), LIB.movz_movk_f32(kP2Y4Movz, kP2Y4Movk)}); break;
    case 3: push_pts(c, kP3PtsA, 2); push_pts(c, kP3PtsB, 2); break;
    case 4: push_pts(c, kP4Pt, 1); break;
    default: push_pts(c, kP5Pt, 1); break;
    }
    return c;
}
// accumulated_weight_scale(N) (0x1132478): the bound of the 8-bit accumulation of N - 1 dilated masks
float weight_scale_for(int n) {
    using namespace va71;
    if (n < LIB.cmp_imm(kWsCmp[0])) return LIB.fmov_imm_f32(kWsFmov[0]);
    if (n <= LIB.cmp_imm(kWsCmp[1])) return LIB.fmov_imm_f32(kWsFmov[1]);
    if (n < LIB.cmp_imm(kWsCmp[2])) return LIB.fmov_imm_f32(kWsFmov[2]);
    if (n < LIB.cmp_imm(kWsCmp[3])) return LIB.fmov_imm_f32(kWsFmov[3]);
    if (n < LIB.cmp_imm(kWsCmp[4])) return LIB.fmov_imm_f32(kWsFmov[4]);
    if (n < LIB.cmp_imm(kWsCmp[5])) return LIB.adrp_ldr_f32(kWsAdrp, kWsLdr);
    return LIB.f32(kWsTable + 4 * (n > LIB.cmp_imm(kWsCmp[6]) ? 1 : 0));
}
}  // namespace

// TileLayout(gray_w, gray_h, tile, stride) (7.1: 0x11267f4 + 0x112674c / 0x1126788; same arithmetic as 8.4.167)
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

// alignment tile size (0x1132930): tuning curve +0xf0 of (float x, int tile) points at the base SNR, then
// 1 << floor(log2(lround((1 - t) * y0 + t * y1)))
int align_tile_size71(float snr) {
    using namespace va71;
    struct Pt { float x; int32_t y; };
    const std::vector<Pt> c = {
        {std::nextafterf(LIB.fmov_imm_f32(kTileX0Fmov), 0.0f), LIB.i32(kTileY0X1)},
        {LIB.f32(kTileY0X1 + 4), (int32_t)LIB.mov_imm_u32(kTileY1Mov)},
        {std::nextafterf(LIB.adrp_ldr_f32(kTileX2Adrp, kTileX2Ldr), 0.0f), LIB.i32(kTileY2X3)},
        {LIB.f32(kTileY2X3 + 4), (int32_t)LIB.mov_imm_u32(kTileY3Mov)},
    };
    int32_t v;
    if (c.front().x >= snr) v = c.front().y;
    else if (c.back().x <= snr) v = c.back().y;
    else {
        size_t ub = 0;
        while (ub < c.size() && !(c[ub].x > snr)) ++ub;
        const float t = (snr - c[ub - 1].x) / (c[ub].x - c[ub - 1].x);
        v = (int32_t)std::lroundf((1.0f - t) * (float)c[ub - 1].y + t * (float)c[ub].y);
    }
    return 1 << (int)std::floor(std::log2((double)v));
}

static DrawUniforms71 U(int prog) { DrawUniforms71 d; d.prog = prog; return d; }
static void set(DrawUniforms71 &d, const char *n, std::initializer_list<float> v) {
    std::vector<double> x; for (float f : v) x.push_back((double)f); d.u[n] = x;
}

void shot71_frame(Shot71 &s, int k, const RawFrame &f, int min_iso) {
    if ((int)s.X.size() <= k) {
        const size_t n = (size_t)k + 1;
        s.X.resize(n); s.gains.resize(n); s.blt.resize(n); s.jx.resize(n); s.jy.resize(n); s.fso.resize(n);
    }
    const TileLayout &L = s.layout;
    const float whitef = (float)s.white;
    const float iW = 1.0f / (float)s.W, iH = 1.0f / (float)s.H;
    {
        const float ms = (float)(f.exp_s * 1000.0), an = (float)((double)f.iso / (double)min_iso);
        s.X[k] = (ms * an) * 1.0f;
    }
    const float xr = s.X[0], xk = s.X[k];
    for (int c = 0; c < 4; ++c) {
        const float bl = f.black[s.site[c]];
        s.gains[k][c] = ((xr * s.wb[c]) / xk) / (whitef - bl);
        s.blt[k][c] = (((s.wb[c] * -xr) / xk) * bl) / (whitef - bl);
    }
    // flow-grid jitter (0x113377c): frame k >= 1 uses table entry (k - 1) % 10, frinta(t * stride)
    if (k == 0) { s.jx[k] = s.jy[k] = 0; }
    else {
        const int j = (k - 1) % 10;
        s.jx[k] = (int)std::round(LIB.f32(va71::kJitterX + 4 * j) * (float)s.flow_stride);
        s.jy[k] = (int)std::round(LIB.f32(va71::kJitterY + 4 * j) * (float)s.flow_stride);
    }
    // flow_scale_offset (0x110e1c0): zw = (1 / raw size) * 2 (jitter - layout offset)
    float dx = (float)(s.jx[k] - L.ox), dy = (float)(s.jy[k] - L.oy);
    dx = dx + dx; dy = dy + dy;
    s.fso[k] = {s.fso_scale[0], s.fso_scale[1], iW * dx, iH * dy};
}

Shot71 setup_shot71(const std::vector<RawFrame> &fr, int SW, int SH, int cx0, int cy0, int bayer, int merge_tile,
                    const float *wb, float snr_scale, int planned_n, int min_iso_in) {
    Shot71 s;
    s.SW = SW; s.SH = SH; s.cx0 = cx0; s.cy0 = cy0;
    s.W = fr[0].w; s.H = fr[0].h; s.GW = s.W / 2; s.GH = s.H / 2;
    s.bayer = bayer; s.white = fr[0].white; s.N = planned_n > 0 ? planned_n : (int)fr.size();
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
    // ---- TileLayout (MergeRaw: tile from MergeOptions' merge-tile curve at the base SNR, stride = tile / 2), rects
    if (merge_tile <= 0) {   // MergeOptions' merge-tile curve: a single point -> its tile size at every SNR
        const int32_t t = LIB.i32(va71::kMergeTilePair + 4);
        if (t != 16 && t != 32 && t != 64) { std::fprintf(stderr, "shot71: unexpected merge tile %d\n", t); std::exit(3); }
        merge_tile = 1 << (int)std::floor(std::log2((double)t));
    }
    s.merge_tile = merge_tile;
    s.layout = make_tile_layout(GW, GH, merge_tile, (merge_tile < 0 ? merge_tile + 1 : merge_tile) >> 1);
    const TileLayout &L = s.layout;
    s.rectA[0] = cx0; s.rectA[1] = cx0 + W; s.rectA[2] = cy0; s.rectA[3] = cy0 + H;
    const int bx0 = cx0 + 2 * L.ox, by0 = cy0 + 2 * L.oy;
    s.rectB[0] = bx0; s.rectB[1] = bx0 + 2 * (L.tile - L.stride + L.stride * L.tw);
    s.rectB[2] = by0; s.rectB[3] = by0 + 2 * (L.tile - L.stride + L.stride * L.th);
    // ---- render params: tuning defaults p0..p13, then p0..p5 from the SNR curves at snr * sqrt(N / 12) (0x11324f4)
    for (int q = 0; q < 3; ++q)
        for (int i = 0; i < 4; ++i) s.p[4 * q + i] = LIB.f32(va71::kDefaultQuads[q] + 4 * i);
    {
        const uint64_t v = LIB.movz_movk_u64(va71::kDefaultP12Mov);
        s.p[12] = bits_f32((uint32_t)v); s.p[13] = bits_f32((uint32_t)(v >> 32));
    }
    const float x = std::sqrt((float)s.N / 12.0f) * s.snr;
    for (int k = 0; k < 6; ++k) s.p[k] = curve_lookup(param_curve(k), x);
    // GL driver 0x110ac24: colour-difference multipliers, motion boost + its variance threshold, motion threshold
    s.p[14] = LIB.f32(va71::kColorDiff); s.p[15] = LIB.f32(va71::kColorDiff + 4);
    s.p[16] = LIB.f32(va71::kBoostVar); s.p[17] = LIB.f32(va71::kBoostVar + 4);
    s.p[18] = LIB.movz_movk_f32(va71::kMotionMovz, va71::kMotionMovk);
    s.align_tile = align_tile_size71(s.snr);
    // force_reference_color_rgb: the base frame's EstimateSnr <= 10 (immediate at 0x110ad34)
    s.force_thr = LIB.movz_f32(va71::kForceRgbMovz);
    s.force_rgb = s.snr <= s.force_thr;
    s.weight_scale = weight_scale_for(s.N);
    s.unb_scale = LIB.f32(va71::kUnbScale);
    s.unb_offset = LIB.f32(va71::kUnbOffset);
    // unblocker_scale (0x110f54c): raw view size over its size rounded up to 8
    s.unb_uv_scale[0] = (float)W / (float)((W + 7) & ~7);
    s.unb_uv_scale[1] = (float)H / (float)((H + 7) & ~7);
    // ---- per frame: exposure product, gains, black-times-gains, jitter, flow_scale_offset
    int min_iso = fr[0].iso;
    for (auto &f : fr) min_iso = std::min(min_iso, f.iso);
    if (min_iso_in > 0) min_iso = min_iso_in;
    if (wb) for (int c = 0; c < 4; ++c) s.wb[c] = wb[c];
    else { s.wb[0] = (float)(1.0 / b.neutral[0]); s.wb[1] = s.wb[2] = (float)(1.0 / b.neutral[1]); s.wb[3] = (float)(1.0 / b.neutral[2]); }
    s.fso_scale[0] = (float)GW / (float)(L.stride * L.tw + (L.tile - L.stride));
    s.fso_scale[1] = (float)GH / (float)(L.stride * L.th + (L.tile - L.stride));
    // per frame (app: shot71_frame, the reference's loop unchanged; X[0] first)
    for (int k = 0; k < (int)fr.size(); ++k) shot71_frame(s, k, fr[k], min_iso);
    if ((int)fr.size() != s.N) return s;   // streaming: the GL-trace uniforms below need every frame
    // ---- uniforms of every draw (RCam's order), for checking against a GL trace
    const float fW = (float)W, fH = (float)H, fGW = (float)GW, fGH = (float)GH;
    const float b25[4] = {2.5f / fW, 2.5f / fH, 1.0f - 2.5f / fW, 1.0f - 2.5f / fH};
    const float b15[4] = {1.5f / fW, 1.5f / fH, 1.0f - 1.5f / fW, 1.0f - 1.5f / fH};
    const float lw = 10.0f, lh = 1.0f;   // noise LUT 10 x 1
    const float *p = s.p;
    const float fr2016 = LIB.f32(va71::kFlowRef) / fGW;
    auto guide = [&](int k) {
        DrawUniforms71 d = U(7);
        set(d, "tex_size", {fW, fH, 1.0f / fW, 1.0f / fH});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b25[0], b25[1], b25[2], b25[3]});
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
        DrawUniforms71 d = U(5);
        set(d, "tex_size", {fW, fH, 1.0f / fW, 1.0f / fH});
        set(d, "frame_info", {(float)k, 0.0f, (float)s.N, k ? 1.0f : 0.0f});
        set(d, "flow_scale_offset", {s.fso[k][0], s.fso[k][1], s.fso[k][2], s.fso[k][3]});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(d, "cov_range_rg", {p[8], p[9] - p[8], p[10], p[11] - p[10]});
        set(d, "cov_range_b", {p[12], p[13] - p[12]});
        return d;
    };
    s.draws.push_back(guide(0));
    { DrawUniforms71 d = U(9); set(d, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH}); s.draws.push_back(d); }
    s.draws.push_back(merge(0));
    for (int k = 1; k < s.N; ++k) {
        s.draws.push_back(guide(k));
        DrawUniforms71 r = U(11);
        set(r, "flow_scale_offset", {s.fso[k][0], s.fso[k][1], s.fso[k][2], s.fso[k][3]});
        set(r, "unblocker_scale", {s.unb_uv_scale[0], s.unb_uv_scale[1]});
        set(r, "unblocker_reduction_threshold", {fr2016 * LIB.f32(va71::kUnbThresh)});
        set(r, "noise_texture_scale_bias", {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh});
        set(r, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(r, "extra_motion_robustness_boost", {p[16]});
        set(r, "motion_robustness_boost_variance_threshold", {p[17]});
        set(r, "extra_motion_robustness_motion_threshold", {fr2016 * p[18]});
        set(r, "color_difference_multiplier", {p[14], p[15], 0.0f, 0.0f});
        set(r, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH});
        s.draws.push_back(r);
        DrawUniforms71 dl = U(13); set(dl, "tex_size", {fGW, fGH, 1.0f / fGW, 1.0f / fGH}); s.draws.push_back(dl);
        DrawUniforms71 cp = U(19); set(cp, "accumulated_weight_scale", {s.weight_scale}); s.draws.push_back(cp);
        s.draws.push_back(merge(k));
    }
    s.draws.push_back(U(17));
    { DrawUniforms71 d = U(21); set(d, "alpha_scale", {s.weight_scale / (float)s.N}); set(d, "alpha_bias", {1.0f / (float)s.N}); s.draws.push_back(d); }
    return s;
}

// ------------------------------------------------------------------------------------------------ noise LUT
// 7.1 CreateNoiseEstimates: per column i (x = i / 9, sqrt domain) and CFA channel c, sd = sqrt(offset_c + x^2 scale_c)
// with RCam's per-channel noise model of the reference frame (rcam_noise_model: the DNG pair scaled by the AwbInfo
// gain), then the variance of sqrt(max(z sd + x^2, 0)) around x over 4096 normal samples z (Marsaglia polar method on
// a std::mt19937 seeded 0, restarted per column); RGBA = (R, (G1 + G2) / 4, B, 0).  logf is evaluated as the emulator
// does (float(log(double))): a 1-ulp difference against the phone's libm is possible.
namespace {
struct PolarNormal {
    bool have = false; float spare = 0.f;
    float operator()(std::mt19937 &g) {
        if (have) { have = false; return spare; }
        float x, y, s;
        for (;;) {
            const float u = (float)g() * 2.3283064365386963e-10f; x = (u + u) + -1.0f;
            const float v = (float)g() * 2.3283064365386963e-10f; y = (v + v) + -1.0f;
            s = x * x + y * y;
            if (s > 1.0f || s == 0.0f) continue;
            break;
        }
        const float f = std::sqrt(((float)std::log((double)s) * -2.0f) / s);
        spare = y * f; have = true;
        return x * f;
    }
};
}  // namespace

std::vector<float> noise_lut71(const RawFrame &ref, const float wb[4]) {
    std::vector<float> lut(10 * 4, 0.f);
    for (int i = 0; i < 10; ++i) {
        const float s = (float)i / 9.0f, lin = s * s;
        float sd[4];
        for (int c = 0; c < 4; ++c) {
            float sc, off;
            const int k = channel_site(ref, c);
            rcam_noise_model(site_noise_s(ref, k), site_noise_o(ref, k), wb[c], sc, off);
            sd[c] = std::sqrt(off + lin * sc);
        }
        std::mt19937 g(0);
        PolarNormal N;
        float acc[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4096; ++k) {
            const float z = N(g) * 1.0f + 0.0f;
            for (int c = 0; c < 4; ++c) {
                const float v = std::sqrt(std::fmax(z * sd[c] + lin, 0.0f));
                const float d = v - s;
                acc[c] += d * d;
            }
        }
        float var[4];
        for (int c = 0; c < 4; ++c) var[c] = acc[c] * 0.000244140625f;
        lut[i * 4 + 0] = var[0];
        lut[i * 4 + 1] = (var[1] + var[2]) * 0.25f;
        lut[i * 4 + 2] = var[3];
        lut[i * 4 + 3] = 0.0f;
    }
    return lut;
}

}  // namespace rcam71m
