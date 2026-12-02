// COPIED from scratchpad/sabre63_repro/src/shot.cpp (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// shot.cpp - see shot.h.  Every value is re-derived from the burst; GCam's tuning data are read from
// libgcam_jni.so at run time (libdata.h).
#include <array>
#include <cmath>

#include "libdata.h"
#include "shot.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre63 {

void mode_crop(int SW, int SH, const std::string &mode, int &cx0, int &cy0, int &cw, int &ch) {
    const double zoom = mode == "zoom2x" ? 2.0 : 1.0;
    // centred crop of size round(S / zoom / 4) * 4 (round half to even), origin on the 2x2 Bayer grid
    cw = (int)std::nearbyint((double)SW / zoom / 4.0) * 4;
    ch = (int)std::nearbyint((double)SH / zoom / 4.0) * 4;
    cx0 = (SW - cw) / 4 * 2;
    cy0 = (SH - ch) / 4 * 2;
}

namespace {
// accumulated_weight_scale for N frames (smallest "nice" bound of the 8-bit accumulation)
float weight_scale(int n) {
    if (n < 2) return 1.0f;
    if (n < 4) return 3.0f;
    if (n < 6) return 5.0f;
    if (n < 16) return 15.0f;
    if (n < 18) return 17.0f;
    if (n < 52) return LIB.f32(0x170784);
    return LIB.f32(0x171390 + (n > 85 ? 4 : 0));
}
DrawUniforms U(int prog) { DrawUniforms d; d.prog = prog; return d; }
void set(DrawUniforms &d, const char *n, std::initializer_list<float> v) {
    std::vector<double> x; for (float f : v) x.push_back((double)f); d.u[n] = x;
}
}  // namespace

Shot setup_shot(std::vector<RawFrame> &fr, const std::string &mode, int bayer, int cx0, int cy0, int tile) {
    Shot s;
    s.cx0 = cx0; s.cy0 = cy0;
    s.N = (int)fr.size();
    s.W = fr[0].w; s.H = fr[0].h;
    s.out_scale = mode == "full2x" ? 2 : 1;
    s.OW = s.W * s.out_scale; s.OH = s.H * s.out_scale;
    const int GW = s.W / 2, GH = s.H / 2, W = s.W, H = s.H;
    // ---- TileLayout and rects (gray = half-res Bayer grid of the view)
    s.layout = make_tile_layout(GW, GH, tile, tile / 2);
    const TileLayout &L = s.layout;
    s.align_x0 = -2 * L.ox; s.align_y0 = -2 * L.oy;
    const int S_ = s.out_scale;
    s.rectA[0] = s.cx0 * S_; s.rectA[1] = (s.cx0 + W) * S_; s.rectA[2] = s.cy0 * S_; s.rectA[3] = (s.cy0 + H) * S_;
    const int bx0 = s.cx0 + 2 * L.ox, by0 = s.cy0 + 2 * L.oy;
    s.rectB[0] = bx0 * S_; s.rectB[1] = (bx0 + 2 * (L.tile - L.stride + L.stride * L.tw)) * S_;
    s.rectB[2] = by0 * S_; s.rectB[3] = (by0 + 2 * (L.tile - L.stride + L.stride * L.th)) * S_;
    // ---- mean signal level (base frame, whole view), SNR, tuning
    const RawFrame &b = fr[0];
    const int rect[4] = {0, W, 0, H};
    s.msl = mean_signal_level(b.px.data(), W, H, rect, bayer, b.black, b.white);
    float ns[4], no[4];
    for (int c = 0; c < 4; ++c) { ns[c] = (float)b.noise_s; no[c] = (float)b.noise_o; }
    s.snr = estimate_snr(s.msl, ns, no, bayer);
    s.rp = sabre_render_params(s.snr, s.N);
    s.force_rgb = s.snr <= LIB.movz_f32(0x144c650);
    const float *p = s.rp.p;
    // ---- per-frame gains: ((X_base * wb_c) / X_k) / (white - black_c), X = exposure_ms * analog gain * digital gain
    int min_iso = fr[0].iso;
    for (auto &f : fr) min_iso = std::min(min_iso, f.iso);
    auto X = [&](const RawFrame &f) {
        const float ms = (float)(f.exp_s * 1000.0), an = (float)((double)f.iso / (double)min_iso);
        return (ms * an) * 1.0f;
    };
    // AwbInfo gains of the base frame in Bayer-channel order R, Gr, Gb, B
    const float wb[4] = {(float)(1.0 / b.neutral[0]), (float)(1.0 / b.neutral[1]), (float)(1.0 / b.neutral[1]), (float)(1.0 / b.neutral[2])};
    // CFA site (row-major) of R, Gr (green in the R row), Gb, B for the GCam bayer enum
    int site[4];
    switch (bayer) {
    case 2: site[0] = 3; site[1] = 2; site[2] = 1; site[3] = 0; break;   // BGGR
    case 3: site[0] = 1; site[1] = 0; site[2] = 3; site[3] = 2; break;   // GRBG
    case 4: site[0] = 2; site[1] = 3; site[2] = 0; site[3] = 1; break;   // GBRG
    default: site[0] = 0; site[1] = 1; site[2] = 2; site[3] = 3; break;  // RGGB
    }
    const float whitef = (float)b.white;
    s.gains.resize(s.N); s.blt.resize(s.N);
    for (int k = 0; k < s.N; ++k) {
        const float x0 = X(fr[0]), xk = X(fr[k]);
        for (int c = 0; c < 4; ++c) {
            const float bl = fr[k].black[site[c]];
            const float g = (x0 * wb[c]) / xk;
            s.gains[k][c] = g / (whitef - bl);
            s.blt[k][c] = -(g * bl) / (whitef - bl);
        }
    }
    // ---- uniforms
    const float fW = (float)W, fH = (float)H, fGW = (float)GW, fGH = (float)GH;
    const float bayer_ts[4] = {fW, fH, 1.0f / fW, 1.0f / fH}, guide_ts[4] = {fGW, fGH, 1.0f / fGW, 1.0f / fGH};
    const float b25[4] = {2.5f / fW, 2.5f / fH, 1.0f - 2.5f / fW, 1.0f - 2.5f / fH};
    const float b15[4] = {1.5f / fW, 1.5f / fH, 1.0f - 1.5f / fW, 1.0f - 1.5f / fH};
    const float lw = 10.0f, lh = 1.0f;   // noise LUT texture 10 x 1
    const float nsb[4] = {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh};
    const float fso[4] = {fGW / (float)(L.stride * (L.tw + 1)), fGH / (float)(L.stride * (L.th + 1)),
                          (float)(-L.ox) * (1.0f / fGW), (float)(-L.oy) * (1.0f / fGH)};
    const float a_rg = 1.0f / (p[9] - p[8]), a_b = 1.0f / (p[13] - p[12]);
    const float flowref = LIB.f32(libaddr::kFlowScaleRef) / fGW;
    auto guide = [&](int k) {
        DrawUniforms d = U(5);
        set(d, "tex_size", {bayer_ts[0], bayer_ts[1], bayer_ts[2], bayer_ts[3]});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b25[0], b25[1], b25[2], b25[3]});
        set(d, "noise_texture_scale_bias", {nsb[0], nsb[1], nsb[2], nsb[3]});
        set(d, "covariance_parameters1", {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]});
        set(d, "covariance_parameters2", {1.0f / (p[0] * p[1]), 1.0f / p[3], 0.0f, 0.0f});
        set(d, "force_reference_color_rgb", {s.force_rgb ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f});
        set(d, "cov_range_rg_factors", {-(p[8] * a_rg), a_rg, -(p[10] * (1.0f / (p[11] - p[10]))), 1.0f / (p[11] - p[10])});
        set(d, "cov_range_b_factor", {-(p[12] * a_b), a_b});
        return d;
    };
    auto merge = [&](int k) {
        DrawUniforms d = U(3);
        set(d, "tex_size", {bayer_ts[0], bayer_ts[1], bayer_ts[2], bayer_ts[3]});
        set(d, "frame_info", {(float)k, 0.0f, (float)s.N, k ? 1.0f : 0.0f});
        set(d, "flow_scale_offset", {fso[0], fso[1], fso[2], fso[3]});
        set(d, "gains", {s.gains[k][0], s.gains[k][1], s.gains[k][2], s.gains[k][3]});
        set(d, "black_levels_times_gains", {s.blt[k][0], s.blt[k][1], s.blt[k][2], s.blt[k][3]});
        set(d, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(d, "cov_range_rg", {p[8], p[9] - p[8], p[10], p[11] - p[10]});
        set(d, "cov_range_b", {p[12], p[13] - p[12]});
        return d;
    };
    s.draws.push_back(guide(0));
    { DrawUniforms d = U(7); set(d, "tex_size", {guide_ts[0], guide_ts[1], guide_ts[2], guide_ts[3]}); s.draws.push_back(d); }
    s.draws.push_back(merge(0));
    const float wscale = weight_scale(s.N);
    for (int k = 1; k < s.N; ++k) {
        s.draws.push_back(guide(k));
        DrawUniforms r = U(9);
        set(r, "flow_scale_offset", {fso[0], fso[1], fso[2], fso[3]});
        set(r, "unblocker_scale", {1.0f, 1.0f});
        set(r, "unblocker_reduction_threshold", {flowref * LIB.f32(libaddr::kUnblockerReduction)});
        set(r, "noise_texture_scale_bias", {nsb[0], nsb[1], nsb[2], nsb[3]});
        set(r, "frame_border_padded", {b15[0], b15[1], b15[2], b15[3]});
        set(r, "extra_motion_robustness_boost", {LIB.f32(libaddr::kMotionBoost)});
        set(r, "motion_robustness_boost_variance_threshold", {LIB.f32(libaddr::kMotionBoostVar)});
        set(r, "extra_motion_robustness_motion_threshold", {flowref * LIB.f32(libaddr::kMotionThresh)});
        set(r, "color_difference_multiplier", {LIB.f32(libaddr::kColorDiffRgb), LIB.f32(libaddr::kColorDiffGreen), 0.0f, 0.0f});
        set(r, "tex_size", {guide_ts[0], guide_ts[1], guide_ts[2], guide_ts[3]});
        s.draws.push_back(r);
        DrawUniforms dl = U(11); set(dl, "tex_size", {guide_ts[0], guide_ts[1], guide_ts[2], guide_ts[3]}); s.draws.push_back(dl);
        DrawUniforms cp = U(17); set(cp, "accumulated_weight_scale", {wscale}); s.draws.push_back(cp);
        s.draws.push_back(merge(k));
    }
    s.draws.push_back(U(15));
    { DrawUniforms d = U(19); set(d, "alpha_scale", {wscale / (float)s.N}); set(d, "alpha_bias", {1.0f / (float)s.N}); s.draws.push_back(d); }
    return s;
}

}  // namespace sabre63
