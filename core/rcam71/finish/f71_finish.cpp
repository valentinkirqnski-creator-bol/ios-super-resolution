// RCam 7.1.015 Low Light / Astro finishing driver (see f71_finish.h).  Order and arguments follow the reference's
// FinishImage 0xe47130 -> FinishRaw 0x1169110 -> ProcessRaw 0x117d7b4 / ProcessLowFrequency 0x11783ec as the oracle
// (harness/night71.py) runs them; every stage and parameter builder is one of our bit-exact modules.
#include "f71_finish.h"
#include "foreign71.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>

#include "ae71_ae.h"
#include "awb71.h"
#include "f71_jpeg.h"
#include "sky71.h"
#include "st71_back.h"
#include "st71_bayer.h"
#include "st71_lf.h"
#include "st71_stages.h"
#include "tab71_args.h"
#include "tun71_finish.h"

namespace f71 {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The merged photo's noise model (RCam's 0x1133078, called with the frame count after the multi-frame merge): each
// site's (S, O) times its white-balance gain, divided by frames / curve(SNR), and the gain (green: the mean) taken out
// again. The curves (R / G / B; knots at an SNR of 0.5 and 4 from the library, the third is built in code) are tuning
// members +0x18, +0x30, +0x48. gains: R, Gr, Gb, B. The mean signal level goes through the same green gains.
void merged_noise(const Lib& lib, int bayer, int frames, const float gains[4], float* msl, float noise8[8], float div[3]) {
    static const int kSite[5][4] = {{0, 1, 2, 3}, {0, 1, 2, 3}, {3, 2, 1, 0}, {1, 0, 3, 2}, {2, 3, 0, 1}};
    static const uint64_t kCurve[3] = {0x17b220, 0x17d180, 0x17d180};
    const int* ch = kSite[bayer];
    auto scale = [](float g, float p[2]) {
        const double d1 = (double)g, d0 = (double)(g * g);
        p[0] = (float)((double)p[0] * (d0 / d1));
        p[1] = (float)((double)p[1] * d0);
    };
    for (int k = 0; k < 4; ++k) scale(gains[ch[k]], noise8 + 2 * k);
    const float level = gains[1] * *msl;
    // the two green sites
    int g0 = -1, g1 = -1;
    for (int k = 0; k < 4; ++k) {
        if (ch[k] == 1) g0 = k;
        if (ch[k] == 2) g1 = k;
    }
    const float S = (noise8[2 * g0] + noise8[2 * g1]) * 0.5f, O = (noise8[2 * g0 + 1] + noise8[2 * g1 + 1]) * 0.5f;
    const float snr = level / std::sqrt(O + S * level);
    for (int c = 0; c < 3; ++c) {
        float x[3], y[3];
        for (int i = 0; i < 2; ++i) {
            x[i] = lib.at<float>(kCurve[c] + 8 * i);
            y[i] = lib.at<float>(kCurve[c] + 8 * i + 4);
        }
        x[2] = 10.0f;
        y[2] = 1.5f;
        float v;
        if (x[0] >= snr) v = y[0];
        else if (x[2] <= snr) v = y[2];
        else {
            const int i = x[1] > snr ? 1 : 2;
            const float t = (snr - x[i - 1]) / (x[i] - x[i - 1]);
            v = y[i] * t + y[i - 1] * (1.0f - t);
        }
        div[c] = (float)frames / v;
    }
    const float green = (gains[1] + gains[2]) * 0.5f;
    for (int k = 0; k < 4; ++k) {
        const int c = ch[k] == 0 ? 0 : ch[k] == 3 ? 2 : 1;
        noise8[2 * k] /= div[c];
        noise8[2 * k + 1] /= div[c];
        scale(1.0f / (c == 1 ? green : gains[ch[k]]), noise8 + 2 * k);
    }
    *msl = (1.0f / green) * level;
}

// AArch64 DecodeBitMasks (logical immediate), for ORR-immediate materialised constants.
bool decode_bitmask(uint32_t n, uint32_t imms, uint32_t immr, bool is64, uint64_t& out) {
    const uint32_t v = (n << 6) | (~imms & 0x3f);
    int len = -1;
    for (int i = 6; i >= 0; --i)
        if (v & (1u << i)) { len = i; break; }
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t s = imms & levels, r = immr & levels;
    if (s == levels) return false;
    uint64_t welem = (s + 1 == 64) ? ~0ull : ((1ull << (s + 1)) - 1);
    // rotate right by r within esize
    uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
    uint64_t rot = r ? (((welem >> r) | (welem << (esize - r))) & emask) : welem;
    uint64_t res = 0;
    for (uint32_t i = 0; i < (is64 ? 64u : 32u); i += esize) res |= rot << i;
    out = is64 ? res : (res & 0xffffffffull);
    return true;
}

// value an ORR (immediate, Rn = zr) / MOVZ / MOVN puts in its register, followed by optional MOVKs
bool mov_value(const Lib& lib, const std::vector<uint64_t>& addrs, uint64_t& v, std::string& err) {
    v = 0;
    for (size_t i = 0; i < addrs.size(); ++i) {
        const uint32_t w = lib.insn(addrs[i]);
        const bool sf = w >> 31;
        if ((w & 0x7f8003e0u) == 0x320003e0u) {          // ORR Rd, ZR, #imm
            if (i) { err = "FRP ctor: ORR after the first instruction"; return false; }
            if (!decode_bitmask((w >> 22) & 1, (w >> 10) & 0x3f, (w >> 16) & 0x3f, sf, v)) {
                err = "FRP ctor: bad logical immediate"; return false;
            }
        } else if (((w >> 23) & 0x3f) == 0x25) {
            const uint32_t opc = (w >> 29) & 3, hw = (w >> 21) & 3;
            const uint64_t imm = (w >> 5) & 0xffff;
            if (opc == 2) v = imm << (16 * hw);
            else if (opc == 0) v = ~(imm << (16 * hw));
            else if (opc == 3 && i) v = (v & ~(0xffffull << (16 * hw))) | (imm << (16 * hw));
            else { err = "FRP ctor: unexpected move-wide"; return false; }
            if (!sf) v &= 0xffffffffull;
        } else {
            err = "FRP ctor: unexpected instruction";
            return false;
        }
    }
    return true;
}

// FinishRawParams default constructor 0xe495c4: +0x680 (float) / +0x684 (int) from `orr x8 ; movk x8` stored by
// `str x8, [x19, #0x680]`; +0x6f8 (int 0) / +0x6fc (float) from `orr x9` stored by `str x9, [x19, #0x6f8]`;
// +0x700 (byte) from `orr w8` stored by `strb w8, [x19, #0x700]`.
struct FrpDefaults { float x680; int32_t x684; float x6fc; uint8_t x700; };
bool frp_defaults(const Lib& lib, FrpDefaults& d, std::string& err) {
    struct Chk { uint64_t a; uint32_t mask, val; };
    const Chk chk[] = {{0xe49608, 0xffffffffu, 0xf9034268u},     // str x8, [x19, #0x680]
                       {0xe4965c, 0xffffffffu, 0xf9037e69u},     // str x9, [x19, #0x6f8]
                       {0xe49660, 0xffffffffu, 0x391c0268u}};    // strb w8, [x19, #0x700]
    for (const Chk& c : chk)
        if ((lib.insn(c.a) & c.mask) != c.val) { err = "FRP ctor 0xe495c4: unexpected store"; return false; }
    uint64_t v;
    if (!mov_value(lib, {0xe49600, 0xe49604}, v, err)) return false;
    const uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    std::memcpy(&d.x680, &lo, 4);
    std::memcpy(&d.x684, &hi, 4);
    if (!mov_value(lib, {0xe49644}, v, err)) return false;
    const uint32_t h9 = (uint32_t)(v >> 32);
    if ((uint32_t)v != 0) { err = "FRP ctor: +0x6f8 not 0"; return false; }
    std::memcpy(&d.x6fc, &h9, 4);
    if (!mov_value(lib, {0xe49610}, v, err)) return false;
    d.x700 = (uint8_t)v;
    return true;
}

// FrameMetadataToRgb 0x198b858 (flag 0) on the noise model: 4 (S, O) pairs in CFA position order -> R, G, B
// (+ zero pair).  The pairs are first put in RGGB order, then 0x1985878 merges the greens:
// G = 2 * (float)((0 + p1 * 0.25) + p2 * 0.25) (double arithmetic).
void noise_to_rgb(int bayer, const float in8[8], float out8[8]) {
    int ord[4] = {0, 1, 2, 3};
    if (bayer == 2) { ord[0] = 3; ord[1] = 2; ord[2] = 1; ord[3] = 0; }
    else if (bayer == 3) { ord[0] = 1; ord[1] = 0; ord[2] = 3; ord[3] = 2; }
    else if (bayer == 4) { ord[0] = 2; ord[1] = 3; ord[2] = 0; ord[3] = 1; }
    float p[4][2];
    for (int i = 0; i < 4; ++i) { p[i][0] = in8[2 * ord[i]]; p[i][1] = in8[2 * ord[i] + 1]; }
    const double q = 0.25;
    double gs = 0.0 + (double)p[1][0] * q, go = 0.0 + (double)p[1][1] * q;
    gs = gs + (double)p[2][0] * q;
    go = go + (double)p[2][1] * q;
    float fs = (float)gs, fo = (float)go;
    fs = fs + fs;
    fo = fo + fo;
    out8[0] = p[0][0]; out8[1] = p[0][1];
    out8[2] = fs; out8[3] = fo;
    out8[4] = p[3][0]; out8[5] = p[3][1];
    out8[6] = 0.0f; out8[7] = 0.0f;
}

// RunHdrAndLcaRaw: exposure fusion over the levels the parameter builder planned.
void run_fusion(const tab::StageArgs& A, const int16_t* rgb, int W, int H, int16_t* out) {
    const int nexp = A.n_exp, nch = 2 * nexp - 1;
    const int nlev = (int)A.levels.size();
    std::vector<std::vector<int16_t>> lap(nlev);
    std::vector<int> lw(nlev + 1), lh(nlev + 1);
    for (int i = 0; i < nlev; ++i) { lw[i] = A.levels[i].w; lh[i] = A.levels[i].h; }
    lw[nlev] = (lw[nlev - 1] + 1) / 2;
    lh[nlev] = (lh[nlev - 1] + 1) / 2;
    std::vector<int16_t> g((size_t)nch * lw[1] * lh[1]);
    {
        const tab::FusionLevel& L = A.levels[0];
        lap[0].resize((size_t)W * H);
        f71lf::fusion_begin(rgb, W, H, A.tone_curves.data(), A.weight_curves.data(), nexp, L.lcf,
                            L.lcf ? L.lcf_map.data() : nullptr, L.dhs, lap[0].data(), g.data(), lw[1], lh[1]);
    }
    for (int i = 1; i < nlev; ++i) {
        const int w = lw[i], h = lh[i];
        if (i == A.partial_fuse_level) {
            std::vector<int16_t> pf(g.size());
            f71lf::fusion_partial_fuse(g.data(), w, h, nexp, A.partial_fuse_amount, pf.data());
            g.swap(pf);
        }
        const tab::FusionLevel& L = A.levels[i];
        lap[i].resize((size_t)w * h);
        std::vector<int16_t> gn((size_t)nch * lw[i + 1] * lh[i + 1]);
        f71lf::fusion_continue(g.data(), w, h, nexp, L.lcf, L.lcf ? L.lcf_map.data() : nullptr, L.dhs, lap[i].data(),
                               gn.data(), lw[i + 1], lh[i + 1]);
        g.swap(gn);
    }
    std::vector<int16_t> coarse((size_t)lw[nlev] * lh[nlev]);
    f71lf::fusion_fuse(g.data(), lw[nlev], lh[nlev], nexp, coarse.data());
    for (int i = nlev - 1; i >= 1; --i) {
        std::vector<int16_t> c2((size_t)lw[i] * lh[i]);
        f71lf::fusion_collapse(coarse.data(), lw[i + 1], lh[i + 1], lap[i].data(), lw[i], lh[i], c2.data());
        coarse.swap(c2);
    }
    std::vector<uint16_t> g2l(A.g2l.begin(), A.g2l.end());
    f71lf::fusion_end(rgb, W, H, coarse.data(), lw[1], lh[1], lap[0].data(), g2l.data(), out);
}

bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
}

}  // namespace

bool night71_to_jpeg(const Lib& lib, const NightShot71& in, std::vector<uint8_t>* jpeg, std::string* err,
                     NightInfo71* info, std::vector<uint8_t>* rgb8) {
    NightInfo71 inf_local;
    NightInfo71& inf = info ? *info : inf_local;
    std::string e;
    if (!lib.ok()) return fail(err, "library not loaded");
    if (!in.base_raw || in.raw_w <= 0 || in.raw_h <= 0 || !in.merge || in.merge_w <= 0 || in.merge_h <= 0)
        return fail(err, "missing input");
    if (in.bayer < 1 || in.bayer > 4) return fail(err, "bayer pattern must be 1..4");
    const auto t0 = Clock::now();

    // ---------------------------------------------------------------- FrameMetadata (as the harness builds it)
    const float exp_ms = (float)(in.exposure_s * 1000.0);
    const float nS = (float)in.noise_S, nO = (float)in.noise_O;
    float noise8[8] = {nS, nO, nS, nO, nS, nO, nS, nO};
    if (in.nz4)
        for (int k = 0; k < 4; ++k) { noise8[2 * k] = in.nz_s[k]; noise8[2 * k + 1] = in.nz_o[k]; }

    // MeasureMeanSignalLevelNormalized on the whole base frame -> FrameMetadata+0x1c
    int msl_tab[4];
    if (!msl_channel_table(lib, msl_tab, e)) return fail(err, e);
    inf.msl = measure_mean_signal_level(msl_tab, in.base_raw, in.raw_w, in.raw_h, in.raw_stride, in.bayer, in.black,
                                        in.white);

    // ---------------------------------------------------------------- AWB on the base frame (10-bit scale)
    int sh;
    if (in.white == 4095) sh = 2;
    else if (in.white == 1023) sh = 0;
    else if (in.white == 16383) sh = 4;
    else return fail(err, "white level must be 1023, 4095 or 16383");
    std::vector<uint16_t> raw10((size_t)in.raw_w * in.raw_h);
    for (int y = 0; y < in.raw_h; ++y)
        for (int x = 0; x < in.raw_w; ++x)
            raw10[(size_t)y * in.raw_w + x] = (uint16_t)(in.base_raw[(size_t)y * in.raw_stride + x] >> sh);
    AwbInput ai;
    ai.raw = raw10.data();
    ai.width = in.raw_w;
    ai.height = in.raw_h;
    ai.stride = in.raw_w;
    ai.white_level = in.white >> sh;
    ai.bayer = in.bayer;
    ai.sensor_id = 0;
    ai.exposure_ms = exp_ms;
    ai.analog_gain = in.analog_gain;
    ai.digital_gain = 1.0f;
    for (int i = 0; i < 4; ++i) ai.black[i] = (float)((double)in.black[i] / (double)(1 << sh));
    AwbResult awb;
    if (!run_awb(lib, ai, &awb, &e)) return fail(err, "AWB: " + e);
    if (in.camera_colours) {
        awb.gains[0] = in.camera_gains[0];
        awb.gains[1] = awb.gains[2] = in.camera_gains[1];
        awb.gains[3] = in.camera_gains[2];
        std::memcpy(awb.rgb2rgb, in.camera_rgb2rgb, sizeof awb.rgb2rgb);
        if (in.foreign_awb > 0.0f) {
            std::string why;
            float g[4], m[9];
            inf.foreign_awb = foreign::light_and_matrix(lib, ai, in.camera_xyz_a, in.camera_xyz_d65, g, m, &why);
            const float k = std::min(1.0f, in.foreign_awb);
            if (inf.foreign_awb) {   // both matrices keep white white, so any mix does
                const float g0 = awb.gains[1];
                for (int i = 0; i < 4; ++i) awb.gains[i] = std::pow(awb.gains[i] / g0, 1.0f - k) * std::pow(g[i], k);
                for (int i = 0; i < 9; ++i) awb.rgb2rgb[i] += k * (m[i] - awb.rgb2rgb[i]);
            }
        }
        std::memcpy(awb.awb_info + 0x04, awb.gains, sizeof awb.gains);
        std::memcpy(awb.awb_info + 0x14, awb.rgb2rgb, sizeof awb.rgb2rgb);
    }
    raw10.clear();
    raw10.shrink_to_fit();
    std::memcpy(inf.awb_gains, awb.gains, sizeof awb.gains);
    inf.awb_lsb = awb.log_scene_brightness;

    // ---------------------------------------------------------------- AE (FinishImage RunAe, Low Light)
    std::vector<float> gm4((size_t)17 * 13 * 4, 1.0f);   // unity SpatialGainMap 17 x 13 x 4 (the app's Java)
    if (in.corner_zoom >= 1.0f) {
        // light lost towards the corners, r = 1 there (as measured for the JPG look, core/photo_look.cpp kFall)
        const double w2 = (double)in.raw_w * in.raw_w, h2 = (double)in.raw_h * in.raw_h, z2 = (double)in.corner_zoom * in.corner_zoom;
        for (int y = 0; y < 13; ++y)
            for (int x = 0; x < 17; ++x) {
                const double u = x / 8.0 - 1.0, v = y / 6.0 - 1.0, r2 = (u * u * w2 + v * v * h2) / (w2 + h2) / z2;
                const float g = (float)(1.0 + r2 * (2.77 + r2 * (-0.48 + r2 * 0.40)));
                for (int c = 0; c < 4; ++c) gm4[((size_t)y * 17 + x) * 4 + c] = g;
            }
    }
    AeInput ae;
    ae.raw = in.base_raw;
    ae.raw_w = in.raw_w;
    ae.raw_h = in.raw_h;
    ae.raw_row_stride = in.raw_stride;
    ae.white_level = in.white;
    ae.bayer_pattern = in.bayer;
    ae.exposure_time_ms = exp_ms;
    ae.analog_gain = in.analog_gain;
    ae.digital_gain = 1.0f;
    ae.post_raw_digital_gain = 1.0f;
    ae.tb_factor = 1;
    ae.tb_exposure_time_ms = exp_ms;
    std::memcpy(ae.awb, awb.awb_info, 0x3c);
    ae.timestamp_ns = 1000000000;
    ae.has_faces = false;
    ae.sensor_id = 0;
    for (int i = 0; i < 4; ++i) ae.black_levels[i] = in.black[i];
    ae.gain_map = gm4.data();
    ae.gm_w = 17;
    ae.gm_h = 13;
    ae.gm_vignette_applied = false;
    ae.ux_mode = 4;
    AeResults aer;
    if (!compute_ae(lib, ae, &aer, &e)) return fail(err, "AE: " + e);
    AeFrp af;
    if (!ae_frp(lib, ae, aer, &af, &e)) return fail(err, "AE FRP: " + e);
    inf.short_tet = aer.short_tet;
    inf.long_tet = aer.long_tet;
    inf.net_gain = af.x6d8;
    inf.hdr_ratio = af.x6dc;

    // ---------------------------------------------------------------- FinishRawParams
    FinishTuning tun;
    if (!decode_finish_tuning(lib, &tun, &e, in.device)) return fail(err, "tuning: " + e);
    FrpDefaults fd;
    if (!frp_defaults(lib, fd, e)) return fail(err, e);
    tab::FrpInput F;
    F.in_w = in.merge_w;
    F.in_h = in.merge_h;
    F.in_channels = in.bayer4 ? 4 : 3;
    F.revert_scale = tun.revert_scale;
    F.yuv_param_pairs = tun.yuv_param_pairs;
    F.luma_recs = tun.luma_recs;
    F.chroma_recs = tun.chroma_recs;
    F.luma0_scale_pairs = tun.luma0_scale_pairs;
    F.sharpen_recs = tun.sharpen_recs;
    F.sharpen_blend_pairs = tun.sharpen_blend_pairs;
    F.default_color_functor = tun.default_color_functor;
    F.sat_lo = tun.sat_lo;
    F.sat_hi = tun.sat_hi;
    F.white_level = in.merge_white;
    F.bayer_pattern = in.bayer4 ? in.bayer : 5;
    F.mean_signal_level = in.bayer4 ? in.bayer_msl : inf.msl;
    // FrameMetadataToRgb on the AWB gains: (R, 0.5 * (Gr + Gb), B, 0)
    F.wb_gains[0] = awb.gains[0];
    F.wb_gains[1] = (awb.gains[1] + awb.gains[2]) * 0.5f;
    F.wb_gains[2] = awb.gains[3];
    F.wb_gains[3] = 0.0f;
    std::memcpy(F.rgb2rgb, awb.rgb2rgb, sizeof F.rgb2rgb);
    F.awb_aux = awb.method;
    F.has_faces = false;
    if (in.bayer4) {
        // no FrameMetadataToRgb: 4 AWB gains, merged noise model and black levels in CFA position order
        for (int c = 0; c < 4; ++c) F.wb_gains[c] = awb.gains[c];
        std::memcpy(F.noise, in.bayer_noise, sizeof F.noise);
        std::memcpy(F.black, in.bayer_black, sizeof F.black);
    } else {
        if (in.merged_frames > 1) merged_noise(lib, in.bayer, in.merged_frames, awb.gains, &inf.msl, noise8, inf.noise_div);
        F.mean_signal_level = inf.msl;
        noise_to_rgb(in.bayer, noise8, F.noise);
        F.black[0] = F.black[1] = F.black[2] = in.merge_black;
        F.black[3] = -1.0f;
    }
    F.frp_680 = fd.x680;
    F.frp_684 = fd.x684;
    F.frp_688 = af.x688;
    // FinishShot's 3-channel switch: (R, mean(Gr, Gb), B) written over the first 3 floats of each 4-float entry;
    // the map keeps its 4-channel strides (x 4, y 68, c 1) and gets channel count 3
    std::vector<float> gm3(gm4);
    for (size_t i = 0; i < (size_t)17 * 13; ++i) {
        const float r = gm4[4 * i + 0], g1 = gm4[4 * i + 1], g2 = gm4[4 * i + 2], b = gm4[4 * i + 3];
        gm3[4 * i + 0] = r;
        gm3[4 * i + 1] = 0.5f * (g1 + g2);
        gm3[4 * i + 2] = b;
    }
    F.gain_map = in.bayer4 ? gm4.data() : gm3.data();   // 4 channels: the map is copied as is
    F.gm_w = 17;
    F.gm_h = 13;
    F.gm_c = in.bayer4 ? 4 : 3;
    F.gm_sx = 4;
    F.gm_sy = 4 * 17;
    F.gm_sc = 1;
    F.frp_6d0 = (int)af.x6d0;
    F.frp_6d8 = af.x6d8;
    F.frp_6dc = af.x6dc;
    F.frp_6e0 = af.x6e0;
    F.out_w = in.bayer4 ? in.out_w : in.merge_w;
    F.out_h = in.bayer4 ? in.out_h : in.merge_h;
    if (in.bayer4) {
        F.crop_x0 = in.crop_x0;
        F.crop_x1 = in.crop_x1;
        F.crop_y0 = in.crop_y0;
        F.crop_y1 = in.crop_y1;
        F.flare_detection = tun.rfp_bytes.size() > 0x108 - 0x20 && tun.rfp_bytes[0x108 - 0x20] != 0;
    }
    F.frp_6fc = fd.x6fc;
    F.highlight_compress = fd.x700 != 0;
    F.sky = in.sky;
    F.finish_mode = 0;
    tab::StageArgs A;
    if (!tab::build_process_raw_args(lib, F, &A, &e)) return fail(err, "ProcessRaw params: " + e);
    if (A.resample) return fail(err, "BilinearDownsample path (output smaller than the merge) is not reproduced");
    // FuzeFrame noise reduction strength (NightShot71::nr_luma / nr_chroma; 1 = RCam's own): the denoisers' noise
    // variances scaled, as the 8.4 finishing does (f84_params_glue)
    if (in.nr_luma != 1.0f) { A.luma_shot *= in.nr_luma; A.luma_read *= in.nr_luma; }
    if (in.nr_chroma != 1.0f) {
        for (float& v : A.chroma_shot) v *= in.nr_chroma;
        for (float& v : A.chroma_read) v *= in.nr_chroma;
    }
    inf.n_exp = A.n_exp;
    inf.ms_params = ms_since(t0);
    const auto t1 = Clock::now();

    // ---------------------------------------------------------------- ProcessRaw
    const int W = in.merge_w, H = in.merge_h;
    std::vector<uint16_t> m3;
    const uint16_t* planar = in.merge;
    if (!in.merge_planar && !in.bayer4) {
        m3.resize((size_t)3 * W * H);
        for (int c = 0; c < 3; ++c)
            for (size_t p = 0; p < (size_t)W * H; ++p) m3[(size_t)c * W * H + p] = in.merge[3 * p + c];
        planar = m3.data();
        if (in.merge_free) std::vector<uint16_t>().swap(*in.merge_free);
    }
    const int YW = A.yuv_w, YH = A.yuv_h;
    std::vector<int16_t> yuv((size_t)3 * YW * YH);
    if (A.bayer4) {
        if (bayer_raw_to_yuv_1x(in.merge, W, H, A.raw_min_x, A.raw_min_y, A.cfa, A.b2y_black, A.b2y_gains, A.b2y_shot,
                                A.b2y_read, A.b2y_s0, yuv.data(), YW, YH))
            return fail(err, "BayerRawToYuv1x rejected the sizes");
    } else if (rgb_raw_to_yuv(planar, W, H, A.yuv_black, A.yuv_gains, yuv.data(), YW, YH))
        return fail(err, "RgbRawToYuv rejected the sizes");
    m3.clear();
    m3.shrink_to_fit();
    const int LW = A.luma_w, LH = A.luma_h;
    if (LW != YW || LH != YH) return fail(err, "luma / yuv size mismatch");
    std::vector<int16_t> ld0((size_t)LW * LH);
    if (luma_denoise(yuv.data(), YW, YH, A.luma_strength, A.luma_revert, A.luma_shot, A.luma_read, ld0.data(), LW, LH))
        return fail(err, "LumaDenoise rejected the sizes");
    const int SW = A.lr_w, SH = A.lr_h;
    const size_t SN = (size_t)SW * SH;
    std::vector<int16_t> small(3 * SN);
    if (box_downsample(ld0.data(), yuv.data() + (size_t)YW * YH, LW, LH, A.box_log2, small.data(), SW, SH))
        return fail(err, "BoxDownsample rejected the sizes");
    std::vector<int16_t> cuv(2 * SN);
    if (chroma_denoise(small.data(), SW, SH, A.chroma_shot, A.chroma_read, A.chroma_strength, cuv.data(), SW, SH))
        return fail(err, "ChromaDenoise rejected the sizes");
    std::vector<int16_t> ys(3 * SN);
    std::copy(small.begin(), small.begin() + SN, ys.begin());
    std::copy(cuv.begin(), cuv.end(), ys.begin() + SN);
    std::vector<int16_t> rgb(3 * SN), rgb2(3 * SN), tm(3 * SN);
    f71lf::apply_color_matrix(ys.data(), SW, SH, A.cm0, A.cm0_lo, A.cm0_hi, rgb.data());
    GainMapCcmConsts gk;
    if (!gk.load(lib, e)) return fail(err, "gain map consts: " + e);
    apply_gain_map_ccm(rgb.data(), SW, SH, A.gain_map.data(), A.gm_w, A.gm_h, A.ccm, A.highlight_compress, A.gm_white,
                       A.gm_rate_x, A.gm_rate_y, A.gm_clip, A.gm_out_scale, rgb2.data(), gk);
    run_fusion(A, rgb2.data(), SW, SH, tm.data());
    tab::dehaze(lib, tm.data(), SW, SH, A.dehaze_strength, A.dehaze_haze);
    // sky (ProcessLowFrequency: SegmentSky on the dehazed image, then DarkenSky in place)
    sky::Consts sk;
    sky::State sst;
    sky::Params sp;
    if (in.sky) {
        if (!sky::consts_load(lib, sk, e)) return fail(err, "sky consts: " + e);
        sky::Model model;
        if (!sky::load_model(lib, model, e)) return fail(err, "sky model: " + e);
        sp.p1 = F.frp_680;
        sp.mode = F.frp_684;
        sp.white = 4095;
        if (!sky::sky_low_frequency(lib, model, sk, sp, tm.data(), SW, SH, sst, e)) {
            // SegmentSky failure: ProcessLowFrequency logs and continues without the sky steps
            sst.ok = false;
        }
        inf.sky_ok = sst.ok;
        inf.sky_ratio = sst.seg.ratio;
    }
    if (A.apply_global_curve) tab::global_curve(tm.data(), tm.size(), A.global_curve.data());
    if (A.lut3d_scale != 4095.0f) return fail(err, "3D LUT scale != 4095 is not reproduced");
    std::vector<int16_t> lo(3 * SN), out2(3 * SN);
    f71lf::apply_lut3d(tm.data(), SW, SH, A.lut3d.data(), lo.data());
    f71lf::apply_color_matrix(lo.data(), SW, SH, A.cm1, A.cm1_lo, A.cm1_hi, out2.data());
    if (in.look_vibrance != 1.0f || in.look_contrast != 1.0f || in.look_brightness != 1.0f) {
        const float white = 4095.0f, pivot = 0.46f, full = 0.30f;   // full: the chroma from which nothing is added
        std::vector<int16_t> curve(4096);
        for (int i = 0; i < 4096; ++i) {
            const float y0 = (float)i / white, c = in.look_contrast;
            const float y = in.look_brightness == 1.0f ? y0 : std::pow(y0, 1.0f / std::max(0.2f, in.look_brightness));
            const float o = y < pivot ? pivot * std::pow(y / pivot, c)
                                      : 1.0f - (1.0f - pivot) * std::pow((1.0f - y) / (1.0f - pivot), c);
            curve[(size_t)i] = (int16_t)std::lround(std::min(1.0f, std::max(0.0f, o)) * white);
        }
        for (size_t p = 0; p < SN; ++p) {
            int16_t &y = out2[p], &u = out2[SN + p], &v = out2[2 * SN + p];
            y = curve[(size_t)std::min(4095, std::max(0, (int)y))];
            const float fu = (float)u, fv = (float)v, ch = std::sqrt(fu * fu + fv * fv) / white;
            const float g = 1.0f + (in.look_vibrance - 1.0f) * std::max(0.0f, 1.0f - ch / full);
            u = (int16_t)std::lround(std::min(2047.0f, std::max(-2047.0f, fu * g)));
            v = (int16_t)std::lround(std::min(2047.0f, std::max(-2047.0f, fv * g)));
        }
    }
    // full-resolution sky luma denoise + composite into the denoised luma (guide of the upsampling)
    if (in.sky && sst.ok && sky::sky_denoise_enabled(sk, sp)) {
        float s2[4], r2[4];
        sky::sky_denoise_levels(sk, A.luma_strength, A.luma_revert, s2, r2);
        // app speed: the sky luma denoise only on the rows the composite reads (weight > 0; identical result: the
        // other rows of ld0 are left exactly as they are by the composite, and luma_denoise_rows == luma_denoise there)
        int sy0 = 0, sy1 = 0;
        sky::sky_rows(sk, sst, LW, LH, 1 << A.box_log2, sy0, sy1);
        if (sy1 > sy0) {
            sy0 = sy0 / 16 * 16;
            sy1 = std::min(LH, (sy1 + 15) / 16 * 16);
            std::vector<int16_t> ld1((size_t)LW * LH, 0);
            if (luma_denoise_rows(yuv.data(), YW, YH, s2, r2, A.luma_shot, A.luma_read, ld1.data(), LW, LH, sy0, sy1))
                return fail(err, "sky LumaDenoise rejected the sizes");
            sky::sky_composite(sk, sst, ld1.data(), LW, ld0.data(), LW, LW, LH, 1 << A.box_log2);
        }
    }
    yuv.clear();
    yuv.shrink_to_fit();
    GuidedConsts* gc = nullptr;
    if (!guided_consts_load(lib, gc, e)) return fail(err, "guided consts: " + e);
    std::unique_ptr<GuidedConsts, void (*)(GuidedConsts*)> gcu(gc, guided_consts_free);
    int OW = A.out_w, OH = A.out_h;
    std::vector<uint8_t> fin((size_t)OW * OH * 3);
    const int rc = guided_upsample_to_8bit(ld0.data(), LW, LH, small.data(), out2.data(), SW, SH, A.guided_factor,
                                           A.guided_curves, fin.data(), OW, OH, 3, (ptrdiff_t)3 * OW, 1, *gc);
    if (rc) return fail(err, "GuidedUpsampleTo8Bit failed");
    inf.ms_stages = ms_since(t1);
    if (in.look_sharpness > 0.0f) foreign::sharpen_rgb8(fin.data(), OW, OH, in.look_sharpness);
    if (in.resize) in.resize(fin, OW, OH);
    inf.out_w = OW;
    inf.out_h = OH;
    const auto t2 = Clock::now();

    // ---------------------------------------------------------------- JPEG
    f71j::JpegTables jt;
    if (!f71j::load_jpeg_tables(lib.path(), jt, e)) return fail(err, "jpeg tables: " + e);
    *jpeg = f71j::encode_jpeg(jt, fin.data(), OW, OH, in.jpeg_quality);
    inf.ms_jpeg = ms_since(t2);
    if (rgb8) rgb8->swap(fin);
    return true;
}

}  // namespace f71
