// Stage arguments of RCam 7.1.015's raw finishing (3-channel Low Light path), rebuilt from FinishRawParams.
// Our own C++17; the reference's constants are read from the 7.1 library at run time (f71::Lib, vaddr == file offset).
//
// Call chain reproduced here (addresses are 7.1.015 vaddrs):
//   FinishRaw 0x1169344: crop (FRP+0x6e4, empty -> whole input), output size (FRP+0x6f4/+0x6f8, <= 0 -> crop size),
//     rate = min((x1 - x0) / out_w, (y1 - y0) / out_h)
//   parameter preparation 0x116b130 (ProcessRawParams, "PRP"):
//     SNR 0x198b4e0, black / gains, noise pairs 0x199260c (-> 0x19856e8), box factor, denoise records,
//     CCM, sharpening curves, local-contrast map (0x128ef38 face mask), haze, HDR ratio / shadow
//   ProcessRaw 0x117d7b4: RgbRawToYuv gains, buffer sizes, noise propagation 0x1185848 / 0x11857f4, BoxDownsample
//   ProcessLowFrequency 0x11783ec: colour matrices 0x1183da0, ApplyGainMapAndCcm 0x1178064, HDR curves 0x123665c,
//     RunHdrAndLcaRaw 0x12389bc (levels, flags, lcf maps 0x1238560, partial fuse 0x1256f54), Dehaze 0x1184ed4,
//     global curve 0x1184cc4 (LUT 0x1967efc), 3D LUT 0x1178248, GuidedUpsampleTo8Bit.
// Every float operation follows the shipped instruction order (no FMA anywhere on these paths).
#include "tab71_args.h"
#include "f71_lib.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace f71 {
namespace tab {

namespace {

float lf(const Lib& lib, uint64_t a) { return lib.at<float>(a); }

// library addresses
constexpr uint64_t A_SNR_MSL_DEFAULT = 0x25326c;   // 0.18 (EstimateSnr: mean signal level from the gain)
constexpr uint64_t A_WHITE16 = 0x25333c;           // 16383.0 (ProcessRaw gains, ApplyGainMapAndCcm white)
constexpr uint64_t A_SHARP_DEF0 = 0x17aed0;        // (0, 0, 1, 1)  default sharpening curve, first 4 floats
constexpr uint64_t A_SHARP_DEF1 = 0x17e720;        // (2, 2, 3, 3)
constexpr uint64_t A_FACE_SCALE = 0x253498;        // 1.6 face rectangle scale (unused without faces)
constexpr uint64_t A_LCF_255 = 0x253510;           // 255.0
constexpr uint64_t A_CM0 = 0x690a44, A_CM1 = 0x690a68;   // YUV -> RGB, RGB -> YUV (3x3 floats)
constexpr uint64_t A_CM0_HI = 0x1179104;           // mov w4, #0x7fff
constexpr uint64_t A_CM0_LO = 0x117910c;           // mov w3, wzr
constexpr uint64_t A_CM1_LO = 0x117c98c;           // mov w3, #-0xfff
constexpr uint64_t A_CM1_HI = 0x117c990;           // mov w4, #0xfff
constexpr uint64_t A_LUT_SCALE = 0x253270;         // 4095.0 (s0 of Apply3DLut)
constexpr uint64_t A_LCF_LO = 0x253804, A_LCF_HI = 0x253168, A_DHS_LO = 0x253454, A_DHS_HI = 0x253808;
constexpr uint64_t A_DEFAULT_FUNCTOR_VPTR = 0x238a520;

// yuv noise propagation constants (0x1185848)
constexpr uint64_t A_YN_PAIR = 0x1789d8;    // (1.0, 0.0)
constexpr uint64_t A_YN_K1 = 0x2531a0;      // 0.7874
constexpr uint64_t A_YN_Q1 = 0x17b020;      // 0.2126, 0.7152, 0.0722, -0.1624
constexpr uint64_t A_YN_K2 = 0x25339c;      // -0.1321
constexpr uint64_t A_YN_K3 = 0x2535f0;      // -0.2341
constexpr uint64_t A_YN_Q2 = 0x17adc0;      // -0.5465, 0.7089, 0.99999, -0.9083
constexpr uint64_t A_YN_K4 = 0x253898;      // 1.3087
constexpr uint64_t A_YN_K5 = 0x2534a0;      // -0.0917

int32_t sat_i32(double v) {
    if (std::isnan(v)) return 0;
    if (v >= 2147483647.0) return INT32_MAX;
    if (v <= -2147483648.0) return INT32_MIN;
    return (int32_t)v;
}
int32_t fcvtps(float f) { return sat_i32(std::ceil((double)f)); }
int32_t fcvtzs(float f) { return sat_i32((double)f); }

// records of n floats (key + n - 1 values) sorted by key (prep 0x116b4d8 / 0x116b5ac / 0x116bd08):
// x <= first key -> first record; x < last key -> upper_bound + lerp a*(1-t) + b*t (0x125d244 / 0x125d174);
// otherwise the last record.  Returns false for an empty table.
bool rec_lookup(const std::vector<float>& tab, int n, float x, float* out) {
    const size_t cnt = tab.size() / (size_t)n;
    if (cnt == 0) return false;
    const float* first = tab.data();
    const float* last = tab.data() + (cnt - 1) * n;
    if (x <= first[0]) { std::memcpy(out, first + 1, sizeof(float) * (n - 1)); return true; }
    if (!(x < last[0])) { std::memcpy(out, last + 1, sizeof(float) * (n - 1)); return true; }
    size_t lo = 0, len = cnt;
    while (len) {
        const size_t h = len >> 1;
        if (tab[(lo + h) * n] <= x) { lo = lo + h + 1; len = len - h - 1; }
        else len = h;
    }
    const float* b = tab.data() + lo * n;
    const float* a = b - n;
    const float d = x - a[0];
    const float t = d / (b[0] - a[0]);
    const float u = 1.0f - t;
    for (int k = 1; k < n; ++k) out[k - 1] = a[k] * u + b[k] * t;
    return true;
}

// pairs (key, value): x <= first key -> first value; last key <= x -> last value; else lerp; empty -> 0
float pair_lookup(const std::vector<float>& tab, float x) {
    const size_t cnt = tab.size() / 2;
    if (!cnt) return 0.0f;
    if (x <= tab[0]) return tab[1];
    if (tab[2 * cnt - 2] <= x) return tab[2 * cnt - 1];
    size_t lo = 0, len = cnt;
    while (len) {
        const size_t h = len >> 1;
        if (tab[2 * (lo + h)] <= x) { lo = lo + h + 1; len = len - h - 1; }
        else len = h;
    }
    const float* b = tab.data() + 2 * lo;
    const float* a = b - 2;
    const float t = (x - a[0]) / (b[0] - a[0]);
    return b[1] * t + a[1] * (1.0f - t);
}

// gflags (double, default 1.0) multiplied in by the prep code: v = (float)(1.0 * (double)v)
float gflag1(float v) { return (float)(1.0 * (double)v); }

// local-contrast map resize (0x1238560): nearest sample, (W/2 + x*Ws)/W clamped
void lcf_resize(const std::vector<uint8_t>& src, int Ws, int Hs, int W, int H, std::vector<uint8_t>& out) {
    out.assign((size_t)W * H, 0);
    for (int y = 0; y < H; ++y) {
        int sy = H ? (H / 2 + y * Hs) / H : 0;
        sy = std::max(0, std::min(sy, Hs - 1));
        for (int x = 0; x < W; ++x) {
            int sx = W ? (W / 2 + x * Ws) / W : 0;
            sx = std::max(0, std::min(sx, Ws - 1));
            out[(size_t)y * W + x] = src[(size_t)sy * Ws + sx];
        }
    }
}

// value of "mov wD, #imm" encoded as ORR wD, wzr, #bitmask-immediate (32-bit); returns false if not that form
bool orr_imm32(uint32_t w, uint32_t* out) {
    if ((w & 0xff8003e0u) != 0x32000000u + 0x3e0u) return false;   // sf=0, opc=01 (ORR), N=0, Rn=wzr
    const uint32_t immr = (w >> 16) & 0x3f, imms = (w >> 10) & 0x3f;
    int len = -1;
    for (int b = 5; b >= 0; --b)
        if (!((imms >> b) & 1)) { len = b; break; }   // highest zero bit of NOT(imms) with N = 0
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    if (S == levels) return false;
    uint32_t welem = (S + 1 >= 32) ? 0xffffffffu : ((1u << (S + 1)) - 1);
    if (R) welem = ((welem >> R) | (welem << (esize - R))) & (esize == 32 ? 0xffffffffu : ((1u << esize) - 1));
    uint32_t v = 0;
    for (uint32_t i = 0; i < 32; i += esize) v |= welem << i;
    *out = v;
    return true;
}

bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ pieces
float estimate_snr(const Lib& lib, float net_gain, float msl, const float noise8[8], int bayer, bool* ok) {
    if (ok) *ok = (bayer == 5);
    if (bayer != 5) return 0.0f;   // the 3-channel path requires kNone (CHECK in FinishRaw / prep)
    const float S = noise8[2], O = noise8[3];   // FrameMetadata+0xa8: the second (shot, read) pair
    if (msl < 0.0f) msl = (net_gain > 0.0f) ? lf(lib, A_SNR_MSL_DEFAULT) / net_gain : lf(lib, A_SNR_MSL_DEFAULT);
    const float v = O + S * msl;
    return msl / std::sqrt(v);
}

// 4 channels: the noise pairs are put in RGGB order (BGGR [3,2,1,0], GRBG [1,0,3,2], GBRG [2,3,0,1]), then the two
// green pairs are averaged: S = (S1 + S2) * 0.5, O = (O1 + O2) * 0.5.
float estimate_snr4(const Lib& lib, float net_gain, float msl, const float noise8[8], int bayer) {
    int ord[4] = {0, 1, 2, 3};
    if (bayer == 2) { ord[0] = 3; ord[1] = 2; ord[2] = 1; ord[3] = 0; }
    else if (bayer == 3) { ord[0] = 1; ord[1] = 0; ord[2] = 3; ord[3] = 2; }
    else if (bayer == 4) { ord[0] = 2; ord[1] = 3; ord[2] = 0; ord[3] = 1; }
    const float S = (noise8[2 * ord[1]] + noise8[2 * ord[2]]) * 0.5f;
    const float O = (noise8[2 * ord[1] + 1] + noise8[2 * ord[2] + 1]) * 0.5f;
    if (msl < 0.0f) msl = (net_gain > 0.0f) ? lf(lib, A_SNR_MSL_DEFAULT) / net_gain : lf(lib, A_SNR_MSL_DEFAULT);
    const float v = O + S * msl;
    return msl / std::sqrt(v);
}

void scale_noise_pair(float g, float pair[2]) {
    const double d1 = (double)g;
    const float gg = g * g;
    const double d0 = (double)gg;
    const double r = (d0 + 0.0) / (d1 + 0.0);
    pair[0] = (float)(r * (double)pair[0]);
    pair[1] = (float)(d0 * (double)pair[1]);
}

// 0x1185848: noise of the RGB channels (shot S_c, read O_c pairs, in6 = S0 O0 S1 O1 S2 O2) propagated through
// the RGB -> YUV transform, scaled by s0.  out[0..2] = read (Y, U, V), out[3..11] = shot 3x3.
void rgb_noise_to_yuv(const Lib& lib, float s0, const float in6[6], float out12[12]) {
    const float c1 = lf(lib, A_YN_PAIR), c0 = lf(lib, A_YN_PAIR + 4);
    const float q10 = lf(lib, A_YN_Q1), q11 = lf(lib, A_YN_Q1 + 4), q12 = lf(lib, A_YN_Q1 + 8),
                q13 = lf(lib, A_YN_Q1 + 12);
    const float q20 = lf(lib, A_YN_Q2), q21 = lf(lib, A_YN_Q2 + 4), q22 = lf(lib, A_YN_Q2 + 8),
                q23 = lf(lib, A_YN_Q2 + 12);
    const float t16 = c1 / s0;
    const float t17 = c0 / s0;
    const float t18 = lf(lib, A_YN_K1) / s0;
    const float t19 = q10 * s0;
    const float t20 = q11 * s0;
    const float t21 = q12 * s0;
    const float t22 = q13 * s0;
    const float t23 = lf(lib, A_YN_K2) / s0;
    const float t24 = lf(lib, A_YN_K3) / s0;
    const float t25 = q20 * s0;
    const float t26 = q21 * s0;
    const float t27 = q22 * s0;
    const float t28 = q23 * s0;
    const float t29 = lf(lib, A_YN_K4) / s0;
    const float t30 = s0 * lf(lib, A_YN_K5);
    const float* x0 = in6;
    const float t31 = t19 * t19, t32 = t20 * t20, t33 = t21 * t21, t34 = t22 * t22, t35 = t25 * t25;
    const float t36 = t26 * t26, t37 = t27 * t27, t38 = t28 * t28, t39 = t30 * t30;
    const float t43 = x0[0] * t31, t44 = t34 * x0[0], t45 = x0[2] * t32, t46 = x0[4] * t33;
    const float t47 = t35 * x0[2], t48 = x0[2] * t35, t49 = x0[4] * t36, t50 = t36 * x0[4];
    const float t51 = t16 * t45, t52 = t23 * t45, t53 = t45 * t24, t54 = t43 * t18, t55 = t16 * t43;
    const float t56 = t17 * t43, t57 = t16 * t46, t58 = t29 * t46, t59 = t46 * t17, t60 = t49 * t16;
    const float t61 = t29 * t50, t62 = t17 * t50;
    const float t63 = t54 + 0.0f, t64 = t63 + t53, t65 = t44 * t16, t66 = t55 + 0.0f, t67 = t56 + 0.0f;
    const float t68 = t48 * t16, t69 = t65 + 0.0f, t70 = t66 + t51, t71 = t67 + t52, t72 = t69 + t68;
    const float t73 = t17 * t44, t74 = t18 * t44, t75 = t23 * t47, t76 = t24 * t47;
    const float t77 = t73 + 0.0f, t78 = t74 + 0.0f, t79 = t70 + t57, t80 = t71 + t58, t81 = t64 + t59;
    const float t82 = t72 + t60, t83 = t77 + t75, t84 = t78 + t76, t85 = t83 + t61, t86 = t84 + t62;
    const float t90 = t31 * x0[1], t91 = t34 * x0[1], t92 = t32 * x0[3], t93 = t35 * x0[3];
    const float t94 = t90 + 0.0f, t95 = t91 + 0.0f, t96 = t33 * x0[5], t97 = t36 * x0[5];
    const float t98 = t94 + t92, t99 = t95 + t93, t100 = t98 + t96, t101 = t99 + t97;
    const float t102 = t37 * x0[0], t103 = t38 * x0[2], t104 = t16 * t102, t105 = t17 * t102;
    const float t106 = t102 * t18, t107 = t39 * x0[4], t108 = t16 * t103, t109 = t23 * t103, t110 = t103 * t24;
    const float t111 = t104 + 0.0f, t112 = t105 + 0.0f, t113 = t106 + 0.0f, t114 = t16 * t107;
    const float t115 = t29 * t107, t116 = t107 * t17, t117 = t111 + t108, t118 = t112 + t109;
    const float t119 = t113 + t110, t120 = t117 + t114, t121 = t118 + t115, t122 = t119 + t116;
    const float t123 = t37 * x0[1], t124 = t38 * x0[3], t125 = t123 + 0.0f, t126 = t125 + t124;
    const float t127 = t39 * x0[5], t128 = t126 + t127;
    out12[0] = t100; out12[1] = t101; out12[2] = t128;
    out12[3] = t79; out12[4] = t80; out12[5] = t81; out12[6] = t82; out12[7] = t85; out12[8] = t86;
    out12[9] = t120; out12[10] = t121; out12[11] = t122;
}

// 0x11857f4: every one of the 12 noise values times 1 / s (0x1985780 divides the pair (1, 1) by s)
void chroma_noise_scale(float s, float io12[12]) {
    const float a = 1.0f / s, b = 1.0f / s;
    for (int i = 0; i < 3; ++i) io12[i] = io12[i] * b;
    for (int i = 3; i < 12; ++i) io12[i] = io12[i] * a;
}

// ------------------------------------------------------------------------------------------------ everything
// 0x127db88 (ProcessRaw, PRP+0x124 rate > 1): two 4-level arrays (in8[0..3], in8[4..7]) shifted by l = log2f(rate)
// levels with linear interpolation: c = ceil(l), t = l - c + 1; out[k] = (1 - t) * a[max(c - 1 + k, 0)] +
// t * a[max(c + k, 0)], entries past index 3 read 0.
void rate_shift4(const float in8[8], float rate, float out8[8]) {
    const float l = (float)std::log2((double)rate);
    const int c = fcvtps(l);
    const float t = (l - (float)c) + 1.0f, u = 1.0f - t;
    auto at = [&](int i, int h) -> float {
        if (i < 0) i = 0;
        return i > 3 ? 0.0f : in8[4 * h + i];
    };
    for (int h = 0; h < 2; ++h)
        for (int k = 0; k < 4; ++k) out8[4 * h + k] = u * at(c - 1 + k, h) + t * at(c + k, h);
}

// 0x127dd60: the same shift over the 3 sharpening records of 8 floats (curve = band); records past index 2 read
// {0, 0, 0, 0, 0, 0, 1, 1}.
void rate_shift_curves(const float in24[24], float rate, float out24[24]) {
    static const float def[8] = {0, 0, 0, 0, 0, 0, 1, 1};
    const float l = (float)std::log2((double)rate);
    const int c = fcvtps(l);
    const float t = (l - (float)c) + 1.0f, u = 1.0f - t;
    auto rec = [&](int i) -> const float* {
        if (i < 0) i = 0;
        return i < 3 ? in24 + 8 * i : def;
    };
    float out[24];
    for (int j = 0; j < 3; ++j) {
        const float* a = rec(c - 1 + j);
        const float* b = rec(c + j);
        for (int e = 0; e < 8; ++e) out[8 * j + e] = u * a[e] + t * b[e];
    }
    std::memcpy(out24, out, sizeof out);
}

bool build_process_raw_args(const Lib& lib, const FrpInput& in, StageArgs* o, std::string* err) {
    *o = StageArgs();
    // ---- paths we do not reproduce
    const bool b4 = in.in_channels == 4;   // 4 channels: method-0 MergeResult (half-resolution Bayer planes)
    if (in.in_channels != 3 && !b4) return fail(err, "num_channels must be 3 or 4 (FinishRaw CHECK)");
    if (!b4 && in.bayer_pattern != 5) return fail(err, "3-channel input requires bayer pattern kNone (5): the reference CHECK-fails");
    if (b4 && in.flare_detection) return fail(err, "4 channels with flare detection (FRP+0x108) is not reproduced");
    if (in.has_faces) return fail(err, "face rectangles (local-contrast face mask 0x128ef38) are not reproduced");
    if (in.has_extra_lcf_map) return fail(err, "extra local-contrast map at FRP+0x720 is not reproduced");
    if (in.finish_mode == 1) return fail(err, "FinishRaw mode 1 (ProcessRaw w1 == 1: resampler 0x122b41c) is not reproduced");
    if (in.frp_6d0 == 2) return fail(err, "FRP+0x6d0 == 2 (CCM colour-space conversion) is not reproduced");
    if (!in.default_color_functor) return fail(err, "colour functor other than the reference's default lambda");
    if (in.in_w <= 0 || in.in_h <= 0) return fail(err, "bad input size");
    if (in.gm_c != in.in_channels || in.gm_w < 2 || in.gm_h < 2 || !in.gain_map)
        return fail(err, "gain map must have num_channels channels (ProcessRaw CHECK) and at least 2x2");

    // ---- FinishRaw: crop, output size, rate
    int x0 = in.crop_x0, x1 = in.crop_x1, y0 = in.crop_y0, y1 = in.crop_y1;
    // empty crop -> the whole input (4 channels: in full-resolution pixels, size << 1)
    if (!(x1 > x0 && y1 > y0)) { x0 = 0; x1 = in.in_w << (b4 ? 1 : 0); y0 = 0; y1 = in.in_h << (b4 ? 1 : 0); }
    if (in.out_w > 0 && in.out_h < 1) return fail(err, "output_width and output_height must be specified together");
    const int ow = in.out_w >= 1 ? in.out_w : x1 - x0;
    const int oh = in.out_h >= 1 ? in.out_h : y1 - y0;
    float rate = (float)(x1 - x0) / (float)ow;
    const float rh = (float)(y1 - y0) / (float)oh;
    if (!(rate <= rh)) rate = rh;
    o->rate = rate;
    o->out_w = ow;
    o->out_h = oh;
    if (rate < 1.0f) return fail(err, "downsample rate < 1 (ProcessRaw CHECK)");

    // ---- prep 0x116b130
    bool ok = true;
    const float snr = b4 ? estimate_snr4(lib, in.frp_6d8, in.mean_signal_level, in.noise, in.bayer_pattern)
                         : estimate_snr(lib, in.frp_6d8, in.mean_signal_level, in.noise, in.bayer_pattern, &ok);
    o->snr = snr;
    const int nch = b4 ? 4 : 3;
    float prp_black[4], prp_gain[4];
    for (int c = 0; c < nch; ++c) {
        prp_black[c] = in.black[c];
        prp_gain[c] = in.frp_6d8 * in.wb_gains[c];
    }
    const float white_f = (float)in.white_level;
    for (int c = 0; c < 4; ++c) {
        float p[2] = {in.noise[2 * c], in.noise[2 * c + 1]};
        scale_noise_pair(white_f - in.black[c], p);
        o->prp_noise[2 * c] = p[0];
        o->prp_noise[2 * c + 1] = p[1];
    }
    if (b4) {
        // 4 channels: black levels and noise pairs from CFA position order to RGGB colour order (the gains are
        // already in colour order): BGGR [3,2,1,0], GRBG [1,0,3,2], GBRG [2,3,0,1]
        int ord[4] = {0, 1, 2, 3};
        if (in.bayer_pattern == 2) { ord[0] = 3; ord[1] = 2; ord[2] = 1; ord[3] = 0; }
        else if (in.bayer_pattern == 3) { ord[0] = 1; ord[1] = 0; ord[2] = 3; ord[3] = 2; }
        else if (in.bayer_pattern == 4) { ord[0] = 2; ord[1] = 3; ord[2] = 0; ord[3] = 1; }
        float bk[4], nz[8];
        for (int c = 0; c < 4; ++c) {
            bk[c] = prp_black[ord[c]];
            nz[2 * c] = o->prp_noise[2 * ord[c]];
            nz[2 * c + 1] = o->prp_noise[2 * ord[c] + 1];
        }
        std::memcpy(prp_black, bk, sizeof bk);
        std::memcpy(o->prp_noise, nz, sizeof nz);
    }
    // box factor: fcvtps(log2f(4 / frp_6fc)) clamped to [1, 2]; gflag override unset (-1)
    int bl = fcvtps((float)std::log2((double)(4.0f / in.frp_6fc)));
    bl = bl < 2 ? bl : 2;
    bl = bl > 1 ? bl : 1;
    o->box_log2 = bl;
    // denoise records
    float lv[8], cv[8];
    if (!rec_lookup(in.luma_recs, 9, snr, lv)) { for (int k = 0; k < 4; ++k) { lv[k] = 1.0f; lv[4 + k] = 0.0f; } }
    if (!rec_lookup(in.chroma_recs, 9, snr, cv)) { for (int k = 0; k < 4; ++k) { cv[k] = 1.0f; cv[4 + k] = 0.0f; } }
    lv[0] = pair_lookup(in.luma0_scale_pairs, in.frp_6fc) * lv[0];
    for (int k = 0; k < 4; ++k) lv[4 + k] = lv[4 + k] * in.revert_scale;
    for (int k = 0; k < 8; ++k) lv[k] = gflag1(lv[k]);
    for (int k = 0; k < 4; ++k) cv[k] = gflag1(cv[k]);
    for (int k = 0; k < 4; ++k) {
        o->luma_strength[k] = lv[k];
        o->luma_revert[k] = lv[4 + k];
        o->chroma_strength[k] = cv[k];
        o->prp_chroma_extra[k] = cv[4 + k];
    }
    std::memcpy(o->prp_luma, lv, sizeof lv);
    std::memcpy(o->prp_chroma, cv, sizeof cv);
    for (int c = 0; c < 3; ++c) o->prp_gain[c] = prp_gain[c];
    o->prp_yuv_pair = pair_lookup(in.yuv_param_pairs, snr);
    // CCM (frame rgb2rgb, row major) as ApplyGainMapAndCcm takes it: ccm[i + 3 j] = M[i][j]
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o->ccm[i + 3 * j] = in.rgb2rgb[3 * i + j];
    o->highlight_compress = in.highlight_compress;
    o->dehaze_strength = gflag1(1.0f);
    o->dehaze_haze = (in.frp_688 * in.frp_6d8) * in.frp_6dc;
    // sharpening curves: 3 curves x 4 knots x (x, y)
    float cur[24];
    if (!rec_lookup(in.sharpen_recs, 25, snr, cur)) {
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 4; ++k) {
                cur[8 * c + k] = lf(lib, A_SHARP_DEF0 + 4 * k);
                cur[8 * c + 4 + k] = lf(lib, A_SHARP_DEF1 + 4 * k);
            }
    }
    const float blend = gflag1(pair_lookup(in.sharpen_blend_pairs, in.frp_6fc));
    for (int i = 0; i < 12; ++i) cur[2 * i + 1] = cur[2 * i] + (cur[2 * i + 1] - cur[2 * i]) * blend;
    std::memcpy(o->sharpen_raw, cur, sizeof cur);
    // local-contrast map: ~64 cells along the long output side, 255 * (1 - face mask) (no faces: 255)
    const int mx = ow > oh ? ow : oh;
    int cw = mx ? ((mx >> 1) + ow * 64) / mx : 0, ch = mx ? ((mx >> 1) + oh * 64) / mx : 0;
    if (cw < 2) cw = 1;
    if (ch < 2) ch = 1;
    o->lcf_w = cw;
    o->lcf_h = ch;
    std::vector<uint8_t> lcf_base;
    {
        (void)A_FACE_SCALE;
        const float v = (1.0f - 0.0f) * lf(lib, A_LCF_255);
        int iv = (v <= 0.0f) ? -fcvtzs(0.5f - v) : fcvtzs(v + 0.5f);
        if (iv > 0xfe) iv = 0xff;
        if (iv < 0) iv = 0;
        lcf_base.assign((size_t)cw * ch, (uint8_t)iv);
    }

    // ---- ProcessRaw 0x117d7b4
    const float w = (float)in.white_level;
    const float wk = lf(lib, A_WHITE16) / w;
    float maxblack = prp_black[0];
    for (int c = 1; c < nch; ++c)
        if (maxblack < prp_black[c]) maxblack = prp_black[c];
    const float k = wk * (w / (w - maxblack));
    float gains4[4];
    for (int c = 0; c < nch; ++c) gains4[c] = k * prp_gain[c];
    for (int c = 0; c < 3; ++c) {
        o->yuv_black[c] = prp_black[c];
        o->yuv_gains[c] = gains4[c];
    }
    float clip = prp_gain[0];
    for (int c = 1; c < nch; ++c)
        if (prp_gain[c] < clip) clip = prp_gain[c];
    // 4 channels: rate >= 2 selects BayerRawToYuv2x with the rate halved (not reproduced)
    if (b4 && rate >= 2.0f) return fail(err, "4 channels with downsample rate >= 2 (BayerRawToYuv2x) is not reproduced");
    const float r9 = rate;
    if (b4) {
        o->bayer4 = true;
        o->cfa = in.bayer_pattern;
        // FinishRaw halves the full-resolution crop for 4 channels (0x19b2090: fcvtzs(x * 0.5)); the planes are
        // handed over with their origin at the crop corner
        o->raw_min_x = -(int)((float)x0 * 0.5f);
        o->raw_min_y = -(int)((float)y0 * 0.5f);
        for (int c = 0; c < 4; ++c) {
            o->b2y_black[c] = prp_black[c];
            o->b2y_gains[c] = gains4[c];
            o->b2y_shot[c] = o->prp_noise[2 * c];
            o->b2y_read[c] = o->prp_noise[2 * c + 1];
        }
        o->b2y_s0 = o->prp_yuv_pair;   // PRP+0x48
    }
    const long sw = std::lround(r9 * (float)ow), sh = std::lround(r9 * (float)oh);
    if ((ow & 1) || (oh & 1)) return fail(err, "output size must be even (ProcessRaw CHECK)");
    o->yuv_w = (int)((sw + 127) & ~127L);
    o->yuv_h = (int)((sh + 15) & ~15L);
    // 0x117e588: output size != lround(rate * output size) -> BilinearDownsample 0x119e714 (s0 = rate) to the
    // padded output size, and 0x11857f4(yuv noise, 4.0) divides all 12 propagated noise values by 4
    o->resample = !((long)ow == sw && (long)oh == sh);
    o->luma_w = o->resample ? ((ow + 127) & ~127) : o->yuv_w;
    o->luma_h = o->resample ? ((oh + 15) & ~15) : o->yuv_h;
    // noise: PRP pairs of channels 0..2 scaled by the RgbRawToYuv gains, propagated to YUV
    float in6[6];
    if (b4) {
        // 4 channels (RawToYuv 0x1176c40): pairs (p0, mean(p1, p2), p3) scaled by (g0, mean(g1, g2), g3)
        const float* q = o->prp_noise;
        float pr[3][2] = {{q[0], q[1]}, {(q[2] + q[4]) * 0.5f, (q[3] + q[5]) * 0.5f}, {q[6], q[7]}};
        const float gg[3] = {gains4[0], (gains4[1] + gains4[2]) * 0.5f, gains4[3]};
        for (int c = 0; c < 3; ++c) {
            scale_noise_pair(gg[c], pr[c]);
            in6[2 * c] = pr[c][0];
            in6[2 * c + 1] = pr[c][1];
        }
    } else {
        for (int c = 0; c < 3; ++c) {
            float p[2] = {o->prp_noise[2 * c], o->prp_noise[2 * c + 1]};
            scale_noise_pair(o->yuv_gains[c], p);
            in6[2 * c] = p[0];
            in6[2 * c + 1] = p[1];
        }
    }
    rgb_noise_to_yuv(lib, 1.0f, in6, o->yuv_noise);
    if (o->resample) chroma_noise_scale(4.0f, o->yuv_noise);   // fmov s0, #4.0 at 0x117e660
    // 0x117ee98: PRP+0x124 (rate) > 1 -> luma (PRP+0x50), chroma (PRP+0x70) and sharpening (PRP+0x2f0) arrays
    // shifted by log2(rate) levels (0x127db88, 0x127dd60)
    float sharp[24];
    std::memcpy(sharp, cur, sizeof sharp);
    if (rate > 1.0f) {
        float t8[8];
        rate_shift4(o->prp_luma, rate, t8);
        for (int k = 0; k < 4; ++k) { o->luma_strength[k] = t8[k]; o->luma_revert[k] = t8[4 + k]; }
        rate_shift4(o->prp_chroma, rate, t8);
        for (int k = 0; k < 4; ++k) o->chroma_strength[k] = t8[k];
        rate_shift_curves(cur, rate, sharp);
    }
    o->luma_read = o->yuv_noise[0];
    o->luma_shot = o->yuv_noise[3];
    const int F = 1 << o->box_log2;
    o->lr_w = (ow / F) & ~1;
    o->lr_h = (oh / F) & ~1;
    if (o->lr_w < 2 || o->lr_h < 2) return fail(err, "low-resolution image too small");
    {
        float t[12];
        std::memcpy(t, o->yuv_noise, sizeof t);
        chroma_noise_scale((float)(F << o->box_log2), t);
        for (int i = 0; i < 3; ++i) o->chroma_read[i] = t[i];
        for (int i = 0; i < 9; ++i) o->chroma_shot[i] = t[3 + i];
    }

    // ---- ProcessLowFrequency 0x11783ec
    // colour matrices (wrapper 0x1183da0 copies the 3x3 rodata buffer element-wise)
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            o->cm0[3 * y + x] = lf(lib, A_CM0 + 4 * (3 * x + y));
            o->cm1[3 * y + x] = lf(lib, A_CM1 + 4 * (3 * x + y));
        }
    if (lib.insn(A_CM0_LO) != 0x2a1f03e3u) return fail(err, "unexpected instruction at 0x117910c");
    uint32_t v0, v1, v2;
    if (!orr_imm32(lib.insn(A_CM0_HI), &v0) || !orr_imm32(lib.insn(A_CM1_LO), &v1) ||
        !orr_imm32(lib.insn(A_CM1_HI), &v2))
        return fail(err, "unexpected colour-matrix clamp instructions");
    const int16_t cm0_hi = (int16_t)v0, cm1_lo = (int16_t)v1, cm1_hi = (int16_t)v2;
    for (int c = 0; c < 3; ++c) {
        o->cm0_lo[c] = 0; o->cm0_hi[c] = cm0_hi;
        o->cm1_lo[c] = cm1_lo; o->cm1_hi[c] = cm1_hi;
    }
    // ApplyGainMapAndCcm (0x1178064): gain map planar (3, h, w)
    o->gm_w = in.gm_w;
    o->gm_h = in.gm_h;
    o->gain_map.resize((size_t)3 * in.gm_w * in.gm_h);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < in.gm_h; ++y)
            for (int x = 0; x < in.gm_w; ++x) {
                const float* g = in.gain_map + x * in.gm_sx + y * in.gm_sy;
                // 4 channels (0x11840d8): (c0, (c1 + c2) * 0.5, c3)
                const float v = !b4 ? g[c * in.gm_sc]
                                    : c == 0 ? g[0] : c == 2 ? g[3 * in.gm_sc] : (g[in.gm_sc] + g[2 * in.gm_sc]) * 0.5f;
                o->gain_map[((size_t)c * in.gm_h + y) * in.gm_w + x] = v;
            }
    o->gm_white = lf(lib, A_WHITE16);
    o->gm_rate_x = (float)(in.gm_w - 1) / (float)(o->lr_w - 1);
    o->gm_rate_y = (float)(in.gm_h - 1) / (float)(o->lr_h - 1);
    o->gm_clip = clip;
    o->gm_out_scale = 0.25f;   // fmov s1, #0.25 at 0x1179a60
    // HDR tone / weight curves
    const int n = hdr_curves(lib, in.frp_6dc, in.frp_6e0, in.has_faces, &o->tone_curves, &o->weight_curves);
    if (n < 0) return fail(err, "HDR curve generator CHECK failed (hdr_ratio < 0.999 or split check)");
    o->n_exp = n;
    o->g2l.resize(4096);
    {
        uint16_t g2l[4096], gc[4096];
        hdr_static_luts(lib, nullptr, g2l, gc);
        for (int i = 0; i < 4096; ++i) o->g2l[i] = (int16_t)g2l[i];
        o->global_curve.assign(gc, gc + 4096);
    }
    // exposure-fusion levels (RunHdrAndLcaRaw 0x12389bc)
    {
        const int W = o->lr_w, H = o->lr_h;
        float f = (float)std::log2((double)((float)std::min(W, H) * 0.5f));
        if (f <= 1.0f) f = 1.0f;
        float ip;
        const float frac = std::modf(f, &ip);
        const int nlev = (int)ip + (frac > 0.0f ? 1 : 0);
        const float llo = lf(lib, A_LCF_LO), lhi = lf(lib, A_LCF_HI), dlo = lf(lib, A_DHS_LO),
                    dhi = lf(lib, A_DHS_HI);
        for (int lev = 0; lev < nlev; ++lev) {
            FusionLevel L;
            const int d = 1 << lev;
            L.w = (d - 1 + W) / d;
            L.h = (d - 1 + H) / d;
            const float s = 1.0f / (float)std::max(L.w, L.h);
            L.lcf = llo <= s && s <= lhi;
            L.dhs = dlo <= s && s <= dhi;
            if (L.lcf) lcf_resize(lcf_base, cw, ch, L.w, L.h, L.lcf_map);
            o->levels.push_back(std::move(L));
        }
        if (frac > 0.0f && nlev >= 2) {
            o->partial_fuse_level = nlev - 1;
            o->partial_fuse_amount = 1.0f - frac;
        }
    }
    // The global curve runs in sky mode too: ProcessLowFrequency jumps to the same curve code (LAB_0127ba30) after
    // SegmentSky / DarkenSky (observed on every sky oracle run: gcurve_out == lut[gcurve_in], same LUT).
    o->apply_global_curve = true;
    // 3D LUT (0x1178248 -> 0x1183a74 with the colour functor)
    o->lut3d.resize((size_t)3 * 17 * 17 * 17);
    build_lut3d(lib, in.awb_aux, in.sat_lo, in.sat_hi, o->lut3d.data());
    o->lut3d_scale = lf(lib, A_LUT_SCALE);
    // GuidedUpsampleTo8Bit: factor and the sharpening curves (stage layout [x|y][band][knot])
    o->guided_factor = F;
    for (int b = 0; b < 3; ++b)
        for (int kk = 0; kk < 4; ++kk) {
            o->guided_curves[b * 4 + kk] = sharp[b * 8 + kk * 2];
            o->guided_curves[12 + b * 4 + kk] = sharp[b * 8 + kk * 2 + 1];
        }
    (void)ok;
    (void)A_DEFAULT_FUNCTOR_VPTR;
    return true;
}

}  // namespace tab
}  // namespace f71
