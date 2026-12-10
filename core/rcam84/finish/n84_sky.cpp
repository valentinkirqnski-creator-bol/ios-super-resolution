// SegmentSky front end (steps a..e of n84_sky.h).  OpenCV (cvx 3.4) resize semantics re-derived and checked value
// for value against Google's code in the emulator (tests/t_sky_seg.cpp).
#include "n84_sky.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sky {
namespace {
// round-to-nearest-ties-away float -> int (AArch64 FCVTAS)
inline int fcvtas(float v) { return (int)std::lround(v); }
// OpenCV saturate_cast<short>(float): cvRound = round half to even (FCVTNS)
inline int cv_round(float v) { return (int)std::nearbyint(v); }

struct XTab { std::vector<int> ofs; std::vector<float> a0, a1; int xmax; };
// OpenCV resize() x table for INTER_LINEAR (ksize 2): border columns get fx = 0 with sx clamped into range
XTab x_table(int sw, int dw) {
    XTab t;
    const double scale = 1.0 / ((double)dw / sw);
    t.xmax = dw;
    for (int dx = 0; dx < dw; ++dx) {
        float fx = (float)((dx + 0.5) * scale - 0.5);
        int sx = (int)std::floor(fx);
        fx -= (float)sx;
        if (sx < 0) { fx = 0.f; sx = 0; }
        if (sx + 1 >= sw) { t.xmax = std::min(t.xmax, dx); if (sx >= sw - 1) { fx = 0.f; sx = sw - 1; } }
        t.ofs.push_back(sx); t.a0.push_back(1.f - fx); t.a1.push_back(fx);
    }
    return t;
}
// y table: no clamping of fy (rows are clamped when fetched)
void y_table(int sh, int dh, std::vector<int>& ofs, std::vector<float>& b0, std::vector<float>& b1) {
    const double scale = 1.0 / ((double)dh / sh);
    for (int dy = 0; dy < dh; ++dy) {
        float fy = (float)((dy + 0.5) * scale - 0.5);
        const int sy = (int)std::floor(fy);
        fy -= (float)sy;
        ofs.push_back(sy); b0.push_back(1.f - fy); b1.push_back(fy);
    }
}
}  // namespace

void gamma_lut_u8(int white, float gamma, std::vector<uint8_t>& lut) {
    lut.assign(white + 1, 0);
    const float inv = 1.f / gamma;
    for (int i = 0; i <= white; ++i) {
        // powf as the emulated libm evaluates it: pow in double, rounded once to float
        const float p = (float)std::pow((double)((float)i / (float)white), (double)inv);
        lut[i] = (uint8_t)fcvtas(p * 255.f);
    }
}

void cv_resize_linear_u8c3(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    const int cn = 3;
    const XTab xt = x_table(sw, dw);
    std::vector<int> ya; std::vector<float> yb0, yb1;
    y_table(sh, dh, ya, yb0, yb1);
    std::vector<short> ia0(dw), ia1(dw);
    for (int dx = 0; dx < dw; ++dx) { ia0[dx] = (short)cv_round(xt.a0[dx] * 2048.f); ia1[dx] = (short)cv_round(xt.a1[dx] * 2048.f); }
    auto hrow = [&](int sy, std::vector<int>& D) {
        const uint8_t* S = src + (size_t)sy * sw * cn;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = xt.ofs[dx] * cn;
            for (int k = 0; k < cn; ++k) {
                if (dx < xt.xmax) D[dx * cn + k] = S[sx + k] * ia0[dx] + S[sx + k + cn] * ia1[dx];
                else D[dx * cn + k] = S[sx + k] * 2048;
            }
        }
    };
    const int width = dw * cn;
    std::vector<int> S0(width), S1(width);
    const int vec_end = width - (width % 8);    // NEON VResizeLinearVec_32s8u covers multiples of 8 (16 then 8)
    for (int dy = 0; dy < dh; ++dy) {
        const int y0 = std::min(std::max(ya[dy], 0), sh - 1), y1 = std::min(std::max(ya[dy] + 1, 0), sh - 1);
        hrow(y0, S0); hrow(y1, S1);
        const int b0 = cv_round(yb0[dy] * 2048.f), b1 = cv_round(yb1[dy] * 2048.f);
        uint8_t* D = dst + (size_t)dy * width;
        for (int x = 0; x < width; ++x) {
            int v;
            if (x < vec_end) v = (((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2) >> 2;
            else v = (S0[x] * b0 + S1[x] * b1 + (1 << 21)) >> 22;
            D[x] = (uint8_t)std::min(std::max(v, 0), 255);
        }
    }
}

void cv_resize_linear_f32c1(const float* src, int sw, int sh, float* dst, int dw, int dh) {
    const XTab xt = x_table(sw, dw);
    std::vector<int> ya; std::vector<float> yb0, yb1;
    y_table(sh, dh, ya, yb0, yb1);
    std::vector<float> H((size_t)sh * dw);
    for (int y = 0; y < sh; ++y) {
        const float* S = src + (size_t)y * sw;
        float* D = H.data() + (size_t)y * dw;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = xt.ofs[dx];
            if (dx < xt.xmax) D[dx] = S[sx] * xt.a0[dx] + S[sx + 1] * xt.a1[dx];
            else D[dx] = S[sx];
        }
    }
    for (int dy = 0; dy < dh; ++dy) {
        const int y0 = std::min(std::max(ya[dy], 0), sh - 1), y1 = std::min(std::max(ya[dy] + 1, 0), sh - 1);
        const float *R0 = H.data() + (size_t)y0 * dw, *R1 = H.data() + (size_t)y1 * dw;
        float* D = dst + (size_t)dy * dw;
        for (int x = 0; x < dw; ++x) D[x] = R0[x] * yb0[dy] + R1[x] * yb1[dy];
    }
}

bool sky_ratio_brightness(const float* mask, int W, int H, const int16_t* img, float thresh, int scale,
                          float& ratio, float rgb[3]) {
    // 0x2439390: R, G, B summed in double over pixels with mask > thresh, then (float)sum / count / scale
    const size_t N = (size_t)W * H;
    int cnt = 0;
    double sr = 0.0, sg = 0.0;
    double sb = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (thresh < mask[i]) {
            ++cnt;
            if (img) {
                sr = sr + (double)img[i];
                sg = sg + (double)img[N + i];
                sb = sb + (double)img[2 * N + i];
            }
        }
    }
    ratio = (float)cnt / (float)(int64_t)N;
    if (!img || cnt < 1) return false;
    const float fc = (float)cnt, fs = (float)scale;
    rgb[0] = ((float)sr / fc) / fs;
    rgb[1] = ((float)sg / fc) / fs;
    rgb[2] = ((float)sb / fc) / fs;
    return true;
}

bool segment_sky_front(const Model& model, const int16_t* img, int W, int H, int interp, SegmentOut& o,
                       std::string& err) {
    if (interp != 1) { err = "sky: only INTER_LINEAR (1) is implemented for the network input resize"; return false; }
    o.W = W; o.H = H;
    std::vector<uint8_t> lut;
    gamma_lut_u8(4095, 2.2f, lut);
    const size_t N = (size_t)W * H;
    o.image_u8.resize(N * 3);
    for (size_t i = 0; i < N; ++i)
        for (int c = 0; c < 3; ++c) {
            const int v = img[c * N + i];
            o.image_u8[i * 3 + c] = lut[v < 0 ? 0 : v > 4095 ? 4095 : v];
        }
    o.net_in_u8.resize(256 * 256 * 3);
    cv_resize_linear_u8c3(o.image_u8.data(), W, H, o.net_in_u8.data(), 256, 256);
    float tab[256];
    for (int v = 0; v < 256; ++v) tab[v] = (float)v / 128.f + -1.f;
    std::vector<float> in(256 * 256 * 3);
    for (size_t i = 0; i < in.size(); ++i) in[i] = tab[o.net_in_u8[i]];
    if (!run_network(model, in, o.net_out, Arith::TFLiteCPU, err)) return false;
    o.mask_raw.resize(N);
    cv_resize_linear_f32c1(o.net_out.data(), 256, 256, o.mask_raw.data(), W, H);
    o.brightness_valid = sky_ratio_brightness(o.mask_raw.data(), W, H, img, 0.5f, 0x7fff, o.sky_ratio, o.brightness);
    return true;
}

}  // namespace sky

namespace sky {
// RefineSkyMask confidence (mask_refinement.cc, 0x26762b4 inner loop): distance of the probability from the
// uncertain band [lo, hi], mapped through d / (1 + (1/sharp - 2)(1 - d)) and clamped to [0.01, 1].
float refine_confidence(float p, float lo, float hi, float sharp) {
    const float one = 1.f;
    const float inv_lo = one / lo, inv_hi = one / (one - hi), k = one / sharp + -2.f;
    float d;
    if (p > hi) d = inv_hi * (p - hi);
    else if (!(p < lo)) d = 0.f;
    else d = inv_lo * (lo - p);
    float den = k * (one - d);
    den = den + one;
    float c = d / den;
    c = (c < 0.f) ? 0.f : (c > one ? one : c);
    const float lo_c = 0.01f;
    c = (c < lo_c) ? lo_c : (c > one ? one : c);
    return c;
}
}  // namespace sky

// ======================================================================== whole chain
#include "f84_params.h"
#include "n84_sky_gf.h"

namespace sky {
namespace {
float lerp1(float a, float b, float t) { const float u = 1.0f - t; const float p = u * a; const float q = b * t; return p + q; }
// ramp 0x211a764: clamp((x - lo) / (hi - lo), 0, 1)
float ramp(float x, float lo, float hi) {
    const float v = (x - lo) / (hi - lo);
    return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
}
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
}  // namespace

bool sky_consts_load(const f84::Lib& lib, SkyConsts& k, std::string& err) {
    // SegmentSky options: {lo, hi} at rodata 0x364c60, sharpness immediate (movz/movk 0x1fe1ed0/0x1fe1edc),
    // {spatial scale, luma smoothness} at 0x364c68, chroma smoothness immediate (0x1fe1f3c/0x1fe1f44)
    k.conf_lo = lib.at<float>(0x364c60);
    k.conf_hi = lib.at<float>(0x364c64);
    k.conf_sharp = bits_f((uint32_t)lib.mov_seq({0x1fe1ed0, 0x1fe1edc}));
    k.gf_spatial = lib.at<float>(0x364c68);
    k.gf_luma = lib.at<float>(0x364c6c);
    k.gf_chroma = bits_f((uint32_t)lib.mov_seq({0x1fe1f3c, 0x1fe1f44}));
    for (int i = 0; i < 4; ++i) {
        k.dn[i] = lib.at<float>(0x367660 + 4 * i);
        k.dn[4 + i] = lib.at<float>(0x367020 + 4 * i);
        k.dn[8 + i] = lib.at<float>(0x3692a0 + 4 * i);
    }
    k.dn[12] = 0.5f;                     // movz w8, #0x3f000000 at 0x1feb044
    k.min_sky_ratio = bits_f((uint32_t)lib.mov_seq({0x1feac60, 0x1feac64}));
    // sky denoise map (GetTuning 0x2974dd8..0x2974e64): keys 5 / 20 / 40 -> sky_luma_denoise_{low,med,high}_snr
    static const char* files[3] = {"sky_luma_denoise_low_snr.binarypb", "sky_luma_denoise_med_snr.binarypb",
                                   "sky_luma_denoise_high_snr.binarypb"};
    static const uint64_t key_at[3] = {0x2974dd8, 0x2974dec, 0x2974e04};
    const uint64_t toc = lib.adrp_target(0x29a0a5c, 0x29a0a60);
    k.keys.clear(); k.levels.clear();
    for (int i = 0; i < 3; ++i) {
        uint64_t d, n;
        if (!f84::params_toc_find(lib, toc, files[i], d, n)) { err = std::string("sky: missing ") + files[i]; return false; }
        std::vector<f84::DenoiseLevel> lv;
        if (!f84::params_parse_levels(lib, d, n, lv) || lv.size() != 5) { err = "sky: bad sky denoise tuning"; return false; }
        std::vector<float> v;
        for (auto& l : lv) { v.push_back(l.strength); v.push_back(l.f2); v.push_back(l.f3); }
        k.keys.push_back(bits_f((uint32_t)lib.mov_seq({key_at[i]})));
        k.levels.push_back(v);
    }
    return true;
}

bool sky_segment(const Model& m, const SkyConsts& k, const int16_t* lin, int W, int H, SkySegment& o, std::string& err) {
    if (!segment_sky_front(m, lin, W, H, k.interp, o.front, err)) return false;
    const size_t N = (size_t)W * H;
    o.refined = false;
    if (o.front.sky_ratio == 0.f) {          // no sky pixel: SegmentSky fills the mask with 0 (0x2118474)
        o.mask.assign(N, 0.f);
        return true;
    }
    if (!k.refine) { o.mask = o.front.mask_raw; return true; }
    o.confidence.resize(N);
    for (size_t i = 0; i < N; ++i) o.confidence[i] = refine_confidence(o.front.mask_raw[i], k.conf_lo, k.conf_hi, k.conf_sharp);
    std::vector<uint8_t> ref(3 * N);
    for (size_t i = 0; i < N; ++i)
        for (int c = 0; c < 3; ++c) ref[c * N + i] = o.front.image_u8[i * 3 + c];
    o.gf_out.resize(N);
    if (!guided_filter(o.front.mask_raw.data(), o.confidence.data(), ref.data(), W, H, k.gf_spatial, k.gf_temporal,
                       k.gf_luma, k.gf_chroma, k.gf_smooth, o.gf_out.data(), err))
        return false;
    o.mask.resize(N);
    for (size_t i = 0; i < N; ++i) { const float v = o.gf_out[i]; o.mask[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
    o.refined = true;
    return true;
}

float sky_snr(const int16_t* luma, int LW, int LH, const float* mask, int MW, int MH, float shot, float read) {
    const int x0 = LW / 16, x1 = (LW * 15) / 16, y0 = LH / 16, y1 = (LH * 15) / 16;
    if (!(y0 < y1)) return 0.f;
    float wsum = 0.f, s = 0.f;
    for (int y = y0; y < y1; ++y) {
        const int my = (int)((((float)y + 0.5f) / (float)LH) * (float)MH);
        for (int x = x0; x < x1; ++x) {
            const int mx = (int)((((float)x + 0.5f) / (float)LW) * (float)MW);
            const float w = mask[(size_t)my * MW + mx];
            wsum = wsum + w;
            const int v = luma[(size_t)y * LW + x];
            s = (float)(std::sqrt((double)(v < 0 ? 0 : v)) * (double)w + (double)s);
        }
    }
    if (wsum == 0.f) return 0.f;
    float mval = s / wsum;
    mval = mval * mval;
    const float var = read + mval * shot;
    return var > 0.f ? mval / std::sqrt(var) : 0.f;
}

void sky_denoise_levels(const SkyConsts& k, float ssnr, float snr, float norm_exposure, float lv[5][3]) {
    const float key = ssnr < snr ? ssnr : snr;
    size_t it = 0;
    while (it < k.keys.size() && !(k.keys[it] > key)) ++it;
    std::vector<float> v;
    if (it == k.keys.size()) v = k.levels.back();
    else if (it == 0) v = k.levels.front();
    else {
        const float t = (key - k.keys[it - 1]) / (k.keys[it] - k.keys[it - 1]);
        v.resize(15);
        for (int i = 0; i < 15; ++i) v[i] = lerp1(k.levels[it - 1][i], k.levels[it][i], t);
    }
    // 0x211a6d4: level 0 strength *= 1 - ramp(key) * ramp(log(normalized exposure)) * (1 - 0.5)
    const float r1 = ramp(key, k.dn[4], k.dn[5]);
    const float r2 = ramp((float)std::log((double)norm_exposure), k.dn[6], k.dn[7]);
    float f = r1 * r2;
    f = f * (1.f - k.dn[12]);
    f = 1.f - f;
    v[0] = f * v[0];
    for (int l = 0; l < 5; ++l) for (int j = 0; j < 3; ++j) lv[l][j] = v[3 * l + j];
}

void composite_with_sky_mask(const float* M, int MW, int MH, const int16_t* upd, int16_t* orig, int W, int H,
                             int factor, float t) {
    const float f = 1.f / (float)factor;
    const float inv = 1.f / (1.f - t);
    const int maxx = MW - 1, maxy = MH - 1;
    for (int y = 0; y < H; ++y) {
        int iy = (int)std::floor(f * (float)y);
        if (iy > maxy) iy = maxy;
        const int iy1 = iy + 1 < maxy ? iy + 1 : maxy;
        const float fy = f * (float)(y - iy * factor);
        const float* r0 = M + (size_t)iy * MW;
        const float* r1 = M + (size_t)iy1 * MW;
        for (int x = 0; x < W; ++x) {
            int ix = (int)std::floor(f * (float)x);
            if (ix > maxx) ix = maxx;
            const int ix1 = ix + 1 < maxx ? ix + 1 : maxx;
            const float fx = f * (float)(x - ix * factor);
            const float a = (1.f - fx) * r0[ix] + fx * r0[ix1];
            const float b = (1.f - fx) * r1[ix] + fx * r1[ix1];
            float m = (1.f - fy) * a + fy * b;
            m = m < 0.f ? 0.f : (m > 1.f ? 1.f : m);
            if (m < t) m = t;
            const float w = inv * (m - t);
            const size_t i = (size_t)y * W + x;
            const float v = (1.f - w) * (float)orig[i] + w * (float)upd[i];
            orig[i] = (int16_t)(int64_t)std::llround(v);   // fcvtas to 64 bit, low 16 bits stored
        }
    }
}

}  // namespace sky

// ======================================================================== DarkenSky (ChangeSkyTone 0x2118ca0)
namespace sky {
namespace {
// std::map<float, V> interpolation as ChangeSkyTone does it: it = upper_bound(x); end -> last; begin -> first;
// else v1 * t + v0 * (1 - t), t = (x - k0) / (k1 - k0)
float map_lerp(const float* keys, const float* vals, int n, float x) {
    int it = 0;
    while (it < n && !(keys[it] > x)) ++it;
    if (it == n) return vals[n - 1];
    if (it == 0) return vals[0];
    const float t = (x - keys[it - 1]) / (keys[it] - keys[it - 1]);
    const float u = 1.f - t;
    const float a = vals[it - 1] * u;
    const float b = vals[it] * t;
    return b + a;
}
float clamp01(float v) { const float c = v > 1.f ? 1.f : v; return v < 0.f ? 0.f : c; }
// Schlick bias curve 0x267625c: clamp(x / ((1 - x) * (1/b - 2) + 1), 0, 1)
float bias_curve(float x, float b) {
    float k = 1.f / b;
    k = k + -2.f;
    float d = (1.f - x) * k;
    d = d + 1.f;
    return clamp01(x / d);
}
bool almost_half(float x) {
    if (x == 0.5f) return true;
    const float eps = 3.814697265625e-06f;           // *(float*)0xdb63d4 (2^-18)
    const float ax = x > 0.f ? x : -x;
    if (ax <= eps && 0.5f <= eps) return true;
    if (!std::isfinite(x)) return false;
    const float m = ax <= 0.5f ? 0.5f : ax;
    const float d = x <= 0.5f ? 0.5f - x : x + -0.5f;
    const float thr = (eps <= m * eps) ? m * eps : eps;
    return d <= thr;
}
}  // namespace

DarkenParams darken_sky_params(const f84::Lib& lib, float p1, float snr, float ne, const float bright[3]) {
    DarkenParams d;
    const float m01 = bright[1] <= bright[0] ? bright[0] : bright[1];
    const float maxb = m01 < bright[2] ? bright[2] : m01;
    // map 1 (6 pairs, rodata 0xab11fc), keyed by p1
    float k1[6], v1[6];
    for (int i = 0; i < 6; ++i) { k1[i] = lib.at<float>(0xab11fc + 8 * i); v1[i] = lib.at<float>(0xab1200 + 8 * i); }
    float s0 = map_lerp(k1, v1, 6, p1);
    s0 = s0 + 1.f;
    const float s2 = maxb + maxb;
    const float s1 = 1.f - maxb;
    s0 = s0 - s2;
    const float b0 = clamp01(s1 / s0);
    // map A (3 entries keyed -7.1 / -3 / -2 of 5 values: code immediates + rodata 0x369560 / 0x369b00), keyed by
    // p1, then map B {0, 0.003, 0.01, 0.025, 0.03} -> those 5 values, keyed by the sky brightness
    const float q0[4] = {lib.at<float>(0x369560), lib.at<float>(0x369564), lib.at<float>(0x369568), lib.at<float>(0x36956c)};
    const float q1[4] = {lib.at<float>(0x369b00), lib.at<float>(0x369b04), lib.at<float>(0x369b08), lib.at<float>(0x369b0c)};
    const float ka[3] = {bits_f((uint32_t)lib.mov_seq({0x2119058, 0x211905c})), -3.0f, -2.0f};
    const float va[3][5] = {{q0[0], q0[1], q0[2], q0[3], 1.0f}, {q0[0], q0[1], q0[2], q0[3], 1.0f},
                            {q1[0], q1[1], q1[2], q1[3], bits_f((uint32_t)lib.mov_seq({0x2119080, 0x2119084}))}};
    float mv[5];
    for (int j = 0; j < 5; ++j) { const float col[3] = {va[0][j], va[1][j], va[2][j]}; mv[j] = map_lerp(ka, col, 3, p1); }
    const float kb[5] = {0.f, bits_f((uint32_t)lib.mov_seq({0x21192e8, 0x21192ec})), bits_f((uint32_t)lib.mov_seq({0x2119308, 0x211930c})),
                         bits_f((uint32_t)lib.mov_seq({0x211931c, 0x2119320})), bits_f((uint32_t)lib.mov_seq({0x2119328, 0x211932c}))};
    const float mb = map_lerp(kb, mv, 5, maxb);
    float bb = b0 + -0.5f;
    bb = bb * mb;
    d.brightness_bias = bb + 0.5f;
    // contrast enhancement for very dark scenes (p1 <= -7.5)
    d.contrast_bias = 0.5f;
    if (!(p1 > -7.5f)) {
        const float a = clamp01(snr + -1.f);
        const float lb = clamp01(((float)std::log((double)ne) + -12.5f) / 2.5f);
        const float c = clamp01((maxb + -0.008f) / bits_f(0x3ac49ba0u));
        float v = a * lb;
        v = v * (1.f - c);
        v = v * 0.5f;
        v = v * 0.2f;
        d.contrast_bias = v + 0.5f;
    }
    d.applied = !(almost_half(d.brightness_bias) && almost_half(d.contrast_bias));
    return d;
}

bool darken_sky(const f84::Lib& lib, float p1, float snr, float ne, const float bright[3], const float* mask,
                int16_t* lin, int W, int H, int white, DarkenParams* out) {
    const DarkenParams d = darken_sky_params(lib, p1, snr, ne, bright);
    if (out) *out = d;
    if (!d.applied) return false;
    const double third_pi = lib.at<double>(0x3661b0), two_pi = lib.at<double>(0x3660f8), pi = lib.at<double>(0x363540);
    const float fw = (float)white;
    const size_t N = (size_t)W * H;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = (size_t)y * W + x;
            const float m = mask[i];
            float rgb[3];
            for (int c = 0; c < 3; ++c) {
                float v = (float)lin[c * N + i] / fw;
                v = v < 1.f ? v : 1.f;       // fmin
                rgb[c] = v > 0.f ? v : 0.f;  // fmax
            }
            const float r = rgb[0], g = rgb[1], b = rgb[2];
            const float mrg = g <= r ? r : g;
            const float V = mrg < b ? b : mrg;
            float S = 0.f, hue = 0.f;
            if (V != 0.f) {
                const float nrg = r <= g ? r : g;
                const float mn = nrg <= b ? nrg : b;
                if (V != mn) {
                    const float C = V - mn;
                    S = C / V;
                    if (V == r) {
                        hue = (float)(((double)(g - b) * third_pi) / (double)C);
                        if (hue < 0.f) hue = (float)((double)hue + two_pi);
                    } else if (V == g) {
                        hue = (float)((double)((b - r) / C + 2.0f) * third_pi);
                    } else {
                        hue = (float)((double)((r - g) / C + 4.0f) * third_pi);
                    }
                }
            }
            float v1 = bias_curve(V, d.brightness_bias);
            if (!(v1 < 0.085f)) {
                const float t = (v1 + -0.085f) / 0.915f;
                v1 = bias_curve(t, d.contrast_bias) * 0.915f + 0.085f;
            }
            const float h6 = (float)((double)(hue * 3.0f) / pi);
            float wr, wg, wb;
            if (h6 < 1.f) { wr = 1.f; wg = h6; wb = 0.f; }
            else if (h6 < 2.f) { wr = 2.f - h6; wg = 1.f; wb = 0.f; }
            else if (h6 < 3.f) { wr = 0.f; wg = 1.f; wb = h6 + -2.f; }
            else if (h6 < 4.f) { wr = 0.f; wg = 4.f - h6; wb = 1.f; }
            else if (h6 < 5.f) { wr = h6 + -4.f; wg = 0.f; wb = 1.f; }
            else { wr = 1.f; wg = 0.f; wb = 6.f - h6; }
            const double base = 1.0 - (double)S;
            const float nw[3] = {(float)((base + (double)(S * wr)) * (double)v1),
                                 (float)((base + (double)(S * wg)) * (double)v1),
                                 (float)((base + (double)(S * wb)) * (double)v1)};
            const float um = 1.f - m;
            for (int c = 0; c < 3; ++c) {
                float o = m * nw[c];
                o = o + um * rgb[c];
                o = o * fw;
                lin[c * N + i] = (int16_t)(int)o;
            }
        }
    return true;
}
}  // namespace sky
