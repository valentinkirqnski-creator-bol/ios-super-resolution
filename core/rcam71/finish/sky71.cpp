// RCam 7.1.015 sky processing (see sky71.h). Arithmetic order follows the 7.1.015 disassembly (no fused multiply-add
// anywhere in these functions; build with -ffp-contract=off).
#include "sky71.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "sky71_gf.h"
#include "sky71_nn.h"

namespace f71 {
namespace sky {
namespace {
inline int fcvtas(float v) { return (int)std::lround(v); }       // FCVTAS (ties away)
inline int cv_round(float v) { return (int)std::nearbyint(v); }  // cvRound (ties even)
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
// 32-bit ORR wd, wzr, #bitmask ("mov wd, #imm" for logical immediates): DecodeBitMasks
bool orr_imm32(uint32_t w, uint32_t& out) {
    if ((w & 0xFF8003E0u) != 0x320003E0u) return false;      // ORR (immediate), sf = 0, N = 0, rn = wzr
    const uint32_t immr = (w >> 16) & 0x3F, imms = (w >> 10) & 0x3F;
    int len = 5;
    while (len > 0 && ((~imms >> len) & 1) == 0) --len;    // highest zero bit of NOT(imms) within 6 bits
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    if (S == levels) return false;
    uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    const uint64_t emask = esize >= 64 ? ~0ull : ((1ull << esize) - 1);
    welem = ((welem >> R) | (welem << ((esize - R) % esize))) & emask;
    uint32_t v = 0;
    for (uint32_t i = 0; i < 32; i += esize) v |= (uint32_t)(welem << i);
    out = v;
    return true;
}
float orr_f(const Lib& lib, uint64_t a) { uint32_t v = 0; if (!orr_imm32(lib.insn(a), v)) return 0.f; return bits_f(v); }

struct XTab { std::vector<int> ofs; std::vector<float> a0, a1; int xmax; };
// OpenCV (cvx 3.4) resize() INTER_LINEAR x table: border columns get fx = 0 with sx clamped into range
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

// ======================================================================== constants
bool consts_load(const Lib& lib, Consts& k, std::string& err) {
    // ProcessLowFrequency 0x117b1e0: ldr q0, [0x17c140] = {lo, hi, sharp, smooth}; x10 = movz/movk 0x117b1f4,
    // 0x117b1fc, 0x117b204 = {spatial, luma}; w9 = 0x117b1f8, 0x117b200 = chroma; strb #1 -> refine
    k.conf_lo = lib.at<float>(0x17c140);
    k.conf_hi = lib.at<float>(0x17c144);
    k.conf_sharp = lib.at<float>(0x17c148);
    k.smooth = lib.at<float>(0x17c14c);
    const uint64_t x10 = lib.mov_seq({0x117b1f4, 0x117b1fc, 0x117b204});
    k.gf_spatial = bits_f((uint32_t)x10);
    k.gf_luma = bits_f((uint32_t)(x10 >> 32));
    k.gf_chroma = bits_f((uint32_t)lib.mov_seq({0x117b1f8, 0x117b200}));
    k.gf_temporal = orr_f(lib, 0x12587e0);       // mov w8, #0x3f800000 (ORR bitmask immediate)
    k.refine = true;
    const uint64_t m1[3] = {0x17ca50, 0x17bc70, 0x17a660};
    for (int q = 0; q < 3; ++q)
        for (int j = 0; j < 2; ++j) {
            k.map1_k[2 * q + j] = lib.at<float>(m1[q] + 8 * j);
            k.map1_v[2 * q + j] = lib.at<float>(m1[q] + 8 * j + 4);
        }
    const uint64_t mb[2] = {0x17c150, 0x17e4e0};
    for (int q = 0; q < 2; ++q)
        for (int j = 0; j < 2; ++j) {
            k.mapB_k[2 * q + j] = lib.at<float>(mb[q] + 8 * j);
            k.mapB_v[2 * q + j] = lib.at<float>(mb[q] + 8 * j + 4);
        }
    k.third_pi = lib.at<double>(0x179fe0);
    k.two_pi = lib.at<double>(0x179f98);
    k.pi = lib.at<double>(0x178840);
    for (int i = 0; i < 4; ++i) { k.block[i] = lib.at<float>(0x17a430 + 4 * i); k.block[4 + i] = lib.at<float>(0x17def0 + 4 * i); }
    k.block[8] = orr_f(lib, 0x1181cc4);
    // sanity: the instructions must be the expected movz/movk forms
    if (!(k.gf_spatial > 0.f) || !(k.gf_temporal > 0.f) || !(k.block[0] < 1.f) || k.map1_k[0] >= k.map1_k[5]) {
        err = "sky71: unexpected constants in the library";
        return false;
    }
    return true;
}

// ======================================================================== SegmentSky
void gamma_lut_u8(int white, float gamma, std::vector<uint8_t>& lut) {
    // 0x125a2e0: lut[i] = fcvtas(powf(i / white, 1 / gamma) * 255)
    lut.assign(white + 1, 0);
    const float inv = 1.f / gamma;
    for (int i = 0; i <= white; ++i) {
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
            for (int c = 0; c < cn; ++c) {
                if (dx < xt.xmax) D[dx * cn + c] = S[sx + c] * ia0[dx] + S[sx + c + cn] * ia1[dx];
                else D[dx * cn + c] = S[sx + c] * 2048;
            }
        }
    };
    const int width = dw * cn;
    std::vector<int> S0(width), S1(width);
    const int vec_end = width - (width % 8);    // NEON VResizeLinearVec_32s8u (16 then 8 lanes)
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
    std::vector<float> Hb((size_t)sh * dw);
    for (int y = 0; y < sh; ++y) {
        const float* S = src + (size_t)y * sw;
        float* D = Hb.data() + (size_t)y * dw;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = xt.ofs[dx];
            if (dx < xt.xmax) D[dx] = S[sx] * xt.a0[dx] + S[sx + 1] * xt.a1[dx];
            else D[dx] = S[sx];
        }
    }
    for (int dy = 0; dy < dh; ++dy) {
        const int y0 = std::min(std::max(ya[dy], 0), sh - 1), y1 = std::min(std::max(ya[dy] + 1, 0), sh - 1);
        const float *R0 = Hb.data() + (size_t)y0 * dw, *R1 = Hb.data() + (size_t)y1 * dw;
        float* D = dst + (size_t)dy * dw;
        for (int x = 0; x < dw; ++x) D[x] = R0[x] * yb0[dy] + R1[x] * yb1[dy];
    }
}

float refine_confidence(float p, float lo, float hi, float sharp) {
    const float one = 1.f;
    const float inv_lo = one / lo, inv_hi = one / (one - hi), kk = one / sharp + -2.f;
    float d;
    if (p > hi) d = inv_hi * (p - hi);
    else if (!(p < lo)) d = 0.f;
    else d = inv_lo * (lo - p);
    float den = kk * (one - d);
    den = den + one;
    float c = d / den;
    c = (c < 0.f) ? 0.f : (c > one ? one : c);
    const float lo_c = 0.01f;
    c = (c < lo_c) ? lo_c : (c > one ? one : c);
    return c;
}

void ratio_brightness(const float* mask, int W, int H, const int16_t* img, float& ratio, float rgb[3]) {
    // 0x1282314 (threshold 0.5, scale 0x7fff): integer sums in double (exact, so the column-major visiting order of
    // the reference's loop does not matter)
    const size_t N = (size_t)W * H;
    int cnt = 0;
    double s[3] = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < N; ++i)
        if (mask[i] > 0.5f) {
            ++cnt;
            for (int c = 0; c < 3; ++c) s[c] = s[c] + (double)img[c * N + i];
        }
    ratio = (float)cnt / (float)(W * H);
    if (cnt < 1) return;
    const float fc = (float)cnt, fs = (float)0x7fff;
    for (int c = 0; c < 3; ++c) rgb[c] = ((float)s[c] / fc) / fs;
}

bool segment_sky(const Model& m, const Consts& k, const int16_t* img, int W, int H, int mode, Segment& o,
                 std::string& err) {
    if (mode != 3) { err = "sky71: SegmentSky mode != 3 (input conversion / output rotation) is not reproduced"; return false; }
    o = Segment();
    o.W = W; o.H = H;
    const size_t N = (size_t)W * H;
    std::vector<uint8_t> lut;
    gamma_lut_u8(4095, 2.2f, lut);
    o.image_u8.resize(N * 3);
    for (size_t i = 0; i < N; ++i)
        for (int c = 0; c < 3; ++c) {
            const int v = img[c * N + i];
            o.image_u8[i * 3 + c] = lut[v < 0 ? 0 : v > 4095 ? 4095 : v];
        }
    // PrepareInput 0x12824b0: cv::resize to 256 x 256, then (v + -128) * 0.0078125
    o.net_in_u8.resize(256 * 256 * 3);
    cv_resize_linear_u8c3(o.image_u8.data(), W, H, o.net_in_u8.data(), 256, 256);
    std::vector<float> in(256 * 256 * 3);
    for (size_t i = 0; i < in.size(); ++i) in[i] = ((float)o.net_in_u8[i] + -128.f) * 0.0078125f;
    if (!run_network(m, in, o.net_out, Arith::TFLiteCPU, err)) return false;
    o.mask_raw.resize(N);
    cv_resize_linear_f32c1(o.net_out.data(), 256, 256, o.mask_raw.data(), W, H);   // 0x12826c8
    if (k.refine) {
        // RefineSkyMask 0x1258218 -> GuidedFilterGenerated 0x196d28c, then clamp to [0, 1] (0x125c62c)
        o.confidence.resize(N);
        for (size_t i = 0; i < N; ++i) o.confidence[i] = refine_confidence(o.mask_raw[i], k.conf_lo, k.conf_hi, k.conf_sharp);
        std::vector<uint8_t> ref(3 * N);
        for (size_t i = 0; i < N; ++i)
            for (int c = 0; c < 3; ++c) ref[c * N + i] = o.image_u8[i * 3 + c];
        o.gf_out.resize(N);
        if (!guided_filter(o.mask_raw.data(), o.confidence.data(), ref.data(), W, H, k.gf_spatial, k.gf_temporal,
                           k.gf_luma, k.gf_chroma, k.smooth != 0.f, o.gf_out.data(), err))
            return false;
        o.mask.resize(N);
        for (size_t i = 0; i < N; ++i) { const float v = o.gf_out[i]; o.mask[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
    } else {
        o.mask = o.mask_raw;
    }
    // ratio / brightness on the unrefined network mask (0x1259f98)
    ratio_brightness(o.mask_raw.data(), W, H, img, o.ratio, o.bright);
    return true;
}

// ======================================================================== DarkenSky
namespace {
// std::map<float, float> lookup of 0x125aa44 / 0x125ab0c: x <= k0 -> v0, k_last <= x -> v_last, else upper_bound
float map_lerp(const float* keys, const float* vals, int n, float x) {
    if (keys[0] >= x) return vals[0];
    if (keys[n - 1] <= x) return vals[n - 1];
    int it = 0;
    while (it < n && !(keys[it] > x)) ++it;
    const float t = (x - keys[it - 1]) / (keys[it] - keys[it - 1]);
    const float a = vals[it - 1] * (1.f - t);
    const float b = vals[it] * t;
    return b + a;
}
}  // namespace

float darken_bias(const Consts& k, float p1, const float bright[3]) {
    const float m01 = bright[0] < bright[1] ? bright[1] : bright[0];
    const float maxb = m01 < bright[2] ? bright[2] : m01;
    float s0 = map_lerp(k.map1_k, k.map1_v, 6, p1);
    s0 = s0 + 1.f;
    const float s2 = maxb + maxb;
    const float s1 = 1.f - maxb;
    s0 = s0 - s2;
    const float b0 = s1 / s0;
    const float b0c = std::fmin(b0, 1.f);
    const float mB = map_lerp(k.mapB_k, k.mapB_v, 4, maxb);
    const float c = (b0 < 0.f) ? -0.5f : (b0c + -0.5f);
    const float v = c * mB;
    return v + 0.5f;
}

void hsv71(const Consts& k, const float rgb[3], float out[3]) {
    const float r = rgb[0], g = rgb[1], b = rgb[2];
    const float mx0 = r < g ? g : r;
    const float V = mx0 < b ? b : mx0;
    out[0] = 0.f; out[1] = 0.f; out[2] = V;
    if (V == 0.f) return;
    const float mn0 = g < r ? g : r;
    const float mn = mn0 > b ? b : mn0;
    if (V == mn) return;
    const float C = V - mn;
    const float S = C / V;
    float h;
    if (r == V) {
        h = (float)(((double)(g - b) * k.third_pi) / (double)C);
        if (h < 0.f) h = (float)((double)h + k.two_pi);
    } else if (g == V) {
        h = (float)((double)((b - r) / C + 2.f) * k.third_pi);
    } else {
        h = (float)((double)((r - g) / C + 4.f) * k.third_pi);
    }
    out[0] = h; out[1] = S;
}

void darken_sky(const Consts& k, float p1, const float bright[3], const float* mask, int16_t* img, int W, int H,
                int white) {
    const float bias = darken_bias(k, p1, bright);
    const float s15 = 1.f / bias + -2.f;
    const float fw = (float)white;
    const size_t N = (size_t)W * H;
    for (size_t i = 0; i < N; ++i) {
        const float m = mask[i];
        float rgb[3];
        for (int c = 0; c < 3; ++c) {
            const float v = std::fmin((float)img[c * N + i] / fw, 1.f);
            rgb[c] = std::fmax(v, 0.f);
        }
        float hsv[3];
        hsv71(k, rgb, hsv);
        const float S = hsv[1], V = hsv[2];
        const float h6 = (float)((double)(hsv[0] * 3.f) / k.pi);
        float d = s15 * (1.f - V);
        d = d + 1.f;
        const float q = V / d;
        const float V2 = (q < 0.f) ? 0.f : std::fmin(q, 1.f);
        float w0, w1, w2;
        if (h6 < 1.f) { w0 = 1.f; w1 = h6; w2 = 0.f; }
        else if (h6 < 2.f) { w0 = 2.f - h6; w1 = 1.f; w2 = 0.f; }
        else if (h6 < 3.f) { w0 = 0.f; w1 = 1.f; w2 = h6 + -2.f; }
        else if (h6 < 4.f) { w0 = 0.f; w1 = 4.f - h6; w2 = 1.f; }
        else if (h6 < 5.f) { w0 = h6 + -4.f; w1 = 0.f; w2 = 1.f; }
        else { w0 = 1.f; w1 = 0.f; w2 = 6.f - h6; }
        const double base = 1.0 - (double)S;
        const float nw[3] = {(float)((base + (double)(S * w0)) * (double)V2),
                             (float)((base + (double)(S * w1)) * (double)V2),
                             (float)((base + (double)(S * w2)) * (double)V2)};
        const float um = 1.f - m;
        for (int c = 0; c < 3; ++c) {
            const float a = m * nw[c];
            const float b = um * rgb[c];
            const float o = (a + b) * fw;
            img[c * N + i] = (int16_t)(int32_t)o;   // fcvtzs w, strh
        }
    }
}

// ======================================================================== sky luma denoise + composite
void sky_denoise_levels(const Consts& k, const float st[4], const float rv[4], float ost[4], float orv[4]) {
    for (int i = 0; i < 4; ++i) { ost[i] = st[i] * k.block[5 + i]; orv[i] = rv[i] * k.block[1 + i]; }
}

// app speed: the rows [y0, y1) holding every pixel whose composite weight w (below) is > 0; outside them the
// composite leaves orig unchanged (w = 0: v = 0 * upd + 1 * o = o exactly), so the sky luma denoise is needed only
// there.  Same float expressions as composite_with_sky_mask.  y0 == y1: no pixel.
void sky_weight_rows(const float* M, int MW, int MH, int W, int H, int factor, float t, int& y0, int& y1) {
    const float f = 1.f / (float)factor;
    const float inv = 1.f / (1.f - t);
    const int maxx = MW - 1, maxy = MH - 1;
    y0 = H; y1 = 0;
    for (int y = 0; y < H; ++y) {
        int iy = (int)std::floor(f * (float)y);
        if (iy > maxy) iy = maxy;
        const int iy1 = iy + 1 >= maxy ? maxy : iy + 1;
        const float fy = f * (float)(y - iy * factor);
        const float ufy = 1.f - fy;
        const float* r0 = M + (size_t)iy * MW;
        const float* r1 = M + (size_t)iy1 * MW;
        bool any = false;
        for (int x = 0; x < W && !any; ++x) {
            int ix = (int)std::floor(f * (float)x);
            if (ix > maxx) ix = maxx;
            const int ix1 = ix + 1 >= maxx ? maxx : ix + 1;
            const float fx = f * (float)(x - ix * factor);
            const float ufx = 1.f - fx;
            const float a = ufx * r0[ix] + fx * r0[ix1];
            const float b = ufx * r1[ix] + fx * r1[ix1];
            const float mm = ufy * a + fy * b;
            float c = mm > 1.f ? 1.f : mm;
            if (mm < 0.f) c = 0.f;
            if (c < t) c = t;
            const float w = inv * (c - t);
            if (!(w == 0.f)) any = true;   // NaN counts as needed
        }
        if (any) { y0 = std::min(y0, y); y1 = y + 1; }
    }
    if (y0 >= y1) { y0 = y1 = 0; }
}

void composite_with_sky_mask(const float* M, int MW, int MH, const int16_t* upd, int ustride, int16_t* orig,
                             int ostride, int W, int H, int factor, float t) {
    const float f = 1.f / (float)factor;
    const float inv = 1.f / (1.f - t);
    const int maxx = MW - 1, maxy = MH - 1;
    for (int y = 0; y < H; ++y) {
        int iy = (int)std::floor(f * (float)y);
        if (iy > maxy) iy = maxy;
        const int iy1 = iy + 1 >= maxy ? maxy : iy + 1;
        const float fy = f * (float)(y - iy * factor);
        const float ufy = 1.f - fy;
        const float* r0 = M + (size_t)iy * MW;
        const float* r1 = M + (size_t)iy1 * MW;
        for (int x = 0; x < W; ++x) {
            int ix = (int)std::floor(f * (float)x);
            if (ix > maxx) ix = maxx;
            const int ix1 = ix + 1 >= maxx ? maxx : ix + 1;
            const float fx = f * (float)(x - ix * factor);
            const float ufx = 1.f - fx;
            const float a = ufx * r0[ix] + fx * r0[ix1];
            const float b = ufx * r1[ix] + fx * r1[ix1];
            const float mm = ufy * a + fy * b;
            float c = mm > 1.f ? 1.f : mm;
            if (mm < 0.f) c = 0.f;
            if (c < t) c = t;
            const float w = inv * (c - t);
            int16_t& o = orig[(size_t)y * ostride + x];
            const float v = w * (float)upd[(size_t)y * ustride + x] + (1.f - w) * (float)o;
            o = (int16_t)std::lround(v);
        }
    }
}

// ======================================================================== driver entry
bool sky_low_frequency(const Lib& lib, const Model& m, const Consts& k, const Params& p, int16_t* rgb, int W, int H,
                       State& st, std::string& err) {
    (void)lib;
    st.ok = false;
    if (!segment_sky(m, k, rgb, W, H, p.mode, st.seg, err)) return false;
    if (p.darken) darken_sky(k, p.p1, st.seg.bright, st.seg.mask.data(), rgb, W, H, p.white);
    st.ok = true;
    return true;
}

bool sky_denoise_enabled(const Consts& k, const Params& p) { return p.denoise && k.block[0] != 1.f; }

void sky_rows(const Consts& k, const State& st, int W, int H, int factor, int& y0, int& y1) {
    sky_weight_rows(st.seg.mask.data(), st.seg.W, st.seg.H, W, H, factor, k.block[0], y0, y1);
}

void sky_composite(const Consts& k, const State& st, const int16_t* ld1, int ustride, int16_t* ld0, int ostride,
                   int W, int H, int factor) {
    composite_with_sky_mask(st.seg.mask.data(), st.seg.W, st.seg.H, ld1, ustride, ld0, ostride, W, H, factor, k.block[0]);
}

}  // namespace sky
}  // namespace f71
