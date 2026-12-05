// rob84s.cpp - GCam 8.4.167 SABRE robustness from the static decompilation (see rob84s.h). Our own implementation of
// the documented math; section numbers refer to ROBUSTNESS_FROM_SCRATCH_ALL.md, shader names to
// SABRE84_SHADERS_WITH_CONSTANTS.md. Textures are emulated on the CPU with their documented formats and filters.
#include "rob84s.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

#include "../parallel.h"

namespace rob84s {

using hhsr::Config;
using hhsr::FlowField;
using hhsr::Image;

namespace {

// ---------------------------------------------------------------- tuning values (libgcastartup.so 8.4.167 data)
constexpr float kColorDiffRgb = 0.07f;      // color_difference_multiplier.x  (float pair @ 0x36bb08)
constexpr float kColorDiffGreen = 0.35f;    // color_difference_multiplier.y
constexpr float kMotionBoost = 6.0f;        // extra_motion_robustness_boost (@ 0x365800)
constexpr float kBoostVarThresh = 25.0f;    // motion_robustness_boost_variance_threshold (@ 0x365804)
constexpr float kMotionFactor = 1e-4f;      // motion threshold factor (float 0x38d1b717 @ 0x280e010)
constexpr float kUnblockerFactor = 1e-4f;   // unblocker_reduction_threshold factor
constexpr int kUnbTile = 8;                 // kSabreUnblockerTileSize
constexpr float kUnbScale = 0.2f;           // kSabreUnblockerScale
constexpr float kUnbOffset = 0.45f;         // kSabreUnblockerOffset
constexpr int kLutN = 10;                   // noise LUT levels
constexpr int kQmcN = 64;                   // noise LUT samples

// ---------------------------------------------------------------- fp16 helpers
inline uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
inline float bitsf(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return bitsf(s);
        float v = (float)m * (1.0f / 16777216.0f);   // subnormal: m * 2^-24
        return s ? -v : v;
    }
    if (e == 31) return bitsf(s | 0x7F800000u | (m << 13));
    return bitsf(s | ((e + 112u) << 23) | (m << 13));
}
// GPU render-target store (RGBA16F): round to nearest even
uint16_t f2h_rne(float f) {
    const uint32_t b = fbits(f), s = (b >> 16) & 0x8000u;
    const uint32_t a = b & 0x7FFFFFFFu;
    if (a >= 0x7F800000u) return (uint16_t)(s | 0x7C00u | (a > 0x7F800000u ? 0x200u : 0));
    if (a >= 0x477FF000u) return (uint16_t)(s | 0x7C00u);                  // overflow -> inf
    if (a < 0x38800000u) {                                                  // subnormal / zero
        const float v = bitsf(a) * 16777216.0f;                             // in units of 2^-24
        const float r = std::nearbyint(v);
        return (uint16_t)(s | (uint32_t)r);
    }
    uint32_t mant = a + 0xC8000000u;                                        // rebias exponent (-112 << 23)
    mant += 0x0FFFu + ((mant >> 13) & 1u);
    return (uint16_t)(s | (mant >> 13));
}
inline float q16(float f) { return h2f(f2h_rne(f)); }
// flow texture: the converter's software float->half (§C B.3): mantissa truncated, |x| < 2^-14 flushed to +0
float f2h_flow(float f) {
    const uint32_t b = fbits(f);
    if ((b & 0x7F800000u) < 0x38000001u) return 0.0f;
    const uint32_t h = ((b >> 16) & 0x8000u) | ((b >> 13) & 0x03FFu) | ((((b & 0x7F800000u) + 0x08000000u) >> 13) & 0x7C00u);
    return h2f((uint16_t)h);
}
inline float unorm8(float v) { return std::nearbyint(std::min(1.0f, std::max(0.0f, v)) * 255.0f) / 255.0f; }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------------------------------------------------------------- CPU texture (interleaved float, w x h x c)
struct Tex {
    int w = 0, h = 0, c = 0;
    std::vector<float> d;
    void alloc(int w_, int h_, int c_) { w = w_; h = h_; c = c_; d.assign((size_t)w * h * c, 0.f); }
    float at(int x, int y, int ch) const {   // CLAMP_TO_EDGE
        x = std::max(0, std::min(w - 1, x));
        y = std::max(0, std::min(h - 1, y));
        return d[((size_t)y * w + x) * c + ch];
    }
    float &ref(int x, int y, int ch) { return d[((size_t)y * w + x) * c + ch]; }
    // GL_NEAREST at uv
    float nearest(float u, float v, int ch) const {
        return at((int)std::floor(u * (float)w), (int)std::floor(v * (float)h), ch);
    }
    // GL_LINEAR at uv (texel centres at (i + 0.5) / w), CLAMP_TO_EDGE
    void linear(float u, float v, float *out) const {
        const float x = u * (float)w - 0.5f, y = v * (float)h - 0.5f;
        const int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
        const float fx = x - (float)x0, fy = y - (float)y0;
        for (int ch = 0; ch < c; ++ch) {
            const float a = at(x0, y0, ch), b = at(x0 + 1, y0, ch), cc = at(x0, y0 + 1, ch), dd = at(x0 + 1, y0 + 1, ch);
            const float top = a + (b - a) * fx, bot = cc + (dd - cc) * fx;
            out[ch] = top + (bot - top) * fy;
        }
    }
};

// SampleBicubicAbsolute (kFunctionSampleBicubic): 4 bilinear taps of a B-spline, |tap| each
void sample_bicubic_abs(const Tex &t, float u, float v, float out[4]) {
    const float tsx = (float)t.w, tsy = (float)t.h, izx = 1.0f / tsx, izy = 1.0f / tsy;
    float g0[2], g1[2], p00[2], p11[2];
    const float uv[2] = {u * tsx + 0.5f, v * tsy + 0.5f};
    for (int k = 0; k < 2; ++k) {
        const float iuv = std::floor(uv[k]), a = uv[k] - iuv;
        const float w0 = (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
        const float w1 = (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
        const float w2 = (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
        const float w3 = (1.0f / 6.0f) * (a * a * a);
        g0[k] = w0 + w1;
        g1[k] = w2 + w3;
        const float h0 = -1.0f + w1 / g0[k], h1 = 1.0f + w3 / g1[k];
        const float iz = k == 0 ? izx : izy;
        p00[k] = (iuv + h0 - 0.5f) * iz;
        p11[k] = (iuv + h1 - 0.5f) * iz;
    }
    float s0[4], s1[4], s2[4], s3[4];
    t.linear(p00[0], p00[1], s0);
    t.linear(p11[0], p00[1], s1);
    t.linear(p00[0], p11[1], s2);
    t.linear(p11[0], p11[1], s3);
    for (int ch = 0; ch < 4; ++ch)
        out[ch] = g0[1] * (g0[0] * std::fabs(s0[ch]) + g1[0] * std::fabs(s1[ch])) +
                  g1[1] * (g0[0] * std::fabs(s2[ch]) + g1[0] * std::fabs(s3[ch]));
}
// SampleBiquadraticAbsolute (REJECTION_ONLY): Dodgson approximating quadratic as 4 bilinear taps, |tap| each
void sample_biquad_abs(const Tex &t, float u, float v, float out[4]) {
    const float tsx = (float)t.w, tsy = (float)t.h;
    float fo[2] = {u * tsx, v * tsy};
    for (float &f : fo) f = f - std::floor(f);
    const float cx = fo[0] * fo[0] - fo[0] + 0.5f, cy = fo[1] * fo[1] - fo[1] + 0.5f;
    const float w0x = u - cx / tsx, w0y = v - cy / tsy, w1x = u + cx / tsx, w1y = v + cy / tsy;
    float a[4], b[4], c[4], d[4];
    t.linear(w0x, w0y, a);
    t.linear(w0x, w1y, b);
    t.linear(w1x, w1y, c);
    t.linear(w1x, w0y, d);
    for (int ch = 0; ch < 4; ++ch) out[ch] = (std::fabs(a[ch]) + std::fabs(b[ch]) + std::fabs(c[ch]) + std::fabs(d[ch])) / 4.0f;
}

struct Border { float x0, y0, x1, y1; };
inline void mirror_uv(const Border &b, float &u, float &v) {   // kFunctionMirrorUVs
    if (u <= b.x0) u = 2.0f * b.x0 - u;
    if (v <= b.y0) v = 2.0f * b.y0 - v;
    if (u > b.x1) u = 2.0f * b.x1 - u;
    if (v > b.y1) v = 2.0f * b.y1 - v;
}

// ---------------------------------------------------------------- noise LUT (§3, §3b)
struct NoiseModel { float shot[4], read[4]; };   // per channel R, Gr, Gb, B, normalised units: var = shot * x + read

// 64 deterministic Box-Muller samples: u = (i + 0.5) / 32, angle from the bit-reversed i (van der Corput)
const std::vector<float> &qmc_samples() {
    static std::vector<float> z;
    static std::once_flag once;
    std::call_once(once, [] {
        z.resize(kQmcN);
        for (int i = 0; i < kQmcN / 2; ++i) {
            uint32_t q = (uint32_t)i, r = 0;
            for (int k = 0; k < 32; ++k) { r = (r << 1) | (q & 1u); q >>= 1; }
            const float u = ((float)i + 0.5f) / (float)(kQmcN / 2);
            const float rad = std::sqrt(-2.0f * std::log(u));
            const float th = (float)r * 2.3283064e-10f * 6.2831855f;
            z[(size_t)2 * i] = rad * std::sin(th);
            z[(size_t)2 * i + 1] = rad * std::cos(th);
        }
    });
    return z;
}
// one LUT row: per level j (x_j = j / 9, sqrt domain) the variance after the sqrt transform; packed (R, (Gr + Gb) / 4, B, 0)
void lut_row(const NoiseModel &m, float row[kLutN][4]) {
    const std::vector<float> &z = qmc_samples();
    for (int j = 0; j < kLutN; ++j) {
        const float xj = (float)j / (float)(kLutN - 1);
        const float mu = xj * xj;   // inverse transform (x^2)
        float var[4];
        for (int c = 0; c < 4; ++c) {
            const float sigma = std::sqrt(std::max(0.0f, m.read[c] + mu * m.shot[c]));
            double acc = 0.0;
            for (int i = 0; i < kQmcN; ++i) {
                const float s = std::sqrt(std::max(mu + sigma * z[(size_t)i], 0.0f));   // forward transform
                acc += (double)(s - xj) * (double)(s - xj);
            }
            var[c] = (float)(acc / kQmcN);
        }
        row[j][0] = var[0];
        row[j][1] = (var[1] + var[2]) * 0.25f;
        row[j][2] = var[3];
        row[j][3] = 0.0f;
    }
}
// texture(noise_estimates_texture, (L, row) * scale_bias.xy + scale_bias.zw): LINEAR along L, exact row
inline void lut_sample(const float row[kLutN][4], float L, float out[3]) {
    const float x = clampf(L * (float)(kLutN - 1), 0.0f, (float)(kLutN - 1));
    const int i0 = (int)std::floor(x), i1 = std::min(i0 + 1, kLutN - 1);
    const float f = x - (float)i0;
    for (int ch = 0; ch < 3; ++ch) out[ch] = row[i0][ch] + (row[i1][ch] - row[i0][ch]) * f;
}

}  // namespace

// ---------------------------------------------------------------- per burst state
struct Shot {
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0;
    bool rejection_only = false;
    int rggb_site[4][2];        // (row, col) of R, Gr, Gb, B inside a 2x2 quad
    float exposure_ref = 0.f;
    float white = 0.f;          // raw white level (green clip point)
    NoiseModel base;            // model A (base WB applied)
    float lut0[kLutN][4];       // row 0: base frame
    Tex base_guide;             // GW x GH x 4, RGBA16F
    Tex base_ref;               // GW x GH x 4, RGBA16F (BaseFrameRefColor output)
    Tex unb;                    // Wt x Ht x 1 (R8 values / 255)
    float unb_scale[2] = {1.f, 1.f};
    Border border_guide{}, border_rej{};
    float thr = 0.f;            // unblocker_reduction_threshold == extra_motion_robustness_motion_threshold (2016 / GW * 1e-4)
};

namespace {

NoiseModel scaled(const NoiseModel &m, float r) {   // 0x2cf2ef0: read * r^2, shot * r
    NoiseModel o;
    for (int c = 0; c < 4; ++c) { o.shot[c] = m.shot[c] * r; o.read[c] = m.read[c] * r * r; }
    return o;
}

// GuideImage pass for one frame (kGuideImage*, SQRT_COLOR_SPACE): RGBA16F (reference colour, signed variance)
void guide_pass(const Image &raw, const Shot &s, const float lut1[kLutN][4], float clip_point, Tex &out) {
    out.alloc(s.GW, s.GH, 4);
    const int W = raw.w;
    const float *px = raw.data.data();
    auto quad = [&](int qx, int qy, float v[4]) {   // extracted Bayer quad (NEAREST, clamped), RGrGbB order
        qx = std::max(0, std::min(s.GW - 1, qx));
        qy = std::max(0, std::min(s.GH - 1, qy));
        for (int k = 0; k < 4; ++k)
            v[k] = px[(size_t)(2 * qy + s.rggb_site[k][0]) * W + 2 * qx + s.rggb_site[k][1]];
    };
    static const float Wt3[3] = {0.25f, 0.5f, 0.25f};
    hhsr::parallel_rows(s.GH, 0, [&](int gy) {
        for (int gx = 0; gx < s.GW; ++gx) {
            float u = ((float)gx + 0.5f) / (float)s.GW, v = ((float)gy + 0.5f) / (float)s.GH;
            mirror_uv(s.border_guide, u, v);
            const int cx = (int)std::floor(u * (float)s.GW), cy = (int)std::floor(v * (float)s.GH);
            float m0[3] = {0, 0, 0}, m1[3] = {0, 0, 0}, avg[3] = {0, 0, 0};
            float m0g = 0, m1g = 0, center_green = 0;
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    float q[4];
                    quad(cx + x, cy + y, q);
                    for (float &e : q) e = std::sqrt(std::max(0.0f, e));
                    const float rgb[3] = {q[0], 0.5f * (q[1] + q[2]), q[3]};
                    const float w = Wt3[x + 1] * Wt3[y + 1];
                    for (int c = 0; c < 3; ++c) { avg[c] += rgb[c] * w; m0[c] += rgb[c]; m1[c] += rgb[c] * rgb[c]; }
                    if (x == 0 && y == 0) center_green = rgb[1];
                    m0g += q[1] + q[2];
                    m1g += q[1] * q[1] + q[2] * q[2];
                }
            float var3[3];
            for (int c = 0; c < 3; ++c) {
                m0[c] /= 9.0f;
                m1[c] /= 9.0f;
                var3[c] = std::max(0.0f, m1[c] - m0[c] * m0[c]);
            }
            m0g /= 18.0f;
            m1g /= 18.0f;
            const float gvar = std::max(0.0f, m1g - m0g * m0g);
            const float luma = avg[0] * 0.25f + avg[1] * 0.5f + avg[2] * 0.25f;
            float n[3];
            lut_sample(lut1, luma, n);   // row 1 (this frame's model)
            const float gvar_noise = 2.0f * n[1];
            float rc[3], rv;
            if (gvar > 3.0f * gvar_noise) {   // force_reference_color_rgb.x == 0
                rc[0] = avg[0]; rc[1] = center_green; rc[2] = avg[2];
                rv = -std::max(var3[1], gvar);
            } else {
                rc[0] = avg[0]; rc[1] = avg[1]; rc[2] = avg[2];
                rv = (var3[0] + var3[1] + var3[2]) * (1.0f / 3.0f);
            }
            if (center_green >= clip_point) rc[0] = rc[1] = rc[2] = 10000.0f;   // kForceRejectReferenceColor
            out.ref(gx, gy, 0) = q16(rc[0]);
            out.ref(gx, gy, 1) = q16(rc[1]);
            out.ref(gx, gy, 2) = q16(rc[2]);
            out.ref(gx, gy, 3) = q16(rv);
        }
    });
}

// ---------------------------------------------------------------- unblocker (§B)
inline int favg(int a, int b) { return (a + b) >> 1; }
inline int ravg(int a, int b) { return (a + b + 1) >> 1; }

void build_unblocker(const Image &ref, const Config &cfg, Shot &s) {
    const int GW = s.GW, GH = s.GH;
    // raw DN of the base frame, back from this app's normalisation: dn = x / (wb_c / wb_G) * (white - black_c) + black_c
    const float wbg = cfg.white_balance[1] > 0.f ? cfg.white_balance[1] : 1.f;
    float black_site[2][2], span_site[2][2], wb_site[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            const float bl = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
            black_site[i][j] = bl;
            span_site[i][j] = std::max(1.f, cfg.white_level - bl);
            const float g = cfg.white_balance[c] / wbg;
            wb_site[i][j] = (std::isfinite(g) && g > 0.f) ? g : 1.f;
        }
    auto dn = [&](int y, int x) {
        y = std::max(0, std::min(ref.h - 1, y));
        x = std::max(0, std::min(ref.w - 1, x));
        const float v = ref.data[(size_t)y * ref.w + x];
        const float d = v / wb_site[y & 1][x & 1] * span_site[y & 1][x & 1] + black_site[y & 1][x & 1];
        return (int)std::lround(std::max(0.f, d));
    };
    // greens per quad (Gr = the green on R's row, Gb the other)
    const int grr = s.rggb_site[1][0], grc = s.rggb_site[1][1], gbr = s.rggb_site[2][0], gbc = s.rggb_site[2][1];
    std::vector<int> gr((size_t)GW * GH), gb((size_t)GW * GH), ga((size_t)GW * GH), gblur((size_t)GW * GH);
    for (int qy = 0; qy < GH; ++qy)
        for (int qx = 0; qx < GW; ++qx) {
            const size_t i = (size_t)qy * GW + qx;
            gr[i] = dn(2 * qy + grr, 2 * qx + grc);
            gb[i] = dn(2 * qy + gbr, 2 * qx + gbc);
            ga[i] = favg(gr[i], gb[i]);   // INFERRED: the blurred buffer is the per-quad green average
        }
    // [1 2 1] x [1 2 1] halving-add blur (same rounding pattern as the final tile blur), clamped
    {
        std::vector<int> tmp((size_t)GW * GH);
        auto A = [&](int x, int y) { return ga[(size_t)std::max(0, std::min(GH - 1, y)) * GW + std::max(0, std::min(GW - 1, x))]; };
        for (int y = 0; y < GH; ++y)
            for (int x = 0; x < GW; ++x) tmp[(size_t)y * GW + x] = ravg(favg(A(x, y - 1), A(x, y + 1)), A(x, y));
        auto T = [&](int x, int y) { return tmp[(size_t)y * GW + std::max(0, std::min(GW - 1, x))]; };
        for (int y = 0; y < GH; ++y)
            for (int x = 0; x < GW; ++x) gblur[(size_t)y * GW + x] = favg(ravg(T(x - 1, y), T(x + 1, y)), T(x, y));
    }
    // green noise in DN: BLg = mean of the two green black levels; r = white - BLg; S_dn = S * r, O_dn = O * r^2
    float blg = 0.f;
    {
        int n = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (cfg.cfa.p[i][j] == 1) { blg += black_site[i][j]; ++n; }
        blg = n ? blg / (float)n : 0.f;
    }
    const float r = cfg.white_level - blg;
    const float S_dn = cfg.alpha_dng[1] * r, O_dn = cfg.beta_dng[1] * r * r;
    const int Wt = (GW + kUnbTile - 1) / kUnbTile, Ht = (GH + kUnbTile - 1) / kUnbTile;
    const int PW = Wt + 2, PH = Ht + 2;
    std::vector<int> P((size_t)PW * PH, 0);
    hhsr::parallel_rows(PH, 0, [&](int py) {
        const int ty = py - 1;
        for (int px = 0; px < PW; ++px) {
            const int tx = px - 1;
            long long Sab = 0, Qab = 0, Sc = 0, Qc = 0;
            for (int yy = 0; yy < kUnbTile; ++yy)
                for (int xx = 0; xx < kUnbTile; ++xx) {
                    const int qx = std::max(0, std::min(GW - 1, tx * kUnbTile + xx));
                    const int qy = std::max(0, std::min(GH - 1, ty * kUnbTile + yy));
                    const size_t i = (size_t)qy * GW + qx;
                    const long long a = gr[i], b = gb[i], c = gblur[i];
                    Sab += a + b; Qab += a * a + b * b;
                    Sc += c; Qc += c * c;
                }
            const long long V = (long long)kUnbTile * kUnbTile;
            auto fdiv = [](long long n, long long d) { long long q = n / d; if ((n % d != 0) && ((n < 0) != (d < 0))) --q; return q; };
            const long long mean = fdiv(Sab + V, 2 * V);
            const long long varab = fdiv(2 * V * Qab - Sab * Sab + 2 * V * V, 4 * V * V);
            const long long varc = fdiv(V * Qc - Sc * Sc + V * V / 2, V * V);
            const float nv = O_dn + S_dn * std::max((float)mean - blg, 0.0f);
            const float ex = (float)varab - 4.0f * nv;
            float u;
            if (varc == 0) u = ex > 0.0f ? kUnbScale : 0.0f;
            else u = kUnbScale * (std::sqrt(std::max(ex, 0.0f) / ((float)varc * 14.222222f)) - kUnbOffset);
            P[(size_t)py * PW + px] = (int)(255.0f * clampf(u, 0.0f, 1.0f));   // truncation
        }
    });
    s.unb.alloc(Wt, Ht, 1);
    auto Pv = [&](int x, int y) { return P[(size_t)y * PW + x]; };
    for (int y = 0; y < Ht; ++y)
        for (int x = 0; x < Wt; ++x) {
            int v[3];
            for (int k = 0; k < 3; ++k) {
                const int c = x + k;
                v[k] = ravg(favg(Pv(c, y), Pv(c, y + 2)), Pv(c, y + 1));
            }
            s.unb.ref(x, y, 0) = (float)favg(ravg(v[0], v[2]), v[1]) / 255.0f;
        }
    auto roundup8 = [](int n) { return (n + 7) & ~7; };
    s.unb_scale[0] = (float)s.W / (float)roundup8(s.W);
    s.unb_scale[1] = (float)s.H / (float)roundup8(s.H);
}

void fill_sites(const Config &cfg, Shot &s) {
    int rr = 0, rc = 0, br = 1, bc = 1;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            if (cfg.cfa.p[i][j] == 0) { rr = i; rc = j; }
            if (cfg.cfa.p[i][j] == 2) { br = i; bc = j; }
        }
    s.rggb_site[0][0] = rr; s.rggb_site[0][1] = rc;            // R
    s.rggb_site[1][0] = rr; s.rggb_site[1][1] = 1 - rc;        // Gr: green on R's row
    s.rggb_site[2][0] = br; s.rggb_site[2][1] = 1 - bc;        // Gb: green on B's row
    s.rggb_site[3][0] = br; s.rggb_site[3][1] = bc;            // B
}

float clip_point_for(float r, const Shot &s) {   // green_clipping_point (§2), base green WB = 1 in this app's normalisation
    const float g = r * 1.0f;
    if (g >= 1.0f) return FLT_MAX;
    const float wl = s.white;
    return (g + r * 1.0f) * 0.5f * ((float)((int)wl - 3) / wl);
}

}  // namespace

std::shared_ptr<Shot> init_shot(const Image &ref, const Config &cfg) {
    if (ref.c != 1 || ref.h < 8 || ref.w < 8 || ref.data.size() < (size_t)ref.h * ref.w || !cfg.bayer_mode) return nullptr;
    auto sp = std::make_shared<Shot>();
    Shot &s = *sp;
    s.W = ref.w; s.H = ref.h;
    s.GW = s.W / 2; s.GH = s.H / 2;
    s.QW = s.GW / 2; s.QH = s.GH / 2;
    s.rejection_only = cfg.scale <= 1.01f;
    s.exposure_ref = ref.exposure;
    s.white = cfg.white_level > 0.f ? cfg.white_level : 65535.f;
    fill_sites(cfg, s);
    s.border_guide = {2.5f / (float)s.W, 2.5f / (float)s.H, 1.0f - 2.5f / (float)s.W, 1.0f - 2.5f / (float)s.H};
    s.border_rej = {1.5f / (float)s.W, 1.5f / (float)s.H, 1.0f - 1.5f / (float)s.W, 1.0f - 1.5f / (float)s.H};
    s.thr = (2016.0f / (float)s.GW) * kUnblockerFactor;
    // model A: the DNG noise profile per channel with the base frame's WB gain (read x g^2, shot x g)
    const float wbg = cfg.white_balance[1] > 0.f ? cfg.white_balance[1] : 1.f;
    const int chan[4] = {0, 1, 1, 2};
    for (int k = 0; k < 4; ++k) {
        const float g0 = cfg.white_balance[chan[k]] / wbg, g = (std::isfinite(g0) && g0 > 0.f) ? g0 : 1.f;
        s.base.shot[k] = cfg.alpha_dng[chan[k]] * g;
        s.base.read[k] = cfg.beta_dng[chan[k]] * g * g;
    }
    lut_row(s.base, s.lut0);
    // base guide (row 1 of the base frame = its own model) + BaseFrameRefColor
    guide_pass(ref, s, s.lut0, clip_point_for(1.0f, s), s.base_guide);
    s.base_ref.alloc(s.GW, s.GH, 4);
    hhsr::parallel_rows(s.GH, 0, [&](int gy) {
        for (int gx = 0; gx < s.GW; ++gx) {
            const float u = ((float)gx + 0.5f) / (float)s.GW, v = ((float)gy + 0.5f) / (float)s.GH;
            float r4[4];
            if (s.rejection_only) sample_biquad_abs(s.base_guide, u, v, r4);
            else sample_bicubic_abs(s.base_guide, u, v, r4);
            if (s.base_guide.at(gx, gy, 3) < 0.0f) r4[3] = -r4[3];
            for (int ch = 0; ch < 4; ++ch) s.base_ref.ref(gx, gy, ch) = q16(r4[ch]);
        }
    });
    build_unblocker(ref, cfg, s);
    return sp;
}

Image frame_weight(const Image &comp, const Shot &s, const FlowField &flow, int tile_size, const Config &cfg) {
    (void)cfg;
    if (comp.w != s.W || comp.h != s.H || comp.data.size() < (size_t)comp.h * comp.w || tile_size <= 0 || flow.nx <= 0 ||
        flow.ny <= 0 || flow.flow.size() < (size_t)flow.nx * flow.ny * 2)
        return Image();
    // ---- exposure ratio r = E_base / E_k: row 1 of the LUT and the clip point
    const float r = (s.exposure_ref > 0.f && comp.exposure > 0.f) ? s.exposure_ref / comp.exposure : 1.0f;
    float lut1[kLutN][4];
    lut_row(scaled(s.base, r), lut1);
    // ---- guide of this frame
    Tex g;
    guide_pass(comp, s, lut1, clip_point_for(r, s), g);
    // ---- flow texture: one texel per tile; xy = displacement in guide UV, z = 3x3 extent (fp32), stored as fp16 (truncated)
    const int nx = flow.nx, ny = flow.ny;
    std::vector<float> fx((size_t)nx * ny), fy((size_t)nx * ny);
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            float dx = flow.dx(ty, tx), dy = flow.dy(ty, tx);
            if (flow.has_global_h) {   // this app's global pre-warp, folded in at the tile centre
                const float cx = ((float)tx + 0.5f) * (float)tile_size, cy = ((float)ty + 0.5f) * (float)tile_size;
                float hx, hy;
                hhsr::apply_homography(flow.global_h, cx + dx, cy + dy, hx, hy);
                dx = hx - cx;
                dy = hy - cy;
            }
            fx[(size_t)ty * nx + tx] = dx / (float)s.W;   // raw px -> guide px (/2) -> UV (/GW)
            fy[(size_t)ty * nx + tx] = dy / (float)s.H;
        }
    Tex ft;
    ft.alloc(nx, ny, 3);
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            float mnx = FLT_MAX, mxx = -FLT_MAX, mny = FLT_MAX, mxy = -FLT_MAX;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    const int xx = std::max(0, std::min(nx - 1, tx + i)), yy = std::max(0, std::min(ny - 1, ty + j));
                    const float a = fx[(size_t)yy * nx + xx], b = fy[(size_t)yy * nx + xx];
                    mnx = std::min(mnx, a); mxx = std::max(mxx, a);
                    mny = std::min(mny, b); mxy = std::max(mxy, b);
                }
            const float ex = mxx - mnx, ey = mxy - mny;
            const float z = std::sqrt(ex * ex + ey * ey);
            ft.ref(tx, ty, 0) = f2h_flow(fx[(size_t)ty * nx + tx]);
            ft.ref(tx, ty, 1) = f2h_flow(fy[(size_t)ty * nx + tx]);
            ft.ref(tx, ty, 2) = f2h_flow(z);
        }
    // ---- rejection (kRejection*): R8 of 1 - weight at guide resolution
    const float kfvs_green = s.rejection_only ? 0.25f : 0.211665f;
    const float kfvs_rgb = s.rejection_only ? 0.0976597f : 0.0898866f;
    std::vector<float> rej((size_t)s.GW * s.GH);
    hhsr::parallel_rows(s.GH, 0, [&](int gy) {
        for (int gx = 0; gx < s.GW; ++gx) {
            const float u = ((float)gx + 0.5f) / (float)s.GW, v = ((float)gy + 0.5f) / (float)s.GH;
            // this app's tile flow: the tile holding the guide pixel's raw centre (NEAREST)
            // through the frame's flow-grid offset (FlowField::tile_off_x / y; 0 = the plain grid)
            const int tx = std::max(0, std::min(nx - 1, (int)std::floor((float)(2 * gx + 1 + flow.tile_off_x) / (float)tile_size)));
            const int ty = std::max(0, std::min(ny - 1, (int)std::floor((float)(2 * gy + 1 + flow.tile_off_y) / (float)tile_size)));
            const float flx = ft.at(tx, ty, 0), fly = ft.at(tx, ty, 1), extent = ft.at(tx, ty, 2);
            float wu = u + flx, wv = v + fly;
            mirror_uv(s.border_rej, wu, wv);
            float ub[1];
            s.unb.linear(u * s.unb_scale[0], v * s.unb_scale[1], ub);
            float unb = unorm8(ub[0]);
            if (extent < s.thr) unb = 0.0f;
            const bool motion = extent > s.thr;   // extra_motion_robustness_motion_threshold = (2016 / GW) * 1e-4
            // ComputeFrameWeight
            float rv[4] = {s.base_ref.at(gx, gy, 0), s.base_ref.at(gx, gy, 1), s.base_ref.at(gx, gy, 2), s.base_ref.at(gx, gy, 3)};
            const bool green_only = rv[3] < 0.0f;
            rv[3] = std::fabs(rv[3]);
            float cv[4];
            if (s.rejection_only) sample_biquad_abs(g, wu, wv, cv);
            else sample_bicubic_abs(g, wu, wv, cv);
            const float luma = green_only ? rv[1] : (rv[0] + rv[1] + rv[2]) * (1.0f / 3.0f);
            float rn[3], cn[3];
            lut_sample(s.lut0, luma, rn);
            lut_sample(lut1, luma, cn);
            const float k = green_only ? kfvs_green : kfvs_rgb;
            for (int c = 0; c < 3; ++c) { rn[c] *= k; cn[c] *= k; }
            rv[3] *= k;
            cv[3] *= k;
            float pixel_variance = std::min(rv[3], cv[3]);
            const float min_variance = green_only ? rn[1] : (rn[0] + rn[1] + rn[2]) * (1.0f / 3.0f);
            float boost = 1.0f;
            if (rv[3] > kBoostVarThresh * min_variance && motion) boost = kMotionBoost;
            float nvar[3], d2[3];
            for (int c = 0; c < 3; ++c) nvar[c] = rn[c] + cn[c];
            pixel_variance *= 2.0f;
            for (int c = 0; c < 3; ++c) {
                const float d = cv[c] - rv[c];
                d2[c] = std::max(0.0f, d * d - nvar[c]);
                d2[c] /= std::max(pixel_variance, nvar[c]);
            }
            float dist = green_only ? kColorDiffGreen * d2[1] : kColorDiffRgb * ((d2[0] + d2[1] + d2[2]) * (1.0f / 3.0f));
            dist *= boost;
            const float w = std::exp2(std::min(-dist, 0.0f));
            const float weight = std::min(1.0f - unb, w);
            rej[(size_t)gy * s.GW + gx] = unorm8(1.0f - weight);
        }
    });
    // ---- DilateMask: quarter resolution, 5x5 box of guide texels 2q-1 .. 2q+3 (clamped), 1 - (S - 0.2) / 2, R8
    Tex dil;
    dil.alloc(s.QW, s.QH, 1);
    hhsr::parallel_rows(s.QH, 0, [&](int qy) {
        for (int qx = 0; qx < s.QW; ++qx) {
            float S = 0.0f;
            for (int j = -1; j <= 3; ++j) {
                const int yy = std::max(0, std::min(s.GH - 1, 2 * qy + j));
                for (int i = -1; i <= 3; ++i) {
                    const int xx = std::max(0, std::min(s.GW - 1, 2 * qx + i));
                    S += rej[(size_t)yy * s.GW + xx];
                }
            }
            dil.ref(qx, qy, 0) = unorm8(1.0f - (S - 0.2f) / 2.0f);
        }
    });
    // ---- merge weight at raw resolution: the dilated weight sampled (LINEAR) at each raw pixel centre
    Image out(s.H, s.W, 1);
    hhsr::parallel_rows(s.H, 0, [&](int y) {
        const float v = ((float)y + 0.5f) / (float)s.H;
        for (int x = 0; x < s.W; ++x) {
            float o[1];
            dil.linear(((float)x + 0.5f) / (float)s.W, v, o);
            out.data[(size_t)y * s.W + x] = o[0];
        }
    });
    return out;
}

}  // namespace rob84s
