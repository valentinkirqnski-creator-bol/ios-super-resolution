// FuzeFrame finishing (see ff_finish.h). Our own code and our own numbers only.
#include "ffinish/ff_finish.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "gcam84/finish/f84_jpeg.h"
#include "gcam84/finish/f84_par.h"

namespace ff {

const float kTdLog2[Params::kTd] = {-9.f, -7.5f, -6.f, -4.5f, -3.f, -1.5f, 0.f, 1.f};

namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float smooth01(float t) { t = clampf(t, 0.f, 1.f); return t * t * (3.f - 2.f * t); }

// ---------------------------------------------------------------- colour setup
bool inv3(const double m[9], double o[9]) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    if (std::fabs(det) < 1e-12) return false;
    const double r = 1.0 / det;
    o[0] = A * r; o[1] = -(b * i - c * h) * r; o[2] = (b * f - c * e) * r;
    o[3] = B * r; o[4] = (a * i - c * g) * r;  o[5] = -(a * f - c * d) * r;
    o[6] = C * r; o[7] = -(a * h - b * g) * r; o[8] = (a * e - b * d) * r;
    return true;
}

// camera (white balanced) -> linear sRGB: inverse of (ColorMatrix x sRGB->XYZ), rows normalised so that white stays
// white (the usual DNG / dcraw construction; the matrices are the published sRGB / D65 ones)
bool cam_to_srgb(const f84::ShotMeta& m, float out[9]) {
    static const double SRGB2XYZ[9] = {0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522,
                                       0.0721750, 0.0193339, 0.1191920, 0.9503041};
    double cs[9], C[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            cs[3 * r + c] = m.color_matrix2[3 * r] * SRGB2XYZ[c] + m.color_matrix2[3 * r + 1] * SRGB2XYZ[3 + c] +
                            m.color_matrix2[3 * r + 2] * SRGB2XYZ[6 + c];
    for (int r = 0; r < 3; ++r) {
        const double s = cs[3 * r] + cs[3 * r + 1] + cs[3 * r + 2];
        if (std::fabs(s) < 1e-12) return false;
        for (int c = 0; c < 3; ++c) cs[3 * r + c] /= s;
    }
    if (!inv3(cs, C)) return false;
    for (int r = 0; r < 3; ++r) {
        const double s = C[3 * r] + C[3 * r + 1] + C[3 * r + 2];
        for (int c = 0; c < 3; ++c) out[3 * r + c] = (float)(C[3 * r + c] / s);
    }
    return true;
}

struct ColorSetup {
    float black = 0, inv_range = 1;
    float clip_inv[3] = {1, 1, 1};   // 1 / (each channel's real clip level in 0..1 units)
    float wb[3] = {1, 1, 1};
    float M[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float clip_desat = 1.f;
    // The sensor can saturate below the declared white level (iPhone 15 merges clip at ~0.85 of it): a channel's
    // clip level is the highest spike of its histogram (bins of 0.5 % of the range): a bin holding >= 0.02 % of the
    // samples and >= 3x the bin below it. No spike = no clipping in this shot = the declared white.
    void detect_clip(const uint16_t* merge, int W, int H) {
        constexpr int NB = 200;
        std::vector<size_t> hist[3];
        for (int c = 0; c < 3; ++c) hist[c].assign(NB + 1, 0);
        size_t n = 0;
        for (int y = 0; y < H; y += 2)
            for (int x = 0; x < W; x += 2, ++n)
                for (int c = 0; c < 3; ++c) {
                    const float u = ((float)merge[((size_t)y * W + x) * 3 + c] - black) * inv_range;
                    hist[c][(size_t)clampf(u * NB, 0.f, (float)NB)]++;
                }
        for (int c = 0; c < 3; ++c) {
            float lvl = 1.f;
            for (int k = NB; k >= NB * 3 / 10; --k)
                if (hist[c][k] * 5000 >= n && hist[c][k] >= 3 * hist[c][k - 1]) { lvl = (float)k / NB; break; }
            clip_inv[c] = 1.f / std::max(lvl, 0.3f);
        }
    }
    bool init(const f84::ShotMeta& m, float desat, std::string& err) {
        black = (float)m.merge_black;
        const float range = (float)(m.merge_white - m.merge_black);
        if (!(range > 0)) { err = "bad merge levels"; return false; }
        inv_range = 1.f / range;
        double g[3];
        for (int c = 0; c < 3; ++c) g[c] = m.as_shot_neutral[c] > 0 ? 1.0 / m.as_shot_neutral[c] : 1.0;
        for (int c = 0; c < 3; ++c) wb[c] = (float)(g[c] / g[1]);
        bool cm_ok = false;
        for (int i = 0; i < 9; ++i) cm_ok |= m.color_matrix2[i] != 0.0;
        if (cm_ok && !cam_to_srgb(m, M)) { err = "singular colour matrix"; return false; }
        clip_desat = desat;
        return true;
    }
    // merge sample -> linear sRGB (1 = sensor white); clip = how clipped the camera channels are (0..1)
    inline void lin(const uint16_t* v, float o[3], float* clip_out) const {
        float u[3], mx = 0.f;
        for (int c = 0; c < 3; ++c) {
            u[c] = clampf(((float)v[c] - black) * inv_range, 0.f, 1.f);
            mx = std::max(mx, u[c] * clip_inv[c]);
        }
        float cw[3];
        for (int c = 0; c < 3; ++c) cw[c] = u[c] * wb[c];
        // sensor clipping: a channel at the raw white lost its true value; blend towards neutral at the brightest
        // white-balanced channel, from 94 % of white on
        const float cl = smooth01((mx - 0.94f) * (1.f / 0.05f));
        if (cl > 0.f && clip_desat > 0.f) {
            // a clipped channel lost its true value: pull the pixel towards neutral at its brightest channel
            const float n = std::max(cw[0], std::max(cw[1], cw[2]));
            const float t = cl * clip_desat;
            for (int c = 0; c < 3; ++c) cw[c] += (n - cw[c]) * t;
        }
        for (int r = 0; r < 3; ++r) o[r] = M[3 * r] * cw[0] + M[3 * r + 1] * cw[1] + M[3 * r + 2] * cw[2];
        if (clip_out) *clip_out = cl;
    }
};

inline float key_of(const float* p) {
    const float mx = std::max(p[0], std::max(p[1], p[2]));
    const float mn = std::min(p[0], std::min(p[1], p[2]));
    return std::max(0.75f * mx + 0.25f * mn, 0.f);
}

// ---------------------------------------------------------------- tone curve
inline float srgb_oetf(float x) {
    return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
}

struct Tone {
    static constexpr int kN = 16384;     // forward LUT over sqrt(x), x in [0, kXMax]
    static constexpr float kXMax = 16.f;
    static constexpr int kNI = 8192;     // inverse LUT over display [0, 1]
    std::vector<float> fwd, inv;
    float sq_scale = 0;
    float ymax = 1.f;

    static float curve(const Params& p, float x) {
        x = std::max(x, 0.f);
        const float k = clampf(p.tc_knee, 0.05f, 0.999f);
        float s = x <= k ? x : k + (1.f - k) * (1.f - std::exp(-(x - k) / (1.f - k)));
        float y = srgb_oetf(s);
        if (p.tc_gamma != 1.f) y = std::pow(y, p.tc_gamma);
        const float c = p.tc_contrast, pv = clampf(p.tc_pivot, 0.05f, 0.95f);
        if (c != 0.f) {
            if (y < pv) y = pv * std::pow(y / pv, 1.f + c);
            else y = 1.f - (1.f - pv) * std::pow((1.f - y) / (1.f - pv), 1.f + c);
        }
        const float b = p.tc_black;
        y = std::max(0.f, (y - b) / (1.f - b));
        return y * p.tc_white;
    }
    void build(const Params& p) { build_fn([&](float x) { return curve(p, x); }); }
    template <class Fn> void build_fn(Fn fn) {
        fwd.resize(kN + 1);
        const float smax = std::sqrt(kXMax);
        sq_scale = kN / smax;
        for (int i = 0; i <= kN; ++i) {
            const float s = (float)i / sq_scale;
            fwd[i] = fn(s * s);
        }
        for (int i = 1; i <= kN; ++i) fwd[i] = std::max(fwd[i], fwd[i - 1]);   // monotone
        ymax = fwd[kN];
        // inverse over display values (x as a function of y), by walking the forward LUT
        inv.resize(kNI + 1);
        int j = 0;
        for (int i = 0; i <= kNI; ++i) {
            const float y = ymax * (float)i / kNI;
            while (j < kN && fwd[j + 1] < y) ++j;
            const float y0 = fwd[j], y1 = fwd[std::min(j + 1, kN)];
            const float f = y1 > y0 ? clampf((y - y0) / (y1 - y0), 0.f, 1.f) : 0.f;
            const float s = ((float)j + f) / sq_scale;
            inv[i] = s * s;
        }
    }
    inline float operator()(float x) const {
        if (!(x > 0.f)) return fwd[0];
        const float t = std::sqrt(std::min(x, kXMax)) * sq_scale;
        const int i = std::min((int)t, kN - 1);
        const float f = t - (float)i;
        return fwd[i] + (fwd[i + 1] - fwd[i]) * f;
    }
    inline float inverse(float y) const {
        const float t = clampf(y / ymax, 0.f, 1.f) * kNI;
        const int i = std::min((int)t, kNI - 1);
        const float f = t - (float)i;
        return inv[i] + (inv[i + 1] - inv[i]) * f;
    }
};

// display curve through the Params::td knots (monotone cubic in log2 x)
float display_curve(const Params& p, float x) {
    const int n = Params::kTd;
    float y[Params::kTd];
    for (int i = 0; i < n; ++i) y[i] = clampf(p.td[i], 0.f, 1.f);
    for (int i = 1; i < n; ++i) y[i] = std::max(y[i], y[i - 1]);
    if (!(x > 0.f)) return 0.f;
    const float* X = kTdLog2;
    const float lx = std::log2(x);
    if (lx <= X[0]) return y[0] * x / std::exp2(X[0]);
    if (lx >= X[n - 1]) return y[n - 1];
    float d[Params::kTd], m[Params::kTd];
    for (int i = 0; i + 1 < n; ++i) d[i] = (y[i + 1] - y[i]) / (X[i + 1] - X[i]);
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (int i = 1; i + 1 < n; ++i) m[i] = (d[i - 1] * d[i] <= 0.f) ? 0.f : 0.5f * (d[i - 1] + d[i]);
    for (int i = 0; i + 1 < n; ++i) {
        if (d[i] == 0.f) { m[i] = m[i + 1] = 0.f; continue; }
        const float a = m[i] / d[i], b = m[i + 1] / d[i], h = a * a + b * b;
        if (h > 9.f) { const float t = 3.f / std::sqrt(h); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
    }
    int k = 0;
    while (k + 2 < n && lx > X[k + 1]) ++k;
    const float hx = X[k + 1] - X[k], t = (lx - X[k]) / hx;
    const float t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * y[k] + (t3 - 2 * t2 + t) * hx * m[k] + (-2 * t3 + 3 * t2) * y[k + 1] +
           (t3 - t2) * hx * m[k + 1];
}

// ---------------------------------------------------------------- float image helpers (single channel)
struct Plane {
    int w = 0, h = 0;
    std::vector<float> d;
    Plane() = default;
    Plane(int W, int H, float v = 0.f) : w(W), h(H), d((size_t)W * H, v) {}
    float& at(int x, int y) { return d[(size_t)y * w + x]; }
    float at(int x, int y) const { return d[(size_t)y * w + x]; }
};

// [1 4 6 4 1]/16 blur + 2x decimation (samples at even positions), clamped borders
Plane pyr_down(const Plane& in) {
    const int W = in.w, H = in.h, GW = (W + 1) / 2, GH = (H + 1) / 2;
    Plane rows(W, GH), out(GW, GH);
    f84::parallel_rows(GH, [&](int j) {
        const int yc = 2 * j;
        const int y[5] = {std::max(yc - 2, 0), std::max(yc - 1, 0), std::min(yc, H - 1), std::min(yc + 1, H - 1),
                          std::min(yc + 2, H - 1)};
        float* o = &rows.d[(size_t)j * W];
        for (int x = 0; x < W; ++x)
            o[x] = (in.at(x, y[0]) + in.at(x, y[4]) + 4.f * (in.at(x, y[1]) + in.at(x, y[3])) + 6.f * in.at(x, y[2])) *
                   (1.f / 16.f);
    });
    f84::parallel_rows(GH, [&](int j) {
        const float* r = &rows.d[(size_t)j * W];
        float* o = &out.d[(size_t)j * GW];
        for (int i = 0; i < GW; ++i) {
            const int xc = 2 * i;
            const int a = std::max(xc - 2, 0), b = std::max(xc - 1, 0), c = std::min(xc, W - 1),
                      d = std::min(xc + 1, W - 1), e = std::min(xc + 2, W - 1);
            o[i] = (r[a] + r[e] + 4.f * (r[b] + r[d]) + 6.f * r[c]) * (1.f / 16.f);
        }
    });
    return out;
}

// bilinear 2x up to W x H (coarse sample i sits at fine position 2i)
Plane pyr_up(const Plane& g, int W, int H) {
    Plane out(W, H);
    f84::parallel_rows(H, [&](int y) {
        const float fy = 0.5f * (float)y;
        const int j0 = std::min((int)fy, g.h - 1), j1 = std::min(j0 + 1, g.h - 1);
        const float ty = fy - (float)j0;
        float* o = &out.d[(size_t)y * W];
        for (int x = 0; x < W; ++x) {
            const float fx = 0.5f * (float)x;
            const int i0 = std::min((int)fx, g.w - 1), i1 = std::min(i0 + 1, g.w - 1);
            const float tx = fx - (float)i0;
            const float a = g.at(i0, j0) + (g.at(i1, j0) - g.at(i0, j0)) * tx;
            const float b = g.at(i0, j1) + (g.at(i1, j1) - g.at(i0, j1)) * tx;
            o[x] = a + (b - a) * ty;
        }
    });
    return out;
}

// box mean of radius r (clamped window), separable running sums
Plane box_mean(const Plane& in, int r) {
    const int W = in.w, H = in.h;
    Plane tmp(W, H), out(W, H);
    f84::parallel_rows(H, [&](int y) {
        const float* s = &in.d[(size_t)y * W];
        float* o = &tmp.d[(size_t)y * W];
        double acc = 0;
        int lo = 0, hi = -1;
        for (int x = 0; x < W; ++x) {
            const int nlo = std::max(x - r, 0), nhi = std::min(x + r, W - 1);
            while (hi < nhi) acc += s[++hi];
            while (lo < nlo) acc -= s[lo++];
            o[x] = (float)(acc / (double)(hi - lo + 1));
        }
    });
    f84::parallel_chunks(W, 64, [&](int x0, int x1) {
        std::vector<double> acc((size_t)(x1 - x0), 0.0);
        int lo = 0, hi = -1;
        for (int y = 0; y < H; ++y) {
            const int nlo = std::max(y - r, 0), nhi = std::min(y + r, H - 1);
            while (hi < nhi) { ++hi; for (int x = x0; x < x1; ++x) acc[x - x0] += tmp.at(x, hi); }
            while (lo < nlo) { for (int x = x0; x < x1; ++x) acc[x - x0] -= tmp.at(x, lo); ++lo; }
            const double inv = 1.0 / (double)(hi - lo + 1);
            for (int x = x0; x < x1; ++x) out.at(x, y) = (float)(acc[x - x0] * inv);
        }
    });
    return out;
}

// ---------------------------------------------------------------- the prepared shot (exposure + local gain)
constexpr float kKeyEps = 1.0f / 16384.f;

struct Prepared {
    float s = 1.f, hdr = 1.f;
    Tone tone;      // fusion domain
    Tone disp;      // display curve
    float hue_c[6] = {0};   // sector centre angles, ascending
    int hue_i[6] = {0};     // sector index (0 R .. 5 M) of each centre
    Plane A, B;    // guided-filter coefficients: log2 gain = A * log2(key + eps) + B (1/4-res grid)
    int factor = 4;
};

void auto_exposure(const LowImage& low, const Params& p, float& s, float& hdr, Stats* st) {
    const size_t n = (size_t)low.w * low.h;
    std::vector<float> k(n);
    double lsum = 0, wsum = 0;
    for (size_t i = 0; i < n; ++i) {
        k[i] = key_of(&low.rgb[3 * i]);
        // centre-weighted log mean (a soft centre emphasis, 2:1 centre vs corner)
        const int x = (int)(i % (size_t)low.w), y = (int)(i / (size_t)low.w);
        const float dx = ((float)x + 0.5f) / (float)low.w - 0.5f, dy = ((float)y + 0.5f) / (float)low.h - 0.5f;
        const float w = 1.f - (dx * dx + dy * dy);
        lsum += w * std::log2((double)k[i] + 1e-3);
        wsum += w;
    }
    const float logmean = (float)std::exp2(lsum / wsum) - 1e-3f;
    std::vector<float> ks = k;
    const size_t q = std::min(n - 1, (size_t)((double)p.ae_hi_pct * (double)(n - 1)));
    std::nth_element(ks.begin(), ks.begin() + q, ks.end());
    const float hi = std::max(ks[q], 1e-4f);
    s = clampf(p.ae_hi_target / hi, p.ae_short_min, p.ae_short_max);
    const float l = p.ae_mid_target / std::max(logmean, 1e-4f);
    hdr = clampf(l / s, p.ae_hdr_min, p.ae_hdr_max);
    s *= p.ae_gain;
    if (p.override_short > 0) s = p.override_short;
    if (p.override_hdr > 0) hdr = p.override_hdr;
    if (st) { st->key_hi = hi; st->key_logmean = logmean; st->short_gain = s; st->hdr_ratio = hdr; }
}

void prepare(const LowImage& low, const Params& p, Prepared& pr, Stats* st) {
    pr.tone.build(p);
    pr.disp.build_fn([&](float x) { return display_curve(p, x); });
    {
        static const float P[6][3] = {{1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 1}};
        float a[6];
        for (int i = 0; i < 6; ++i) {
            const float y = 0.2126f * P[i][0] + 0.7152f * P[i][1] + 0.0722f * P[i][2];
            a[i] = std::atan2(P[i][0] - y, P[i][2] - y);
        }
        int idx[6] = {0, 1, 2, 3, 4, 5};
        std::sort(idx, idx + 6, [&](int u, int v) { return a[u] < a[v]; });
        for (int i = 0; i < 6; ++i) { pr.hue_c[i] = a[idx[i]]; pr.hue_i[i] = idx[i]; }
    }
    auto_exposure(low, p, pr.s, pr.hdr, st);
    const int W = low.w, H = low.h, n = std::max(p.n_exp, 1);
    const size_t N = (size_t)W * H;
    std::vector<float> gains(n);
    for (int i = 0; i < n; ++i) gains[i] = pr.s * (n > 1 ? std::pow(pr.hdr, (float)i / (float)(n - 1)) : 1.f);

    Plane key(W, H), wsum(W, H);
    for (size_t i = 0; i < N; ++i) key.d[i] = key_of(&low.rgb[3 * i]);
    const float inv2s2 = 1.f / (2.f * p.fuse_sigma * p.fuse_sigma);
    auto weight = [&](float t, int i) {
        float w = std::exp(-(t - p.fuse_mu) * (t - p.fuse_mu) * inv2s2);
        if (p.fuse_shadow > 0.f && n > 1) w *= 1.f + p.fuse_shadow * (float)i / (float)(n - 1) * (1.f - t);
        return w + 1e-6f;
    };
    f84::parallel_rows(H, [&](int y) {
        for (int x = 0; x < W; ++x) {
            const size_t q = (size_t)y * W + x;
            float s = 0.f;
            for (int i = 0; i < n; ++i) s += weight(pr.tone(gains[i] * key.d[q]), i);
            wsum.d[q] = s;
        }
    });
    // levels until the coarsest side is <= 8
    int levels = 1;
    for (int w = W, h = H; std::min(w, h) > 8 && levels < 12; w = (w + 1) / 2, h = (h + 1) / 2) ++levels;
    std::vector<Plane> acc;   // fused Laplacian pyramid
    for (int i = 0; i < n; ++i) {
        Plane t(W, H), w(W, H);
        f84::parallel_rows(H, [&](int y) {
            for (int x = 0; x < W; ++x) {
                const size_t q = (size_t)y * W + x;
                const float tv = pr.tone(gains[i] * key.d[q]);
                t.d[q] = tv;
                w.d[q] = weight(tv, i) / wsum.d[q];
            }
        });
        std::vector<Plane> gt(1, t), gw(1, w);
        for (int l = 1; l < levels; ++l) { gt.push_back(pyr_down(gt.back())); gw.push_back(pyr_down(gw.back())); }
        if (acc.empty()) {
            acc.resize(levels);
            for (int l = 0; l < levels; ++l) acc[l] = Plane(gt[l].w, gt[l].h);
        }
        for (int l = 0; l < levels; ++l) {
            Plane lap = gt[l];
            if (l + 1 < levels) {
                const Plane up = pyr_up(gt[l + 1], gt[l].w, gt[l].h);
                for (size_t q = 0; q < lap.d.size(); ++q) lap.d[q] -= up.d[q];
            }
            for (size_t q = 0; q < lap.d.size(); ++q) acc[l].d[q] += gw[l].d[q] * lap.d[q];
        }
    }
    // collapse (detail levels scaled by local_contrast)
    Plane F = acc[levels - 1];
    for (int l = levels - 2; l >= 0; --l) {
        Plane up = pyr_up(F, acc[l].w, acc[l].h);
        const float g = l < 2 ? p.lc_fine : (l < 4 ? p.lc_mid : p.local_contrast);
        for (size_t q = 0; q < up.d.size(); ++q) up.d[q] += g * acc[l].d[q];
        F = std::move(up);
    }
    // local gain (log2), clamped to the exposure range
    Plane I(W, H), P(W, H);
    const float gmin = std::log2(gains[0] * 0.5f), gmax = std::log2(gains[n - 1] * 2.f);
    for (size_t q = 0; q < N; ++q) {
        const float k = key.d[q];
        I.d[q] = std::log2(k + kKeyEps);
        const float target = pr.tone.inverse(clampf(F.d[q], 0.f, pr.tone.ymax));
        P.d[q] = clampf(std::log2((target + kKeyEps) / (k + kKeyEps)), gmin, gmax);
    }
    // fast guided filter: P ~ a * I + b in each window
    const int r = std::max(p.gf_radius, 1);
    Plane IP(W, H), II(W, H);
    for (size_t q = 0; q < N; ++q) { IP.d[q] = I.d[q] * P.d[q]; II.d[q] = I.d[q] * I.d[q]; }
    const Plane mI = box_mean(I, r), mP = box_mean(P, r), mIP = box_mean(IP, r), mII = box_mean(II, r);
    Plane a(W, H), b(W, H);
    for (size_t q = 0; q < N; ++q) {
        const float var = mII.d[q] - mI.d[q] * mI.d[q];
        const float cov = mIP.d[q] - mI.d[q] * mP.d[q];
        a.d[q] = cov / (var + std::max(p.gf_eps, 1e-6f));
        b.d[q] = mP.d[q] - a.d[q] * mI.d[q];
    }
    pr.A = box_mean(a, r);
    pr.B = box_mean(b, r);
}

// linear sRGB pixel + log2 local gain -> display RGB (0..1)
inline void shade(const float lin[3], float lg, const Prepared& pr, const Params& p, float out[3]) {
    const float g = std::exp2(lg);
    float d[3];
    for (int c = 0; c < 3; ++c) d[c] = pr.disp(std::max(lin[c], 0.f) * g);
    const float y = 0.2126f * d[0] + 0.7152f * d[1] + 0.0722f * d[2];
    const float yy = clampf(y, 0.f, 1.f);
    const float f = yy < 0.5f ? p.sat_shadow + (1.f - p.sat_shadow) * (yy * 2.f)
                              : 1.f + (p.sat_highlight - 1.f) * ((yy - 0.5f) * 2.f);
    float sg = p.saturation * f;
    float yo = y;
    const float cb = d[2] - y, cr = d[0] - y;
    const float cm = cb * cb + cr * cr;
    if (cm > 1e-10f) {
        // hue sector interpolation (centres = hue angles of the display primaries / secondaries)
        float h = std::atan2(cr, cb);
        if (h < pr.hue_c[0]) h += 6.2831853f;
        int k = 0;
        while (k < 5 && h >= pr.hue_c[k + 1]) ++k;
        const float h0 = pr.hue_c[k], h1 = k < 5 ? pr.hue_c[k + 1] : pr.hue_c[0] + 6.2831853f;
        const float t = clampf((h - h0) / (h1 - h0), 0.f, 1.f);
        const int i0 = pr.hue_i[k], i1 = pr.hue_i[(k + 1) % 6];
        const float ts = t * t * (3.f - 2.f * t);
        sg *= p.hs[i0] + (p.hs[i1] - p.hs[i0]) * ts;
        const float amt = std::min(std::sqrt(cm) * 2.f, 1.f);
        yo = y + (p.hl[i0] + (p.hl[i1] - p.hl[i0]) * ts) * amt;
    }
    for (int c = 0; c < 3; ++c) out[c] = clampf(yo + (d[c] - y) * sg, 0.f, 1.f);
}

// ---------------------------------------------------------------- sharpening (u8 RGB, in place)
void sharpen_rgb8(uint8_t* rgb, int W, int H, const Params& p) {
    if (p.sharp_fine == 0.f && p.sharp_mid == 0.f && p.sharp_coarse == 0.f) return;
    std::vector<uint8_t> Y((size_t)W * H);
    f84::parallel_rows(H, [&](int y) {
        const uint8_t* s = rgb + (size_t)y * W * 3;
        uint8_t* o = &Y[(size_t)y * W];
        for (int x = 0; x < W; ++x) o[x] = (uint8_t)((54 * s[3 * x] + 183 * s[3 * x + 1] + 19 * s[3 * x + 2] + 128) >> 8);
    });
    const int band = 64, m = 10;   // b4 = four [1 4 6 4 1] passes per axis: support +-8
    const int nb = (H + band - 1) / band;
    const float core = std::max(p.sharp_core, 0.f), lim = std::max(p.sharp_limit, 0.f);
    f84::parallel_chunks(nb, 1, [&](int b0, int b1) {
        std::vector<float> src, t1, b1v, b2v, b3v, b4v, tmp;
        for (int b = b0; b < b1; ++b) {
            const int y0 = b * band, y1 = std::min(H, y0 + band);
            const int ys = std::max(0, y0 - m), ye = std::min(H, y1 + m), R = ye - ys;
            src.assign((size_t)W * R, 0.f);
            for (int y = ys; y < ye; ++y)
                for (int x = 0; x < W; ++x) src[(size_t)(y - ys) * W + x] = Y[(size_t)y * W + x];
            auto blur = [&](const std::vector<float>& in, std::vector<float>& out) {
                tmp.assign(in.size(), 0.f);
                out.assign(in.size(), 0.f);
                for (int r = 0; r < R; ++r) {
                    const float* s = &in[(size_t)r * W];
                    float* o = &tmp[(size_t)r * W];
                    for (int x = 0; x < W; ++x) {
                        const int a = std::max(x - 2, 0), bb = std::max(x - 1, 0), d = std::min(x + 1, W - 1),
                                  e = std::min(x + 2, W - 1);
                        o[x] = (s[a] + s[e] + 4.f * (s[bb] + s[d]) + 6.f * s[x]) * (1.f / 16.f);
                    }
                }
                for (int r = 0; r < R; ++r) {
                    const int ya = std::max(r - 2, 0), yb = std::max(r - 1, 0), yd = std::min(r + 1, R - 1),
                              ye2 = std::min(r + 2, R - 1);
                    float* o = &out[(size_t)r * W];
                    for (int x = 0; x < W; ++x)
                        o[x] = (tmp[(size_t)ya * W + x] + tmp[(size_t)ye2 * W + x] +
                                4.f * (tmp[(size_t)yb * W + x] + tmp[(size_t)yd * W + x]) + 6.f * tmp[(size_t)r * W + x]) *
                               (1.f / 16.f);
                }
            };
            blur(src, b1v);
            blur(b1v, b2v);
            if (p.sharp_coarse != 0.f) { blur(b2v, b3v); blur(b3v, b4v); }
            for (int y = y0; y < y1; ++y) {
                const size_t r = (size_t)(y - ys) * W;
                uint8_t* px = rgb + (size_t)y * W * 3;
                for (int x = 0; x < W; ++x) {
                    const float d1 = src[r + x] - b1v[r + x], d2 = b1v[r + x] - b2v[r + x];
                    auto cored = [&](float d) {
                        const float a = std::fabs(d);
                        return a <= core ? 0.f : (d > 0 ? a - core : core - a);
                    };
                    float delta = p.sharp_fine * cored(d1) + p.sharp_mid * cored(d2);
                    if (p.sharp_coarse != 0.f) delta += p.sharp_coarse * (b2v[r + x] - b4v[r + x]);
                    delta = clampf(delta, -lim, lim);
                    for (int c = 0; c < 3; ++c) {
                        const float v = (float)px[3 * x + c] + delta;
                        px[3 * x + c] = (uint8_t)clampf(v + 0.5f, 0.f, 255.f);
                    }
                }
            }
        }
    });
}

}  // namespace

// ================================================================ public
bool set_param(Params& p, const std::string& n, float v) {
#define FFP(name) if (n == #name) { p.name = v; return true; }
#define FFPI(name) if (n == #name) { p.name = (int)std::lround(v); return true; }
    FFP(ae_hi_pct) FFP(ae_hi_target) FFP(ae_short_min) FFP(ae_short_max) FFP(ae_mid_target) FFP(ae_hdr_max)
    FFP(ae_hdr_min) FFP(ae_gain) FFP(override_short) FFP(override_hdr)
    FFPI(n_exp) FFP(fuse_mu) FFP(fuse_sigma) FFP(fuse_shadow) FFP(local_contrast) FFP(lc_fine) FFP(lc_mid) FFPI(gf_radius) FFP(gf_eps)
    FFP(tc_knee) FFP(tc_gamma) FFP(tc_contrast) FFP(tc_pivot) FFP(tc_black) FFP(tc_white)
    FFP(saturation) FFP(sat_shadow) FFP(sat_highlight) FFP(clip_desat)
    FFP(sharp_fine) FFP(sharp_mid) FFP(sharp_coarse) FFP(sharp_core) FFP(sharp_limit) FFPI(jpeg_quality)
#undef FFP
#undef FFPI
    if (n.size() == 3 && n[0] == 'h' && (n[1] == 's' || n[1] == 'l') && n[2] >= '0' && n[2] < '6') {
        (n[1] == 's' ? p.hs : p.hl)[n[2] - '0'] = v;
        return true;
    }
    if (n.size() == 3 && n[0] == 't' && n[1] == 'd' && n[2] >= '0' && n[2] < '0' + Params::kTd) { p.td[n[2] - '0'] = v; return true; }
    return false;
}

std::string params_to_string(const Params& p) {
    std::ostringstream o;
    o << "ae_hi_pct=" << p.ae_hi_pct << " ae_hi_target=" << p.ae_hi_target << " ae_short_min=" << p.ae_short_min
      << " ae_short_max=" << p.ae_short_max << " ae_mid_target=" << p.ae_mid_target << " ae_hdr_max=" << p.ae_hdr_max
      << " ae_hdr_min=" << p.ae_hdr_min << " ae_gain=" << p.ae_gain << " override_short=" << p.override_short
      << " override_hdr=" << p.override_hdr << " n_exp=" << p.n_exp << " fuse_mu=" << p.fuse_mu
      << " fuse_sigma=" << p.fuse_sigma << " fuse_shadow=" << p.fuse_shadow << " local_contrast=" << p.local_contrast << " lc_fine=" << p.lc_fine << " lc_mid=" << p.lc_mid
      << " gf_radius=" << p.gf_radius << " gf_eps=" << p.gf_eps << " tc_knee=" << p.tc_knee << " tc_gamma=" << p.tc_gamma
      << " tc_contrast=" << p.tc_contrast << " tc_pivot=" << p.tc_pivot << " tc_black=" << p.tc_black
      << " tc_white=" << p.tc_white << " saturation=" << p.saturation << " sat_shadow=" << p.sat_shadow
      << " sat_highlight=" << p.sat_highlight << " clip_desat=" << p.clip_desat << " sharp_fine=" << p.sharp_fine
      << " sharp_mid=" << p.sharp_mid << " sharp_coarse=" << p.sharp_coarse << " sharp_core=" << p.sharp_core << " sharp_limit=" << p.sharp_limit;
    for (int i = 0; i < Params::kTd; ++i) o << " td" << i << "=" << p.td[i];
    for (int i = 0; i < 6; ++i) o << " hs" << i << "=" << p.hs[i] << " hl" << i << "=" << p.hl[i];
    return o.str();
}

bool make_low(const f84::ShotMeta& meta, const uint16_t* merge, int factor, LowImage& out, std::string& err) {
    ColorSetup cs;
    if (!cs.init(meta, 1.f, err)) return false;
    cs.detect_clip(merge, meta.merge_w, meta.merge_h);
    const int W = meta.merge_w, H = meta.merge_h;
    const int LW = std::max(W / factor, 1), LH = std::max(H / factor, 1);
    out.w = LW;
    out.h = LH;
    out.rgb.assign((size_t)LW * LH * 3, 0.f);
    out.clip.assign((size_t)LW * LH, 0.f);
    const float inv = 1.f / (float)(factor * factor);
    f84::parallel_rows(LH, [&](int j) {
        for (int i = 0; i < LW; ++i) {
            float s[3] = {0, 0, 0}, cl = 0.f;
            for (int dy = 0; dy < factor; ++dy) {
                const uint16_t* row = merge + ((size_t)(j * factor + dy) * W + (size_t)i * factor) * 3;
                for (int dx = 0; dx < factor; ++dx) {
                    float o[3], c;
                    cs.lin(row + 3 * dx, o, &c);
                    s[0] += o[0]; s[1] += o[1]; s[2] += o[2]; cl += c;
                }
            }
            float* o = &out.rgb[((size_t)j * LW + i) * 3];
            for (int c = 0; c < 3; ++c) o[c] = s[c] * inv;
            out.clip[(size_t)j * LW + i] = cl * inv;
        }
    });
    return true;
}

void render_low(const LowImage& low, const Params& p, std::vector<float>& disp, Stats* st) {
    Prepared pr;
    prepare(low, p, pr, st);
    const size_t N = (size_t)low.w * low.h;
    disp.assign(N * 3, 0.f);
    for (size_t q = 0; q < N; ++q) {
        const float* lin = &low.rgb[3 * q];
        const float lg = pr.A.d[q] * std::log2(key_of(lin) + kKeyEps) + pr.B.d[q];
        shade(lin, lg, pr, p, &disp[3 * q]);
    }
}

bool finish_rgb8(const f84::ShotMeta& meta, const uint16_t* merge, const Params& p, std::vector<uint8_t>& rgb8,
                 Stats* st_in, std::string& err) {
    Stats st_local;
    Stats& st = st_in ? *st_in : st_local;
    const auto t_all = clk::now();
    const int W = meta.merge_w, H = meta.merge_h;
    if (W < 16 || H < 16 || !merge) { err = "empty merge"; return false; }
    constexpr int F = 4;
    auto t = clk::now();
    LowImage low;
    if (!make_low(meta, merge, F, low, err)) return false;
    Prepared pr;
    prepare(low, p, pr, &st);
    st.ms_low = ms_since(t);

    t = clk::now();
    ColorSetup cs;
    if (!cs.init(meta, p.clip_desat, err)) return false;
    cs.detect_clip(merge, W, H);
    rgb8.assign((size_t)W * H * 3, 0);
    const int LW = low.w, LH = low.h;
    f84::parallel_rows(H, [&](int y) {
        // low-res row coordinate of this row's centre (low pixel j covers rows [F j, F j + F))
        const float fy = clampf(((float)y + 0.5f) / F - 0.5f, 0.f, (float)(LH - 1));
        const int j0 = std::min((int)fy, LH - 1), j1 = std::min(j0 + 1, LH - 1);
        const float ty = fy - (float)j0;
        const uint16_t* src = merge + (size_t)y * W * 3;
        uint8_t* dst = rgb8.data() + (size_t)y * W * 3;
        for (int x = 0; x < W; ++x) {
            const float fx = clampf(((float)x + 0.5f) / F - 0.5f, 0.f, (float)(LW - 1));
            const int i0 = std::min((int)fx, LW - 1), i1 = std::min(i0 + 1, LW - 1);
            const float tx = fx - (float)i0;
            auto bil = [&](const Plane& P) {
                const float a = P.at(i0, j0) + (P.at(i1, j0) - P.at(i0, j0)) * tx;
                const float b = P.at(i0, j1) + (P.at(i1, j1) - P.at(i0, j1)) * tx;
                return a + (b - a) * ty;
            };
            float lin[3], out[3];
            cs.lin(src + 3 * x, lin, nullptr);
            const float lg = bil(pr.A) * std::log2(key_of(lin) + kKeyEps) + bil(pr.B);
            shade(lin, lg, pr, p, out);
            for (int c = 0; c < 3; ++c) dst[3 * x + c] = (uint8_t)(out[c] * 255.f + 0.5f);
        }
    });
    st.ms_full = ms_since(t);
    t = clk::now();
    sharpen_rgb8(rgb8.data(), W, H, p);
    st.ms_sharpen = ms_since(t);
    st.out_w = W;
    st.out_h = H;
    char note[256];
    std::snprintf(note, sizeof note, "FF finishing: short gain %.4g  HDR ratio %.4g  (key p%.1f %.4g, log-mean %.4g)",
                  st.short_gain, st.hdr_ratio, 100.0 * p.ae_hi_pct, st.key_hi, st.key_logmean);
    st.note = note;
    st.ms_total = ms_since(t_all);
    return true;
}

// ---------------------------------------------------------------- JPEG with the standard tables (T.81 Annex K)
void encode_jpeg_std(const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out) {
    static const uint8_t kLumaQ[64] = {16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
                                       14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
                                       18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
                                       49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
    static const uint8_t kChromaQ[64] = {17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
                                         24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
                                         99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
                                         99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};
    static const int kZigZag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
    static const uint8_t kDcLumBits[17] = {0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
    static const uint8_t kDcChrBits[17] = {0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
    static const uint8_t kDcVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static const uint8_t kAcLumBits[17] = {0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
    static const uint8_t kAcLumVals[162] = {
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
        0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
        0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
        0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};
    static const uint8_t kAcChrBits[17] = {0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77};
    static const uint8_t kAcChrVals[162] = {
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
        0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36,
        0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
        0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
        0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};
    f84::JpegTables t;
    for (int i = 0; i < 64; ++i) { t.base_q[0][i] = kLumaQ[i]; t.base_q[1][i] = kChromaQ[i]; t.natural[i] = kZigZag[i]; }
    t.n_knots = 2;
    t.knot_q[0] = 0.f; t.knot_v[0] = 0.f;
    t.knot_q[1] = 100.f; t.knot_v[1] = 100.f;
    const uint8_t* bits[4] = {kDcLumBits, kDcChrBits, kAcLumBits, kAcChrBits};
    const uint8_t* vals[4] = {kDcVals, kDcVals, kAcLumVals, kAcChrVals};
    const int nv[4] = {12, 12, 162, 162};
    for (int k = 0; k < 4; ++k) {
        std::memcpy(t.bits[k], bits[k], 17);
        t.vals[k].assign(vals[k], vals[k] + nv[k]);
    }
    f84::encode_jpeg_tables(t, rgb, w, h, quality, out);
}

bool finish_jpeg(const f84::ShotMeta& meta, const uint16_t* merge, const Params& p, std::vector<uint8_t>& jpeg,
                 Stats* st_in, std::string& err, std::vector<uint8_t>* rgb8_out) {
    Stats st_local;
    Stats& st = st_in ? *st_in : st_local;
    std::vector<uint8_t> rgb8;
    if (!finish_rgb8(meta, merge, p, rgb8, &st, err)) return false;
    const auto t = clk::now();
    encode_jpeg_std(rgb8.data(), meta.merge_w, meta.merge_h, p.jpeg_quality, jpeg);
    st.ms_jpeg = ms_since(t);
    if (rgb8_out) rgb8_out->swap(rgb8);
    return true;
}

}  // namespace ff
