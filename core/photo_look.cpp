#include "photo_look.h"

#include "parallel.h"
#include "photo_look_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace hhsr {
namespace {

using namespace photo_look_tables;
using Plane = std::vector<float>;

constexpr float kYr = .25f, kYg = .65f, kYb = .10f;   // brightness of white-balanced camera RGB
constexpr int kMapSide = 1008;                        // long side of the picture the brightness map is computed on
constexpr float kBaseline = .5f;                      // stops at exposure 0
constexpr float kFall[3] = {2.77f, -.48f, .40f};    // light lost to the corners: 1 + a r2 + b r4 + c r6, r = 1 there
constexpr float kCrisp = .4f;                         // fine contrast that the brightness map takes away, given back
constexpr float kCore = .05f, kEdge = .75f;           // ... except faint noise (stops), and no more than this at strong edges

inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }

// log2 / exp2 to about 1e-5, plain arithmetic so that the loops vectorise
inline float flog2(float x) {
    uint32_t i;
    std::memcpy(&i, &x, 4);
    const int e = (int)(i >> 23) - 127;
    i = (i & 0x7fffffu) | 0x3f800000u;
    float m;
    std::memcpy(&m, &i, 4);
    const float t = (m - 1.f) / (m + 1.f), t2 = t * t;   // atanh series, |t| <= 1/3
    return (float)e + t * (2.88539008f + t2 * (.961796694f + t2 * (.577078016f + t2 * (.412198583f + t2 * .32059890f))));
}
inline float fexp2(float x) {
    x = clampf(x, -60.f, 60.f);
    const float f0 = std::floor(x), f = x - f0;
    const float p = 1.f + f * (.693147181f + f * (.240226507f + f * (.0555041087f + f * (.00961812911f +
                    f * (.00133335581f + f * .000154035304f)))));
    int32_t e = (int32_t)f0 + 127;
    e = (int32_t)((uint32_t)e << 23);
    float s;
    std::memcpy(&s, &e, 4);
    return p * s;
}
inline float level(float r, float g, float b) {   // stops below white
    return clampf(flog2(std::max(kYr * r + kYg * g + kYb * b, 1.f / 2048.f)), -11.f, 1.f);
}
inline float encode(float v) {
    return v <= .0031308f ? 12.92f * v : 1.055f * fexp2(flog2(v) * (1.f / 2.4f)) - .055f;
}

// ---- small-picture helpers (the brightness map) ----------------------------------------------------------------------

inline int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
    return i;
}

// separable symmetric blur, k[0] the centre weight
void blur(const float* s, int w, int h, const float* k, int r, float* d, Plane& tmp) {
    tmp.resize((size_t)w * h);
    for (int y = 0; y < h; ++y) {
        float* t = tmp.data() + (size_t)y * w;
        const float* c = s + (size_t)y * w;
        for (int x = 0; x < w; ++x) t[x] = c[x] * k[0];
        for (int q = 1; q <= r; ++q) {
            const float* a = s + (size_t)mirror(y - q, h) * w;
            const float* b = s + (size_t)mirror(y + q, h) * w;
            for (int x = 0; x < w; ++x) t[x] += k[q] * (a[x] + b[x]);
        }
    }
    for (int y = 0; y < h; ++y) {
        const float* t = tmp.data() + (size_t)y * w;
        float* o = d + (size_t)y * w;
        const int x0 = std::min(r, w), x1 = std::max(x0, w - r);
        auto edge = [&](int x) {
            float v = t[x] * k[0];
            for (int q = 1; q <= r; ++q) v += k[q] * (t[mirror(x - q, w)] + t[mirror(x + q, w)]);
            o[x] = v;
        };
        for (int x = 0; x < x0; ++x) edge(x);
        for (int x = x0; x < x1; ++x) o[x] = t[x] * k[0];
        for (int q = 1; q <= r; ++q)
            for (int x = x0; x < x1; ++x) o[x] += k[q] * (t[x - q] + t[x + q]);
        for (int x = x1; x < w; ++x) edge(x);
    }
}

// (2r+1)^2 mean, edges repeated
void box(const Plane& s, int w, int h, int r, Plane& d) {
    Plane t((size_t)w * h);
    const float n = 1.f / (float)((2 * r + 1) * (2 * r + 1));
    for (int y = 0; y < h; ++y) {
        const float* a = s.data() + (size_t)y * w;
        for (int x = 0; x < w; ++x) {
            float v = 0.f;
            for (int q = -r; q <= r; ++q) v += a[std::min(std::max(x + q, 0), w - 1)];
            t[(size_t)y * w + x] = v;
        }
    }
    d.assign((size_t)w * h, 0.f);
    for (int y = 0; y < h; ++y)
        for (int q = -r; q <= r; ++q) {
            const float* a = t.data() + (size_t)std::min(std::max(y + q, 0), h - 1) * w;
            for (int x = 0; x < w; ++x) d[(size_t)y * w + x] += a[x] * n;
        }
}

const float kBin[3] = {6.f / 16.f, 4.f / 16.f, 1.f / 16.f};

struct Pyramid {
    static constexpr int kLevels = 7;
    int w[kLevels + 1], h[kLevels + 1];
    Plane wt[kLevels];   // 1 / the blur of the sample positions, for expand
    void init(int W, int H) {
        w[0] = W;
        h[0] = H;
        for (int l = 0; l < kLevels; ++l) {
            w[l + 1] = (w[l] + 1) / 2;
            h[l + 1] = (h[l] + 1) / 2;
            Plane o((size_t)w[l] * h[l], 0.f), t;
            for (int y = 0; y < h[l]; y += 2)
                for (int x = 0; x < w[l]; x += 2) o[(size_t)y * w[l] + x] = 1.f;
            wt[l].resize(o.size());
            blur(o.data(), w[l], h[l], kBin, 2, wt[l].data(), t);
            for (float& v : wt[l]) v = 1.f / v;
        }
    }
    void reduce(const Plane& s, int l, Plane& d, Plane& a, Plane& t) const {   // level l -> l + 1
        a.resize((size_t)w[l] * h[l]);
        blur(s.data(), w[l], h[l], kBin, 2, a.data(), t);
        d.resize((size_t)w[l + 1] * h[l + 1]);
        for (int y = 0; y < h[l + 1]; ++y)
            for (int x = 0; x < w[l + 1]; ++x) d[(size_t)y * w[l + 1] + x] = a[(size_t)y * 2 * w[l] + 2 * x];
    }
    void expand(const Plane& s, int l, Plane& d, Plane& a, Plane& t) const {   // level l + 1 -> l
        a.assign((size_t)w[l] * h[l], 0.f);
        for (int y = 0; y < h[l + 1]; ++y)
            for (int x = 0; x < w[l + 1]; ++x) a[(size_t)y * 2 * w[l] + 2 * x] = s[(size_t)y * w[l + 1] + x];
        d.resize(a.size());
        blur(a.data(), w[l], h[l], kBin, 2, d.data(), t);
        for (size_t i = 0; i < d.size(); ++i) d[i] *= wt[l][i];
    }
};

// y without its steps smaller than `sig` stops (fast local Laplacian filter): what is left are the large steps
void large_steps(const Pyramid& P, const Plane& y, float sig, Plane& out) {
    constexpr int L = Pyramid::kLevels;
    Plane G[L + 1], O[L + 1], a, t;
    G[0] = y;
    for (int l = 0; l < L; ++l) P.reduce(G[l], l, G[l + 1], a, t);
    for (int l = 0; l <= L; ++l) O[l].assign(G[l].size(), 0.f);
    const float step = sig * .5f;
    const auto mm = std::minmax_element(y.begin(), y.end());
    const float g0 = std::floor(*mm.first / step) * step;
    const int n = std::max(1, (int)std::ceil((*mm.second + step - g0) / step));
    std::mutex mu;
    parallel_rows(n, 0, [&](int i) {
        const float g = g0 + step * (float)i;
        Plane p[L + 1], e, b, c;
        p[0].resize(y.size());
        for (size_t k = 0; k < y.size(); ++k) p[0][k] = clampf(y[k] - g, -sig, sig);
        for (int l = 0; l < L; ++l) {
            P.reduce(p[l], l, p[l + 1], b, c);
            P.expand(p[l + 1], l, e, b, c);
            for (size_t k = 0; k < e.size(); ++k)
                p[l][k] = (p[l][k] - e[k]) * std::max(0.f, 1.f - std::fabs(G[l][k] - g) / step);
        }
        // a value lies between two steps, so every pixel gets two terms and the order of the threads does not matter
        std::lock_guard<std::mutex> lk(mu);
        for (int l = 0; l < L; ++l)
            for (size_t k = 0; k < p[l].size(); ++k) O[l][k] += p[l][k];
    });
    Plane r((size_t)P.w[L] * P.h[L], 0.f), e;
    for (int l = L - 1; l >= 0; --l) {
        P.expand(r, l, e, a, t);
        r.resize(e.size());
        for (size_t k = 0; k < e.size(); ++k) r[k] = e[k] + O[l][k];
    }
    out.resize(y.size());
    for (size_t k = 0; k < y.size(); ++k) out[k] = y[k] - r[k];
}

float local_table(const float* T, float u, float v) {   // u: exposed level, v: detail, in stops
    const float a = clampf((u + 10.f) / 10.5f * 39.f, 0.f, 37.999f), b = clampf((v / 4.f + 1.f) * .5f * 12.f, 0.f, 11.999f);
    const int i = (int)a, j = (int)b;
    const float f = a - (float)i, e = b - (float)j;
    const float* p = T + i * 13 + j;
    return (1.f - f) * ((1.f - e) * p[0] + e * p[1]) + f * ((1.f - e) * p[13] + e * p[14]);
}

// The network of the brightness map: 20 inputs, two hidden layers of 48 with x / (1 + e^-x), one output in stops
constexpr int kIn = 20, kHid = 48;
float map_net(const float* in) {
    float x[kIn], a[kHid], b[kHid];
    for (int i = 0; i < kIn; ++i) x[i] = clampf((in[i] - kNetMean[i]) * kNetScale[i], -4.f, 4.f);
    auto layer = [](const float* w, const float* bias, const float* v, int n, float* o) {
        for (int j = 0; j < kHid; ++j) {
            const float* p = w + j * n;
            float s = bias[j];
            for (int i = 0; i < n; ++i) s += p[i] * v[i];
            o[j] = s / (1.f + fexp2(-1.44269504f * s));
        }
    };
    layer(kNetW0, kNetB0, x, kIn, a);
    layer(kNetW1, kNetB1, a, kHid, b);
    float s = kNetB2[0];
    for (int i = 0; i < kHid; ++i) s += kNetW2[i] * b[i];
    return s;
}

struct Look {
    const uint16_t* rgb = nullptr;
    int W = 0, H = 0, k = 1, w = 0, h = 0;   // k: full-size pixels per map pixel
    float gain[3] = {1.f, 1.f, 1.f};         // white balance, and 1 / 65535
    float ev = 0.f;
    float fall = 0.f;                        // corner correction: r2 per squared pixel from the centre, 0 = off
    Plane A, B;                              // brightness map: stops = A * level + B

    void row(int y, float* r, float* g, float* b) const {
        const uint16_t* s = rgb + (size_t)y * W * 3u;
        for (int x = 0; x < W; ++x) {
            r[x] = std::min((float)s[x * 3] * gain[0], 1.f);
            g[x] = std::min((float)s[x * 3 + 1] * gain[1], 1.f);
            b[x] = std::min((float)s[x * 3 + 2] * gain[2], 1.f);
        }
        if (fall <= 0.f) return;
        const float dy = (float)y + .5f - .5f * (float)H;
        for (int x = 0; x < W; ++x) {
            const float dx = (float)x + .5f - .5f * (float)W, q = std::min((dx * dx + dy * dy) * fall, 1.f);
            const float v = 1.f + q * (kFall[0] + q * (kFall[1] + q * kFall[2]));
            r[x] *= v;   // over 1 is kept: the highlights are pulled down later
            g[x] *= v;
            b[x] *= v;
        }
    }

    void make_map() {
        k = std::max(1, (int)std::lround((double)std::max(W, H) / kMapSide));
        w = (W + k - 1) / k;
        h = (H + k - 1) / k;
        Plane y((size_t)w * h), ys, tmp, cr(y.size()), cg(y.size()), cb(y.size());
        parallel_rows(h, 0, [&](int j) {
            Plane r(W), g(W), b(W), s((size_t)w, 0.f);
            float *sr = cr.data() + (size_t)j * w, *sg = cg.data() + (size_t)j * w, *sb = cb.data() + (size_t)j * w;
            const int y0 = j * k, y1 = std::min(H, y0 + k);
            for (int q = y0; q < y1; ++q) {
                row(q, r.data(), g.data(), b.data());
                for (int x = 0; x < W; ++x) {
                    const int i = x / k;
                    s[i] += kYr * r[x] + kYg * g[x] + kYb * b[x];
                    sr[i] += r[x];
                    sg[i] += g[x];
                    sb[i] += b[x];
                }
            }
            for (int x = 0; x < w; ++x) {
                const float m = s[x] / (float)((y1 - y0) * (std::min(W, (x + 1) * k) - x * k));
                y[(size_t)j * w + x] = clampf(flog2(std::max(m, 1.f / 2048.f)), -11.f, 1.f);
            }
        });
        ys.resize(y.size());
        const float g1 = std::exp(-1.f / .72f), g2 = std::exp(-4.f / .72f), gn = 1.f / (1.f + 2.f * (g1 + g2));
        const float gk[3] = {gn, g1 * gn, g2 * gn};
        blur(y.data(), w, h, gk, 2, ys.data(), tmp);
        Pyramid P;
        P.init(w, h);
        Plane m(y.size(), ev), big;
        const float sig[3] = {5.f, 1.5f, .5f};
        const float* T[3] = {kLocal0, kLocal1, kLocal2};
        std::vector<Plane> in(11);   // what the network sees of each pixel: level, detail at 3 strengths, 7 surrounds
        in[0].resize(y.size());
        for (size_t i = 0; i < y.size(); ++i) in[0][i] = y[i] + ev;
        for (int t = 0; t < 3; ++t) {
            large_steps(P, ys, sig[t], big);
            in[1 + t].resize(y.size());
            for (size_t i = 0; i < y.size(); ++i) {
                m[i] += local_table(T[t], big[i] + ev, y[i] - big[i]);
                in[1 + t][i] = y[i] - big[i];
            }
        }
        {
            Plane G[Pyramid::kLevels + 1], a, t;
            G[0] = y;
            for (int l = 0; l < Pyramid::kLevels; ++l) P.reduce(G[l], l, G[l + 1], a, t);
            parallel_rows(Pyramid::kLevels, 0, [&](int l) {
                Plane s = G[l + 1], d, a2, t2;
                for (int q = l; q >= 0; --q) {
                    P.expand(s, q, d, a2, t2);
                    s.swap(d);
                }
                for (size_t i = 0; i < y.size(); ++i) s[i] -= y[i];
                in[4 + l].swap(s);
            });
        }
        // the look depends on the whole picture too: its dark, middle and bright ends
        float ends[4];
        {
            Plane s = in[0];
            const float at[4] = {.05f, .25f, .75f, .95f};
            for (int q = 0; q < 4; ++q) {
                auto it = s.begin() + (std::ptrdiff_t)((float)(s.size() - 1) * at[q]);
                std::nth_element(s.begin(), it, s.end());
                ends[q] = *it;
            }
        }
        // the local lift also depends on the colour: reds come out darker, yellow-greens brighter
        Plane sr, sg, sb;
        box(cr, w, h, 1, sr);
        box(cg, w, h, 1, sg);
        box(cb, w, h, 1, sb);
        const float lo = (float)(k * k) / 2048.f;
        parallel_rows(h, 0, [&](int j) {
          float f[kIn];
          for (int q = 0; q < 4; ++q) f[16 + q] = ends[q];
          for (size_t i = (size_t)j * w, e = i + w; i < e; ++i) {
            const float lg = flog2(std::max(sg[i], lo));
            const float a = clampf(flog2(std::max(sr[i], lo)) - lg, -1.25f, 1.25f) / 1.25f;
            const float b = clampf(flog2(std::max(sb[i], lo)) - lg, -1.5f, .75f) / 1.125f;
            for (int q = 0; q < 11; ++q) f[q] = in[q][i];
            f[11] = a;
            f[12] = b;
            f[13] = a * a;
            f[14] = a * b;
            f[15] = b * b;
            m[i] += kHue[0] * a + kHue[1] * b + kHue[2] * a * a + kHue[3] * a * b + kHue[4] * b * b + map_net(f);
          }
        });
        // the map as a line in the brightness of the small picture, so that it can follow the full-size edges
        const size_t n = y.size();
        Plane c(n), mi, mp, ip, ii;
        box(y, w, h, 2, mi);
        box(m, w, h, 2, mp);
        for (size_t i = 0; i < n; ++i) c[i] = y[i] * m[i];
        box(c, w, h, 2, ip);
        for (size_t i = 0; i < n; ++i) c[i] = y[i] * y[i];
        box(c, w, h, 2, ii);
        Plane a(n), b(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = (ip[i] - mi[i] * mp[i]) / (std::max(ii[i] - mi[i] * mi[i], 0.f) + .005f);
            b[i] = mp[i] - a[i] * mi[i];
        }
        box(a, w, h, 1, A);
        box(b, w, h, 1, B);
    }

    void map_row(const Plane& z, int y, float* o) const {   // one full-size row of a map, bilinear
        const float v = ((float)y + .5f) / (float)k - .5f;
        const int v0 = std::min(std::max((int)std::floor(v), 0), std::max(h - 2, 0)), v1 = std::min(v0 + 1, h - 1);
        const float f = clampf(v - (float)v0, 0.f, 1.f);
        const float *p = z.data() + (size_t)v0 * w, *q = z.data() + (size_t)v1 * w;
        for (int x = 0; x < W; ++x) {
            const float u = ((float)x + .5f) / (float)k - .5f;
            const int u0 = std::min(std::max((int)std::floor(u), 0), std::max(w - 2, 0)), u1 = std::min(u0 + 1, w - 1);
            const float e = clampf(u - (float)u0, 0.f, 1.f);
            o[x] = (p[u0] * (1.f - e) + p[u1] * e) * (1.f - f) + (q[u0] * (1.f - e) + q[u1] * e) * f;
        }
    }
};

// Linear light after the brightness map -> display sRGB
void paint(const float* r, const float* g, const float* b, int n, uint8_t* o) {
    constexpr int kN = 256;
    float xr[kN], xg[kN], xb[kN], S[kN], cu[kN], cv[kN], lv[kN], fade[kN], lr[kN], lg[kN], lb[kN];
    static const float P2S[9] = {2.0341926f, -.7274198f, -.3067655f, -.2288108f, 1.2317292f, -.0029216f,
                                 -.0085649f, -.1532726f, 1.1618390f};   // ProPhoto primaries -> sRGB primaries
    const float* M = kMatrix;
    for (int s = 0; s < n; s += kN) {
        const int m = std::min(kN, n - s);
        for (int i = 0; i < m; ++i) {
            const float R = r[s + i], G = g[s + i], Bl = b[s + i];
            const float p = M[0] * R + M[1] * G + M[2] * Bl, q = M[3] * R + M[4] * G + M[5] * Bl,
                        t = M[6] * R + M[7] * G + M[8] * Bl;
            const float a = std::max(P2S[0] * p + P2S[1] * q + P2S[2] * t, 1e-7f),
                        c = std::max(P2S[3] * p + P2S[4] * q + P2S[5] * t, 1e-7f),
                        d = std::max(P2S[6] * p + P2S[7] * q + P2S[8] * t, 1e-7f);
            S[i] = a + c + d;
            const float u = (a - c) / S[i], v = (d - c) / S[i];
            // hue / purity scale, smooth at neutral so that colour noise on grey things stays invisible
            const float pu = u * fexp2(-.2f * flog2(u * u + .0625f)), pv = v * fexp2(-.2f * flog2(v * v + .0625f));
            cu[i] = clampf(pu * .62f + .5f, 0.f, 1.f) * 16.f;
            cv[i] = clampf(pv * .62f + .5f, 0.f, 1.f) * 16.f;
            const float ls = flog2(S[i] * (1.f / 3.f)), fd = clampf((ls + 7.5f) * (1.f / 1.5f), 0.f, 1.f);
            lv[i] = clampf((ls + 8.5f) / 10.5f, 0.f, 1.f) * 6.f;
            fade[i] = fd * fd * (3.f - 2.f * fd);   // near black the colour is mostly noise: no correction there
            constexpr float ks = 1024.f / 13.5f;
            lr[i] = clampf((flog2(std::max(p, 1e-6f)) + 11.f) * ks, 0.f, 1023.999f);
            lg[i] = clampf((flog2(std::max(q, 1e-6f)) + 11.f) * ks, 0.f, 1023.999f);
            lb[i] = clampf((flog2(std::max(t, 1e-6f)) + 11.f) * ks, 0.f, 1023.999f);
        }
        for (int i = 0; i < m; ++i) {
            auto cur = [](float z) {
                const int j = (int)z;
                return kCurve[j] + (z - (float)j) * (kCurve[j + 1] - kCurve[j]);
            };
            xr[i] = cur(lr[i]);
            xg[i] = cur(lg[i]);
            xb[i] = cur(lb[i]);
        }
        for (int i = 0; i < m; ++i) {
            const float p = xr[i], q = xg[i], t = xb[i];
            xr[i] = encode(clampf(P2S[0] * p + P2S[1] * q + P2S[2] * t, 0.f, 1.f));
            xg[i] = encode(clampf(P2S[3] * p + P2S[4] * q + P2S[5] * t, 0.f, 1.f));
            xb[i] = encode(clampf(P2S[6] * p + P2S[7] * q + P2S[8] * t, 0.f, 1.f));
        }
        for (int i = 0; i < m; ++i) {
            const int a = std::min((int)cu[i], 15), c = std::min((int)cv[i], 15), d = std::min((int)lv[i], 5);
            const float fa = cu[i] - (float)a, fc = cv[i] - (float)c, fd = lv[i] - (float)d;
            float t[3] = {0.f, 0.f, 0.f};
            for (int q = 0; q < 8; ++q) {
                const float wq = ((q & 1) ? fa : 1.f - fa) * ((q & 2) ? fc : 1.f - fc) * ((q & 4) ? fd : 1.f - fd) * fade[i];
                const float* e = kColour + (((a + (q & 1)) * 17 + c + ((q >> 1) & 1)) * 7 + d + (q >> 2)) * 3;
                t[0] += wq * e[0];
                t[1] += wq * e[1];
                t[2] += wq * e[2];
            }
            uint8_t* z = o + (size_t)(s + i) * 3u;
            z[0] = (uint8_t)(clampf(xr[i] + t[0], 0.f, 1.f) * 255.f + .5f);
            z[1] = (uint8_t)(clampf(xg[i] + t[1], 0.f, 1.f) * 255.f + .5f);
            z[2] = (uint8_t)(clampf(xb[i] + t[2], 0.f, 1.f) * 255.f + .5f);
        }
    }
}

// Rows j0 .. j1 of the finished picture
void strip(const Look& K, int j0, int j1, uint8_t* out) {
    constexpr int kM = 12;   // rows needed above and below
    const int W = K.W, H = K.H, n = j1 - j0 + 2 * kM;
    const size_t N = (size_t)n * W;
    // chroma as red and blue minus brightness; green follows from the two
    Plane r(N), g(N), b(N), Y(N), I(N), II(N), ir(N), ib(N), y(N);
    auto at = [&](Plane& p, int j) { return p.data() + (size_t)j * W; };
    for (int j = 0; j < n; ++j) {
        const int q = std::min(std::max(j0 - kM + j, 0), H - 1);
        float *R = at(r, j), *G = at(g, j), *Bl = at(b, j), *L = at(Y, j), *s = at(I, j), *ss = at(II, j), *a = at(ir, j),
              *c = at(ib, j), *l = at(y, j);
        K.row(q, R, G, Bl);
        for (int x = 0; x < W; ++x) {
            L[x] = kYr * R[x] + kYg * G[x] + kYb * Bl[x];
            l[x] = level(R[x], G[x], Bl[x]);
            s[x] = std::sqrt(L[x]);
            ss[x] = s[x] * s[x];
            R[x] -= L[x];
            Bl[x] -= L[x];
            a[x] = s[x] * R[x];
            c[x] = s[x] * Bl[x];
        }
    }
    Plane t((size_t)W);
    // 5 x 5 mean in place of rows [lo + 2, hi - 2) -> d (rows outside are not valid)
    auto mean5 = [&](Plane& p, int lo, int hi, Plane& d) {
        for (int j = lo + 2; j < hi - 2; ++j) {
            const float *a0 = at(p, j - 2), *a1 = at(p, j - 1), *a2 = at(p, j), *a3 = at(p, j + 1), *a4 = at(p, j + 2);
            for (int x = 0; x < W; ++x) t[x] = (a0[x] + a1[x] + a2[x] + a3[x] + a4[x]) * .04f;
            float* o = at(d, j);
            for (int x = 2; x < W - 2; ++x) o[x] = t[x - 2] + t[x - 1] + t[x] + t[x + 1] + t[x + 2];
            for (int x = 0; x < W; ++x) {
                if (x == 2 && W > 4) x = W - 2;
                float v = 0.f;
                for (int q = -2; q <= 2; ++q) v += t[std::min(std::max(x + q, 0), W - 1)];
                o[x] = v;
            }
        }
    };
    const int c0 = kM - 4, c1 = n - kM + 4;
    Plane mi(N), mii(N), mr(N), mb(N), mir(N), mib(N);
    mean5(I, c0, c1, mi);
    mean5(II, c0, c1, mii);
    mean5(r, c0, c1, mr);
    mean5(b, c0, c1, mb);
    mean5(ir, c0, c1, mir);
    mean5(ib, c0, c1, mib);
    for (size_t i = (size_t)(c0 + 2) * W; i < (size_t)(c1 - 2) * W; ++i) {
        const float v = 1.f / (std::max(mii[i] - mi[i] * mi[i], 0.f) + 2e-4f);
        const float a = (mir[i] - mi[i] * mr[i]) * v, c = (mib[i] - mi[i] * mb[i]) * v;
        mir[i] = a;
        mr[i] -= a * mi[i];
        mib[i] = c;
        mb[i] -= c * mi[i];
    }
    mean5(mir, c0 + 2, c1 - 2, ir);
    mean5(mr, c0 + 2, c1 - 2, II);
    mean5(mib, c0 + 2, c1 - 2, ib);
    mean5(mb, c0 + 2, c1 - 2, mi);

    float gk[kM + 1], gs = 0.f;
    for (int q = 0; q <= kM; ++q) {
        gk[q] = std::exp(-(float)(q * q) / 32.f);
        gs += q ? 2.f * gk[q] : gk[q];
    }
    for (float& v : gk) v /= gs;
    Plane A((size_t)W), B((size_t)W), s1((size_t)W), s2((size_t)W);
    for (int j = kM; j < n - kM; ++j) {
        const int q = j0 + j - kM;
        K.map_row(K.A, q, A.data());
        K.map_row(K.B, q, B.data());
        const float* l = at(y, j);
        for (int x = 0; x < W; ++x) s1[x] = gk[0] * l[x];
        for (int d = 1; d <= kM; ++d) {
            const float *u = at(y, j - d), *v = at(y, j + d);
            for (int x = 0; x < W; ++x) s1[x] += gk[d] * (u[x] + v[x]);
        }
        const int x0 = std::min(kM, W), x1 = std::max(x0, W - kM);
        for (int x = 0; x < W; ++x) {
            if (x == x0) x = x1;
            if (x >= W) break;
            float v = gk[0] * s1[x];
            for (int d = 1; d <= kM; ++d) v += gk[d] * (s1[std::max(x - d, 0)] + s1[std::min(x + d, W - 1)]);
            s2[x] = v;
        }
        for (int x = x0; x < x1; ++x) s2[x] = gk[0] * s1[x];
        for (int d = 1; d <= kM; ++d)
            for (int x = x0; x < x1; ++x) s2[x] += gk[d] * (s1[x - d] + s1[x + d]);
        float *R = at(r, j), *G = at(g, j), *Bl = at(b, j);
        const float *L = at(Y, j), *s = at(I, j), *ar = at(ir, j), *br = at(II, j), *ab = at(ib, j), *bb = at(mi, j);
        for (int x = 0; x < W; ++x) {
            const float cr = ar[x] * s[x] + br[x], cb = ab[x] * s[x] + bb[x], cg = -(kYr * cr + kYb * cb) * (1.f / kYg);
            const float d0 = l[x] - s2[x], d2 = d0 * d0, dc = clampf(d0, -kEdge, kEdge) * d2 / (d2 + kCore * kCore);
            const float e = fexp2(A[x] * l[x] + B[x] + kCrisp * dc);
            R[x] = std::max(L[x] + cr, 0.f) * e;
            G[x] = std::max(L[x] + cg, 0.f) * e;
            Bl[x] = std::max(L[x] + cb, 0.f) * e;
        }
        paint(R, G, Bl, W, out + (size_t)q * W * 3u);
    }
}

}  // namespace

bool photo_look_from_rgb16(const uint16_t* rgb, int W, int H, const LinearDngColorInfo& info, const PhotoLookParams& p,
                           std::vector<uint8_t>& out) {
    out.clear();
    if (!rgb || W < 8 || H < 8) return false;
    Look K;
    K.rgb = rgb;
    K.W = W;
    K.H = H;
    K.ev = p.exposure_ev + kBaseline;
    if (p.corner_zoom >= 1.f)
        K.fall = 4.f / ((float)W * (float)W + (float)H * (float)H) / (p.corner_zoom * p.corner_zoom);
    // AsShotNeutral is the camera's neutral in the stored samples (1, 1, 1 when they are already balanced); without it
    // the private tag's gains, which the writer fills in for samples that still need balancing.
    float g[3] = {1.f, 1.f, 1.f};
    if (info.has_as_shot_neutral && info.as_shot_neutral[1] > 1e-6f) {
        for (int c = 0; c < 3; c += 2)
            if (info.as_shot_neutral[c] > 1e-6f) g[c] = info.as_shot_neutral[1] / info.as_shot_neutral[c];
    } else if (info.has_wb && info.wb[1] > 1e-6f) {
        for (int c = 0; c < 3; c += 2) g[c] = info.wb[c] / info.wb[1];
    }
    for (int c = 0; c < 3; ++c) K.gain[c] = ((std::isfinite(g[c]) && g[c] > 0.f) ? g[c] : 1.f) / 65535.f;
    K.make_map();
    out.resize((size_t)W * H * 3u);
    constexpr int kRows = 48;
    parallel_rows((H + kRows - 1) / kRows, 0, [&](int s) { strip(K, s * kRows, std::min(H, (s + 1) * kRows), out.data()); });
    return true;
}

bool photo_look_from_dng(const std::string& path, const PhotoLookParams& p, std::vector<uint8_t>& out, int& W, int& H, int& orientation) {
    out.clear();
    W = H = 0;
    orientation = 1;
    std::vector<uint16_t> rgb;
    LinearDngColorInfo info;
    if (!load_linear_dng_rgb16_info(path, rgb, W, H, info) || W <= 0 || H <= 0) return false;
    orientation = info.orientation;
    return photo_look_from_rgb16(rgb.data(), W, H, info, p, out);
}

void shrink_rgb8(std::vector<uint8_t>& rgb8, int& W, int& H, size_t max_pixels) {
    if (W <= 0 || H <= 0 || max_pixels == 0 || (size_t)W * (size_t)H <= max_pixels) return;
    const double s = std::sqrt((double)max_pixels / ((double)W * (double)H));
    int nw = std::max(1, (int)std::lround(W * s)), nh = std::max(1, (int)std::lround(H * s));
    if ((size_t)nw * (size_t)nh > max_pixels) nh = std::max(1, (int)(max_pixels / (size_t)nw));
    // per output position: the first source position and its weights (n of them, summing to 1)
    struct Axis { int n = 0; std::vector<int> first; std::vector<float> w; };
    auto axis = [](int from, int to) {
        const double step = (double)from / (double)to, reach = 2.0 * step, pi = 3.14159265358979323846;
        Axis a;
        a.n = std::min(from, (int)std::ceil(2.0 * reach) + 1);
        a.first.resize((size_t)to);
        a.w.resize((size_t)to * (size_t)a.n);
        for (int i = 0; i < to; ++i) {
            const double c = (i + 0.5) * step - 0.5;
            const int f = std::min(from - a.n, std::max(0, (int)std::ceil(c - reach)));
            float* w = &a.w[(size_t)i * (size_t)a.n];
            double sum = 0.0;
            a.first[(size_t)i] = f;
            for (int k = 0; k < a.n; ++k) {
                const double t = std::fabs((f + k - c) / step);
                const double v = t < 1e-9 ? 1.0 : (t >= 2.0 ? 0.0 : 2.0 * std::sin(pi * t) * std::sin(pi * t * 0.5) / (pi * pi * t * t));
                w[k] = (float)v;
                sum += v;
            }
            for (int k = 0; k < a.n; ++k) w[k] = (float)(w[k] / sum);
        }
        return a;
    };
    const Axis ax = axis(W, nw), ay = axis(H, nh);
    std::vector<uint8_t> out((size_t)nw * (size_t)nh * 3u);
    const size_t row = (size_t)W * 3u;
    parallel_rows(nh, 0, [&](int y) {
        std::vector<float> v(row, 0.f);   // the source rows of this output row, weighted
        const float* wy = &ay.w[(size_t)y * (size_t)ay.n];
        for (int k = 0; k < ay.n; ++k) {
            const uint8_t* r = rgb8.data() + (size_t)(ay.first[(size_t)y] + k) * row;
            for (size_t i = 0; i < row; ++i) v[i] += wy[k] * (float)r[i];
        }
        uint8_t* o = out.data() + (size_t)y * (size_t)nw * 3u;
        for (int x = 0; x < nw; ++x, o += 3) {
            const float* wx = &ax.w[(size_t)x * (size_t)ax.n];
            const float* p = v.data() + (size_t)ax.first[(size_t)x] * 3u;
            float c[3] = {0.f, 0.f, 0.f};
            for (int k = 0; k < ax.n; ++k, p += 3)
                for (int q = 0; q < 3; ++q) c[q] += wx[k] * p[q];
            for (int q = 0; q < 3; ++q) o[q] = (uint8_t)std::min(255.f, std::max(0.f, c[q] + 0.5f));
        }
    });
    rgb8 = std::move(out);
    W = nw;
    H = nh;
}

}  // namespace hhsr
