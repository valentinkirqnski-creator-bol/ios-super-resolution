// alg6_84.cpp - Algorithm 6 (IPOL / Wronski) robustness on the GCam 8.4 engine's frames (see alg6_84.h). NOT Google's.
#include "alg6_84.h"
#include "../gpu/sb84_passes.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace alg6_84 {

namespace {

int n_threads(int want) {
    if (want > 0) return want;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return (int)std::min(hw, 6u);
}

void par_for(int n, int threads, const std::function<void(int, int)> &body) {   // body(begin, end)
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) { body(0, n); return; }
    std::vector<std::thread> ts;
    const int chunk = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int b = t * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        ts.emplace_back([&, b, e] { body(b, e); });
    }
    for (auto &t : ts) t.join();
}

// ---------------------------------------------------------------- Monte Carlo noise curves (88759c3 robustness.cpp,
// fast_monte_carlo.py): NumPy RandomState (MT19937 + polar Box-Muller), seeded per brightness bin
constexpr int kPatches = 100000;
constexpr int kBins = 1000;
constexpr float kTol = 3.f;

struct NumpyRandomState {
    static constexpr int N = 624, M = 397;
    uint32_t key[N]{};
    int pos = N, has_gauss = 0;
    double gauss = 0.0;
    explicit NumpyRandomState(uint32_t seed) {
        for (int i = 0; i < N; ++i) {
            key[i] = seed;
            seed = (1812433253u * (seed ^ (seed >> 30)) + (uint32_t)i + 1u) & 0xffffffffu;
        }
    }
    uint32_t next() {
        uint32_t y;
        if (pos == N) {
            int i;
            for (i = 0; i < N - M; ++i) {
                y = (key[i] & 0x80000000u) | (key[i + 1] & 0x7fffffffu);
                key[i] = key[i + M] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            }
            for (; i < N - 1; ++i) {
                y = (key[i] & 0x80000000u) | (key[i + 1] & 0x7fffffffu);
                key[i] = key[i + (M - N)] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            }
            y = (key[N - 1] & 0x80000000u) | (key[0] & 0x7fffffffu);
            key[N - 1] = key[M - 1] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            pos = 0;
        }
        y = key[pos++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    double dbl() {
        const long a = (long)(next() >> 5), b = (long)(next() >> 6);
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }
    double gaussian() {
        if (has_gauss) { has_gauss = 0; const double t = gauss; gauss = 0.0; return t; }
        double f, x1, x2, r2;
        do {
            x1 = 2.0 * dbl() - 1.0;
            x2 = 2.0 * dbl() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        f = std::sqrt(-2.0 * std::log(r2) / r2);
        gauss = f * x1;
        has_gauss = 1;
        return f * x2;
    }
};

void non_linearity_bound(float alpha, float beta, float tol, float &xmin, float &xmax) {
    const double a = alpha, b = beta, t2 = (double)tol * tol;
    xmin = (float)(t2 / 2.0 * (a + std::sqrt(t2 * a * a + 4.0 * b)));
    const double inner = std::pow(2.0 + t2 * a, 2.0) - 4.0 * (1.0 + t2 * b);
    xmax = (float)((2.0 + t2 * a - std::sqrt(std::max(0.0, inner))) / 2.0);
}

void unitary_mc(float alpha, float beta, float b, float &diff_mean, float &std_mean) {
    const double bd = b, scale = std::sqrt(std::max(0.0, (double)alpha * bd + (double)beta));
    NumpyRandomState rng(1337u + (uint32_t)std::lround(bd * (double)kBins));
    static thread_local std::vector<double> m1, s1, m2, s2;
    auto fill = [&](std::vector<double> &means, std::vector<double> &stds) {
        means.resize(kPatches);
        stds.resize(kPatches);
        for (int i = 0; i < kPatches; ++i) {
            double p[9], m = 0.0;
            for (int j = 0; j < 9; ++j) {
                double v = bd + scale * rng.gaussian();
                v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                p[j] = v;
                m += v;
            }
            m /= 9.0;
            double s = 0.0;
            for (int j = 0; j < 9; ++j) s += (p[j] - m) * (p[j] - m);
            means[(size_t)i] = m;
            stds[(size_t)i] = std::sqrt(s / 9.0);
        }
    };
    fill(m1, s1);
    fill(m2, s2);
    double ss = 0.0, sd = 0.0;
    for (int i = 0; i < kPatches; ++i) {
        ss += 0.5 * (s1[(size_t)i] + s2[(size_t)i]);
        sd += std::fabs(m1[(size_t)i] - m2[(size_t)i]);
    }
    diff_mean = (float)(sd / kPatches);
    std_mean = (float)(ss / kPatches);
}

struct Curves { std::vector<float> std_c, diff_c; };

Curves build_curves(float alpha, float beta, int threads) {
    Curves c;
    c.std_c.assign(kBins + 1, 0.f);
    c.diff_c.assign(kBins + 1, 0.f);
    if (!(alpha > 0.f) && !(beta > 0.f)) return c;
    float xmin, xmax;
    non_linearity_bound(alpha, beta, kTol, xmin, xmax);
    const int imin = (int)std::ceil(xmin * (float)kBins) + 1, imax = (int)std::floor(xmax * (float)kBins) - 1;
    const bool full = imin > kBins;
    std::vector<int> bins;
    for (int i = 0; i <= kBins; ++i)
        if (full || i <= imin || i >= imax) bins.push_back(i);
    par_for((int)bins.size(), threads, [&](int b0, int b1) {
        for (int j = b0; j < b1; ++j) {
            const int i = bins[(size_t)j];
            unitary_mc(alpha, beta, i / (float)kBins, c.diff_c[(size_t)i], c.std_c[(size_t)i]);
        }
    });
    if (!full && imin >= 0 && imax <= kBins && imin < imax) {   // interp_MC: linear in the squared values
        const float s2a = c.std_c[(size_t)imin] * c.std_c[(size_t)imin], s2b = c.std_c[(size_t)imax] * c.std_c[(size_t)imax];
        const float d2a = c.diff_c[(size_t)imin] * c.diff_c[(size_t)imin], d2b = c.diff_c[(size_t)imax] * c.diff_c[(size_t)imax];
        const float b0 = (imin - 1) / (float)kBins, b1 = (imax + 1) / (float)kBins;
        for (int i = imin; i <= imax; ++i) {
            const float nb = (i / (float)kBins - b0) / (b1 - b0);
            c.std_c[(size_t)i] = std::sqrt(std::max(0.f, nb * (s2b - s2a) + s2a));
            c.diff_c[(size_t)i] = std::sqrt(std::max(0.f, nb * (d2b - d2a) + d2a));
        }
    }
    return c;
}

std::mutex g_cache_mu;
std::map<std::pair<float, float>, std::shared_ptr<Curves>> g_cache;   // ~8 KB per entry, never evicted

std::shared_ptr<Curves> curves_cached(float alpha, float beta, int threads) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    auto it = g_cache.find({alpha, beta});
    if (it != g_cache.end()) return it->second;
    auto c = std::make_shared<Curves>(build_curves(alpha, beta, threads));
    g_cache[{alpha, beta}] = c;
    return c;
}

// ---------------------------------------------------------------- guide + local statistics
const int kSwz[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {1, 0, 3, 2}, {2, 3, 0, 1}};   // uniform order <- quad (TL TR BL BR)

// half-res linear guide (R, mean G, B): raw * gains + blt per site (the engine's normalisation, no clamp)
void make_guide(const uint16_t *raw, int W, int GW, int GH, int swz, const float g[4], const float o[4], float *guide,
                int threads) {
    const int *pm = kSwz[std::max(0, std::min(3, swz))];
    par_for(GH, threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < GW; ++x) {
                const uint16_t *q0 = raw + (size_t)(2 * y) * W + 2 * x, *q1 = q0 + W;
                const float t[4] = {(float)q0[0], (float)q0[1], (float)q1[0], (float)q1[1]};
                float s[4];
                for (int k = 0; k < 4; ++k) s[k] = t[pm[k]] * g[k] + o[k];
                float *d = guide + ((size_t)y * GW + x) * 3;
                d[0] = s[0];
                d[1] = 0.5f * (s[1] + s[2]);
                d[2] = s[3];
            }
    });
}

// 3x3 population mean / variance, clamped borders; var may be null
void local_stats(const float *guide, int GW, int GH, float *mean, float *var, int threads) {
    par_for(GH, threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < GW; ++x)
                for (int c = 0; c < 3; ++c) {
                    float s = 0.f, s2 = 0.f;
                    for (int i = -1; i <= 1; ++i) {
                        const int yy = std::max(0, std::min(GH - 1, y + i));
                        for (int j = -1; j <= 1; ++j) {
                            const int xx = std::max(0, std::min(GW - 1, x + j));
                            const float v = guide[((size_t)yy * GW + xx) * 3 + c];
                            s += v;
                            s2 += v * v;
                        }
                    }
                    const float m = s / 9.f;
                    mean[((size_t)y * GW + x) * 3 + c] = m;
                    if (var) var[((size_t)y * GW + x) * 3 + c] = s2 / 9.f - m * m;
                }
    });
}

inline float dodgson_w(float x) {
    const float ax = std::fabs(x);
    if (ax <= 0.5f) return -2.f * ax * ax + 1.f;
    if (ax <= 1.5f) return ax * ax - 2.5f * ax + 1.5f;
    return 0.f;
}

// Dodgson approximating quadratic at guide coordinate (ly, lx) (88759c3 sample_dogson): nch planes of an interleaved
// 3-channel image; false when the centre is outside the guide (Python: +inf)
inline bool dodgson3(const float *img, int GW, int GH, float ly, float lx, float out[3]) {
    if (!(ly >= 0.f && ly < (float)GH && lx >= 0.f && lx < (float)GW)) return false;
    const int cy = (int)std::lround(ly), cx = (int)std::lround(lx);
    float acc[3] = {0.f, 0.f, 0.f}, wacc = 0.f;
    for (int i = -1; i <= 1; ++i) {
        const int y = std::max(0, std::min(GH - 1, cy + i));
        const float wy = dodgson_w((float)y - ly);
        for (int j = -1; j <= 1; ++j) {
            const int x = std::max(0, std::min(GW - 1, cx + j));
            const float w = wy * dodgson_w((float)x - lx);
            const float *p = img + ((size_t)y * GW + x) * 3;
            acc[0] += p[0] * w;
            acc[1] += p[1] * w;
            acc[2] += p[2] * w;
            wacc += w;
        }
    }
    for (int c = 0; c < 3; ++c) out[c] = acc[c] / wacc;
    return true;
}

inline int curve_index(float b) {
    if (!std::isfinite(b)) return 0;
    const long id = std::lround(1000.f * b);
    return (int)std::max(0L, std::min((long)kBins, id));
}

}  // namespace

bool Robustness::begin(const Shot &shot, const Params &prm, const uint16_t *raw0, const float gains0[4], const float blt0[4],
                       std::string *why) {
    S_ = shot;
    P_ = prm;
    if (S_.W < 8 || S_.H < 8 || (S_.W & 1) || (S_.H & 1) || !raw0) {
        if (why) *why = "alg6: geometry";
        return false;
    }
    GW_ = S_.W / 2;
    GH_ = S_.H / 2;
    const int T = n_threads(S_.threads);
    std::vector<float> g((size_t)GW_ * GH_ * 3);
    make_guide(raw0, S_.W, GW_, GH_, S_.swz, gains0, blt0, g.data(), T);
    ref_mean_.assign(g.size(), 0.f);
    local_stats(g.data(), GW_, GH_, ref_mean_.data(), nullptr, T);
    // noise curves in the guide's units: y = G x (x normalised, var S x + O) -> var(y) = G S y + G^2 O; averaged green / 2
    const float G[3] = {S_.wb[0], 0.5f * (S_.wb[1] + S_.wb[2]), S_.wb[3]}, wc[3] = {1.f, 0.5f, 1.f};
    for (int c = 0; c < 3; ++c) {
        const float a = G[c] * S_.noise_s * wc[c], b = G[c] * G[c] * S_.noise_o * wc[c];
        const std::shared_ptr<Curves> cv = curves_cached(a, b, T);
        std_c_[c] = cv->std_c;
        diff_c_[c] = cv->diff_c;
    }
    return true;
}

float Robustness::sigma_t(int c, int i) const { return std_c_[c][(size_t)std::max(0, std::min(kBins, i))]; }
float Robustness::d_t(int c, int i) const { return diff_c_[c][(size_t)std::max(0, std::min(kBins, i))]; }

void Robustness::release() {
    std::vector<float>().swap(ref_mean_);
}

bool Robustness::frame(const FrameIn &in, uint8_t *out, FrameStats *st, std::string *why) {
    if (ref_mean_.empty() || !in.raw || !in.flow || !in.tcx || !in.tcy || !out || S_.tw < 1 || S_.th < 1) {
        if (why) *why = "alg6: not initialised";
        return false;
    }
    const int W = S_.W, H = S_.H, GW = GW_, GH = GH_, tw = S_.tw, th = S_.th, T = n_threads(S_.threads);
    // ---- comparison guide + its local statistics (lines 8, 13)
    std::vector<float> cmean((size_t)GW * GH * 3), cvar((size_t)GW * GH * 3);
    {
        std::vector<float> g((size_t)GW * GH * 3);
        make_guide(in.raw, W, GW, GH, S_.swz, in.gains, in.blt, g.data(), T);
        local_stats(g.data(), GW, GH, cmean.data(), cvar.data(), T);
    }
    // ---- per flow tile: the flow (raw px) at the texel, + the pre-alignment model at the texel's centre; s (lines 15-23)
    std::vector<float> fx((size_t)tw * th), fy((size_t)tw * th), S((size_t)tw * th);
    for (int ty = 0; ty < th; ++ty)
        for (int tx = 0; tx < tw; ++tx) {
            const size_t i = (size_t)ty * tw + tx;
            float u = sb84_h2f((sb84_u32)in.flow[i * 4]), v = sb84_h2f((sb84_u32)in.flow[i * 4 + 1]);
            if (in.pre_on) {
                const float cx = (((float)tx + 0.5f) / (float)tw - in.fso[2]) / in.fso[0];
                const float cy = (((float)ty + 0.5f) / (float)th - in.fso[3]) / in.fso[1];
                u += cx * in.pre[0] + cy * in.pre[1] + in.pre[2];
                v += cx * in.pre[3] + cy * in.pre[4] + in.pre[5];
            }
            fx[i] = u * (float)W;
            fy[i] = v * (float)H;
        }
    long long n_s1 = 0;
    for (int ty = 0; ty < th; ++ty)
        for (int tx = 0; tx < tw; ++tx) {
            float mnx = std::numeric_limits<float>::infinity(), mny = mnx, mxx = -mnx, mxy = -mnx;
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j) {
                    const int yy = ty + i, xx = tx + j;
                    if (yy < 0 || yy >= th || xx < 0 || xx >= tw) continue;
                    const size_t k = (size_t)yy * tw + xx;
                    mnx = std::min(mnx, fx[k]); mxx = std::max(mxx, fx[k]);
                    mny = std::min(mny, fy[k]); mxy = std::max(mxy, fy[k]);
                }
            const float mx = mxx - mnx, my = mxy - mny;
            const bool irregular = std::sqrt(mx * mx + my * my) > P_.Mt;
            S[(size_t)ty * tw + tx] = irregular ? P_.s1 : P_.s2;
            n_s1 += irregular ? 1 : 0;
        }
    // per raw column / row: the merge's flow texel (nearest of tc * fso.xy + fso.zw)
    std::vector<int> txo((size_t)W), tyo((size_t)H);
    for (int x = 0; x < W; ++x) txo[(size_t)x] = sb84_nearest_index(sb84_mad(in.tcx[x], in.fso[0], in.fso[2]), tw);
    for (int y = 0; y < H; ++y) tyo[(size_t)y] = sb84_nearest_index(sb84_mad(in.tcy[y], in.fso[1], in.fso[3]), th);
    // ---- per raw pixel R (lines 24-32), stored as u8 (the 5x5 min below commutes with the monotone rounding)
    std::vector<uint8_t> R((size_t)W * H);
    std::vector<long long> oob_rows((size_t)H, 0);
    const float t = P_.t;
    par_for(H, T, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            long long oob = 0;
            uint8_t *row = R.data() + (size_t)y * W;
            const float ly_ref = ((float)y + 0.5f) / 2.f - 0.5f;
            for (int x = 0; x < W; ++x) {
                const size_t ti = (size_t)tyo[(size_t)y] * tw + txo[(size_t)x];
                float flx = fx[ti], fly = fy[ti];
                if (in.pre_on) {   // the model per pixel, exactly as the merge adds it (in uv) on top of the texel flow
                    const float u0 = sb84_h2f((sb84_u32)in.flow[ti * 4]), v0 = sb84_h2f((sb84_u32)in.flow[ti * 4 + 1]);
                    flx = (u0 + in.tcx[x] * in.pre[0] + in.tcy[y] * in.pre[1] + in.pre[2]) * (float)W;
                    fly = (v0 + in.tcx[x] * in.pre[3] + in.tcy[y] * in.pre[4] + in.pre[5]) * (float)H;
                }
                float mu_p[3], var_p[3], mu_r[3];
                const float ly = ((float)y + fly + 0.5f) / 2.f - 0.5f, lx = ((float)x + flx + 0.5f) / 2.f - 0.5f;
                if (!dodgson3(cmean.data(), GW, GH, ly, lx, mu_p) || !dodgson3(cvar.data(), GW, GH, ly, lx, var_p)) {
                    row[x] = 0;   // warped out of the frame: d = inf -> R = 0
                    ++oob;
                    continue;
                }
                dodgson3(ref_mean_.data(), GW, GH, ly_ref, ((float)x + 0.5f) / 2.f - 0.5f, mu_r);
                float sig2 = 0.f, d2 = 0.f;
                for (int c = 0; c < 3; ++c) {
                    const int id = curve_index(mu_p[c]);
                    const float st_ = std_c_[c][(size_t)id], dt = diff_c_[c][(size_t)id];
                    sig2 += std::max(st_ * st_, var_p[c]);
                    const float dp = std::fabs(mu_p[c] - mu_r[c]), dp2 = dp * dp, den = dp2 + dt * dt;
                    const float shrink = den > 0.f ? dp2 / den : 0.f;
                    d2 += dp2 * shrink * shrink;
                }
                const float s = S[ti];
                float r;
                if (sig2 > 0.f) r = s * std::exp(-d2 / sig2) - t;
                else r = d2 > 0.f ? -t : s - t;
                r = std::min(1.f, std::max(0.f, r));
                row[x] = (uint8_t)std::lrint(r * 255.f);
            }
            oob_rows[(size_t)y] = oob;
        }
    });
    std::vector<float>().swap(cmean);
    std::vector<float>().swap(cvar);
    // ---- r = 5x5 local min (line 34), separable, clamped borders
    std::vector<uint8_t> tmp((size_t)W * H);
    par_for(H, T, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const uint8_t *s = R.data() + (size_t)y * W;
            uint8_t *d = tmp.data() + (size_t)y * W;
            for (int x = 0; x < W; ++x) {
                uint8_t m = 255;
                for (int j = -2; j <= 2; ++j) m = std::min(m, s[std::max(0, std::min(W - 1, x + j))]);
                d[x] = m;
            }
        }
    });
    par_for(H, T, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            uint8_t *d = out + (size_t)y * W;
            for (int x = 0; x < W; ++x) {
                uint8_t m = 255;
                for (int i = -2; i <= 2; ++i) m = std::min(m, tmp[(size_t)std::max(0, std::min(H - 1, y + i)) * W + x]);
                d[x] = m;
            }
        }
    });
    if (st) {
        double sum = 0.0;
        long long oob = 0;
        for (int y = 0; y < H; ++y) {
            const uint8_t *d = out + (size_t)y * W;
            long long rs = 0;
            for (int x = 0; x < W; ++x) rs += d[x];
            sum += (double)rs;
            oob += oob_rows[(size_t)y];
        }
        st->mean_r = sum / (255.0 * (double)W * H);
        st->frac_s1 = (double)n_s1 / ((double)tw * th);
        st->frac_oob = (double)oob / ((double)W * H);
    }
    return true;
}

}  // namespace alg6_84
