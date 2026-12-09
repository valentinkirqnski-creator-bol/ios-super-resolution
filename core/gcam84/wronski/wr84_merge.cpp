// wr84_merge.cpp - see wr84_merge.h. Host side of the Wronski merge on GCam 8.4: uniforms, 88759c3's SNR tuning (with
// its Monte Carlo noise std, ported verbatim from 88759c3 core/robustness.cpp), the CPU passes and the CPU device.
// Bit-exactness: IEEE float, no contraction (PC: -ffp-contract=off; Xcode: the pragmas below).
#include "wr84_merge.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>

#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace wr84 {

namespace {

void par_rows(int n, int threads, const std::function<void(int)> &body) {
    if (n <= 0) return;
    int nt = threads > 0 ? threads : (int)std::thread::hardware_concurrency();
    nt = std::max(1, std::min(nt, n));
    if (nt == 1) {
        for (int i = 0; i < n; ++i) body(i);
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) body(i); });
    for (auto &x : th) x.join();
}

// ------------------------------------------------------------------ 88759c3 core/robustness.cpp (verbatim port)
// NumPy RandomState (legacy) - MT19937 + polar Box-Muller, seeded per brightness bin.
struct NumpyRandomState {
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfu;
    static constexpr uint32_t UPPER_MASK = 0x80000000u;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffu;
    uint32_t key[N]{};
    int pos = N;
    int has_gauss = 0;
    double gauss = 0.0;
    explicit NumpyRandomState(uint32_t seed) { rk_seed(seed); }
    void rk_seed(uint32_t seed) {
        seed &= 0xffffffffu;
        for (int i = 0; i < N; ++i) {
            key[i] = seed;
            seed = (1812433253u * (seed ^ (seed >> 30)) + (uint32_t)i + 1u) & 0xffffffffu;
        }
        pos = N;
        has_gauss = 0;
        gauss = 0.0;
    }
    uint32_t rk_random() {
        uint32_t y;
        if (pos == N) {
            int i;
            for (i = 0; i < N - M; ++i) {
                y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
                key[i] = key[i + M] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            }
            for (; i < N - 1; ++i) {
                y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
                key[i] = key[i + (M - N)] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            }
            y = (key[N - 1] & UPPER_MASK) | (key[0] & LOWER_MASK);
            key[N - 1] = key[M - 1] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            pos = 0;
        }
        y = key[pos++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    double rk_double() {
        long a = (long)(rk_random() >> 5);
        long b = (long)(rk_random() >> 6);
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }
    double rk_gauss() {
        if (has_gauss) {
            const double tmp = gauss;
            gauss = 0.0;
            has_gauss = 0;
            return tmp;
        }
        double f, x1, x2, r2;
        do {
            x1 = 2.0 * rk_double() - 1.0;
            x2 = 2.0 * rk_double() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        f = std::sqrt(-2.0 * std::log(r2) / r2);
        gauss = f * x1;
        has_gauss = 1;
        return f * x2;
    }
};

constexpr int k_n_patches = 100000;
constexpr int k_n_brightness = 1000;
constexpr float k_tol = 3.f;

void get_non_linearity_bound(float alpha, float beta, float tol, float &xmin, float &xmax) {
    double a = (double)alpha, b = (double)beta, t = (double)tol;
    double tol_sq = t * t;
    xmin = (float)(tol_sq / 2.0 * (a + std::sqrt(tol_sq * a * a + 4.0 * b)));
    double inner = std::pow(2.0 + tol_sq * a, 2.0) - 4.0 * (1.0 + tol_sq * b);
    xmax = (float)((2.0 + tol_sq * a - std::sqrt(std::max(0.0, inner))) / 2.0);
}

// linear domain only (sqrt_domain = false: SNR tuning)
void unitary_MC(float alpha, float beta, float b, float &diff_mean, float &std_mean) {
    const double bd = (double)b;
    const double scale = std::sqrt(std::max(0.0, (double)alpha * bd + (double)beta));
    const uint32_t seed = 1337u + (uint32_t)std::lround(bd * (double)k_n_brightness);
    NumpyRandomState rng(seed);
    const int n = k_n_patches;
    auto fill_patch_stats = [&](std::vector<double> &means, std::vector<double> &stds) {
        means.resize((size_t)n);
        stds.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            double p[9];
            double m = 0.0;
            for (int j = 0; j < 9; ++j) {
                double v = bd + scale * rng.rk_gauss();
                v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                p[j] = v;
                m += p[j];
            }
            m /= 9.0;
            double s = 0.0;
            for (int j = 0; j < 9; ++j) {
                double d = p[j] - m;
                s += d * d;
            }
            means[(size_t)i] = m;
            stds[(size_t)i] = std::sqrt(s / 9.0);
        }
    };
    std::vector<double> m1, s1, m2, s2;
    fill_patch_stats(m1, s1);
    fill_patch_stats(m2, s2);
    double sum_std = 0.0;
    double sum_diff = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_std += 0.5 * (s1[(size_t)i] + s2[(size_t)i]);
        sum_diff += std::fabs(m1[(size_t)i] - m2[(size_t)i]);
    }
    diff_mean = (float)(sum_diff / n);
    std_mean = (float)(sum_std / n);
}

float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
// snr_tuning.cpp lerpf (params.lerp: t clipped to [0, 1])
float lerpf(float x, float x0, float x1, float y0, float y1) {
    if (x1 <= x0) return y0;
    float t = (x - x0) / (x1 - x0);
    t = clampf(t, 0.f, 1.f);
    return y0 + (y1 - y0) * t;
}

}  // namespace

// robustness.cpp noise_curve_index + noise_std_single (no curve cache / Python dump: the same value)
float noise_std_at_brightness(float brightness, float alpha, float beta) {
    const size_t n = (size_t)k_n_brightness + 1;
    size_t idx = 0;
    if (std::isfinite(brightness)) {
        const long id = std::lround(1000.f * brightness);
        idx = id < 0 ? 0 : (size_t)std::min<long>(id, (long)n - 1);
    }
    if (!(alpha > 0.f) && !(beta > 0.f)) return 0.f;   // prepare_noise_curve_spec: zero curves
    float xmin, xmax;
    get_non_linearity_bound(alpha, beta, k_tol, xmin, xmax);
    const int imin = (int)std::ceil(xmin * (float)k_n_brightness) + 1;
    const int imax = (int)std::floor(xmax * (float)k_n_brightness) - 1;
    const bool full_mc = imin > k_n_brightness;
    const int i = (int)idx;
    if (full_mc || i < imin || i > imax) {
        float d, s;
        unitary_MC(alpha, beta, i / (float)k_n_brightness, d, s);
        return s;
    }
    float d_lo, s_lo, d_hi, s_hi;
    unitary_MC(alpha, beta, imax / (float)k_n_brightness, d_hi, s_hi);
    unitary_MC(alpha, beta, imin / (float)k_n_brightness, d_lo, s_lo);
    const float b0 = (imin - 1) / (float)k_n_brightness;
    const float b1 = (imax + 1) / (float)k_n_brightness;
    const float denom = b1 - b0;
    const float s2_min = s_lo * s_lo;
    const float s2_max = s_hi * s_hi;
    const float b = i / (float)k_n_brightness;
    const float norm_b = (b - b0) / denom;
    const float s2 = norm_b * (s2_max - s2_min) + s2_min;
    return std::sqrt(std::max(0.f, s2));
}

void cfa_info(int bayer, int ch[4], int &ry, int &rx, int &by, int &bx, int &blue_top, int &diag) {
    int p[4];
    switch (bayer) {
    case 2: p[0] = 2; p[1] = 1; p[2] = 1; p[3] = 0; break;   // BGGR
    case 3: p[0] = 1; p[1] = 0; p[2] = 2; p[3] = 1; break;   // GRBG
    case 4: p[0] = 1; p[1] = 2; p[2] = 0; p[3] = 1; break;   // GBRG
    default: p[0] = 0; p[1] = 1; p[2] = 1; p[3] = 2; break;  // RGGB
    }
    ry = rx = by = bx = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = p[i * 2 + j];
            ch[i * 2 + j] = c;
            if (c == 0) { ry = i; rx = j; } else if (c == 2) { by = i; bx = j; }
        }
    blue_top = (by == 0) ? 1 : 0;   // kernels.cpp t16_blue_top
    diag = (p[0] == 1) ? 1 : 0;     // kernels.cpp t16_diag
}

// types.h Config::noise_alpha() / noise_beta() with noise_model_match_460 = true (wb gain = guide weight = 1)
float noise_alpha_460(const float a[3]) {
    float s = 0.f;
    for (int c = 0; c < 3; ++c) s += a[c] * 1.f * 1.f;
    return s / 3.f;
}
float noise_beta_460(const float b[3]) {
    float s = 0.f;
    for (int c = 0; c < 3; ++c) {
        const float g = 1.f;
        s += b[c] * g * g * 1.f;
    }
    return s / 3.f;
}

void snr_tune(const uint16_t *raw0, int W, int H, const float gs[4], const float bs[4], float alpha, float beta, Derived &d) {
    // snr_tuning.cpp tune_config_snr: brightness = mean(ref) as a sequential float sum over the row-major samples
    float sum = 0.f;
    for (int y = 0; y < H; ++y) {
        const uint16_t *r = raw0 + (size_t)y * W;
        const int s0 = (y & 1) * 2;
        for (int x = 0; x < W; ++x) sum += wr84_val(r, 0, 0, x, gs[s0 + (x & 1)], bs[s0 + (x & 1)]);
    }
    const float brightness = sum / (float)((size_t)W * (size_t)H);
    const float sigma = noise_std_at_brightness(brightness, alpha, beta);
    float snr = (sigma > 1e-8f) ? brightness / sigma : 15.f;
    snr = clampf(snr, 6.f, 30.f);
    d.brightness = brightness;
    d.sigma = sigma;
    d.snr = snr;
    d.D_th = lerpf(snr, 6.f, 30.f, 0.81f, 0.71f);
    d.D_tr = lerpf(snr, 6.f, 30.f, 1.24f, 1.0f);
}

bool make_setup(const ShotIn &in, const Params &prm, const uint16_t *raw0, Setup &s, std::string *why) {
    auto bad = [&](const char *m) { if (why) *why = m; return false; };
    const int NF = (int)in.gains.size();
    if (NF < 1 || (int)in.blt.size() != NF || (int)in.fso.size() != NF) return bad("wronski: per-frame uniforms missing");
    if (in.W < 4 || in.H < 4 || (in.W & 1) || (in.H & 1) || in.scale < 1 || in.OW != in.W * in.scale || in.OH != in.H * in.scale)
        return bad("wronski: geometry");
    if (in.tw < 1 || in.th < 1 || in.QW < 1 || in.QH < 1) return bad("wronski: texture sizes");
    if (!(prm.k_shrink > 0.f) || !(prm.k_detail > 0.f)) return bad("wronski: k_detail / k_shrink must be > 0");
    s = Setup();
    int ch[4], ry, rx, by, bx, blue_top, diag;
    cfa_info(in.bayer, ch, ry, rx, by, bx, blue_top, diag);
    const float a3[3] = {in.noise_s, in.noise_s, in.noise_s}, b3[3] = {in.noise_o, in.noise_o, in.noise_o};
    s.d.alpha = noise_alpha_460(a3);
    s.d.beta = noise_beta_460(b3);
    if (!(s.d.alpha > 0.f)) return bad("wronski: no noise model (GAT needs alpha > 0)");
    std::vector<std::array<float, 4>> gs((size_t)NF), bs((size_t)NF);
    for (int k = 0; k < NF; ++k)
        for (int c = 0; c < 4; ++c) {
            gs[(size_t)k][(size_t)in.site[c]] = in.gains[(size_t)k][(size_t)c];
            bs[(size_t)k][(size_t)in.site[c]] = in.blt[(size_t)k][(size_t)c];
        }
    if (prm.d_snr_lerp) {
        if (!raw0) return bad("wronski: no base frame for the SNR");
        snr_tune(raw0, in.W, in.H, gs[0].data(), bs[0].data(), s.d.alpha, s.d.beta, s.d);
    } else {
        s.d.D_th = prm.D_th;
        s.d.D_tr = prm.D_tr;
    }
    Wr84CovP &C = s.cov_base;
    std::memset(&C, 0, sizeof C);
    C.W = in.W; C.H = in.H; C.GW = in.W / 2; C.GH = in.H / 2;
    C.ry = ry; C.rx = rx; C.by = by; C.bx = bx; C.blue_top = blue_top; C.diag = diag;
    C.alpha = s.d.alpha; C.beta = s.d.beta;
    C.k_detail = prm.k_detail; C.k_denoise = prm.k_denoise; C.D_th = s.d.D_th; C.D_tr = s.d.D_tr;
    C.k_stretch = prm.k_stretch; C.k_shrink = prm.k_shrink;
    C.selection = prm.selection;
    for (int k = 0; k < NF; ++k) {
        Wr84CovP c = C;
        Wr84MergeP m;
        std::memset(&m, 0, sizeof m);
        m.W = in.W; m.H = in.H; m.GW = in.W / 2; m.GH = in.H / 2;
        m.OW = in.OW; m.y0 = 0; m.rows = 0;
        m.scale = (float)in.scale;
        for (int q = 0; q < 4; ++q) {
            c.gs[q] = m.gs[q] = gs[(size_t)k][(size_t)q];
            c.bs[q] = m.bs[q] = bs[(size_t)k][(size_t)q];
            m.ch[q] = ch[q];
            m.fso[q] = in.fso[(size_t)k][(size_t)q];
        }
        if (k > 0 && (int)in.pre_on.size() == NF && (int)in.pre.size() == NF && in.pre_on[(size_t)k]) {
            m.pre_on = 1;
            for (int q = 0; q < 6; ++q) m.pre[q] = in.pre[(size_t)k][(size_t)q];
        }
        m.tw = in.tw; m.th = in.th; m.QW = in.QW; m.QH = in.QH;
        s.cov.push_back(c);
        s.merge.push_back(m);
    }
    std::memset(&s.norm, 0, sizeof s.norm);
    s.norm.OW = in.OW; s.norm.QW = in.QW; s.norm.QH = in.QH;
    s.norm.a_scale = in.a_scale; s.norm.a_bias = in.a_bias;
    return true;
}

// ------------------------------------------------------------------ CPU passes
void cov_cpu(const Wr84CovP &p, const uint16_t *raw, float *cov, int threads) {
    par_rows(p.GH, threads, [&](int y) {
        for (int x = 0; x < p.GW; ++x) wr84_cov_pixel(raw, p, y, x, cov + ((size_t)y * p.GW + x) * 3);
    });
}
void comp_band_cpu(const Wr84MergeP &p, const uint8_t *alu, const uint16_t *raw, const float *cov, const uint16_t *flow,
                   const uint8_t *dil, const float *tox, const float *toy, float *nd, int threads) {
    par_rows(p.rows, threads, [&](int r) {
        const int hr_i = p.y0 + r;
        for (int x = 0; x < p.OW; ++x)
            wr84_comp_pixel(alu, raw, cov, flow, dil, p, hr_i, x, tox[x], toy[hr_i], nd + ((size_t)r * p.OW + x) * 6);
    });
}
void ref_band_cpu(const Wr84MergeP &p, const uint16_t *raw, const float *cov, float *nd, int threads) {
    par_rows(p.rows, threads, [&](int r) {
        for (int x = 0; x < p.OW; ++x) wr84_ref_pixel(raw, cov, p, p.y0 + r, x, nd + ((size_t)r * p.OW + x) * 6);
    });
}
void norm_band_cpu(const Wr84NormP &p, const uint8_t *alu, const uint8_t *accum, const float *tox, const float *toy, const float *nd,
                   uint16_t *norm, int threads) {
    par_rows(p.rows, threads, [&](int r) {
        for (int x = 0; x < p.OW; ++x) {
            const size_t i = (size_t)r * p.OW + x;
            sb84_u32 o4[4];
            wr84_norm_pixel(alu, p, accum, tox[x], toy[p.y0 + r], nd + i * 6, o4);
            for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (uint16_t)o4[c];
        }
    });
}

namespace {
class CpuDevice84 : public Device84 {
public:
    explicit CpuDevice84(int t) : threads_(t) {}
    const char *name() const override { return "CPU"; }
    void cov(const Wr84CovP &p, SbBuf84 raw, SbBuf84 cov) override {
        cov_cpu(p, (const uint16_t *)raw.cpu, (float *)cov.cpu, threads_);
    }
    void comp(const Wr84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 flow, SbBuf84 dil, SbBuf84 tox, SbBuf84 toy,
              SbBuf84 nd) override {
        comp_band_cpu(p, (const uint8_t *)alu.cpu, (const uint16_t *)raw.cpu, (const float *)cov.cpu, (const uint16_t *)flow.cpu,
                      (const uint8_t *)dil.cpu, (const float *)tox.cpu, (const float *)toy.cpu, (float *)nd.cpu, threads_);
    }
    void ref(const Wr84MergeP &p, SbBuf84 raw, SbBuf84 cov, SbBuf84 nd) override {
        ref_band_cpu(p, (const uint16_t *)raw.cpu, (const float *)cov.cpu, (float *)nd.cpu, threads_);
    }
    void norm(const Wr84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 out) override {
        norm_band_cpu(p, (const uint8_t *)alu.cpu, (const uint8_t *)accum.cpu, (const float *)tox.cpu, (const float *)toy.cpu,
                      (const float *)nd.cpu, (uint16_t *)out.cpu, threads_);
    }

private:
    int threads_ = 0;
};
}  // namespace

std::unique_ptr<Device84> make_cpu_device(int threads) { return std::unique_ptr<Device84>(new CpuDevice84(threads)); }

bool merge_band(Device84 &dev, const Setup &s, int y0, int rows, SbBuf84 alu, const std::vector<SbBuf84> &raw,
                const std::vector<SbBuf84> &cov, const std::vector<SbBuf84> &flow, const std::vector<SbBuf84> &dil, SbBuf84 accum,
                SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 norm, std::string *why) {
    const int NF = (int)s.merge.size();
    if (NF < 1 || (int)raw.size() != NF || (int)cov.size() != NF || (int)flow.size() != NF || (int)dil.size() != NF) {
        if (why) *why = "wronski: buffers per frame";
        return false;
    }
    const int OW = s.norm.OW;
    if (nd.bytes < nd_bytes(OW, rows) || norm.bytes < (size_t)OW * rows * 8) {
        if (why) *why = "wronski: band buffers too small";
        return false;
    }
    std::memset(nd.cpu, 0, nd_bytes(OW, rows));
    for (int k = 1; k < NF; ++k) {   // 88759c3: every comparison frame, then the reference
        Wr84MergeP P = s.merge[(size_t)k];
        P.y0 = y0;
        P.rows = rows;
        dev.comp(P, alu, raw[(size_t)k], cov[(size_t)k], flow[(size_t)k], dil[(size_t)k], tox, toy, nd);
    }
    Wr84MergeP P0 = s.merge[0];
    P0.y0 = y0;
    P0.rows = rows;
    dev.ref(P0, raw[0], cov[0], nd);
    Wr84NormP N = s.norm;
    N.y0 = y0;
    N.rows = rows;
    dev.norm(N, alu, accum, tox, toy, nd, norm);
    dev.commit();
    return dev.wait(why);
}

}  // namespace wr84
