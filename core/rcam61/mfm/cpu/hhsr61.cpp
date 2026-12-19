// hhsr61.cpp - CPU setup of the Handheld MFSR merge option (see hhsr61.h). Strict float evaluation (no contraction):
// the build compiles core/rcam61 with -ffp-contract=off.
#include "hhsr61.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mfm61 {
namespace hh61 {

namespace {

// np.interp for one value
double np_interp(double x, const double *xp, const double *fp, int n) {
    if (n == 1) return fp[0];
    if (x < xp[0]) return fp[0];
    if (x > xp[n - 1]) return fp[n - 1];
    if (x == xp[n - 1]) return fp[n - 1];
    int j = 0;
    while (j + 1 < n && xp[j + 1] <= x) ++j;
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double r = slope * (x - xp[j]) + fp[j];
    if (std::isnan(r)) {
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
    }
    return r;
}

// The SNR's two float32 vectors (v^2 and alpha v + beta over the sites' values in (0, 1), sites R, G1, G2, B in turn,
// rows, columns), produced one value at a time in that order.
struct SnrStream {
    const uint16_t *view = nullptr;
    int W = 0, H = 0, flip = 0;
    const float *norm = nullptr;   // 4 x 65536: normalised value per merge-domain site and sensor value
    float a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0};
    bool top = true;               // v^2, else alpha v + beta
    int s = 0, y = 0, x = 0;
    void reset(bool t) {
        top = t;
        s = 0;
        y = 0;
        x = 0;
    }
    // the next value of the vector; false at the end
    bool next(float &out) {
        while (s < 4) {
            const int sy = s >> 1, sx = s & 1;
            if (y == 0 && x == 0) { y = sy; x = sx; }
            while (y < H) {
                while (x < W) {
                    const int vx = flip ? W - 1 - x : x, vy = flip ? H - 1 - y : y;
                    const float v = norm[(size_t)s * 65536 + view[(size_t)vy * W + vx]];
                    x += 2;
                    if (v > 0.f && v < 1.f) {
                        if (top) out = v * v;
                        else {
                            const float av = a[s] * v;
                            out = av + b[s];
                        }
                        return true;
                    }
                }
                y += 2;
                x = sx;
            }
            ++s;
            y = 0;
            x = 0;
        }
        return false;
    }
    float pull() {
        float v = 0.f;
        next(v);
        return v;
    }
};

// numpy FLOAT_pairwise_sum (stride 1) over the next n values of the stream (left block first)
float pairwise_stream(SnrStream &src, size_t n) {
    if (n < 8) {
        float res = 0.f;
        for (size_t i = 0; i < n; ++i) res += src.pull();
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; ++j) r[j] = src.pull();
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += src.pull();
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += src.pull();
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    const float l = pairwise_stream(src, n2);
    const float r = pairwise_stream(src, n - n2);
    return l + r;
}

}  // namespace

Params resolve(double snr, int n_frames) {
    Params r;
    const double x = snr * std::sqrt((double)n_frames / 12.0);
    {
        const double xp[2] = {7.2, 14.4}, fp[2] = {0.33, 0.25};
        r.sigma_detail = np_interp(x, xp, fp, 2);
    }
    {
        const double xp[3] = {5.4, 11, 27}, fp[3] = {4.2, 4.0, 3.0};
        r.k_denoise = np_interp(x, xp, fp, 3);
    }
    {
        const double xp[5] = {0.9, 1, 3.6, 12.6, 27}, fp[5] = {0.01, 0.0012, 0.0012, 0.001, 0.001};
        r.D_th = np_interp(x, xp, fp, 5);
    }
    {
        const double xp[4] = {0.9, 2.7, 10.8, 27}, fp[4] = {0.028, 0.025, 0.015, 0.009};
        r.D_tr = np_interp(x, xp, fp, 4);
    }
    r.k_stretch = 3.0;
    r.k_shrink = 1.5;
    // fixed fusion kernel for every shot (not the per-shot SNR / frame-count values)
    r.sigma_detail = kKDetail;
    r.k_denoise = kKDenoise;
    return r;
}

void dn_table(const double black[4], double white, const double wb[4], float gain, float *table) {
    for (int s = 0; s < 4; ++s) {
        const double b = black[s], g = wb[s];
        for (int d = 0; d < 65536; ++d) {
            const float v = (float)(((double)d - b) / (white - b));
            float t = (float)((double)v * g);
            if (gain != 1.0f) t = t * gain;
            table[(size_t)s * 65536 + d] = t;
        }
    }
}

double estimate_snr(const uint16_t *view, int W, int H, int flip, const double black[4], double white, const double alpha[4],
                    const double beta[4]) {
    std::vector<float> norm((size_t)4 * 65536);
    for (int s = 0; s < 4; ++s)
        for (int d = 0; d < 65536; ++d) norm[(size_t)s * 65536 + d] = (float)(((double)d - black[s]) / (white - black[s]));
    SnrStream st;
    st.view = view;
    st.W = W;
    st.H = H;
    st.flip = flip;
    st.norm = norm.data();
    for (int s = 0; s < 4; ++s) {
        st.a[s] = (float)alpha[s];
        st.b[s] = (float)beta[s];
    }
    // the vectors' length (the same for both)
    size_t n = 0;
    {
        float v;
        st.reset(true);
        while (st.next(v)) ++n;
    }
    // np.add.reduce: identity 0, then one pairwise sum
    st.reset(true);
    float stop = 0.f;
    stop += pairwise_stream(st, n);
    st.reset(false);
    float sbot = 0.f;
    sbot += pairwise_stream(st, n);
    const float q = stop / sbot;
    return (double)std::sqrt(q);
}

void noise_lut(const double alpha[4], const double beta[4], float *lut) {
    constexpr int S = 4096;
    std::vector<double> draws((size_t)S * 4);   // the same draws for every point (seed 0)
    numpy_standard_normal(0, draws.size(), draws.data());
    std::fill(lut, lut + kLutRows * kLutPoints * 4, 0.f);
    const double step = 1.0 / (double)(kLutPoints - 1);
    for (int i = 0; i < kLutPoints; ++i) {
        double u = (double)i * step;
        u = u + 0.0;
        if (i == kLutPoints - 1) u = 1.0;
        const double mean = u * u;
        double sigma[4], acc[4] = {0, 0, 0, 0};
        for (int c = 0; c < 4; ++c) sigma[c] = std::sqrt(beta[c] + alpha[c] * mean);
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < 4; ++c) {
                const double ds = draws[(size_t)s * 4 + c] * sigma[c];
                const double raw = mean + ds;
                const double e = std::sqrt(std::max(raw, 0.0)) - u;
                acc[c] += e * e;
            }
        double mse[4];
        for (int c = 0; c < 4; ++c) mse[c] = acc[c] / (double)S;
        float *t = lut + ((size_t)2 * kLutPoints + i) * 4;   // row 2
        t[0] = (float)mse[0];
        t[1] = (float)(0.25 * (mse[1] + mse[3]));
        t[2] = (float)mse[2];
        t[3] = 0.f;
    }
}

}  // namespace hh61
}  // namespace mfm61
