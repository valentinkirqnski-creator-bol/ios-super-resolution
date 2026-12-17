// ssr_cpu.cpp - CPU stages of the SSR merge other than the alignment (see ssr_internal.h). Every operation follows
// the reference's numpy / scipy evaluation: dtype promotions, operation order, numpy's pairwise float32 sums and
// scipy ndimage's double-precision line buffers (symmetric-filter form).
#include "ssr_internal.h"

#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>

namespace hhsr {
namespace ssr {

int cfa_flip(const int cfa[2][2]) {
    auto is = [&](int a, int b, int c, int d) { return cfa[0][0] == a && cfa[0][1] == b && cfa[1][0] == c && cfa[1][1] == d; };
    if (is(0, 1, 1, 2)) return 0;
    if (is(2, 1, 1, 0)) return 1;
    if (is(1, 0, 2, 1)) return 2;
    if (is(1, 2, 0, 1)) return 3;
    return -1;
}

void normalise(const uint16_t* dn, const Meta& m, int flip, float* out) {
    const int w = m.w, h = m.h;
    // RGGB site -> black index: (0,0) R = 0, (0,1) = 1, (1,0) = 3, (1,1) = 2 (utils_dng.get_raw_arrays)
    const int bi[2][2] = {{0, 1}, {3, 2}};
    for (int y = 0; y < h; ++y) {
        const int sy = (flip == 1 || flip == 3) ? h - 1 - y : y;
        for (int x = 0; x < w; ++x) {
            const int sx = (flip == 1 || flip == 2) ? w - 1 - x : x;
            const int b = m.black[bi[y & 1][x & 1]];
            const double v = (double)((int)dn[(size_t)sy * w + sx] - b) / (double)(m.white - b);
            out[(size_t)y * w + x] = (float)v;
        }
    }
}

void apply_wb(const float* in, int w, int h, const double wb[4], float* out) {
    const double g[2][2] = {{wb[0], wb[1]}, {wb[3], wb[2]}};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t)y * w + x;
            out[i] = (float)((double)in[i] * g[y & 1][x & 1]);
        }
}

void dn_table(const Meta& m, float* table) {
    // RGGB site -> black / white-balance index (utils_dng.get_raw_arrays, utils_image.apply_wb_to_raw)
    const int idx[4] = {0, 1, 3, 2};
    for (int s = 0; s < 4; ++s) {
        const int b = m.black[idx[s]];
        const double g = m.wb[idx[s]];
        for (int d = 0; d < 65536; ++d) {
            const float v = (float)((double)(d - b) / (double)(m.white - b));
            table[(size_t)s * 65536 + d] = (float)((double)v * g);
        }
    }
}

namespace {

// numpy FLOAT_pairwise_sum (stride 1)
float pairwise_f(const float* a, size_t n) {
    if (n < 8) {
        float res = 0.f;
        for (size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_f(a, n2) + pairwise_f(a + n2, n - n2);
}

// np.add.reduce of a contiguous float32 vector: identity 0, then one pairwise call
float np_sum_f(const std::vector<float>& a) {
    float acc = 0.f;
    acc += pairwise_f(a.data(), a.size());
    return acc;
}

// np.interp for one value
double np_interp(double x, const double* xp, const double* fp, int n) {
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

// scipy.ndimage.correlate1d with a symmetric 3-tap filter (w0 centre, w1 sides) on one line, double buffers.
// mode: 0 nearest, 1 reflect.
inline int ext_index(int i, int n, int mode) {
    if (i >= 0 && i < n) return i;
    if (mode == 0) return i < 0 ? 0 : n - 1;
    // reflect (d c b a | a b c d | d c b a), one sample out at most
    return i < 0 ? -i - 1 : 2 * n - i - 1;
}
template <typename T>
void sym3_line(const T* in, ptrdiff_t stride, int n, double w0, double w1, int mode, double* out) {
    for (int i = 0; i < n; ++i) {
        const double c = (double)in[(ptrdiff_t)i * stride];
        const double l = (double)in[(ptrdiff_t)ext_index(i - 1, n, mode) * stride];
        const double r = (double)in[(ptrdiff_t)ext_index(i + 1, n, mode) * stride];
        double o = c * w0;
        o += (l + r) * w1;
        out[i] = o;
    }
}
// convolve1d along axis 0 then axis 1 (scipy's line passes), T = float (output rounded to float per pass) or double
template <typename T>
void sym3_2d(std::vector<T>& img, int w, int h, double w0, double w1, int mode) {
    std::vector<double> line((size_t)std::max(w, h));
    std::vector<T> tmp(img.size());
    for (int x = 0; x < w; ++x) {
        sym3_line(img.data() + x, w, h, w0, w1, mode, line.data());
        for (int y = 0; y < h; ++y) tmp[(size_t)y * w + x] = (T)line[y];
    }
    for (int y = 0; y < h; ++y) {
        sym3_line(tmp.data() + (size_t)y * w, 1, w, w0, w1, mode, line.data());
        for (int x = 0; x < w; ++x) img[(size_t)y * w + x] = (T)line[x];
    }
}

}  // namespace

double estimate_snr(const float* p, int w, int h, const double alpha[4], const double beta[4]) {
    // sites: r (0,0) a0/b0, g1 (0,1) a1/b1, g2 (1,0) a3/b3, b (1,1) a2/b2; concatenated r, g1, g2, b
    const int sy[4] = {0, 0, 1, 1}, sx[4] = {0, 1, 0, 1}, ci[4] = {0, 1, 3, 2};
    std::vector<float> top, bot;
    top.reserve((size_t)w * h);
    bot.reserve((size_t)w * h);
    for (int s = 0; s < 4; ++s) {
        const float a = (float)alpha[ci[s]], b = (float)beta[ci[s]];
        for (int y = sy[s]; y < h; y += 2)
            for (int x = sx[s]; x < w; x += 2) {
                const float v = p[(size_t)y * w + x];
                if (v > 0.f && v < 1.f) {
                    top.push_back(v * v);
                    const float av = a * v;
                    bot.push_back(av + b);
                }
            }
    }
    const float st = np_sum_f(top), sb = np_sum_f(bot);
    const float q = st / sb;
    return (double)std::sqrt(q);
}

Resolved resolve(double snr, int n_frames) {
    Resolved r;
    r.tile_size = snr < 0.5 ? 32 : (snr < 2.7 ? 64 : 16);
    // derive_tile_sizes: cap 64, divided by radius + 1 after each level (exact in binary for these radii)
    r.tiles[0] = r.tile_size;
    double cap = 64.0;
    for (int lv = 1; lv < kLevels; ++lv) {
        const double t = std::max(8.0, std::min((double)r.tiles[lv - 1], cap));
        r.tiles[lv] = (int)t;
        cap /= (double)(kRadii[lv] + 1);
    }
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
    return r;
}

Plane grey(const float* p, int w, int h) {
    const int gw = w / 2, gh = h / 2;
    std::vector<float> g((size_t)gw * gh);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            const float* r0 = p + (size_t)(2 * y) * w + 2 * x;
            const float* r1 = r0 + w;
            float s = r0[0] + r0[1];
            s = s + r1[0];
            s = s + r1[1];
            g[(size_t)y * gw + x] = s * 0.25f;
        }
    sym3_2d(g, gw, gh, 0.5, 0.25, 0);
    Plane out(gw, gh);
    for (size_t i = 0; i < g.size(); ++i) out.v[i] = std::min(1.f, std::max(0.f, g[i]));
    return out;
}

void prepare_flow(const Flow& f, int gw, int gh, std::vector<float>& tex) {
    const int fw = f.dx.w, fh = f.dx.h;
    std::vector<float> u((size_t)fw * fh), v((size_t)fw * fh);
    const float W = (float)gw, H = (float)gh;
    for (size_t i = 0; i < u.size(); ++i) {
        u[i] = f.dx.v[i] / W;
        v[i] = f.dy.v[i] / H;
    }
    auto at = [&](const std::vector<float>& a, int x, int y) {
        x = std::min(fw - 1, std::max(0, x));
        y = std::min(fh - 1, std::max(0, y));
        return a[(size_t)y * fw + x];
    };
    std::vector<float> mu(u.size()), mv(u.size());
    for (int y = 0; y < fh; ++y)
        for (int x = 0; x < fw; ++x) {
            float a[9], b[9];
            int k = 0;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i, ++k) {
                    a[k] = at(u, x + i, y + j);
                    b[k] = at(v, x + i, y + j);
                }
            std::nth_element(a, a + 4, a + 9);
            std::nth_element(b, b + 4, b + 9);
            mu[(size_t)y * fw + x] = a[4];
            mv[(size_t)y * fw + x] = b[4];
        }
    tex.assign((size_t)fw * fh * 4, 0.f);
    for (int y = 0; y < fh; ++y)
        for (int x = 0; x < fw; ++x) {
            float lo0 = at(mu, x, y), hi0 = lo0, lo1 = at(mv, x, y), hi1 = lo1;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    const float a = at(mu, x + i, y + j), b = at(mv, x + i, y + j);
                    lo0 = std::min(lo0, a); hi0 = std::max(hi0, a);
                    lo1 = std::min(lo1, b); hi1 = std::max(hi1, b);
                }
            const float s0 = hi0 - lo0, s1 = hi1 - lo1;
            float* t = &tex[((size_t)y * fw + x) * 4];
            t[0] = mu[(size_t)y * fw + x];
            t[1] = mv[(size_t)y * fw + x];
            t[2] = (float)std::hypot((double)s0, (double)s1);
            t[3] = 0.f;
        }
}

void unblocker_scores(const float* p, int w, int h, const double alpha[4], const double beta[4],
                      std::vector<float>& score_out, int* cols_out, int* rows_out) {
    constexpr int TS = 8;
    const int rows = h / (2 * TS), cols = w / (2 * TS);
    if (!rows || !cols) {
        score_out.assign(1, 0.f);
        *cols_out = *rows_out = 1;
        return;
    }
    const int gw = cols * TS, gh = rows * TS;   // green planes of the cropped reference
    std::vector<float> g1((size_t)gw * gh), g2((size_t)gw * gh), avg((size_t)gw * gh);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            const float a = p[(size_t)(2 * y) * w + 2 * x + 1];
            const float b = p[(size_t)(2 * y + 1) * w + 2 * x];
            g1[(size_t)y * gw + x] = a;
            g2[(size_t)y * gw + x] = b;
            const float s = a + b;
            avg[(size_t)y * gw + x] = s * 0.5f;
        }
    sym3_2d(avg, gw, gh, 0.5, 0.25, 1);
    const double ga = (alpha[1] + alpha[3]) * 0.5, gb = (beta[1] + beta[3]) * 0.5;
    const double s_ = std::sqrt(128.0 / 9.0), t_ = 0.45, fb = 0.2;
    std::vector<double> score((size_t)rows * cols, 0.0);
    for (int ty = 0; ty < rows; ++ty)
        for (int tx = 0; tx < cols; ++tx) {
            double sc = 0.0, sf = 0.0;
            for (int y = 0; y < TS; ++y)
                for (int x = 0; x < TS; ++x) sc += (double)avg[(size_t)(ty * TS + y) * gw + tx * TS + x];
            for (int k = 0; k < 2; ++k)
                for (int y = 0; y < TS; ++y)
                    for (int x = 0; x < TS; ++x)
                        sf += (double)(k ? g2 : g1)[(size_t)(ty * TS + y) * gw + tx * TS + x];
            const double mc = sc / 64.0, mf = sf / 128.0;
            double vc = 0.0, vf = 0.0;
            for (int y = 0; y < TS; ++y)
                for (int x = 0; x < TS; ++x) {
                    const double d = (double)avg[(size_t)(ty * TS + y) * gw + tx * TS + x] - mc;
                    vc += d * d;
                }
            for (int k = 0; k < 2; ++k)
                for (int y = 0; y < TS; ++y)
                    for (int x = 0; x < TS; ++x) {
                        const double d = (double)(k ? g2 : g1)[(size_t)(ty * TS + y) * gw + tx * TS + x] - mf;
                        vf += d * d;
                    }
            vc /= 64.0;
            vf /= 128.0;
            const double signal = std::max(0.0, mf);
            vf -= 4.0 * (gb + signal * ga);
            double s = 0.0;
            if (vc > 0.0) {
                const double ratio = std::sqrt(std::max(0.0, vf) / vc);
                s = fb * (ratio / s_ - t_);
            } else if (vf > 0.0) {
                s = fb;
            }
            score[(size_t)ty * cols + tx] = std::min(1.0, std::max(0.0, s));
        }
    sym3_2d(score, cols, rows, 0.5, 0.25, 1);
    score_out.resize(score.size());
    for (size_t i = 0; i < score.size(); ++i) score_out[i] = (float)score[i];
    *cols_out = cols;
    *rows_out = rows;
}

void noise_lut(const double alpha[4], const double beta[4], float* lut) {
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
        float* t = lut + ((size_t)2 * kLutPoints + i) * 4;   // row 2
        t[0] = (float)mse[0];
        t[1] = (float)(0.25 * (mse[1] + mse[3]));
        t[2] = (float)mse[2];
        t[3] = 0.f;
    }
}

}  // namespace ssr
}  // namespace hhsr
