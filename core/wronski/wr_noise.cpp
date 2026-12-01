// Port of monte_carlo.generate_noise_lut -- see wr_noise.h. Float64 like numpy; channel order of
// the draws' last axis is R, G1, B, G2.
#include "wr_noise.h"

#include <cmath>
#include <cstdio>
#include <random>

namespace wr {

bool generate_noise_lut(const std::string& path, const double alpha[4], const double beta[4],
                        std::vector<float>& tex, int points) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || hdr[1] != 9 || hdr[2] != 4) { std::fclose(f); return false; }
    const int S = hdr[0];
    std::vector<double> d1((size_t)S * 36), d2((size_t)S * 36);
    if (std::fread(d1.data(), 8, d1.size(), f) != d1.size() || std::fread(d2.data(), 8, d2.size(), f) != d2.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    static const double W[9] = {1 / 16., 2 / 16., 1 / 16., 2 / 16., 4 / 16., 2 / 16., 1 / 16., 2 / 16., 1 / 16.};
    tex.assign((size_t)2 * points * 4, 0.f);
    std::vector<double> y1((size_t)S * 9), y2((size_t)S * 9);
    for (int i = 0; i < points; ++i) {
        const double u = points > 1 ? (double)i / (points - 1) : 0.0;   // np.linspace(0, 1, points)
        const double mean = u * u;
        double sigma[4];
        for (int c = 0; c < 4; ++c) sigma[c] = std::sqrt(beta[c] + alpha[c] * mean);
        double se_y = 0, se_c1 = 0, se_c2 = 0, s_var = 0, s_gd = 0, s_yd = 0;
        for (int s = 0; s < S; ++s) {
            double yw = 0, c1w = 0, c2w = 0, gdw = 0;
            double ysum = 0, ysq = 0;
            for (int k = 0; k < 9; ++k) {
                const double* a = &d1[((size_t)s * 9 + k) * 4];
                const double* b = &d2[((size_t)s * 9 + k) * 4];
                const double r = std::sqrt(std::fmax(mean + a[0] * sigma[0], 0.0));
                const double g1 = std::sqrt(std::fmax(mean + a[1] * sigma[1], 0.0));
                const double bl = std::sqrt(std::fmax(mean + a[2] * sigma[2], 0.0));
                const double g2 = std::sqrt(std::fmax(mean + a[3] * sigma[3], 0.0));
                const double yy1 = (r + g1 + g2 + bl) / 4;
                double m2 = 0;
                for (int c = 0; c < 4; ++c) m2 += std::sqrt(std::fmax(mean + b[c] * sigma[c], 0.0));
                const double yy2 = m2 / 4;
                y1[(size_t)s * 9 + k] = yy1;
                y2[(size_t)s * 9 + k] = yy2;
                yw += yy1 * W[k];
                c1w += ((-r + g1 + g2 - bl) / 4) * W[k];
                c2w += (r / 2 - bl / 4) * W[k];
                gdw += ((g1 - g2) * (g1 - g2)) * W[k];
                ysum += yy1;
                s_yd += (yy1 - yy2) * (yy1 - yy2);
            }
            const double ym = ysum / 9;
            for (int k = 0; k < 9; ++k) ysq += (y1[(size_t)s * 9 + k] - ym) * (y1[(size_t)s * 9 + k] - ym);
            s_var += ysq / 9;                        // y_1.var(axis=1)
            se_y += (yw - u) * (yw - u);
            se_c1 += c1w * c1w;
            se_c2 += c2w * c2w;
            s_gd += gdw;
        }
        const double y_error = se_y / S;
        float* t0 = &tex[((size_t)0 * points + i) * 4];
        float* t1 = &tex[((size_t)1 * points + i) * 4];
        t0[0] = (float)y_error;
        t0[1] = (float)(se_c1 / S);
        t0[2] = (float)(se_c2 / S);
        t0[3] = (float)std::sqrt(y_error + s_var / S);
        t1[0] = (float)std::sqrt(s_gd / S);
        t1[1] = (float)(s_yd / ((double)S * 9));
        t1[2] = 0.f;
        t1[3] = 0.f;
    }
    return true;
}

std::vector<float> sabre_noise_lut(const double alpha[4], const double beta[4], const float wb[4]) {
    const int cols = 10, samples = 4096;
    const int ch[4] = {0, 1, 3, 2};   // R, G1, G2, B in the R, G1, B, G2 inputs
    const double two_pi = 6.283185307179586476925;
    std::vector<float> lut((size_t)cols * 4, 0.f);
    for (int i = 0; i < cols; ++i) {
        const double s = (double)i / (cols - 1), lin = s * s;
        double sd[4];
        for (int c = 0; c < 4; ++c) {
            const double g = wb[ch[c]];
            sd[c] = std::sqrt(beta[ch[c]] * g * g + lin * alpha[ch[c]] * g);
        }
        std::mt19937 rng(0);
        double acc[4] = {0, 0, 0, 0}, z_sin = 0;
        for (int k = 0; k < samples; ++k) {
            double z;
            if ((k & 1) == 0) {
                const double u1 = ((double)rng() + 1.0) / 4294967296.0;
                const double u2 = ((double)rng() + 1.0) / 4294967296.0;
                const double r = std::sqrt(-2.0 * std::log(u1));
                z = r * std::cos(two_pi * u2);
                z_sin = r * std::sin(two_pi * u2);
            } else {
                z = z_sin;
            }
            for (int c = 0; c < 4; ++c) {
                const double v = std::sqrt(std::fmax(0.0, z * sd[c] + lin));
                acc[c] += (v - s) * (v - s);
            }
        }
        double var[4];
        for (int c = 0; c < 4; ++c) var[c] = acc[c] / samples;
        lut[(size_t)i * 4 + 0] = (float)var[0];
        lut[(size_t)i * 4 + 1] = (float)((var[1] + var[2]) * 0.25);
        lut[(size_t)i * 4 + 2] = (float)var[3];
        lut[(size_t)i * 4 + 3] = (float)std::sqrt(var[1] + var[2]);
    }
    return lut;
}

}  // namespace wr
