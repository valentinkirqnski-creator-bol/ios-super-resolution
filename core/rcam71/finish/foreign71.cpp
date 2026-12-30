// foreign71.cpp - see foreign71.h
#include "foreign71.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "f71_par.h"

namespace f71 {
namespace foreign {
namespace {

struct M3 {
    double m[9];
};
M3 mul(const M3& a, const M3& b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[3 * i + j] = a.m[3 * i] * b.m[j] + a.m[3 * i + 1] * b.m[3 + j] + a.m[3 * i + 2] * b.m[6 + j];
    return r;
}
void apply(const M3& a, const double v[3], double o[3]) {
    for (int i = 0; i < 3; ++i) o[i] = a.m[3 * i] * v[0] + a.m[3 * i + 1] * v[1] + a.m[3 * i + 2] * v[2];
}
bool inverse(const M3& a, M3& r) {
    const double* p = a.m;
    const double c0 = p[4] * p[8] - p[5] * p[7], c1 = p[5] * p[6] - p[3] * p[8], c2 = p[3] * p[7] - p[4] * p[6];
    const double det = p[0] * c0 + p[1] * c1 + p[2] * c2;
    if (!std::isfinite(det) || std::fabs(det) < 1e-4) return false;
    const double q[9] = {c0, p[2] * p[7] - p[1] * p[8], p[1] * p[5] - p[2] * p[4],
                         c1, p[0] * p[8] - p[2] * p[6], p[2] * p[3] - p[0] * p[5],
                         c2, p[1] * p[6] - p[0] * p[7], p[0] * p[4] - p[1] * p[3]};
    for (int i = 0; i < 9; ++i) r.m[i] = q[i] / det;
    return true;
}
// scaled so that green of the D50 white is 1
bool normalised(const double s[9], M3& r) {
    const double g = s[3] * 0.9642 + s[4] + s[5] * 0.8249;
    if (!std::isfinite(g) || !(g > 0.05)) return false;
    for (int i = 0; i < 9; ++i) r.m[i] = s[i] / g;
    return true;
}
M3 mix(const M3& d65, const M3& a, double k) {
    M3 r;
    for (int i = 0; i < 9; ++i) r.m[i] = d65.m[i] * (1.0 - k) + a.m[i] * k;
    return r;
}
// share of the lamp-light matrix at this colour temperature (linear in 1 / T)
double lamp_share(double t) {
    return std::min(1.0, std::max(0.0, (1.0 / t - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0)));
}
double temperature(const double xyz[3]) {   // McCamy
    const double s = xyz[0] + xyz[1] + xyz[2], x = xyz[0] / s, y = xyz[1] / s, n = (x - 0.332) / (0.1858 - y);
    const double t = ((449.0 * n + 3525.0) * n + 6823.3) * n + 5520.33;
    return std::isfinite(t) ? std::min(10000.0, std::max(2000.0, t)) : 6000.0;
}

// XYZ -> camera of a phone with the reference sensor, from the metadata of a DNG file it took: daylight, lamp light
constexpr double kRefD65[9] = {1.7266, -0.8203, -0.2656, -0.9688, 1.8750, 0.0391, 0.0391, -0.1484, 0.7734};
constexpr double kRefA[9] = {2.8125, -1.9453, -0.4922, -1.0703, 2.1797, -0.0078, 0.0547, -0.1406, 1.2422};
// What the two phones' matrices leave over: fitted on iPhone 15 daylight photos (their light = the iPhone's own white
// balance), checked on others and on lamp light.
constexpr double kFit[3] = {0.860, 1.0, 0.924};

}  // namespace

bool light_and_matrix(const Lib& lib, const AwbInput& in, const double xyz_a[9], const double xyz_d65[9], float gains[4],
                      float rgb2rgb[9], std::string* why) {
    auto fail = [&](const std::string& s) {
        if (why) *why = s;
        return false;
    };
    M3 cd, ca, rd, ra;
    if (!normalised(xyz_d65, cd)) return fail("no colour matrix");
    if (!normalised(xyz_a, ca)) ca = cd;
    normalised(kRefD65, rd);
    normalised(kRefA, ra);
    // the raw's colours: every other quad, black 0, white 1
    const int qw = in.width / 4, qh = in.height / 4;
    if (qw < 64 || qh < 48 || in.bayer < 1 || in.bayer > 4) return fail("raw size or layout");
    const int red = in.bayer == 1 ? 0 : in.bayer == 2 ? 3 : in.bayer == 3 ? 1 : 2;   // red's place in the quad; blue opposite
    std::vector<float> rgb((size_t)qw * qh * 3);
    par_rows(qh, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < qw; ++x) {
                const uint16_t* p = in.raw + (size_t)(4 * y) * in.stride + 4 * x;
                float v[4];
                for (int i = 0; i < 4; ++i) v[i] = ((float)p[(i >> 1) * in.stride + (i & 1)] - in.black[i]) / ((float)in.white_level - in.black[i]);
                float* o = &rgb[((size_t)y * qw + x) * 3];
                o[0] = v[red];
                o[2] = v[3 - red];
                o[1] = 0.5f * (v[red ^ 1] + v[red ^ 2]);
            }
    });
    std::vector<uint16_t> raw((size_t)qw * qh * 4);
    AwbInput a = in;
    a.raw = raw.data();
    a.width = a.stride = 2 * qw;
    a.height = 2 * qh;
    a.bayer = 1;
    a.white_level = 1023;
    for (float& b : a.black) b = 64.0f;
    a.gain_map = nullptr;
    double t = 6000.0;
    AwbResult r;
    M3 m{};
    double back[3] = {1, 1, 1};
    for (int pass = 0; pass < 2; ++pass) {
        const double k = lamp_share(t);
        M3 inv;
        if (!inverse(mix(cd, ca, k), inv)) return fail("colour matrix not invertible");
        m = mul(mix(rd, ra, k), inv);
        for (int i = 0; i < 9; ++i) m.m[i] *= kFit[i / 3];
        par_rows(qh, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
                for (int x = 0; x < qw; ++x) {
                    const float* c = &rgb[((size_t)y * qw + x) * 3];
                    uint16_t v[3];
                    for (int i = 0; i < 3; ++i) {
                        const float s = (float)m.m[3 * i] * c[0] + (float)m.m[3 * i + 1] * c[1] + (float)m.m[3 * i + 2] * c[2];
                        v[i] = (uint16_t)std::min(1023.0f, std::max(0.0f, s * 959.0f + 64.5f));
                    }
                    uint16_t* o = &raw[(size_t)(2 * y) * (2 * qw) + 2 * x];
                    o[0] = v[0];
                    o[1] = o[2 * qw] = v[1];
                    o[2 * qw + 1] = v[2];
                }
        });
        std::string e;
        if (!run_awb(lib, a, &r, &e)) return fail("AWB: " + e);
        M3 mi;
        if (!inverse(m, mi)) return fail("conversion not invertible");
        const double n[3] = {r.gains[1] / r.gains[0], 1.0, r.gains[1] / r.gains[3]};   // the light in reference colours
        apply(mi, n, back);
        for (double v : back)
            if (!std::isfinite(v) || !(v > 0.02)) return fail("implausible light");
        double xyz[3];
        apply(inv, back, xyz);
        t = temperature(xyz);
    }
    const double g[3] = {back[1] / back[0], 1.0, back[1] / back[2]};
    if (g[0] > 8.0 || g[2] > 8.0 || g[0] < 0.4 || g[2] < 0.4) return fail("implausible light");
    // balanced camera RGB -> sensor -> reference sensor -> balanced -> the AWB's matrix; white stays white
    M3 c;
    for (int i = 0; i < 3; ++i) {
        const double rg[3] = {r.gains[0] / r.gains[1], 1.0, r.gains[3] / r.gains[1]};
        for (int j = 0; j < 3; ++j) {
            c.m[3 * i + j] = 0;
            for (int k = 0; k < 3; ++k) c.m[3 * i + j] += r.rgb2rgb[3 * i + k] * rg[k] * m.m[3 * k + j] / g[j];
        }
        const double s = c.m[3 * i] + c.m[3 * i + 1] + c.m[3 * i + 2];
        if (!std::isfinite(s) || !(s > 0.2)) return fail("implausible matrix");
        for (int j = 0; j < 3; ++j) c.m[3 * i + j] /= s;
    }
    gains[0] = (float)g[0];
    gains[1] = gains[2] = 1.0f;
    gains[3] = (float)g[2];
    for (int i = 0; i < 9; ++i) rgb2rgb[i] = (float)c.m[i];
    return true;
}

void sharpen_rgb8(unsigned char* rgb, int w, int h, float amount) {
    if (!rgb || w < 8 || h < 8 || !(amount > 0.0f)) return;
    constexpr float k[4] = {0.39905f, 0.24204f, 0.05401f, 0.00443f};   // sigma 1
    constexpr float kFaint = 3.0f, kOver = 0.15f;
    const size_t n = (size_t)w * h;
    std::vector<uint8_t> luma(n);
    par_rows(h, [&](int a, int b) {
        for (int y = a; y < b; ++y)
            for (int x = 0; x < w; ++x) {
                const uint8_t* p = rgb + ((size_t)y * w + x) * 3;
                luma[(size_t)y * w + x] = (uint8_t)((77 * p[0] + 150 * p[1] + 29 * p[2] + 128) >> 8);
            }
    });
    par_rows(h, [&](int a, int b) {
        std::vector<float> v((size_t)w + 6);
        const uint8_t* r[7];
        for (int y = a; y < b; ++y) {
            for (int i = -3; i <= 3; ++i) r[i + 3] = &luma[(size_t)std::min(h - 1, std::max(0, y + i)) * w];
            for (int x = 0; x < w; ++x)
                v[(size_t)x + 3] = k[0] * r[3][x] + k[1] * (r[2][x] + r[4][x]) + k[2] * (r[1][x] + r[5][x]) + k[3] * (r[0][x] + r[6][x]);
            for (int i = 0; i < 3; ++i) { v[(size_t)i] = v[3]; v[(size_t)w + 3 + i] = v[(size_t)w + 2]; }
            uint8_t* o = rgb + (size_t)y * w * 3;
            for (int x = 0; x < w; ++x, o += 3) {
                const float* q = &v[(size_t)x + 3];
                const float yy = r[3][x], d = yy - (k[0] * q[0] + k[1] * (q[-1] + q[1]) + k[2] * (q[-2] + q[2]) + k[3] * (q[-3] + q[3]));
                const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
                int lo = 255, hi = 0;
                for (int j = 2; j <= 4; ++j)
                    for (int i = x0; i <= x1; ++i) { lo = std::min<int>(lo, r[j][i]); hi = std::max<int>(hi, r[j][i]); }
                const float room = kOver * (float)(hi - lo);
                const float t = std::min((float)hi + room, std::max((float)lo - room, yy + amount * d * (d * d / (d * d + kFaint * kFaint))));
                const int add = (int)std::lround(t - yy);
                if (add == 0) continue;
                for (int c = 0; c < 3; ++c) o[c] = (uint8_t)std::min(255, std::max(0, (int)o[c] + add));
            }
        }
    });
}

}  // namespace foreign
}  // namespace f71
