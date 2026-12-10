// RCam 7.1.015 Expose_HQ (ae_finish.cc, 0x1271c9c) + ExposeHqHalide (0x12722bc) + its two curves, our own
// re-implementation (ported from the 6.3 replica pg_exposehq.cpp; the 7.1 pipeline and wrapper are the same
// algorithm, only the data addresses changed).  See ae71_internal.h.
//
// Pipeline:
//   lin_c   = s16(rint(min(float(in_c) * ((1/white_level) * rgb_scales[c]), 1) * 4095))
//   M       = s16(clamp(rint(ccm * 4096), -32768, 32767))                        (Q12 matrix)
//   o_c     = min(sat_u16((sum_k lin_k * M[c][k] + 2048) >> 12), 4095)
//   L       = (min(o) + 3 max(o) + 2) >> 2;   g = max(punch[min(L,4095)] / max(L,1), 1)
//   q_c     = sat_curve[min(u16(fcvtzu(rint(g * o_c))), 4095)]
//   mid     = s16(max(q) + min(q)) >> 1;  f = 4095 - mid
//   w       = fma((shadow_sat - highlight_sat) * (f*f), (1/4095)^2, highlight_sat)
//   r_c     = s16(rint(fma(q_c - centre, w, centre))),  centre = (min(q) + max(q)) * 0.5
//   out_c   = clamp(s16(r_c + 8) >> 4, 0, 255)
#include "ae71_internal.h"

#include <algorithm>
#include <memory>
#include <mutex>

namespace f71 {
namespace ae71 {

namespace {

inline int16_t s16_of_float(float v) { return (int16_t)(uint16_t)(uint32_t)fcvtzs(frinti(v)); }

// Library data (ELF vaddrs).  Curve builders: sat 0x1967efc, punch∘inverse-sat 0x1967e2c (via 0x196763c),
// spline 0x1968084, bisection inverse 0x1967928 (128 points, 16 halvings).
constexpr uint64_t kGamma = 0x179c10;       // double 0.4545454 (1/2.2 as float), exponent before both splines
constexpr uint64_t k4095 = 0x178ef0;        // double 4095.0 (table scale)
constexpr uint64_t kPunchKnots = 0x868698;  // 17 doubles (0x196763c copies 0x88 bytes)
constexpr uint64_t kSatKnots = 0x868720;    // 33 doubles (0x1967efc / 0x196758c copy 0x108 bytes)

std::vector<double> knots(const Lib& lib, uint64_t a, int n) {
    std::vector<double> k(n);
    for (int i = 0; i < n; ++i) k[i] = rd_f64(lib, a + 8 * (uint64_t)i);
    return k;
}

// 0x1968084: uniform cubic Hermite spline on [0, 1] (central-difference tangents, quadratic end segments).
double spline_eval(double x, const std::vector<double>& P) {
    const size_t n = P.size();
    if (n == 0) return 0.0;
    if (n == 2) return (1.0 - x) * P[0] + P[1] * x;
    if (n == 1) return P[0];
    const uint64_t last = n - 2;
    const double t = (double)(n - 1) * x;
    const uint64_t ti = (std::isnan(t) || t <= 0.0) ? 0 : (t >= 18446744073709551616.0 ? ~0ull : (uint64_t)t);
    const uint64_t i = last <= ti ? last : ti;
    const double fr = t - (double)i;
    double p0, b, a2, a3;
    if (i == 0) {
        p0 = P[0];
        const double m = (P[2] - P[0]) * 0.5;
        a3 = ((P[0] + m) - P[1]) * 0.5;
        b = m + a3 * -3.0;
        a2 = 0.0;
    } else {
        p0 = P[i];
        const double p1 = P[i + 1];
        const double m = (p1 - P[i - 1]) * 0.5;
        b = m;
        if (ti < last) {
            const double m1 = (P[i + 2] - p0) * 0.5;
            a3 = (p0 + p0) + (m + (m1 - (p1 + p1)));
            a2 = ((p1 - m) - p0) - a3;
        } else {
            a3 = ((p0 + m) - p1) * 0.5;
            a2 = a3 * -3.0;
        }
    }
    return p0 + fr * (b + fr * (a2 + fr * a3));
}

int16_t quantise(double v, double s) {      // fmul, fadd 0.5, fminnm s, fmaxnm 0 (fcmp/fcsel), fcvtzs
    v = fminnm_d(v * s + 0.5, s);
    if (v <= 0.0) v = 0.0;
    return (int16_t)(int32_t)fcvtzs64(v);
}

}  // namespace

void exposehq_halide(const uint16_t* in, int width, int height, ptrdiff_t in_row_stride, const float rgb_scales[3],
                     const float ccm[9], const int16_t* punch, const int16_t* satc, float white_level, float hs,
                     float ss, uint8_t* out, ptrdiff_t out_row_stride) {
    const float inv_wl = 1.0f / white_level;
    float sc[3];
    for (int c = 0; c < 3; ++c) sc[c] = inv_wl * rgb_scales[c];
    int16_t M[9];
    for (int i = 0; i < 9; ++i) {
        float m = frinti(ccm[i] * 4096.0f);
        m = a_fmax(a_fmin(m, 32767.0f), -32768.0f);
        M[i] = (int16_t)fcvtzs(m);
    }
    const float dsat = ss - hs;
    const float r4095 = 1.0f / 4095.0f;
    const float kq = r4095 * r4095;
    for (int y = 0; y < height; ++y) {
        const uint16_t* ip = in + (ptrdiff_t)y * in_row_stride;
        uint8_t* op = out + (ptrdiff_t)y * out_row_stride;
        for (int x = 0; x < width; ++x) {
            int16_t lin[3];
            for (int c = 0; c < 3; ++c) lin[c] = s16_of_float(a_fmin((float)ip[3 * x + c] * sc[c], 1.0f) * 4095.0f);
            int o[3];
            for (int c = 0; c < 3; ++c) {
                const int32_t acc = (int32_t)((uint32_t)(lin[0] * M[3 * c + 0]) + (uint32_t)(lin[1] * M[3 * c + 1]) +
                                              (uint32_t)(lin[2] * M[3 * c + 2]) + 0x800u);
                int32_t s = acc >> 12;
                s = std::min(std::max(s, 0), 65535);
                o[c] = std::min(s, 4095);
            }
            const int mn = std::min(std::min(o[0], o[1]), o[2]);
            const int mx = std::max(std::max(o[0], o[1]), o[2]);
            const int L = (mn + 3 * mx + 2) >> 2;
            const int den = std::max(L, 1);
            const int idx = std::min(L, 4095);
            const float g = a_fmax((float)punch[idx] / (float)den, 1.0f);
            int16_t q[3];
            for (int c = 0; c < 3; ++c) {
                const uint16_t s = (uint16_t)fcvtzu(frinti(g * (float)o[c]));
                q[c] = satc[std::min<int>(s, 4095)];
            }
            const int16_t qmn = std::min(std::min(q[0], q[1]), q[2]);
            const int16_t qmx = std::max(std::max(q[0], q[1]), q[2]);
            const int16_t mid = (int16_t)((int16_t)(qmx + qmn) >> 1);
            const float f = 4095.0f - (float)mid;
            const float w = std::fmaf(dsat * (f * f), kq, hs);
            const float ctr = ((float)qmn + (float)qmx) * 0.5f;
            for (int c = 0; c < 3; ++c) {
                const int16_t r = s16_of_float(std::fmaf((float)q[c] - ctr, w, ctr));
                const int v = (int16_t)(r + 8) >> 4;
                op[3 * x + c] = (uint8_t)std::min(std::max(v, 0), 255);
            }
        }
    }
}

bool exposehq_build_curves(const Lib& lib, int16_t punch_inv_sat[4096], int16_t sat[4096]) {
    if (!lib.ok() || lib.size() < 0x900000) return false;
    const double gamma = rd_f64(lib, kGamma);
    const double s4095 = rd_f64(lib, k4095);
    const std::vector<double> punch = knots(lib, kPunchKnots, 17);
    const std::vector<double> satk = knots(lib, kSatKnots, 33);
    auto S = [&](double x) { return spline_eval(std::pow(x, gamma), satk); };     // 0x196758c
    // 0x1967928: inverse of S on 128 points by 16 halvings (f(0), f(1) are evaluated and ignored)
    const int n = 128;
    std::vector<double> inv(n, 0.0);
    inv[n - 1] = 1.0;
    const double step = 1.0 / (double)(n - 1);
    for (int k = 1; k < n - 1; ++k) {
        const double y = step * (double)k;
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 16; ++it) {
            const double mid = (lo + hi) * 0.5;
            if (S(mid) > y) hi = mid; else lo = mid;
        }
        inv[k] = (lo + hi) * 0.5;
    }
    for (int i = 0; i < 4096; ++i) {
        const double x = (double)i / s4095;
        sat[i] = quantise(S(x), s4095);                                                         // 0x1967efc
        punch_inv_sat[i] = quantise(spline_eval(spline_eval(std::pow(x, gamma), punch), inv), s4095);  // 0x1967e2c
    }
    return true;
}

const ExposeHqCurves* exposehq_cached_curves(const Lib& lib) {
    static std::mutex mu;
    static const Lib* owner = nullptr;
    static std::unique_ptr<ExposeHqCurves> curves;
    std::lock_guard<std::mutex> lk(mu);
    if (!curves || owner != &lib) {
        auto c = std::make_unique<ExposeHqCurves>();
        if (!exposehq_build_curves(lib, c->punch_inv_sat, c->sat)) return nullptr;
        curves = std::move(c);
        owner = &lib;
    }
    return curves.get();
}

void exposehq_rgb_scales(float g, const float awb_gains[4], float rgb_scales[3]) {
    rgb_scales[0] = awb_gains[0] * g;
    rgb_scales[1] = (awb_gains[1] + awb_gains[2]) * 0.5f * g;
    rgb_scales[2] = awb_gains[3] * g;
}

bool expose_hq(const Lib& lib, float exposure_scale, const uint16_t* in, int width, int height,
               ptrdiff_t in_row_stride, int white_level, const float awb_gains[4], const float awb_ccm[9],
               const float saturation[2], uint8_t* out, ptrdiff_t out_row_stride, const ExposeHqCurves* curves) {
    if (!curves) curves = exposehq_cached_curves(lib);
    if (!curves) return false;
    float sc[3];
    exposehq_rgb_scales(exposure_scale, awb_gains, sc);
    exposehq_halide(in, width, height, in_row_stride, sc, awb_ccm, curves->punch_inv_sat, curves->sat,
                    (float)white_level, saturation[0], saturation[1], out, out_row_stride);
    return true;
}

}  // namespace ae71
}  // namespace f71
