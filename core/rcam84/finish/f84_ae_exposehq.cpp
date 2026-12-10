// RCam 8.4 ExposeHq (ae_finish.cc 0x298bb64) + ExposeHqHalide (0x2993c8c), our re-implementation.  The trial
// renderer the AE (TetToAvgLdrValue) uses to turn a 15-bit SplitHdrImage thumbnail into 8-bit RGB.
//
// Pipeline (vector arithmetic of the shipped Halide code; FMA where noted):
//   lin_c   = s16(rint(min(float(in_c) * ((1/white_level) * rgb_scales[c]), 1) * 4095))
//   M       = s16(clamp(rint(ccm * 4096), -32768, 32767))                        (Q12 matrix)
//   o_c     = min(sat_u16((sum_k lin_k * M[c][k] + 2048) >> 12), 4095)
//   L       = (min(o) + 3 max(o) + 2) >> 2;   g = max(punch[min(L,4095)] / max(L,1), 1)
//   q_c     = sat_curve[min(u16(fcvtzu(rint(g * o_c))), 4095)]
//   mid     = s16(max(q) + min(q)) >> 1;  f = 4095 - mid
//   w       = fma((shadow_sat - highlight_sat) * (f*f), (1/4095)^2, highlight_sat)
//   r_c     = s16(rint(fma(q_c - centre, w, centre))),  centre = (min(q) + max(q)) * 0.5
//   out_c   = clamp(s16(r_c + 8) >> 4, 0, 255)
// Curves (function-static tables 0x299d5c4 / 0x299d6bc): uniform Catmull-Rom (Hermite) splines over the knot
// vectors at 0xb00530 (17 doubles, "punch") and 0xb005b8 (33 doubles, saturation), evaluated at pow(x, gamma)
// (gamma: double at 0x3659c8); punch is composed with the 128-point bisection inverse of the saturation curve
// (0x299d150); tables quantised as int(clamp(v * 4095 + 0.5, 0, 4095)) (4095.0 decoded from 0x299d634/0x299d640).
#include "f84_ae_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace f84 {
namespace ae {

namespace {
inline float rint_f(float v) { return std::nearbyint(v); }
inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
inline uint32_t fcvtzu(float f) {
    if (std::isnan(f) || f <= 0.0f) return 0;
    if (f >= 4294967296.0f) return 0xffffffffu;
    return (uint32_t)f;
}
inline float a_fmin(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float a_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
inline int16_t s16_of_float(float v) { return (int16_t)(uint16_t)(uint32_t)fcvtzs(rint_f(v)); }

double spline_eval(double x, const std::vector<double>& P) {
    const size_t n = P.size();
    if (n == 0) return 0.0;
    if (n == 1) return P[0];
    if (n == 2) return (1.0 - x) * P[0] + P[1] * x;
    const uint64_t last = n - 2;
    const double t = (double)(n - 1) * x;
    const uint64_t ti = (std::isnan(t) || t <= 0.0) ? 0 : (t >= 18446744073709551616.0 ? ~0ull : (uint64_t)t);
    const uint64_t i = last > ti ? ti : last;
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
        if (last > ti) {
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

int16_t quantise(double v, double s) {
    v = v * s + 0.5;
    v = std::fmin(v, s);
    v = std::fmax(v, 0.0);
    return (int16_t)(int32_t)v;
}

struct Curves {
    int16_t punch_inv_sat[4096];
    int16_t sat[4096];
};

bool build_curves(const Lib& lib, Curves* c) {
    const double gamma = lib.at<double>(0x3659c8);
    uint64_t s_bits = lib.mov_seq({0x299d634, 0x299d640});
    double s4095;
    std::memcpy(&s4095, &s_bits, 8);
    if (!(s4095 > 1.0)) return false;
    const std::vector<double> punch = lib.vec<double>(0xb00530, 17);
    const std::vector<double> sat = lib.vec<double>(0xb005b8, 33);
    auto S = [&](double x) { return spline_eval(std::pow(x, gamma), sat); };
    // 0x299ce04 (new in 8.4): punch = 0.25 * x^gamma + 0.75 * spline(x^gamma)  (FMOV immediates)
    auto Pn = [&](double x) {
        const double g = std::pow(x, gamma);
        return g * 0.25 + spline_eval(g, punch) * 0.75;
    };
    const int n = 128;
    std::vector<double> inv(n, 0.0);
    inv[n - 1] = 1.0;
    for (int k = 1; k < n - 1; ++k) {
        const double y = (1.0 / (double)(n - 1)) * (double)k;
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 16; ++it) {
            const double mid = (lo + hi) * 0.5;
            if (S(mid) <= y) lo = mid; else hi = mid;
        }
        inv[k] = (lo + hi) * 0.5;
    }
    for (int i = 0; i < 4096; ++i) {
        const double x = (double)i / s4095;
        c->sat[i] = quantise(S(x), s4095);
        c->punch_inv_sat[i] = quantise(spline_eval(Pn(x), inv), s4095);
    }
    return true;
}

const Curves* curves(const Lib& lib) {
    static std::mutex mu;
    static std::map<const Lib*, std::unique_ptr<Curves>> cache;
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(&lib);
    if (it != cache.end()) return it->second.get();
    auto c = std::make_unique<Curves>();
    if (!build_curves(lib, c.get())) return nullptr;
    const Curves* p = c.get();
    cache[&lib] = std::move(c);
    return p;
}
}  // namespace

namespace {
struct EhqK {
    float c[8];          // log polynomial: z^4 chain {a, b, c, d} and {e, f, g, h} (0x2994554..0x29945b0)
    float ln2, k4095;    // 0x2994578/0x29945b4, 0x2994550/0x2994580
    int16_t kq;          // sqrdmulh factor of the highlight term (0x299493c, MOVZ)
};
EhqK ehq_consts(const Lib& lib) {
    EhqK k;
    auto mf = [&](uint64_t a, uint64_t b) { uint32_t u = (uint32_t)lib.mov_seq({a, b}); float f; std::memcpy(&f, &u, 4); return f; };
    k.c[0] = mf(0x2994554, 0x2994594); k.c[1] = mf(0x299455c, 0x2994598);
    k.c[2] = mf(0x2994560, 0x299459c); k.c[3] = mf(0x2994564, 0x29945a0);
    k.c[4] = mf(0x2994568, 0x29945a4); k.c[5] = mf(0x299456c, 0x29945a8);
    k.c[6] = mf(0x2994570, 0x29945ac); k.c[7] = mf(0x2994574, 0x29945b0);
    k.ln2 = mf(0x2994578, 0x29945b4);
    k.k4095 = mf(0x2994550, 0x2994580);
    k.kq = (int16_t)lib.mov_seq({0x299493c});
    return k;
}
inline int32_t rshrn12(int32_t x) { return (int16_t)(uint16_t)(uint32_t)((x + 2048) >> 12); }   // rshrn #12 (32 -> 16)
inline int16_t sqrdmulh16(int16_t a, int16_t b) {
    int64_t p = 2 * (int64_t)a * (int64_t)b + 0x8000;
    p >>= 16;
    if (p > 32767) p = 32767;
    if (p < -32768) p = -32768;
    return (int16_t)p;
}
}  // namespace

// ExposeHqHalide (0x2993c8c), 8.4 fixed-point version (dataflow read from the shipped vector code):
//   per channel: g_c = (1/white) * (scale_c * 4095); shift_c = clamp(floor(fast_log(g_c) / ln2), 0, 16);
//     mant_c = clamp(rint(((1/white) * (scale_c * 4095)) / 2^shift_c * 32768), 0, 65535)
//   lin_c = min(sat16((min(uqshl16(in_c, shift_c) * mant_c, 0x7fffffff) + 2^14) >> 15), 4095)
//   o_c = min(sat_u16((sum_k lin_k * M[c][k] + 2048) >> 12), 4095),  M = clamp(rint(ccm * 4096), s16)
//   L = urhadd(urhadd(max o, min o), max o);  g = max((1 / max(L, 1)) * punch[L], 1)
//   q_c = sat[min(rint(g * o_c), 4095)]
//   ctr = (qmin + qmax + 1) >> 1; f = 4095 - ctr; w = hs_q + r12(r12(f*f) * (ss_q - hs_q))   (Q12)
//   s_c = max(ctr + r12((q_c - ctr) * w), 0);  h = r12(qmax * f); k = sqrdmulh(r12(h*h), kq)
//   out_c = sat_u8((s_c + r12((q_c - s_c) * k) + 8) >> 4)        r12(x) = (x + 2048) >> 12 (16-bit)
void exposehq_halide_k(const Lib& lib, const uint16_t* in, int width, int height, const float rgb_scales[3],
                       const float ccm[9], const int16_t* punch, const int16_t* satc, float white_level, float hs,
                       float ss, uint8_t* out) {
    static std::mutex mu;
    static std::map<const Lib*, EhqK> cache;
    EhqK K;
    {
        std::lock_guard<std::mutex> g(mu);
        auto it = cache.find(&lib);
        if (it == cache.end()) it = cache.emplace(&lib, ehq_consts(lib)).first;
        K = it->second;
    }
    const float inv = 1.0f / white_level;
    int sh[3];
    uint32_t mant[3];
    for (int c = 0; c < 3; ++c) {
        const float g = inv * (rgb_scales[c] * K.k4095);
        const float x = (g <= 0.0f) ? 1.0f : g;
        uint32_t b;
        std::memcpy(&b, &x, 4);
        uint32_t w5 = b & 0x807fffffu;
        const int32_t w7 = 127 - ((int32_t)w5 >> 22);
        w5 = (w5 & ~(0x7fu << 23)) | (((uint32_t)w7 & 0x7fu) << 23);
        float m;
        std::memcpy(&m, &w5, 4);
        m = m + -1.0f;
        const float z = m * m;
        float p1 = z * K.c[0] + K.c[1];
        p1 = z * p1 + K.c[2];
        p1 = z * p1 + K.c[3];
        p1 = z * p1;
        p1 = p1 + 1.0f;
        float p2 = z * K.c[4] + K.c[5];
        p2 = z * p2 + K.c[6];
        p2 = z * p2 + K.c[7];
        p2 = z * p2;
        const int32_t e = ((int32_t)b >> 23) - w7;
        const float t = (float)e * K.ln2;
        float lg = p2 + m * p1;
        lg = t + lg;
        if (g <= 0.0f) lg = (g < 0.0f) ? std::nanf("") : -INFINITY;
        float s = std::floor(lg / K.ln2);
        s = a_fmax(a_fmin(s, 16.0f), 0.0f);
        sh[c] = fcvtzs(s);
        float mm = (inv * (rgb_scales[c] * K.k4095)) / (float)(1 << sh[c]);
        mm = rint_f(mm * 32768.0f);
        mm = a_fmax(a_fmin(mm, 65535.0f), 0.0f);
        mant[c] = (uint32_t)fcvtzs(mm);
    }
    int16_t M[9];
    for (int i = 0; i < 9; ++i) {
        float m = rint_f(ccm[i] * 4096.0f);
        m = a_fmax(a_fmin(m, 32767.0f), -32768.0f);
        M[i] = (int16_t)fcvtzs(m);
    }
    auto q12 = [](float v) {
        float r = rint_f(v * 4096.0f);
        r = a_fmax(a_fmin(r, 32767.0f), -32768.0f);
        return (int16_t)fcvtzs(r);
    };
    const int16_t hs_q = q12(hs), ss_q = q12(ss);
    const int16_t dsat = (int16_t)(ss_q - hs_q);
    for (int y = 0; y < height; ++y) {
        const uint16_t* ip = in + (ptrdiff_t)y * width * 3;
        uint8_t* op = out + (ptrdiff_t)y * width * 3;
        for (int x = 0; x < width; ++x) {
            int32_t lin[3];
            for (int c = 0; c < 3; ++c) {
                uint32_t v = (uint32_t)ip[3 * x + c] << sh[c];
                if (v > 0xffffu) v = 0xffffu;
                uint64_t p = (uint64_t)v * mant[c];
                if (p > 0x7fffffffu) p = 0x7fffffffu;
                int64_t r = ((int64_t)p + 0x4000) >> 15;
                if (r > 32767) r = 32767;
                lin[c] = std::min((int32_t)r, 4095);
            }
            int o[3];
            for (int c = 0; c < 3; ++c) {
                const int64_t acc = (int64_t)lin[0] * M[3 * c] + (int64_t)lin[1] * M[3 * c + 1] + (int64_t)lin[2] * M[3 * c + 2];
                int64_t s = (acc + 2048) >> 12;
                s = std::min<int64_t>(std::max<int64_t>(s, 0), 65535);
                o[c] = (int)std::min<int64_t>(s, 4095);
            }
            const int mn = std::min(std::min(o[0], o[1]), o[2]);
            const int mx = std::max(std::max(o[0], o[1]), o[2]);
            const int a = (mx + mn + 1) >> 1;
            const int L = (a + mx + 1) >> 1;
            const float g = a_fmax((1.0f / (float)std::max(L, 1)) * (float)punch[L], 1.0f);
            int16_t q[3];
            for (int c = 0; c < 3; ++c) {
                const int32_t idx = std::min(fcvtzs(rint_f(g * (float)o[c])), 4095);
                q[c] = satc[idx];
            }
            const int16_t qmn = std::min(std::min(q[0], q[1]), q[2]);
            const int16_t qmx = std::max(std::max(q[0], q[1]), q[2]);
            const int16_t ctr = (int16_t)(((int32_t)qmn + qmx + 1) >> 1);
            const int16_t f = (int16_t)(4095 - ctr);
            const int16_t f2 = (int16_t)rshrn12((int32_t)f * f);
            const int16_t w = (int16_t)(hs_q + (int16_t)rshrn12((int32_t)f2 * dsat));
            const int16_t h = (int16_t)rshrn12((int32_t)qmx * (int16_t)(4095 - qmn));
            const int16_t h2 = (int16_t)rshrn12((int32_t)h * h);
            const int16_t k = sqrdmulh16(h2, K.kq);
            for (int c = 0; c < 3; ++c) {
                int16_t s = (int16_t)(ctr + (int16_t)rshrn12((int32_t)(int16_t)(q[c] - ctr) * w));
                if (s < 0) s = 0;
                const int16_t r = (int16_t)(s + (int16_t)rshrn12((int32_t)(int16_t)(q[c] - s) * k));
                const int v = ((int32_t)r + 8) >> 4;
                op[3 * x + c] = (uint8_t)std::min(std::max(v, 0), 255);
            }
        }
    }
}

bool expose_hq(const Lib& lib, float g, const uint16_t* in, int w, int h, const float awb_gains[4],
               const float awb_ccm[9], const float saturation[2], uint8_t* out) {
    const Curves* c = curves(lib);
    if (!c) return false;
    const float sc[3] = {awb_gains[0] * g, ((awb_gains[1] + awb_gains[2]) * 0.5f) * g, awb_gains[3] * g};
    exposehq_halide_k(lib, in, w, h, sc, awb_ccm, c->punch_inv_sat, c->sat, 32767.0f, saturation[0], saturation[1], out);
    return true;
}

bool exposehq_curves(const Lib& lib, int16_t* punch, int16_t* sat) {
    const Curves* c = curves(lib);
    if (!c) return false;
    std::memcpy(punch, c->punch_inv_sat, sizeof(c->punch_inv_sat));
    std::memcpy(sat, c->sat, sizeof(c->sat));
    return true;
}

}  // namespace ae
}  // namespace f84
