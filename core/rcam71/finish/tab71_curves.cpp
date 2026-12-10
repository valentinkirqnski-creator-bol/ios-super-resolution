// HDR exposure-fusion curves and the static 12-bit curve LUTs of RCam 7.1.015 (libgcastartup.so), our own C++17.
//
// Static LUTs (lazily built function-local statics in Google's code; doubles, no FMA):
//   fA(x) = eval(T7,  (ln(x + 0.06) + 2.8134) * 0.3482)      0x19674c0, T7  = 7 doubles at 0x868660
//   fB(x) = eval(T17, x^0.4545)                                 0x1967778 helper, T17 = 17 doubles at 0x868698
//   fC(x) = eval(T33, x^0.4545)                                 0x196758c, T33 = 33 doubles at 0x868720
//   eval  = uniformly spaced cubic (0x1968084); inverse tables of 128 points by bisection (0x1967928)
//   gamma  LUT 0x1967bac: 4095 * fA(i / 4095)                  (tone curves of the curve generator)
//   g2l    LUT 0x1967d5c: 4095 * invC(fB(invA(i / 4095)))      (every exposure-fusion stage, a15 / End a4)
//   gcurve LUT 0x1967efc: 4095 * fC(i / 4095)                  (global tone curve after Dehaze)
//   each entry = fcvtzs(fmaxnm(fminnm(f * 4095 + 0.5, 4095), 0)).
// These are the 6.3.017 curves (0x1594284 / 0x159435c / 0x1594448 / 0x15949dc / 0x1594c04), same tables.
//
// Curve generator 0x123665c (googlex/rcam/tonemap/hdr_raw.cc), called by ProcessLowFrequency at 0x1179ed8 with
// s0 = PRP+0x204 (FRP+0x6dc, HDR ratio r), s1 = PRP+0x208 (FRP+0x6e0, p), w0 = faces present.  Same algorithm
// as 6.3's 0xc1e02c (see the 6.3 replica's pg_hdrcurves.cpp) with three 7.1 changes:
//   * the gain base exponent is max(fmin(r, 8.3) - 1, 0) (6.3: max(r - 1, 0));
//   * the "long" weight-table parameter is clamp((log2 r - 1.29866) / 1.70134) * 0.2 with both constants
//     folded in the library (6.3 evaluated log2(2.46), log2(8) at run time);
//   * the toe flattening strength is clamp((log2 r - 1) * 0.75647) (6.3: (log2 r - log2 2) / (log2 5 - log2 2)).
// libm (log2f, logf, expf, powf, log, pow) is evaluated as the double-precision function rounded to float, as
// the oracle emulator does.
#include "tab71_args.h"
#include "f71_lib.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace f71 {
namespace tab {

namespace {

float lf(const Lib& lib, uint64_t a) { return lib.at<float>(a); }
double ld(const Lib& lib, uint64_t a) { return lib.at<double>(a); }

// ---- library addresses (vaddr == file offset)
constexpr uint64_t A_T7 = 0x868660, A_T17 = 0x868698, A_T33 = 0x868720;
constexpr uint64_t A_LOG_OFF = 0x179510, A_LOG_ADD = 0x179c08, A_LOG_MUL = 0x178b88, A_GAMMA = 0x179c10,
                   A_FULL = 0x178ef0;
constexpr uint64_t A_MIN_RATIO = 0x25378c;   // 0.999
constexpr uint64_t A_LONG_ADD = 0x2532cc;    // -log2(2.46)
constexpr uint64_t A_LONG_DIV = 0x25389c;    // log2(8 / 2.46)
constexpr uint64_t A_LONG_SCALE = 0x253734;  // 0.2
constexpr uint64_t A_Q_OFF = 0x253758;       // -0.65
constexpr uint64_t A_Q_DIV = 0x2534a4;       // -0.1
constexpr uint64_t A_BASE_HI = 0x2538a0;     // 1.078
constexpr uint64_t A_BASE_LO = 0x253690;     // 1.03
constexpr uint64_t A_EXP_CLAMP = 0x253354;   // 8.3
constexpr uint64_t A_SPLIT_RATIO = 0x253694; // 2.03
constexpr uint64_t A_LOG2_SPLIT = 0x253800;  // log2(2.03)
constexpr uint64_t A_W2_OFF = 0x2531a4;      // -1.001
constexpr uint64_t A_W2_SCALE = 0x2533a0;    // 12.658
constexpr uint64_t A_TABLE = 0x78b158;       // 5x5 floats
constexpr uint64_t A_IMM_T1 = 0x1236a78;     // movz/movk w9: 0.333
constexpr uint64_t A_IMM_T2 = 0x1236a9c;     // movz/movk w9: 0.667
constexpr uint64_t A_LUT_MAX = 0x253270;     // 4095.0f
constexpr uint64_t A_FLAT_SCALE = 0x25327c;  // 1 / log2(2.5)
constexpr uint64_t A_WT_OFF = 0x25380c;      // 0.588235
constexpr uint64_t A_WT_FRAC = 0x2534a8;     // 0.960784
constexpr uint64_t A_WT_RDIV = 0x25375c;     // 40.0

// ---- AArch64 semantics
float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
float fmaxnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
float fmin_(float a, float b) {   // FMIN: NaN propagates
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
double fminnm_d(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a < b ? a : b;
}
double fmaxnm_d(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a > b ? a : b;
}
int32_t sat_i32(double v) {
    if (std::isnan(v)) return 0;
    if (v >= 2147483647.0) return INT32_MAX;
    if (v <= -2147483648.0) return INT32_MIN;
    return (int32_t)v;
}
int32_t fcvtzs(float f) { return sat_i32((double)f); }
int32_t fcvtms(float f) { return sat_i32(std::floor((double)f)); }
int32_t fcvtps(float f) { return sat_i32(std::ceil((double)f)); }
uint64_t fcvtzu_d(double d) {
    if (std::isnan(d) || d <= 0.0) return 0;
    if (d >= 18446744073709551616.0) return UINT64_MAX;
    return (uint64_t)d;
}
float m_log2f(float x) { return (float)std::log2((double)x); }
float m_logf(float x) { return (float)std::log((double)x); }
float m_expf(float x) { return (float)std::exp((double)x); }
float m_powf(float x, float y) { return (float)std::pow((double)x, (double)y); }

// float built by "movz wN, #lo ; movk wN, #hi, lsl #16" at address a
float movzk_f32(const Lib& lib, uint64_t a) {
    uint32_t v = (uint32_t)lib.mov_seq({a, a + 4});
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

// uniformly spaced cubic table evaluation (0x1968084)
double curve_eval(const double* t, size_t n, double x) {
    if (n == 0) return 0.0;
    if (n == 2) return (1.0 - x) * t[0] + t[1] * x;
    if (n == 1) return t[0];
    const uint64_t n2 = (uint64_t)n - 2;
    const double xs = (double)(uint64_t)(n - 1) * x;
    const uint64_t i = fcvtzu_d(xs);
    const uint64_t k = (n2 > i) ? i : n2;
    const double f = xs - (double)k;
    double a, c1, c2, c3;
    if (k == 0) {
        a = t[0];
        c1 = (t[2] - t[0]) * 0.5;
        c3 = ((t[0] + c1) - t[1]) * 0.5;
        c1 = c1 + c3 * -3.0;
        c2 = 0.0;
    } else {
        const double* p = t + k;
        a = p[0];
        const double b = p[1];
        c1 = (b - p[-1]) * 0.5;
        if (n2 > i) {
            const double q = (p[2] - a) * 0.5;
            c3 = (a + a) + (c1 + (q - (b + b)));
            c2 = ((b - c1) - a) - c3;
        } else {
            c3 = ((a + c1) - b) * 0.5;
            c2 = c3 * -3.0;
        }
    }
    return a + f * (c1 + f * (c2 + f * c3));
}

struct Curves {
    std::vector<double> t7, t17, t33;
    double log_off, log_add, log_mul, gam, full;
    explicit Curves(const Lib& lib) {
        t7 = lib.vec<double>(A_T7, 7);
        t17 = lib.vec<double>(A_T17, 17);
        t33 = lib.vec<double>(A_T33, 33);
        log_off = ld(lib, A_LOG_OFF);
        log_add = ld(lib, A_LOG_ADD);
        log_mul = ld(lib, A_LOG_MUL);
        gam = ld(lib, A_GAMMA);
        full = ld(lib, A_FULL);
    }
    double fA(double x) const { return curve_eval(t7.data(), 7, (std::log(x + log_off) + log_add) * log_mul); }
    double fB(double x) const { return curve_eval(t17.data(), 17, std::pow(x, gam)); }
    double fC(double x) const { return curve_eval(t33.data(), 33, std::pow(x, gam)); }
};

// inverse of a monotone curve sampled at n points by bisection (0x1967928)
template <class F>
std::vector<double> inverse_table(F f, int n) {
    std::vector<double> t(n, 0.0);
    t[n - 1] = 1.0;
    for (int k = 1; k < n - 1; k++) {
        const double tgt = (1.0 / (double)(n - 1)) * (double)k;
        (void)f(0.0);
        (void)f(1.0);
        double lo, hi, mid;
        if (f(0.5) <= tgt) { lo = 0.5; mid = 0.75; hi = 1.0; }
        else { lo = 0.0; mid = 0.25; hi = 0.5; }
        if (f(mid) <= tgt) lo = mid; else hi = mid;
        for (int it = 0; it < 14; it++) {
            const double m = (lo + hi) * 0.5;
            if (f(m) <= tgt) lo = m; else hi = m;
        }
        t[k] = (lo + hi) * 0.5;
    }
    return t;
}

template <class F>
void make_lut(F f, double full, uint16_t* out) {
    for (int i = 0; i < 4096; i++) {
        double v = fminnm_d(f((double)i / full) * full + 0.5, full);
        v = fmaxnm_d(v, 0.0);
        out[i] = (uint16_t)sat_i32(v);
    }
}

void box_pass(const float* src, float* dst, int n, int r) {
    double sum = 0.0;
    int cnt = 0;
    for (int k = -r; k < n; ++k) {
        const int out = k - r - 1, in = k + r;
        if (out >= 0 && out < n) { sum = sum - (double)src[out]; --cnt; }
        if (in >= 0 && in < n) { sum = sum + (double)src[in]; ++cnt; }
        if (k >= 0) dst[k] = (float)(sum / (double)cnt);
    }
}

}  // namespace

void hdr_static_luts(const Lib& lib, uint16_t gamma[4096], uint16_t g2l[4096], uint16_t gcurve[4096]) {
    const Curves c(lib);
    if (gamma) make_lut([&](double x) { return c.fA(x); }, c.full, gamma);
    if (g2l) {
        const std::vector<double> invA = inverse_table([&](double x) { return c.fA(x); }, 128);
        const std::vector<double> invC = inverse_table([&](double x) { return c.fC(x); }, 128);
        make_lut([&](double x) { return curve_eval(invC.data(), 128, c.fB(curve_eval(invA.data(), 128, x))); },
                 c.full, g2l);
    }
    if (gcurve) make_lut([&](double x) { return c.fC(x); }, c.full, gcurve);
}

void hdr_weight_table(const Lib& lib, float param, int16_t table[4096]) {
    const int n = 4096;
    const float fn = (float)n;
    const float knee = fn * lf(lib, A_WT_FRAC);
    const float start = (param + lf(lib, A_WT_OFF)) * fn;
    const float inv = 1.0f / (knee - start);
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        const float v = inv * (knee - (float)i);
        const float c = (v < 1.0f) ? v : 1.0f;
        a[i] = (c > 0.0f) ? c : 0.0f;
    }
    // radius: function-local static computed once from the first table (always 4096 entries)
    const int r = fcvtzs(fn / lf(lib, A_WT_RDIV));
    if (-r < n) {
        box_pass(a.data(), b.data(), n, r);
        box_pass(b.data(), a.data(), n, r);
    }
    for (int i = 0; i < n; ++i) {
        const float v = fmaxnm(fminnm(a[i], 1.0f), 0.0f);
        table[i] = (int16_t)fcvtzs(v * 4096.0f);   // fcvtzs #12
    }
}

int hdr_curves(const Lib& lib, float r, float p, bool faces, std::vector<int16_t>* tc_out,
               std::vector<int16_t>* wc_out) {
    const int N = 4096;
    tc_out->clear();
    wc_out->clear();
    if (r < lf(lib, A_MIN_RATIO)) return -1;
    const float lr = m_log2f(r);

    float long_param = 0.0f;
    if (faces) {
        float s = (lr + lf(lib, A_LONG_ADD)) / lf(lib, A_LONG_DIV);
        s = fmaxnm(fminnm(s, 1.0f), 0.0f);
        long_param = s * lf(lib, A_LONG_SCALE);
    }
    std::vector<int16_t> med(N), lng(N);
    hdr_weight_table(lib, 0.0f, med.data());
    hdr_weight_table(lib, long_param, lng.data());

    const float rowc = fmaxnm(fminnm(p * 5.0f + -0.5f, 4.0f), 0.0f);
    const float q = fmaxnm(fminnm((p + lf(lib, A_Q_OFF)) / lf(lib, A_Q_DIV), 1.0f), 0.0f);
    const float colc = fmaxnm(fminnm(lr, 4.0f), 0.0f);
    const int r0 = fcvtms(rowc), c0 = fcvtms(colc);
    const int r1 = (r0 + 1 < 4) ? r0 + 1 : 4, c1 = (c0 + 1 < 4) ? c0 + 1 : 4;
    const float base = q * lf(lib, A_BASE_HI) + (1.0f - q) * lf(lib, A_BASE_LO);
    const float G = m_powf(base, fmaxnm(fmin_(r, lf(lib, A_EXP_CLAMP)) + -1.0f, 0.0f));

    // exposure list: t (gain interpolation parameter) and w (blend weight)
    std::vector<float> t, w;
    if (r <= lf(lib, A_SPLIT_RATIO)) {
        const float w0 = fminnm((r + lf(lib, A_W2_OFF)) * lf(lib, A_W2_SCALE), 1.0f);
        if (w0 > 0.0f) { t.push_back(0.0f); w.push_back(w0); }
    } else {
        const float m = lr / lf(lib, A_LOG2_SPLIT) + 1.0f;
        const int h = fcvtps(m * 0.5f);
        const int ne = 2 * h;
        const float f = 1.0f - ((float)ne - m) * 0.5f;
        w.push_back(1.0f);
        t.push_back(0.0f);
        if (h == 2) {
            w.push_back(f);
            w.push_back(f);
            t.push_back(movzk_f32(lib, A_IMM_T1));
            t.push_back(movzk_f32(lib, A_IMM_T2));
        } else {
            const int last = ne - 1;
            const float fl = (float)last;
            const int split1 = fcvtzs(fl * 0.25f), split2 = fcvtzs(fl * 0.75f);
            if (split1 < 0 || split2 < 0 || split2 < split1 + 2) return -1;
            if (h >= 2) {
                const float g1 = 1.0f - f;
                const float inv_a = 1.0f / fl, inv_b = 1.0f / (float)(ne - 3);
                const float wmid = f + g1 * 0.5f;
                for (int i = 1; i < last; ++i) {
                    const int k = (i > split1) ? ((i > split2) ? 2 : 1) : 0;
                    const float ta = f * (inv_a * (float)i);
                    const float tb = g1 * (inv_b * (float)(i - k));
                    t.push_back(ta + tb);
                    const int d1 = i - split1, d2 = i - split2;
                    const bool near = d1 == 0 || d1 == 1 || d2 == 0 || d2 == 1;
                    w.push_back(near ? wmid : 1.0f);
                }
            }
        }
    }
    t.push_back(1.0f);
    w.push_back(1.0f);
    const int n = (int)t.size();

    // per-exposure gains
    auto tab = [&](int row, int col) { return lf(lib, A_TABLE + 4 * (uint64_t)(row * 5 + col)); };
    const float fa = rowc - (float)r0, fb = colc - (float)c0;
    const float ga = 1.0f - fa;
    const float lc0 = ga * tab(r0, c0) + fa * tab(r1, c0);
    const float lc1 = ga * tab(r0, c1) + fa * tab(r1, c1);
    const float inner = (1.0f - fb) * lc0 + fb * lc1;
    const float Gr = G * r;
    std::vector<float> gain(n);
    for (int i = 0; i < n; ++i) {
        const float li = m_logf(inner), lg = m_logf(Gr);
        gain[i] = m_expf(lg * t[i] + li * (1.0f - t[i]));
    }

    // tone curves
    uint16_t lut[4096];
    hdr_static_luts(lib, lut, nullptr, nullptr);
    const float lut_max = lf(lib, A_LUT_MAX);
    std::vector<int16_t>& tc = *tc_out;
    std::vector<int16_t>& wc = *wc_out;
    tc.assign((size_t)n * N, 0);
    wc.assign((size_t)n * N, 0);
    for (int x = 0; x < N; ++x) {
        const float fx = (float)x;
        for (int i = 0; i < n; ++i) {
            const float v = fmaxnm(fminnm(gain[i] * fx, lut_max), 0.0f);
            const int u = fcvtzs(v);
            const int lo = std::max(std::min(u, 0xfff), 0);
            const int hi = std::max((u + 1 >= 0xfff) ? 0xfff : u + 1, 0);
            const float fr = v - (float)lo;
            const float y = fr * (float)(int16_t)lut[hi] + (1.0f - fr) * (float)(int16_t)lut[lo];
            const int yi = fcvtzs(y);
            tc[(size_t)i * N + x] = (int16_t)fcvtzs((float)yi + 0.5f);
        }
    }

    // weight curves
    for (int x = 0; x < N; ++x) {
        int remaining = 0x1000;
        for (int j = n - 1; j >= 0; --j) {
            int tw;
            if (j == n - 1) tw = lng[(uint16_t)tc[(size_t)j * N + x]];
            else if (j >= 1) tw = med[(uint16_t)tc[(size_t)j * N + x]];
            else tw = 0x1000;
            const float fw = w[j] * (float)tw;
            int v = (fw > 0.0f) ? fcvtzs(fw + 0.5f) : -fcvtzs(0.5f - fw);
            v = std::min(v, remaining);
            wc[(size_t)j * N + x] = (int16_t)v;
            remaining -= v;
        }
        if (remaining >= 1) {
            int16_t& c = wc[(size_t)(n - 1) * N + x];
            c = (int16_t)(uint16_t)((uint16_t)c + (uint16_t)remaining);
        }
    }

    // pull each tone curve but the last towards its value at the first x with positive weight
    if (n >= 2) {
        float s = (lr + -1.0f) * lf(lib, A_FLAT_SCALE);
        s = fmaxnm(fminnm(s, 1.0f), 0.0f);
        s = s + (1.0f - s) * 0.0f;
        const float keep = 1.0f - s;
        for (int row = 0; row < n - 1; ++row) {
            for (int x = 0; x < 0xfff; ++x) {
                if (wc[(size_t)row * N + x] <= 0) continue;
                const int v0 = tc[(size_t)row * N + x];
                if (x != 0 && v0 >= 0) {
                    const float pull = s * (float)v0;
                    for (int xx = 0; xx < x; ++xx) {
                        int16_t& c = tc[(size_t)row * N + xx];
                        const int iv = fcvtzs(pull + keep * (float)c);
                        const float fv = (float)iv;
                        c = (int16_t)((iv < 1) ? -fcvtzs(0.5f - fv) : fcvtzs(fv + 0.5f));
                    }
                }
                break;
            }
        }
    }
    return n;
}

}  // namespace tab
}  // namespace f71
