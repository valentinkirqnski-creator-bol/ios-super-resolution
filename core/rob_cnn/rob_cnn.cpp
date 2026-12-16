// rob_cnn.cpp - CNN Robustness, host side (see rob_cnn.h). The inputs are built exactly as the network was trained
// (the PC training scripts' guide_from_mosaic / map_coordinates(order 3, mode "nearest") / flow_z), the network is
// rob_cnn_net.inc.
#include "rob_cnn.h"
#include "rob_cnn_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>

#include "../parallel.h"

// ---- the network, compiled as C++ (the Metal twin compiles the same text: rob_cnn_metal.mm)
#define RC_INLINE static inline
#define RC_IN const float *
#define RC_WP const float *
#define rc_exp(v) std::exp(v)
#define rc_log(v) std::log(v)
#define rc_log2(v) std::log2(v)
#define rc_sqrt(v) std::sqrt(v)
#define rc_maxf(a, b) std::max((float)(a), (float)(b))
#define rc_minf(a, b) std::min((float)(a), (float)(b))
#define rc_clampi(v, lo, hi) std::min(std::max((int)(v), (int)(lo)), (int)(hi))
#define ROBCNN_EMIT(...) __VA_ARGS__
#include "rob_cnn_net.inc"
#undef ROBCNN_EMIT

namespace robcnn {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if !defined(__APPLE__)
// The CPU device: plain buffers, the network row-parallel.
class CpuGpu : public Gpu {
public:
    CpuGpu(int GW, int GH) : GW_(GW), GH_(GH) {
        const size_t n = (size_t)GW * GH;
        r_.assign(3 * n, 0.0f);
        c_.assign(3 * n, 0.0f);
        z_.assign(n, 0.0f);
        o_.assign(n, 0.0f);
    }
    float *R() override { return r_.data(); }
    float *C() override { return c_.data(); }
    float *Z() override { return z_.data(); }
    float *out() override { return o_.data(); }
    const char *name() const override { return "CPU"; }
    bool run(const float g[3], float S, float O, std::string *) override {
        const float *R = r_.data(), *C = c_.data(), *Z = z_.data();
        float *o = o_.data();
        const int GW = GW_, GH = GH_;
        hhsr::parallel_rows(GH, 0, [&](int y) {
            for (int x = 0; x < GW; ++x)
                o[(size_t)y * GW + x] = rc_pixel(x, y, GW, GH, g[0], g[1], g[2], S, O, R, C, Z, kWeights);
        });
        return true;
    }

private:
    int GW_, GH_;
    std::vector<float> r_, c_, z_, o_;
};
#endif

// scipy.ndimage "mirror" border (d c b | a b c d | c b a)
inline int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * (n - 1) - i;
    return i;
}
// scipy.ndimage "reflect" border (d c b a | a b c d | d c b a)
inline int reflect(int i, int n) {
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
}

// The guide of one frame into dst (3 x GH x GW): per CFA quad v = (dn - black) / (white - black) x gain, then
// sqrt(max(0, R g0)), sqrt(max(0, (Gr + Gb) / 2 g1)), sqrt(max(0, B g2)), then 1-2-1 along y and x (mirror border).
void guide(const Ctx &c, const uint16_t *dn, float gain, float *dst) {
    const int W = c.W, GW = c.GW, GH = c.GH;
    const size_t N = (size_t)GW * GH;
    std::vector<float> s(3 * N);
    float inv[4];
    for (int i = 0; i < 4; ++i) inv[i] = 1.0f / (c.white - c.black[i]);
    auto at = [&](int gy, int gx, int site) {
        const int y = 2 * gy + (site >> 1), x = 2 * gx + (site & 1);
        return ((float)dn[(size_t)y * W + x] - c.black[site]) * inv[site] * gain;
    };
    hhsr::parallel_rows(GH, 0, [&](int gy) {
        for (int gx = 0; gx < GW; ++gx) {
            const size_t i = (size_t)gy * GW + gx;
            const float r = at(gy, gx, c.site[0]);
            const float g = 0.5f * (at(gy, gx, c.site[1]) + at(gy, gx, c.site[2]));
            const float b = at(gy, gx, c.site[3]);
            s[i] = std::sqrt(std::max(0.0f, r * c.g[0]));
            s[N + i] = std::sqrt(std::max(0.0f, g * c.g[1]));
            s[2 * N + i] = std::sqrt(std::max(0.0f, b * c.g[2]));
        }
    });
    std::vector<float> t(3 * N);
    hhsr::parallel_rows(3 * GH, 0, [&](int cy) {   // along y
        const int ch = cy / GH, y = cy % GH;
        const float *a = &s[(size_t)ch * N + (size_t)mirror(y - 1, GH) * GW];
        const float *b = &s[(size_t)ch * N + (size_t)y * GW];
        const float *d = &s[(size_t)ch * N + (size_t)mirror(y + 1, GH) * GW];
        float *o = &t[(size_t)ch * N + (size_t)y * GW];
        for (int x = 0; x < GW; ++x) o[x] = 0.25f * a[x] + 0.5f * b[x] + 0.25f * d[x];
    });
    hhsr::parallel_rows(3 * GH, 0, [&](int cy) {   // along x
        const int ch = cy / GH, y = cy % GH;
        const float *a = &t[(size_t)ch * N + (size_t)y * GW];
        float *o = &dst[(size_t)ch * N + (size_t)y * GW];
        for (int x = 0; x < GW; ++x) o[x] = 0.25f * a[mirror(x - 1, GW)] + 0.5f * a[x] + 0.25f * a[mirror(x + 1, GW)];
    });
}

// scipy.ndimage.map_coordinates(order=3, mode="nearest", prefilter=True) of one plane: the plane is padded by 12 with
// its edge values, the cubic B-spline coefficients are computed (pole sqrt(3) - 2, mirror initialisation; the
// padding makes the initialisation's effect < 1e-6), and evaluated at the coordinate + 12 (clamped to the padded plane)
struct Spline {
    static const int P = 12;
    int w = 0, h = 0;   // padded
    std::vector<float> c;
    void build(const float *src, int GW, int GH) {
        w = GW + 2 * P;
        h = GH + 2 * P;
        std::vector<double> d((size_t)w * h);
        for (int y = 0; y < h; ++y) {
            const int sy = std::min(std::max(y - P, 0), GH - 1);
            for (int x = 0; x < w; ++x) d[(size_t)y * w + x] = src[(size_t)sy * GW + std::min(std::max(x - P, 0), GW - 1)];
        }
        const double z = std::sqrt(3.0) - 2.0;
        auto line = [z](double *v, int n, ptrdiff_t st) {   // in-place 1D cubic B-spline prefilter
            for (int i = 0; i < n; ++i) v[i * st] *= 6.0;   // (1 - z)(1 - 1/z)
            // causal init, mirror: sum z^k v[k]
            double sum = v[0], zk = z;
            const int K = std::min(n, 64);
            for (int k = 1; k < K; ++k) { sum += zk * v[k * st]; zk *= z; }
            v[0] = sum;
            for (int i = 1; i < n; ++i) v[i * st] += z * v[(i - 1) * st];
            v[(n - 1) * st] = (z / (z * z - 1.0)) * (v[(n - 1) * st] + z * v[(n - 2) * st]);
            for (int i = n - 2; i >= 0; --i) v[i * st] = z * (v[(i + 1) * st] - v[i * st]);
        };
        hhsr::parallel_rows(h, 0, [&](int y) { line(&d[(size_t)y * w], w, 1); });
        hhsr::parallel_rows(w, 0, [&](int x) { line(&d[(size_t)x], h, w); });
        c.resize(d.size());
        for (size_t i = 0; i < d.size(); ++i) c[i] = (float)d[i];
    }
    float at(float yy, float xx) const {
        const double ty = std::min(std::max((double)yy + P, 0.0), (double)(h - 1));
        const double tx = std::min(std::max((double)xx + P, 0.0), (double)(w - 1));
        const int iy = (int)std::floor(ty), ix = (int)std::floor(tx);
        const double uy = ty - iy, ux = tx - ix;
        double wy[4], wx[4];
        auto wts = [](double u, double *o) {
            const double u2 = u * u, u3 = u2 * u;
            o[0] = (1.0 - u) * (1.0 - u) * (1.0 - u) / 6.0;
            o[1] = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0;
            o[2] = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0;
            o[3] = u3 / 6.0;
        };
        wts(uy, wy);
        wts(ux, wx);
        double s = 0.0;
        for (int a = 0; a < 4; ++a) {
            const int y = std::min(std::max(iy - 1 + a, 0), h - 1);
            const float *row = &c[(size_t)y * w];
            double r = 0.0;
            for (int b = 0; b < 4; ++b) r += wx[b] * row[std::min(std::max(ix - 1 + b, 0), w - 1)];
            s += wy[a] * r;
        }
        return (float)s;
    }
};

// scipy.ndimage maximum_filter / minimum_filter (size 48, mode "reflect") range of one line: window [i - 24, i + 23]
void range_line(const float *v, ptrdiff_t st, int n, float *mx, float *mn, ptrdiff_t ost) {
    const int a = 24, b = 23;
    std::deque<int> qmax, qmin;
    auto val = [&](int j) { return v[(ptrdiff_t)reflect(j, n) * st]; };
    int next = -a;
    for (int i = 0; i < n; ++i) {
        for (; next <= i + b; ++next) {
            const float x = val(next);
            while (!qmax.empty() && val(qmax.back()) <= x) qmax.pop_back();
            qmax.push_back(next);
            while (!qmin.empty() && val(qmin.back()) >= x) qmin.pop_back();
            qmin.push_back(next);
        }
        while (qmax.front() < i - a) qmax.pop_front();
        while (qmin.front() < i - a) qmin.pop_front();
        mx[(ptrdiff_t)i * ost] = val(qmax.front());
        mn[(ptrdiff_t)i * ost] = val(qmin.front());
    }
}

// max - min of f over the 48 x 48 window (separable: rows, then columns)
void range2d(const float *f, int GW, int GH, std::vector<float> &out) {
    const size_t N = (size_t)GW * GH;
    std::vector<float> mx(N), mn(N), mx2(N), mn2(N);
    hhsr::parallel_rows(GH, 0, [&](int y) {
        range_line(&f[(size_t)y * GW], 1, GW, &mx[(size_t)y * GW], &mn[(size_t)y * GW], 1);
    });
    hhsr::parallel_rows(GW, 0, [&](int x) {
        std::vector<float> hi(GH), lo(GH), unused(GH);
        range_line(&mx[x], GW, GH, hi.data(), unused.data(), 1);   // max of the row maxima
        range_line(&mn[x], GW, GH, unused.data(), lo.data(), 1);   // min of the row minima
        for (int y = 0; y < GH; ++y) {
            mx2[(size_t)y * GW + x] = hi[y];
            mn2[(size_t)y * GW + x] = lo[y];
        }
    });
    out.resize(N);
    for (size_t i = 0; i < N; ++i) out[i] = mx2[i] - mn2[i];
}

}  // namespace

std::shared_ptr<Ctx> begin_shot(const uint16_t *dn, int W, int H, const int site[4], const float black[4], float white,
                                const float wb[4], double S, double O, std::string *why) {
    auto fail = [&](const std::string &w) {
        if (why) *why = w;
        return std::shared_ptr<Ctx>();
    };
    if (!dn || W < 8 || H < 8 || (W & 1) || (H & 1)) return fail("unsupported frame size");
    if (!(S > 0.0) || !(O >= 0.0)) return fail("the reference has no noise profile");
    if (!(wb[1] > 0.0f) || !(wb[0] > 0.0f) || !(wb[3] > 0.0f)) return fail("no white balance");
    auto c = std::make_shared<Ctx>();
    c->W = W; c->H = H; c->GW = W / 2; c->GH = H / 2;
    for (int i = 0; i < 4; ++i) {
        c->site[i] = site[i];
        c->black[i] = black[i];
        if (site[i] < 0 || site[i] > 3) return fail("unsupported CFA");
        if (!(white > black[i])) return fail("white level at or below black");
    }
    c->white = white;
    c->g[0] = wb[0] / wb[1];
    c->g[1] = 1.0f;
    c->g[2] = wb[3] / wb[1];
    c->S = (float)S;
    c->O = (float)O;
    std::string w;
#if defined(__APPLE__)
    c->gpu = make_metal(c->GW, c->GH, &w);
#else
    c->gpu.reset(new CpuGpu(c->GW, c->GH));
#endif
    if (!c->gpu) return fail("network device: " + w);
    guide(*c, dn, 1.0f, c->gpu->R());
    return c;
}

bool frame_mask(Ctx &c, const uint16_t *dn, float gain, const float *fx, const float *fy, std::vector<float> &mask,
                std::string *why) {
    if (!c.gpu || !dn || !fx || !fy) {
        if (why) *why = "not initialised";
        return false;
    }
    const double t0 = now_ms();
    const int GW = c.GW, GH = c.GH;
    const size_t N = (size_t)GW * GH;
    {   // the comparison guide, sampled at p + f / 2 (guide px)
        std::vector<float> g(3 * N);
        guide(c, dn, gain, g.data());
        float *C = c.gpu->C();
        for (int ch = 0; ch < 3; ++ch) {
            Spline sp;
            sp.build(&g[(size_t)ch * N], GW, GH);
            float *o = &C[(size_t)ch * N];
            hhsr::parallel_rows(GH, 0, [&](int y) {
                for (int x = 0; x < GW; ++x) {
                    const size_t i = (size_t)y * GW + x;
                    o[i] = sp.at((float)y + fy[i] * 0.5f, (float)x + fx[i] * 0.5f);
                }
            });
        }
    }
    {   // flow variation
        std::vector<float> ry, rx;
        range2d(fy, GW, GH, ry);
        range2d(fx, GW, GH, rx);
        float *Z = c.gpu->Z();
        for (size_t i = 0; i < N; ++i) Z[i] = std::hypot(ry[i], rx[i]);
    }
    const double t1 = now_ms();
    std::string w;
    if (!c.gpu->run(c.g, c.S, c.O, &w)) {
        if (why) *why = std::string("network (") + c.gpu->name() + "): " + w;
        return false;
    }
    const double t2 = now_ms();
    c.ms_guides = t1 - t0;
    c.ms_net = t2 - t1;
    mask.assign(c.gpu->out(), c.gpu->out() + N);
    return true;
}

bool write_u8(const std::vector<float> &mask, int GW, int GH, uint8_t *dst, int dw, int dh) {
    if (!dst || mask.size() != (size_t)GW * GH) return false;
    auto q = [](float v) { return (uint8_t)std::lround(std::min(1.0f, std::max(0.0f, v)) * 255.0f); };
    if (dw == GW && dh == GH) {
        for (size_t i = 0; i < mask.size(); ++i) dst[i] = q(mask[i]);
        return true;
    }
    if (dw == GW / 2 && dh == GH / 2) {
        for (int y = 0; y < dh; ++y)
            for (int x = 0; x < dw; ++x) {
                const size_t i = (size_t)(2 * y) * GW + 2 * x;
                dst[(size_t)y * dw + x] = q(0.25f * (mask[i] + mask[i + 1] + mask[i + GW] + mask[i + GW + 1]));
            }
        return true;
    }
    return false;
}

}  // namespace robcnn
