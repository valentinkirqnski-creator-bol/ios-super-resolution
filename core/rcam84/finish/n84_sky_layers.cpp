// SkySegmenter layer kernels (see n84_sky_layers.h for the arithmetic contract of each policy).
#include "n84_sky_layers.h"
#include "f84_par.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace sky {
namespace {

// ARM FMAX/FMIN semantics for the clamps the TFLite kernels apply (fmax(-0, +0) = +0; NaN not expected here)
inline float relu0(float v) { return v > 0.f ? v : 0.f; }

// ---------------------------------------------------------------- ruy KernelFloatNeon depth order
// The kernel (ruy kernel_arm64.cc KernelFloatNeon, 8x8 destination block in v16..v31) software-pipelines the depth
// loop 4 levels at a time.  Accumulators of rows 0-3 x cols 0-3 of each 8x8 block ("early": v16, v18, v20, v22)
// see the depth levels in order; all others ("late") receive level w2-4 (w2 = depth & ~3) after w2-3 .. w2-1 when
// depth >= 8.  Rows = output channels (LHS = filter), cols = output pixels (RHS = input / im2col).
struct RuyOrder {
    std::vector<int> late;   // depth order for late accumulators (identity when depth < 8)
    explicit RuyOrder(int K) {
        late.reserve(K);
        if (K < 8) { for (int k = 0; k < K; ++k) late.push_back(k); return; }
        const int w2 = K & ~3;
        for (int k = 0; k <= w2 - 5; ++k) late.push_back(k);
        late.push_back(w2 - 3); late.push_back(w2 - 2); late.push_back(w2 - 1); late.push_back(w2 - 4);
        for (int k = w2; k < K; ++k) late.push_back(k);
    }
};

template <bool kFma>
struct Dot {
    static inline float fma(float a, float b, float c) {
        if (kFma) return __builtin_fmaf(a, b, c);
        return std::fmaf(a, b, c);
    }
};

// the hot loop: one output pixel's patch xv[K] against O filter rows; compiled with and without hardware FMA
template <bool kFma>
inline void conv_pixel(const float* xv, const float* w, const float* bias, int O, int K, const int* late, bool p_early,
                       bool relu, Arith a, float* out) {
    for (int o = 0; o < O; ++o) {
        const float* wr = w + (size_t)o * K;
        float acc = 0.f;
        if (a == Arith::Native) {
            for (int k = 0; k < K; ++k) acc = acc + xv[k] * wr[k];
            acc = acc + bias[o];
        } else {
            if (p_early && (o & 7) < 4) {
                for (int k = 0; k < K; ++k) acc = Dot<kFma>::fma(xv[k], wr[k], acc);
            } else {
                for (int q = 0; q < K; ++q) { const int k = late[q]; acc = Dot<kFma>::fma(xv[k], wr[k], acc); }
            }
            acc = acc + bias[o];
        }
        out[o] = relu ? relu0(acc) : acc;
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("fma")))
#endif
void conv_pixel_fma(const float* xv, const float* w, const float* bias, int O, int K, const int* late, bool p_early,
                    bool relu, Arith a, float* out) {
    conv_pixel<true>(xv, w, bias, O, K, late, p_early, relu, a, out);
}
void conv_pixel_soft(const float* xv, const float* w, const float* bias, int O, int K, const int* late, bool p_early,
                     bool relu, Arith a, float* out) {
    conv_pixel<false>(xv, w, bias, O, K, late, p_early, relu, a, out);
}
bool have_fma() {
#if defined(__x86_64__) || defined(__i386__)
    static const bool f = __builtin_cpu_supports("fma");
    return f;
#else
    return true;   // APP: arm64 (iPhone) always has a fused multiply-add (fmadd), as RCam's ruy kernel uses
#endif
}

}  // namespace

void conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias, int stride,
            int pad_t, int pad_l, bool relu, float* out, Shape4 os) {
    const int C = is.c, O = os.c, K = kh * kw * C;
    const RuyOrder ord(K);
    const bool fma = have_fma();
    // APP CHANGE (FuzeFrame): output rows in parallel (f84_par.h). Every output pixel is computed by the same code from
    // the same inputs (the (p & 7) block-phase rule depends only on the pixel index), so the bytes do not depend on the
    // thread count.
    f84::parallel_chunks(os.h, 1, [&](int oy0, int oy1) {
    std::vector<float> patch(K);
    for (int oy = oy0; oy < oy1; ++oy)
        for (int ox = 0; ox < os.w; ++ox) {
            const float* xv;
            if (kh == 1 && kw == 1 && stride == 1 && pad_t == 0 && pad_l == 0) {
                xv = in + ((size_t)oy * is.w + ox) * C;
            } else {
                for (int ky = 0; ky < kh; ++ky)
                    for (int kx = 0; kx < kw; ++kx) {
                        const int iy = oy * stride + ky - pad_t, ix = ox * stride + kx - pad_l;
                        float* dst = patch.data() + (size_t)(ky * kw + kx) * C;
                        if (iy < 0 || iy >= is.h || ix < 0 || ix >= is.w) std::fill(dst, dst + C, 0.f);
                        else std::memcpy(dst, in + ((size_t)iy * is.w + ix) * C, sizeof(float) * C);
                    }
                xv = patch.data();
            }
            const int p = oy * os.w + ox;
            float* o = out + (size_t)p * O;
            if (fma) conv_pixel_fma(xv, w, bias, O, K, ord.late.data(), (p & 7) < 4, relu, a, o);
            else conv_pixel_soft(xv, w, bias, O, K, ord.late.data(), (p & 7) < 4, relu, a, o);
        }
    });
}

void depthwise_conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias,
                      int stride, int pad_t, int pad_l, int dm, bool relu, float* out, Shape4 os) {
    (void)a;   // TFLite's float depthwise accumulates unfused from the bias: identical rule for both policies
    const int O = os.c;
    f84::parallel_chunks(os.h, 1, [&](int oy0, int oy1) {   // APP CHANGE: rows in parallel (disjoint outputs)
    for (int oy = oy0; oy < oy1; ++oy)
        for (int ox = 0; ox < os.w; ++ox)
            for (int o = 0; o < O; ++o) {
                const int c = o / dm;
                float acc = bias[o];
                for (int ky = 0; ky < kh; ++ky)
                    for (int kx = 0; kx < kw; ++kx) {
                        const int iy = oy * stride + ky - pad_t, ix = ox * stride + kx - pad_l;
                        const float xv = (iy < 0 || iy >= is.h || ix < 0 || ix >= is.w)
                                             ? 0.f : in[((size_t)iy * is.w + ix) * is.c + c];
                        const float prod = xv * w[(size_t)(ky * kw + kx) * O + o];
                        acc = acc + prod;
                    }
                out[((size_t)oy * os.w + ox) * O + o] = relu ? relu0(acc) : acc;
            }
    });
}

static void binop(bool is_add, const float* x, Shape4 xs, const float* b, size_t bn, bool relu, float* out) {
    const size_t n = xs.count();
    for (size_t i = 0; i < n; ++i) {
        const float bv = bn == n ? b[i] : bn == (size_t)xs.c ? b[i % xs.c] : b[0];
        const float v = is_add ? x[i] + bv : x[i] * bv;
        out[i] = relu ? relu0(v) : v;
    }
}
void add(Arith, const float* x, Shape4 xs, const float* b, size_t bn, bool relu, float* out) { binop(true, x, xs, b, bn, relu, out); }
void mul(Arith, const float* x, Shape4 xs, const float* b, size_t bn, bool relu, float* out) { binop(false, x, xs, b, bn, relu, out); }

void pad(const float* in, Shape4 is, const int32_t* p, float* out, Shape4 os) {
    std::fill(out, out + os.count(), 0.f);
    for (int y = 0; y < is.h; ++y)
        for (int x = 0; x < is.w; ++x)
            std::memcpy(out + (((size_t)(y + p[2]) * os.w) + (x + p[4])) * os.c + p[6],
                        in + ((size_t)y * is.w + x) * is.c, sizeof(float) * is.c);
}

void max_pool(const float* in, Shape4 is, int k, int stride, int pad_t, int pad_l, bool relu, float* out, Shape4 os) {
    for (int oy = 0; oy < os.h; ++oy)
        for (int ox = 0; ox < os.w; ++ox)
            for (int c = 0; c < os.c; ++c) {
                float m = -std::numeric_limits<float>::max();
                for (int ky = 0; ky < k; ++ky)
                    for (int kx = 0; kx < k; ++kx) {
                        const int iy = oy * stride + ky - pad_t, ix = ox * stride + kx - pad_l;
                        if (iy < 0 || iy >= is.h || ix < 0 || ix >= is.w) continue;
                        m = std::max(m, in[((size_t)iy * is.w + ix) * is.c + c]);
                    }
                out[((size_t)oy * os.w + ox) * os.c + c] = relu ? relu0(m) : m;
            }
}

void resize_bilinear(Arith a, const float* in, Shape4 is, bool align_corners, bool half_pixel, float* out, Shape4 os) {
    const int H = is.h, W = is.w, C = is.c;
    if (a == Arith::TFLiteCPU && !align_corners && !half_pixel && os.h == 2 * H && os.w == 2 * W) {
        // TFLite optimized ResizeBilinear2x2
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const int x1 = std::min(x + 1, W - 1), y1 = std::min(y + 1, H - 1);
                const float* p00 = in + ((size_t)y * W + x) * C;
                const float* p10 = in + ((size_t)y * W + x1) * C;
                const float* p01 = in + ((size_t)y1 * W + x) * C;
                const float* p11 = in + ((size_t)y1 * W + x1) * C;
                float* o00 = out + ((size_t)(2 * y) * os.w + 2 * x) * C;
                float* o01 = o00 + C;
                float* o10 = out + ((size_t)(2 * y + 1) * os.w + 2 * x) * C;
                float* o11 = o10 + C;
                for (int c = 0; c < C; ++c) {
                    o00[c] = p00[c];
                    o01[c] = (p00[c] + p10[c]) * 0.5f;
                    o10[c] = (p00[c] + p01[c]) * 0.5f;
                    o11[c] = ((p00[c] + p01[c]) + (p10[c] + p11[c])) * 0.25f;
                }
            }
        return;
    }
    // generic kernel: output = sum over 4 corners of in * scale, accumulated unfused from 0
    const float hs = align_corners && os.h > 1 ? (float)(H - 1) / (float)(os.h - 1) : (float)H / (float)os.h;
    const float ws = align_corners && os.w > 1 ? (float)(W - 1) / (float)(os.w - 1) : (float)W / (float)os.w;
    for (int y = 0; y < os.h; ++y) {
        const float iy = half_pixel ? ((float)y + 0.5f) * hs - 0.5f : (float)y * hs;
        const int y0 = std::max((int)std::floor(iy), 0), y1 = std::min(y0 + 1, H - 1);
        const float dy = iy - (float)y0;
        for (int x = 0; x < os.w; ++x) {
            const float ix = half_pixel ? ((float)x + 0.5f) * ws - 0.5f : (float)x * ws;
            const int x0 = std::max((int)std::floor(ix), 0), x1 = std::min(x0 + 1, W - 1);
            const float dx = ix - (float)x0;
            const float s00 = (1.f - dy) * (1.f - dx), s01 = (1.f - dy) * dx, s10 = dy * (1.f - dx), s11 = dy * dx;
            float* o = out + ((size_t)y * os.w + x) * C;
            const float* q00 = in + ((size_t)y0 * W + x0) * C;
            const float* q01 = in + ((size_t)y0 * W + x1) * C;
            const float* q10 = in + ((size_t)y1 * W + x0) * C;
            const float* q11 = in + ((size_t)y1 * W + x1) * C;
            for (int c = 0; c < C; ++c) {
                float v = 0.f;
                v = v + q00[c] * s00;
                v = v + q01[c] * s01;
                v = v + q10[c] * s10;
                v = v + q11[c] * s11;
                o[c] = v;
            }
        }
    }
}

float eigen_pexp(float x0) {
    // Eigen pexp_float (Cephes polynomial, FMA form)
    const float x = std::max(std::min(x0, 88.723f), -88.723f);
    const float m = std::floor(std::fmaf(x, 1.44269504088896341f, 0.5f));
    float r = std::fmaf(m, -0.693359375f, x);
    r = std::fmaf(m, 2.12194440e-4f, r);
    const float r2 = r * r, r3 = r2 * r;
    float y = std::fmaf(1.9875691500E-4f, r, 1.3981999507E-3f);
    float y1 = std::fmaf(4.1665795894E-2f, r, 1.6666665459E-1f);
    const float y2 = r + 1.f;
    y = std::fmaf(y, r, 8.3334519073E-3f);
    y1 = std::fmaf(y1, r, 5.0000001201E-1f);
    y = std::fmaf(y, r3, y1);
    y = std::fmaf(y, r2, y2);
    return std::max(std::ldexp(y, (int)m), x0);
}

float eigen_logistic(float x0) {
    // Eigen 3.4 scalar_logistic_op<float>::packetOp (EIGEN_VECTORIZE_FMA): exp(x) below -9, else a 9/10 rational
    if (x0 < -9.f) return eigen_pexp(x0);
    const float x = std::min(x0, 15.7243833541870117f);
    const float x2 = x * x;
    float p = std::fmaf(x2, 4.37031012579801e-11f, 1.15627324459942e-07f);
    p = std::fmaf(x2, p, 6.08574864600143e-05f);
    p = std::fmaf(x2, p, 8.51377133304701e-03f);
    p = std::fmaf(x2, p, 2.48287947061529e-01f);
    p = x * p;
    float q = std::fmaf(x2, 6.10247389755681e-13f, 5.76102136993427e-09f);
    q = std::fmaf(x2, q, 6.29106785017040e-06f);
    q = std::fmaf(x2, q, 1.70198817374094e-03f);
    q = std::fmaf(x2, q, 1.16817656904453e-01f);
    q = std::fmaf(x2, q, 9.93151921023180e-01f);
    return p / q + 0.5f;
}

void logistic(Arith a, const float* in, size_t n, float* out) {
    for (size_t i = 0; i < n; ++i)
        out[i] = a == Arith::TFLiteCPU ? eigen_logistic(in[i]) : 1.f / (1.f + std::exp(-in[i]));
}

}  // namespace sky
