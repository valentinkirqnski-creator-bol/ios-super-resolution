// SkySegmenter layer kernels (see sky71_layers.h for the arithmetic contract of each policy).
#include "sky71_layers.h"
#include "f71_par.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace f71 {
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

__attribute__((target("fma"))) void conv_pixel_fma(const float* xv, const float* w, const float* bias, int O, int K,
                                                   const int* late, bool p_early, bool relu, Arith a, float* out) {
    conv_pixel<true>(xv, w, bias, O, K, late, p_early, relu, a, out);
}
void conv_pixel_soft(const float* xv, const float* w, const float* bias, int O, int K, const int* late, bool p_early,
                     bool relu, Arith a, float* out) {
    conv_pixel<false>(xv, w, bias, O, K, late, p_early, relu, a, out);
}
bool have_fma() {
    static const bool f = __builtin_cpu_supports("fma");
    return f;
}

}  // namespace

void conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias, int stride,
            int pad_t, int pad_l, bool relu, float* out, Shape4 os) {
    const int C = is.c, O = os.c, K = kh * kw * C;
    const RuyOrder ord(K);
    const bool fma = have_fma();
    par_rows(os.h, [&](int r0, int r1) {   // per output pixel independent (app speed; same arithmetic)
    std::vector<float> patch(K);
    for (int oy = r0; oy < r1; ++oy)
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
    }, 1);
}

void depthwise_conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias,
                      int stride, int pad_t, int pad_l, int dm, bool relu, float* out, Shape4 os) {
    (void)a;   // TFLite's float depthwise accumulates unfused from the bias: identical rule for both policies
    const int O = os.c;
    par_rows(os.h, [&](int r0, int r1) {
    for (int oy = r0; oy < r1; ++oy)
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
    }, 1);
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

float eigen_logistic_vec(float x0) {
    // RCam 7.1.015's TFLite LOGISTIC (activations.cc Eval 0x12f00cc -> Eigen 3.3 scalar_logistic_op<float>::packetOp,
    // NEON body 0x12f0588): x clamped to [-18, 18], 7/6-term rational in x^2 with fused multiply-adds (fmla),
    // p / q + 0.5 clamped to [0, 1].  Same coefficients as 8.4 (Eigen 3.4), different cutoffs / no exp branch.
    const float x = std::max(std::min(x0, 18.f), -18.f);
    const float x2 = x * x;
    float p = std::fmaf(0x1.806aa20000000p-35f, x2, 0x1.f09d960000000p-24f);
    p = std::fmaf(p, x2, 0x1.fe82760000000p-15f);
    p = std::fmaf(p, x2, 0x1.16fab00000000p-7f);
    p = std::fmaf(p, x2, 0x1.fc7e640000000p-3f);
    p = x * p;
    float q = std::fmaf(0x1.5789ea0000000p-41f, x2, 0x1.8be4f60000000p-28f);
    q = std::fmaf(q, x2, 0x1.a62fba0000000p-18f);
    q = std::fmaf(q, x2, 0x1.be2a7e0000000p-10f);
    q = std::fmaf(q, x2, 0x1.de7c300000000p-4f);
    q = std::fmaf(q, x2, 0x1.fc7e680000000p-1f);
    const float r = p / q + 0.5f;
    return std::max(std::min(r, 1.f), 0.f);
}

float eigen_logistic_scalar(float x) {
    // scalar head / tail of the same Eigen assignment (elements before 16-byte output alignment and the last n % 4):
    // x < -18 -> 0, x > 18 -> 1, else 1 / (1 + expf(-x)) (libm expf; the oracle's host libm evaluates it as
    // (float)exp((double)x)).
    if (x < -18.f) return 0.f;
    if (x > 18.f) return 1.f;
    const float e = (float)std::exp((double)-x);
    return 1.f / (e + 1.f);
}

void logistic(Arith a, const float* in, size_t n, float* out) {
    if (a != Arith::TFLiteCPU) {
        for (size_t i = 0; i < n; ++i) out[i] = 1.f / (1.f + std::exp(-in[i]));
        return;
    }
    // TFLite's arena aligns tensor data to 16 bytes or more, so the vector body starts at element 0; the last n % 4
    // elements take the scalar path.
    const size_t nv = n & ~(size_t)3;
    for (size_t i = 0; i < nv; ++i) out[i] = eigen_logistic_vec(in[i]);
    for (size_t i = nv; i < n; ++i) out[i] = eigen_logistic_scalar(in[i]);
}

}  // namespace sky
}  // namespace f71
