// fewframe61.cpp - see fewframe61.h
#include "fewframe61.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "cpu/par61.h"
#include "fewframe61_weights.h"

namespace mfm61 {
namespace {

constexpr int C = 48, CIN = 52;
constexpr float kMaxChange = 0.3f;   // no correction larger than this (square root domain): a guard, never reached by the test bursts' edges

struct Weights {                     // the network's parameters in the order they were exported
    const float *hw, *hb;
    struct { const float *dw, *db, *aw, *ab, *bw, *bb; } m[4];
    const float *tw, *tb;
    Weights() {
        const float *p = reinterpret_cast<const float *>(kFewFrame61);
        auto take = [&](int n) { const float *q = p; p += n; return q; };
        hw = take(C * CIN * 9); hb = take(C);
        for (auto &b : m) {
            b.dw = take(C * 9); b.db = take(C);
            b.aw = take(2 * C * C); b.ab = take(2 * C);
            b.bw = take(C * 2 * C); b.bb = take(C);
        }
        tw = take(C * C * 9); tb = take(C);
    }
};
const Weights &weights() { static const Weights w; return w; }

// nc channels of (nx + 2) x (ny + 2) floats, the border is zero (the convolutions' padding). All channels of a row lie
// together: a convolution walks through them, and whole planes would keep falling on the same cache lines
struct Planes {
    float *p; int nx, ny, stride, nc;
    float *row(int c, int y) const { return p + ((size_t)(y + 1) * nc + c) * stride + 1; }
};

inline void taps(float *__restrict o, const float *__restrict a, const float *__restrict b, const float *__restrict c, const float *w, int n) {
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8];
    for (int x = 0; x < n; ++x) {
        float v = std::fma(w0, a[x - 1], o[x]);
        v = std::fma(w1, a[x], v); v = std::fma(w2, a[x + 1], v);
        v = std::fma(w3, b[x - 1], v); v = std::fma(w4, b[x], v); v = std::fma(w5, b[x + 1], v);
        v = std::fma(w6, c[x - 1], v); v = std::fma(w7, c[x], v); o[x] = std::fma(w8, c[x + 1], v);
    }
}
void conv3(const Planes &in, int cin, const Planes &out, int cout, const float *w, const float *bias, bool relu) {
    for (int y = 0; y < out.ny; ++y)
        for (int c = 0; c < cout; ++c) {
            float *o = out.row(c, y);
            std::fill(o, o + out.nx, bias[c]);
            for (int k = 0; k < cin; ++k) taps(o, in.row(k, y - 1), in.row(k, y), in.row(k, y + 1), w + (size_t)(c * cin + k) * 9, out.nx);
            if (relu) for (int x = 0; x < out.nx; ++x) o[x] = std::max(o[x], 0.0f);
        }
}
void depth3(const Planes &in, const Planes &out, const float *w, const float *bias) {
    for (int y = 0; y < out.ny; ++y)
        for (int c = 0; c < C; ++c) {
            float *o = out.row(c, y);
            std::fill(o, o + out.nx, bias[c]);
            taps(o, in.row(c, y - 1), in.row(c, y), in.row(c, y + 1), w + (size_t)c * 9, out.nx);
        }
}
inline void mix8(float *__restrict o, const float *__restrict a, const float *__restrict b, const float *__restrict c, const float *__restrict d,
                 const float *__restrict e, const float *__restrict f, const float *__restrict g, const float *__restrict h, const float *w, int n) {
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
    for (int x = 0; x < n; ++x) {
        float v = std::fma(w1, b[x], std::fma(w0, a[x], o[x]));
        v = std::fma(w3, d[x], std::fma(w2, c[x], v));
        v = std::fma(w5, f[x], std::fma(w4, e[x], v));
        o[x] = std::fma(w7, h[x], std::fma(w6, g[x], v));
    }
}
// one row of a 1x1 convolution: o += sum_k w[k] in[k], 8 inputs at a time (their number is a multiple of 8)
inline void mix(float *o, const float *const *in, const float *w, int k_in, int n) {
    for (int k = 0; k < k_in; k += 8)
        mix8(o, in[k], in[k + 1], in[k + 2], in[k + 3], in[k + 4], in[k + 5], in[k + 6], in[k + 7], w + k, n);
}
// x += B relu(A d)
void widen_narrow(const Planes &d, const Planes &x, const float *aw, const float *ab, const float *bw, const float *bb, float *tmp) {
    const int n = x.nx;
    const float *in[2 * C];
    for (int y = 0; y < x.ny; ++y) {
        for (int k = 0; k < C; ++k) in[k] = d.row(k, y);
        for (int c = 0; c < 2 * C; ++c) {
            float *o = tmp + (size_t)c * n;
            std::fill(o, o + n, ab[c]);
            mix(o, in, aw + (size_t)c * C, C, n);
            for (int i = 0; i < n; ++i) o[i] = std::max(o[i], 0.0f);
        }
        for (int k = 0; k < 2 * C; ++k) in[k] = tmp + (size_t)k * n;
        for (int c = 0; c < C; ++c) {
            float *o = x.row(c, y);
            for (int i = 0; i < n; ++i) o[i] += bb[c];
            mix(o, in, bw + (size_t)c * 2 * C, 2 * C, n);
        }
    }
}

}  // namespace

FewFrame61::FewFrame61(const Setup &s, Sink sink) : s_(s), sink_(std::move(sink)) {
    static_assert(sizeof(kFewFrame61) == 82656 * 4, "few-frame network: weight count");
    const size_t n = (size_t)(s.W / 4) * (s.H / 4);
    act_.resize(n);
    for (size_t i = 0; i < n; ++i) act_[i] = std::min(1.0f, std::max(0.0f, (4.0f - (float)s.acc[i] / 255.0f * 25.0f) * 0.5f));
}

double FewFrame61::changed_fraction() const { return (double)worked_ / std::max<double>(1.0, (double)act_.size()); }

bool FewFrame61::push(const uint16_t *rgb, int rows) {
    const size_t rs = (size_t)s_.W * 3;
    // rows above what the next tiles still look at are dropped
    const int keep = std::max(in_y0_, done_ - 4 * kHalo);
    if (keep > in_y0_) {
        std::memmove(in_.data(), in_.data() + (size_t)(keep - in_y0_) * rs, (size_t)(in_y1_ - keep) * rs * 2);
        in_y0_ = keep;
    }
    const size_t need = (size_t)(in_y1_ - in_y0_ + rows) * rs;
    if (in_.size() < need) in_.resize(need);
    std::memcpy(in_.data() + (size_t)(in_y1_ - in_y0_) * rs, rgb, (size_t)rows * rs * 2);
    in_y1_ += rows;
    const int to = in_y1_ >= s_.H ? s_.H : (in_y1_ / 4 - kHalo) * 4;
    return to <= done_ || flush(to);
}

bool FewFrame61::flush(int y_to) {
    const size_t rs = (size_t)s_.W * 3;
    const int y0 = done_, rows = y_to - y0;
    if (out_.size() < (size_t)rows * rs) out_.resize((size_t)rows * rs);
    std::memcpy(out_.data(), in_.data() + (size_t)(y0 - in_y0_) * rs, (size_t)rows * rs * 2);
    const int GW = s_.W / 4, GH = s_.H / 4, gy0 = y0 / 4, gy1 = y_to / 4;
    struct T { int x, y, nx, ny; };
    std::vector<T> work;
    const int nr = (gy1 - gy0 + kTileY - 1) / kTileY;   // rows of tiles, of about equal height
    for (int r = 0; r < nr; ++r)
        for (int cx = 0; cx < GW; cx += kTileX) {
            const int cy = gy0 + (gy1 - gy0) * r / nr;
            const T t{cx, cy, std::min(kTileX, GW - cx), gy0 + (gy1 - gy0) * (r + 1) / nr - cy};
            bool any = false;   // the strength is interpolated between cells: one cell around counts too
            for (int y = std::max(0, cy - 1); y < std::min(GH, cy + t.ny + 1) && !any; ++y)
                for (int x = std::max(0, cx - 1); x < std::min(GW, cx + t.nx + 1); ++x)
                    if (act_[(size_t)y * GW + x] > 0.0f) { any = true; break; }
            if (any) { work.push_back(t); worked_ += (long long)t.nx * t.ny; }
        }
    par61::rows((int)work.size(), 1, [&](int a, int b) {
        std::vector<float> mem;
        for (int i = a; i < b; ++i) tile(work[(size_t)i].x, work[(size_t)i].y, work[(size_t)i].nx, work[(size_t)i].ny, out_.data(), y0, mem);
    });
    done_ = y_to;
    return sink_(out_.data(), y0, rows);
}

// cells [cx, cx + nx) x [cy, cy + ny) of the output
void FewFrame61::tile(int cx, int cy, int nx, int ny, uint16_t *out, int out_y0, std::vector<float> &mem) const {
    const int W = s_.W, H = s_.H, GW = W / 4, GH = H / 4, ty = ny + 2 * kHalo;
    const int tx = (nx + 2 * kHalo + 15) / 16 * 16;   // whole vectors: extra cells on one side change nothing
    const bool turn = s_.bayer == 1;
    const size_t pl = (size_t)(tx + 2) * (ty + 2);
    mem.assign(pl * (CIN + C + C) + (size_t)2 * C * tx, 0.0f);
    const Planes in{mem.data(), tx, ty, tx + 2, CIN}, x{in.p + pl * CIN, tx, ty, tx + 2, C}, d{x.p + pl * C, tx, ty, tx + 2, C};
    float *tmp = d.p + pl * C;
    const float inv[3] = {1.0f / (65535.0f * s_.sg[0]), 1.0f / (65535.0f * s_.sg[1]), 1.0f / (65535.0f * s_.sg[2])};
    // network cell (i, j) <-> image cell; turned: both the cells and the pixels inside them run backwards
    auto cell = [&](int i, int j, int &gx, int &gy) {
        gx = cx - kHalo + (turn ? tx - 1 - i : i);
        gy = cy - kHalo + (turn ? ty - 1 - j : j);
    };
    for (int j = 0; j < ty; ++j)
        for (int i = 0; i < tx; ++i) {
            int gx, gy;
            cell(i, j, gx, gy);
            gx = std::min(GW - 1, std::max(0, gx));   // outside the image: the nearest cell
            gy = std::min(GH - 1, std::max(0, gy));
            float mean[3] = {0, 0, 0};
            for (int v = 0; v < 4; ++v) {
                const uint16_t *r = &in_[((size_t)(gy * 4 + (turn ? 3 - v : v) - in_y0_) * W + (size_t)gx * 4) * 3];
                for (int u = 0; u < 4; ++u)
                    for (int c = 0; c < 3; ++c) {
                        const float q = std::sqrt(std::min((float)r[(turn ? 3 - u : u) * 3 + c] * inv[c], 4.0f));
                        mean[c] += q;
                        in.row(c * 16 + v * 4 + u, j)[i] = q - 0.5f;
                    }
            }
            in.row(48, j)[i] = (float)s_.acc[(size_t)gy * GW + gx] / 255.0f * 25.0f * 0.25f;
            for (int c = 0; c < 3; ++c) {
                const float q = mean[c] * (1.0f / 16.0f), v = std::max(q * q * s_.sg[c], 1e-4f);
                in.row(49 + c, j)[i] = std::sqrt((s_.alpha * v + s_.beta) / (4.0f * v * s_.sg[c])) * 20.0f;
            }
        }
    const struct Weights &w = weights();
    conv3(in, CIN, x, C, w.hw, w.hb, true);
    for (const auto &b : w.m) {
        depth3(x, d, b.dw, b.db);
        widen_narrow(d, x, b.aw, b.ab, b.bw, b.bb, tmp);
    }
    conv3(x, C, d, C, w.tw, w.tb, false);
    for (int j = kHalo; j < kHalo + ny; ++j)
        for (int i = kHalo; i < tx - kHalo; ++i) {
            int gx, gy;
            cell(i, j, gx, gy);
            if (gx < cx || gx >= cx + nx) continue;
            // the strength at the 16 pixels: bilinear between the cells' centres
            float a[3][3], top = 0.0f;
            for (int v = 0; v < 3; ++v)
                for (int u = 0; u < 3; ++u)
                    top = std::max(top, a[v][u] = act_[(size_t)std::min(GH - 1, std::max(0, gy + v - 1)) * GW + std::min(GW - 1, std::max(0, gx + u - 1))]);
            if (!(top > 0.0f)) continue;
            for (int v = 0; v < 4; ++v) {
                const float fy = ((float)v + 0.5f) * 0.25f - 0.5f;
                const int y0 = fy < 0.0f ? 0 : 1;
                const float ky = fy < 0.0f ? fy + 1.0f : fy;
                uint16_t *r = out + ((size_t)(gy * 4 + v - out_y0) * W + (size_t)gx * 4) * 3;
                for (int u = 0; u < 4; ++u, r += 3) {
                    const float fx = ((float)u + 0.5f) * 0.25f - 0.5f;
                    const int x0 = fx < 0.0f ? 0 : 1;
                    const float kx = fx < 0.0f ? fx + 1.0f : fx;
                    const float m = (a[y0][x0] * (1.0f - kx) + a[y0][x0 + 1] * kx) * (1.0f - ky) + (a[y0 + 1][x0] * (1.0f - kx) + a[y0 + 1][x0 + 1] * kx) * ky;
                    if (!(m > 0.0f) || std::max(r[0], std::max(r[1], r[2])) == 65535) continue;   // blown pixels stay
                    const int k = (turn ? 3 - v : v) * 4 + (turn ? 3 - u : u);
                    for (int c = 0; c < 3; ++c) {
                        const float e = d.row(c * 16 + k, j)[i];
                        if (!(std::fabs(e) < 1e6f)) continue;
                        const float q = std::max(0.0f, std::sqrt((float)r[c] * inv[c]) + m * std::min(kMaxChange, std::max(-kMaxChange, e)));
                        r[c] = (uint16_t)std::min(65535.0f, q * q * 65535.0f * s_.sg[c] + 0.5f);
                    }
                }
            }
        }
}

}  // namespace mfm61
