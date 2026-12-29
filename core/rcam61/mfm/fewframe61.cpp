// fewframe61.cpp - see fewframe61.h
#include "fewframe61.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "cpu/par61.h"

namespace mfm61 {
namespace {

constexpr float kMaxChange = 0.3f;   // no correction larger than this (square root domain): a guard, never reached by the test bursts' edges

// everywhere: the most other frames the network is told of. It was trained on 1 to 3; told more, it adds noise
constexpr float kMaxCount = 3.0f;

}  // namespace

FewFrame61::FewFrame61(const Setup &s, Sink sink) : s_(s), sink_(std::move(sink)) {
    const size_t n = (size_t)(s.W / 4) * (s.H / 4);
    act_.resize(n);
    for (size_t i = 0; i < n; ++i) act_[i] = s.everywhere ? 1.0f : std::min(1.0f, std::max(0.0f, (4.0f - (float)s.acc[i] / 255.0f * 25.0f) * 0.5f));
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
    // whole rows of tiles only: a tile costs the same however much of it is used
    int to = s_.H;
    if (in_y1_ < s_.H) to = done_ + std::max(0, in_y1_ / 4 - kHalo - done_ / 4) / kOut * kOut * 4;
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
    for (int cy = gy0; cy < gy1; cy += kOut)
        for (int cx = 0; cx < GW; cx += kOut) {
            const T t{cx, cy, std::min(kOut, GW - cx), std::min(kOut, gy1 - cy)};
            bool any = false;   // the strength is interpolated between cells: one cell around counts too
            for (int y = std::max(0, cy - 1); y < std::min(GH, cy + t.ny + 1) && !any; ++y)
                for (int x = std::max(0, cx - 1); x < std::min(GW, cx + t.nx + 1); ++x)
                    if (act_[(size_t)y * GW + x] > 0.0f) { any = true; break; }
            if (any) work.push_back(t);
        }
    // one lane prepares or blends its tile while the network works on another lane's
    const int lanes = std::max(1, std::min(s_.net->lanes(), (int)work.size()));
    if (lanes_.size() < (size_t)lanes) lanes_.resize((size_t)lanes);
    std::atomic<int> next{0};
    par61::rows(work.empty() ? 0 : lanes, 1, [&](int a, int b) {
        for (int k = a; k < b; ++k)
            for (int i; !failed_ && (i = next.fetch_add(1)) < (int)work.size();) {
                const T &t = work[(size_t)i];
                if (tile(k, t.x, t.y, t.nx, t.ny, out_.data(), y0, lanes_[(size_t)k])) worked_ += (long long)t.nx * t.ny;
                else failed_ = true;
            }
    });
    done_ = y_to;
    return sink_(out_.data(), y0, rows);
}

// cells [cx, cx + nx) x [cy, cy + ny) of the output; false: the network did not run, the image is unchanged
bool FewFrame61::tile(int lane, int cx, int cy, int nx, int ny, uint16_t *out, int out_y0, std::vector<float> &mem) const {
    const int W = s_.W, H = s_.H, GW = W / 4, GH = H / 4, N = kTile;
    const bool turn = s_.bayer == 1;
    const size_t pl = (size_t)N * N;
    mem.resize(pl * (kIn + kChange));
    float *const in = mem.data(), *const change = in + pl * kIn;
    const float inv[3] = {1.0f / (65535.0f * s_.sg[0]), 1.0f / (65535.0f * s_.sg[1]), 1.0f / (65535.0f * s_.sg[2])};
    // network cell (i, j) <-> image cell; turned: both the cells and the pixels inside them run backwards
    auto cell = [&](int i, int j, int &gx, int &gy) {
        gx = cx - kHalo + (turn ? N - 1 - i : i);
        gy = cy - kHalo + (turn ? N - 1 - j : j);
    };
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            float *const at = in + (size_t)j * N + i;
            int gx, gy;
            cell(i, j, gx, gy);
            gx = std::min(GW - 1, std::max(0, gx));   // outside the image: the nearest cell
            gy = std::min(std::min(GH, in_y1_ / 4) - 1, std::max(in_y0_ / 4, gy));
            float mean[3] = {0, 0, 0};
            for (int v = 0; v < 4; ++v) {
                const uint16_t *r = &in_[((size_t)(gy * 4 + (turn ? 3 - v : v) - in_y0_) * W + (size_t)gx * 4) * 3];
                for (int u = 0; u < 4; ++u)
                    for (int c = 0; c < 3; ++c) {
                        const float q = std::sqrt(std::min((float)r[(turn ? 3 - u : u) * 3 + c] * inv[c], 4.0f));
                        mean[c] += q;
                        at[(size_t)(c * 16 + v * 4 + u) * pl] = q - 0.5f;
                    }
            }
            const float count = (float)s_.acc[(size_t)gy * GW + gx] / 255.0f * 25.0f;
            at[48 * pl] = (s_.everywhere ? std::min(count, kMaxCount) : count) * 0.25f;
            for (int c = 0; c < 3; ++c) {
                const float q = mean[c] * (1.0f / 16.0f), v = std::max(q * q * s_.sg[c], 1e-4f);
                at[(size_t)(49 + c) * pl] = std::sqrt((s_.alpha * v + s_.beta) / (4.0f * v * s_.sg[c])) * 20.0f;
            }
        }
    if (!s_.net->run(lane, in, change)) return false;
    for (int j = kHalo; j < N - kHalo; ++j)
        for (int i = kHalo; i < N - kHalo; ++i) {
            int gx, gy;
            cell(i, j, gx, gy);
            if (gx < cx || gx >= cx + nx || gy < cy || gy >= cy + ny) continue;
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
                        const float e = change[(size_t)(c * 16 + k) * pl + (size_t)j * N + i];
                        if (!(std::fabs(e) < 1e6f)) continue;
                        const float q = std::max(0.0f, std::sqrt((float)r[c] * inv[c]) + m * std::min(kMaxChange, std::max(-kMaxChange, e)));
                        r[c] = (uint16_t)std::min(65535.0f, q * q * 65535.0f * s_.sg[c] + 0.5f);
                    }
                }
            }
        }
    return true;
}

}  // namespace mfm61
