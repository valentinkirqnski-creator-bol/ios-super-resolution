// n71_hotpix.cpp - see n71_hotpix.h.  Our own code; behaviour matched to RCam 7.1.015 by emulator fuzzing.
#include "n71_hotpix.h"

#include <algorithm>
#include <cmath>

namespace n71 {

uint16_t hp_q8(float x) {
    float v = std::nearbyintf(x * 256.0f);          // frinti (nearest-even in the default mode)
    v = std::fmin(v, 65535.0f);
    v = std::fmax(v, 0.0f);
    return (uint16_t)(int)v;
}

HotPixelQ hp_params(const float black[4], const float g[4], int white, float t_lo, float t_hi, int kth, bool normalized) {
    HotPixelQ q;
    float mb = black[0];
    mb = black[1] <= mb ? mb : black[1];
    mb = black[2] <= mb ? mb : black[2];
    mb = black[3] <= mb ? mb : black[3];
    const float s = (float)white / ((float)white - mb);
    for (int c = 0; c < 4; ++c) {
        q.black[c] = (uint16_t)(int16_t)std::llround(black[c]);
        q.gain[c] = hp_q8(s * g[c]);
    }
    q.t_lo = hp_q8(t_lo);
    q.t_hi = hp_q8(t_hi);
    q.white = (uint16_t)white;
    q.kth = kth;
    q.normalized = normalized;
    return q;
}

void hp_raster_gains(const float a[4], int bayer, float o[4]) {
    static const int P[5][4] = {{0, 1, 2, 3}, {0, 1, 2, 3}, {3, 2, 1, 0}, {1, 0, 3, 2}, {2, 3, 0, 1}};
    const int* p = P[(bayer >= 1 && bayer <= 4) ? bayer : 0];
    for (int c = 0; c < 4; ++c) o[c] = a[p[c]];
}

uint16_t hp_normalized_px(uint16_t g, uint16_t l, uint16_t r, uint16_t u, uint16_t dn) {
    uint16_t v[5] = {g, l, r, u, dn};
    std::nth_element(v, v + 2, v + 5);
    const uint32_t med = v[2] > 1 ? v[2] : 1u;
    const uint32_t n = ((uint32_t)g << 6) / med;
    return (uint16_t)(n < 65535u ? n : 65535u);
}

bool hp_detect_px(uint16_t centre, const uint16_t nb[12], const HotPixelQ& q) {
    uint16_t s[12];
    std::copy(nb, nb + 12, s);
    std::nth_element(s, s + (q.kth - 1), s + 12, [](uint16_t a, uint16_t b) { return a > b; });
    const uint32_t m = s[q.kth - 1];
    const uint32_t acc = (uint32_t)q.t_hi + m * (uint32_t)q.t_lo;
    const uint16_t thr = (uint16_t)(acc >> 8);
    return centre > thr;
}

static const int DX[12] = {0, -1, 0, 1, -2, -1, 1, 2, -1, 0, 1, 0};
static const int DY[12] = {-2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 2};

std::vector<HotPixel> hp_detect(const uint16_t* raw, int W, int H, int stride, const HotPixelQ& q) {
    std::vector<HotPixel> out;
    const int QW = W / 2, QH = H / 2;
    std::vector<uint16_t> g((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) g[(size_t)y * W + x] = hp_gain_px(raw[(size_t)y * stride + x], ((y & 1) << 1) | (x & 1), q);
    auto gv = [&](int x, int y) -> uint16_t { return (x < 0 || y < 0 || x >= W || y >= H) ? 0 : g[(size_t)y * W + x]; };
    std::vector<uint16_t> v;
    if (q.normalized) {
        v.resize(g.size());
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                v[(size_t)y * W + x] = hp_normalized_px(gv(x, y), gv(x - 2, y), gv(x + 2, y), gv(x, y - 2), gv(x, y + 2));
    } else {
        v.swap(g);
    }
    auto nv = [&](int x, int y) -> uint16_t { return (x < 0 || y < 0 || x >= W || y >= H) ? 0 : v[(size_t)y * W + x]; };
    for (int c = 0; c < 4; ++c)
        for (int qy = 0; qy < QH; ++qy)
            for (int qx = 0; qx < QW; ++qx) {
                const int x = 2 * qx + (c & 1), y = 2 * qy + (c >> 1);
                uint16_t nb[12];
                for (int k = 0; k < 12; ++k) nb[k] = nv(x + DX[k], y + DY[k]);
                if (hp_detect_px(nv(x, y), nb, q)) out.push_back({x, y});
            }
    return out;
}

void hp_suppress(uint16_t* raw, int W, int H, int stride, const std::vector<HotPixel>& list) {
    for (const HotPixel& p : list) {
        const int x = p.x, y = p.y;
        const uint32_t L = x >= 2 ? raw[(size_t)y * stride + x - 2] : 0;
        const uint32_t R = x + 2 < W ? raw[(size_t)y * stride + x + 2] : 0;
        const uint32_t U = y >= 2 ? raw[(size_t)(y - 2) * stride + x] : 0;
        const uint32_t D = y + 2 < H ? raw[(size_t)(y + 2) * stride + x] : 0;
        const uint32_t lo = std::max(std::min(L, U), std::min(R, D));
        const uint32_t hi = std::min(std::max(L, U), std::max(R, D));
        raw[(size_t)y * stride + x] = (uint16_t)((lo + hi) >> 1);       // 0xccd768: truncating mean, no parity term
    }
}

std::vector<HotPixel> hp_merge(const std::vector<HotPixel>& dst, const std::vector<HotPixel>& src) {
    std::vector<HotPixel> m = dst;
    m.insert(m.end(), src.begin(), src.end());
    std::sort(m.begin(), m.end(), [](const HotPixel& a, const HotPixel& b) { return a.y != b.y ? a.y < b.y : a.x < b.x; });
    m.erase(std::unique(m.begin(), m.end(), [](const HotPixel& a, const HotPixel& b) { return a.x == b.x && a.y == b.y; }),
            m.end());
    return m;
}

std::vector<HotPixel> hp_detect_burst(const std::vector<const uint16_t*>& raws, int W, int H, int stride,
                                      const std::vector<std::array<float, 4>>& blacks,
                                      const std::vector<std::array<float, 4>>& gains, int white,
                                      float t_lo_b, float t_hi_b_per_frame, int kth_b) {
    const size_t n = raws.size();
    if (n == 0) return {};
    std::vector<uint16_t> sum((size_t)W * H, 0);
    for (size_t i = 0; i < n; ++i)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                sum[(size_t)y * W + x] = (uint16_t)(sum[(size_t)y * W + x] + raws[i][(size_t)y * stride + x]);
    float bs[4] = {0, 0, 0, 0}, gs[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 4; ++c) { bs[c] = blacks[i][c] + bs[c]; gs[c] = gains[i][c] + gs[c]; }
    const float fn = (float)(uint64_t)n;
    float gm[4];
    for (int c = 0; c < 4; ++c) gm[c] = gs[c] / fn;
    const float t_hi = fn * t_hi_b_per_frame;
    const int wN = (int)((uint32_t)n * (uint32_t)white);
    HotPixelQ q = hp_params(bs, gm, wN, t_lo_b, t_hi, kth_b, false);
    std::vector<HotPixel> a = hp_detect(sum.data(), W, H, W, q);
    q.normalized = true;
    std::vector<HotPixel> b = hp_detect(sum.data(), W, H, W, q);
    return hp_merge(a, b);
}

}  // namespace n71
