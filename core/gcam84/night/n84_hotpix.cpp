// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09; nightsight84.exe, bit-exact vs Google) for
// the app's Night Sight mode (core/nightsight84_app.h).
// n84_hotpix.cpp - see n84_hotpix.h.  Our own code; constants derived from the GCam 8.4.167 behaviour (no Google code).
#include "n84_hotpix.h"

#include <algorithm>
#include <cmath>
#include <cfenv>

namespace n84 {

uint16_t hp_q8(float x) {
    float v = std::nearbyintf(x * 256.0f);          // frinti: current rounding mode (nearest-even)
    v = std::fmin(v, 65535.0f);
    v = std::fmax(v, 0.0f);
    return (uint16_t)(int)v;
}

HotPixelQ hp_params(const float black[4], const float g[4], int white, float t_lo, float t_hi, int kth) {
    HotPixelQ q;
    float mb = black[0];
    mb = black[1] <= mb ? mb : black[1];          // max as GCam evaluates it (b1 <= m ? m : b1)
    mb = black[2] <= mb ? mb : black[2];
    mb = black[3] <= mb ? mb : black[3];
    const float s = (float)white / ((float)white - mb);
    for (int c = 0; c < 4; ++c) {
        q.black[c] = (uint16_t)(int16_t)std::llround(black[c]);   // fcvtas: nearest, ties away
        q.gain[c] = hp_q8(s * g[c]);
    }
    q.t_lo = hp_q8(t_lo);
    q.t_hi = hp_q8(t_hi);
    q.white = (uint16_t)white;          // the pipeline's clamp is a 16-bit lane (low 16 bits of the int)
    q.kth = kth;
    return q;
}

bool hp_detect_px(uint16_t centre, const uint16_t nb[12], const HotPixelQ& q) {
    uint16_t s[12];
    std::copy(nb, nb + 12, s);
    std::nth_element(s, s + (q.kth - 1), s + 12, [](uint16_t a, uint16_t b) { return a > b; });
    const uint32_t m = s[q.kth - 1];
    const uint32_t acc = (uint32_t)q.t_hi + m * (uint32_t)q.t_lo;     // umlal (32-bit, modular)
    const uint16_t thr = (uint16_t)(acc >> 8);                         // shrn (truncating narrow)
    return centre > thr;
}

static const int DX[12] = {0, -1, 0, 1, -2, -1, 1, 2, -1, 0, 1, 0};
static const int DY[12] = {-2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 2};

std::vector<HotPixel> hp_detect(const uint16_t* raw, int W, int H, int stride, const HotPixelQ& q) {
    std::vector<HotPixel> out;
    const int QW = W / 2, QH = H / 2;
    auto nv = [&](int x, int y) -> uint16_t {
        if (x < 0 || y < 0 || x >= W || y >= H) return 0;
        return hp_normalize_px(raw[(size_t)y * stride + x], ((y & 1) << 1) | (x & 1), q);
    };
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
        raw[(size_t)y * stride + x] = (uint16_t)((hi + (((unsigned)y >> 1) + ((unsigned)x >> 1) & 1u) + lo) >> 1);
    }
}

std::vector<HotPixel> hp_detect_burst(const std::vector<const uint16_t*>& raws, int W, int H, int stride,
                                      const std::vector<std::array<float, 4>>& blacks, const float gains[4], int white,
                                      int shot_mode, float t_lo_b, float t_hi_b_per_frame) {
    const size_t n = raws.size();
    std::vector<uint16_t> sum((size_t)W * H, 0);
    for (size_t i = 0; i < n; ++i)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                sum[(size_t)y * W + x] = (uint16_t)(sum[(size_t)y * W + x] + raws[i][(size_t)y * stride + x]);
    float bs[4] = {0, 0, 0, 0}, gs[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 4; ++c) { bs[c] = blacks[i][c] + bs[c]; gs[c] = gains[c] + gs[c]; }
    const float fn = (float)(uint64_t)n;
    float gm[4];
    for (int c = 0; c < 4; ++c) gm[c] = gs[c] / fn;
    const float t_hi = fn * t_hi_b_per_frame;
    const int kth = shot_mode == 2 ? 3 : 2;
    HotPixelQ q = hp_params(bs, gm, (int)n * white, t_lo_b, t_hi, kth);
    return hp_detect(sum.data(), W, H, W, q);
}

std::vector<HotPixel> hp_merge(const std::vector<HotPixel>& base, const std::vector<HotPixel>& burst) {
    std::vector<HotPixel> m = base;
    m.insert(m.end(), burst.begin(), burst.end());
    std::sort(m.begin(), m.end(), [](const HotPixel& a, const HotPixel& b) { return a.y != b.y ? a.y < b.y : a.x < b.x; });
    m.erase(std::unique(m.begin(), m.end(), [](const HotPixel& a, const HotPixel& b) { return a.x == b.x && a.y == b.y; }),
            m.end());
    return m;
}

}  // namespace n84
