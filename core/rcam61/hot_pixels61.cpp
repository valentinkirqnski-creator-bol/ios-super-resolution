// hot_pixels61.cpp - see hot_pixels61.h
#include "hot_pixels61.h"

#include <algorithm>
#include <cmath>

#include "mfm/cpu/par61.h"

namespace hhsr {
namespace {

inline float median4(float a, float b, float c, float d) {
    return 0.5f * (std::max(std::min(a, b), std::min(c, d)) + std::min(std::max(a, b), std::max(c, d)));
}
inline float median8(float* v) {
    std::nth_element(v, v + 4, v + 8);
    const float hi = v[4];
    return 0.5f * (hi + *std::max_element(v, v + 4));
}

}  // namespace

std::vector<uint32_t> find_hot_pixels(const HotPixelInput& in) {
    const int n = (int)in.frames.size(), w = in.w, h = in.h;
    std::vector<uint32_t> out;
    if (n < 4 || w < 16 || h < 16 || !(in.noise_s > 0.0)) return out;
    const float range = (float)in.white - 0.25f * (in.black[0] + in.black[1] + in.black[2] + in.black[3]);
    if (!(range > 1.0f)) return out;
    const float inv = 1.0f / (range * (float)n);
    constexpr int kRow = 64;
    const int parts = (h + kRow - 1) / kRow;
    std::vector<std::vector<uint32_t>> found((size_t)parts);
    par61::rows(parts, 1, [&](int a, int b) {
        for (int part = a; part < b; ++part) {
            const int y0 = part * kRow, y1 = std::min(h, y0 + kRow), r0 = std::max(0, y0 - 3), r1 = std::min(h, y1 + 3);
            // the mean frame of these rows, black 0, white 1
            std::vector<float> m((size_t)(r1 - r0) * w, 0.0f);
            for (const uint16_t* f : in.frames)
                for (int y = r0; y < r1; ++y) {
                    const uint16_t* s = f + (size_t)y * w;
                    float* d = &m[(size_t)(y - r0) * w];
                    for (int x = 0; x < w; ++x) d[x] += (float)s[x];
                }
            for (int y = r0; y < r1; ++y) {
                float* d = &m[(size_t)(y - r0) * w];
                const float k0 = in.black[(y & 1) * 2] * (float)n, k1 = in.black[(y & 1) * 2 + 1] * (float)n;
                for (int x = 0; x < w; ++x) d[x] = (d[x] - ((x & 1) ? k1 : k0)) * inv;
            }
            for (int y = std::max(y0, 3); y < std::min(y1, h - 3); ++y) {
                const float* c = &m[(size_t)(y - r0) * w];
                for (int x = 3; x < w - 3; ++x) {
                    const float v = c[x];
                    const float quick = std::max(std::max(c[x - 2], c[x + 2]), std::max(c[x - 2 * w], c[x + 2 * w]));
                    if (!(v > 1.25f * quick)) continue;
                    float r[8] = {c[x - 2 * w - 2], c[x - 2 * w], c[x - 2 * w + 2], c[x - 2], c[x + 2], c[x + 2 * w - 2], c[x + 2 * w], c[x + 2 * w + 2]};
                    const float base = std::max(0.0f, median8(r)), e = v - base;
                    const float sigma = (float)std::sqrt((in.noise_s * base + in.noise_o) * 1.2 / n);
                    if (!(e > 6.0f * sigma) || !(e > 0.5f * base)) continue;
                    // the pixels beside it: a light reaches them as well
                    const float ge = e * in.gain[in.cfa[(y & 1) * 2 + (x & 1)]];
                    float beside = 0.0f;
                    for (int j = -1; j <= 1; ++j)
                        for (int i = -1; i <= 1; ++i) {
                            if ((i == 0) == (j == 0) && !(i && j)) continue;
                            const float* q = c + x + i + (ptrdiff_t)j * w;
                            const float o = median4(q[2 * (i ? i : 1)], q[(ptrdiff_t)2 * w * (j ? j : 1)], q[-2 * (i ? i : 1)], q[-(ptrdiff_t)2 * w * (j ? j : 1)]);
                            beside += (q[0] - o) * in.gain[in.cfa[((y + j) & 1) * 2 + ((x + i) & 1)]] * (i && j ? 0.5f : 1.0f);
                        }
                    beside /= 6.0f;   // 4 beside, 4 corners at half weight
                    const float slack = 2.0f * sigma * in.gain[in.cfa[(y & 1) * 2 + (x & 1)]] / std::sqrt(4.0f);
                    if (beside > 0.10f * ge + slack) continue;
                    // in nearly every frame
                    int votes = 0;
                    const float need = 0.3f * e * range;
                    for (const uint16_t* f : in.frames) {
                        const uint16_t* p = f + (size_t)y * w + x;
                        votes += (float)p[0] - median4(p[-2], p[2], p[-2 * (ptrdiff_t)w], p[2 * (ptrdiff_t)w]) > need;
                    }
                    if (votes * 10 >= n * 8) found[(size_t)part].push_back((uint32_t)((size_t)y * w + x));
                }
            }
        }
    });
    for (const auto& f : found) out.insert(out.end(), f.begin(), f.end());
    return out;
}

void remove_hot_pixels(uint16_t* raw, int w, int h, const std::vector<uint32_t>& list) {
    for (uint32_t i : list) {
        const int x = (int)(i % (uint32_t)w), y = (int)(i / (uint32_t)w);
        if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) continue;
        uint16_t* p = raw + i;
        const int a = p[-2], b = p[2], c = p[-2 * (ptrdiff_t)w], d = p[2 * (ptrdiff_t)w];
        p[0] = (uint16_t)((std::max(std::min(a, b), std::min(c, d)) + std::min(std::max(a, b), std::max(c, d)) + 1) >> 1);
    }
}

}  // namespace hhsr
