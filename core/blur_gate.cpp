// blur_gate.cpp - see blur_gate.h.
#include "blur_gate.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "parallel.h"

namespace hhsr {

FrameSharpness measure_frame_sharpness(const Image& raw, const Config& cfg, float gain) {
    FrameSharpness r;
    if (raw.c != 1 || raw.h < 16 || raw.w < 16 || raw.data.size() < (size_t)raw.h * (size_t)raw.w || !cfg.bayer_mode)
        return r;
    const int H = raw.h, W = raw.w;
    // central window: the middle half in each direction (even-aligned)
    const int x0 = (W / 4) & ~1, x1 = (3 * W / 4) & ~1;
    const int y0 = (H / 4) & ~1, y1 = (3 * H / 4) & ~1;
    // green sites: (row parity, column parity) of the two greens of the 2x2 pattern
    int gpar_col[2] = {-1, -1};   // per row parity, the column parity of its green
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            if (cfg.cfa.p[i][j] == 1) gpar_col[i] = j;
    if (gpar_col[0] < 0 || gpar_col[1] < 0 || gpar_col[0] == gpar_col[1]) return r;   // not a Bayer layout
    const float g = (std::isfinite(gain) && gain > 0.f) ? gain : 1.f;
    // greens are pre-white-balanced to wb[G] / wb[G] = 1: sensor saturation is 1 (x the exposure gain, capped at 1)
    const float clip = 0.95f * std::min(1.f, g);
    // every other row pair (rows y, y+1 with y = y0, y0 + 4, ...): plenty of samples, half the reads
    const int nrows = std::max(0, (y1 - 1 - y0 + 3) / 4);
    std::vector<double> ssq((size_t)nrows, 0.0), slev((size_t)nrows, 0.0);
    std::vector<long long> cnt((size_t)nrows, 0);
    parallel_rows(nrows, cfg.num_threads, [&](int k) {
        const int y = y0 + 4 * k;
        if (y + 1 >= H) return;
        const float* p0 = &raw.data[(size_t)y * W];
        const float* p1 = &raw.data[(size_t)(y + 1) * W];
        int xs = x0 + ((gpar_col[y & 1] - x0) & 1);   // first green column of row y at or after x0
        if (xs < 1) xs += 2;
        double s = 0.0, l = 0.0;
        long long n = 0;
        for (int x = xs; x + 1 < x1; x += 2) {
            const float a = p0[x], bl = p1[x - 1], br = p1[x + 1];   // g0 and its two diagonal greens below
            if (std::max(a, std::max(bl, br)) >= clip) continue;
            const double d1 = (double)bl - a, d2 = (double)br - a;
            s += d1 * d1 + d2 * d2;
            l += ((double)a + bl + br) / 3.0;
            ++n;
        }
        ssq[(size_t)k] = s;
        slev[(size_t)k] = l;
        cnt[(size_t)k] = n;
    });
    double s = 0.0, l = 0.0;
    long long n = 0;
    for (int k = 0; k < nrows; ++k) { s += ssq[(size_t)k]; l += slev[(size_t)k]; n += cnt[(size_t)k]; }
    if (n < 1000) return r;
    r.samples = n;
    r.grad = s / (double)n;
    r.mean = l / (double)n;
    // DNG noise profile (normalised): var(x) = alpha x + beta at sensor level x. The loader multiplied this frame by
    // the gain g, so at the frame's level v = g x: var(v) = g alpha v + g^2 beta. d = (difference of two samples):
    // E[d1^2 + d2^2] = 4 var for independent noise.
    const double alpha = std::max(0.0, (double)cfg.alpha_dng[1]), beta = std::max(0.0, (double)cfg.beta_dng[1]);
    const double var = (double)g * alpha * std::max(0.0, r.mean) + (double)g * g * beta;
    r.noise = 4.0 * var;
    r.score = std::max(0.0, r.grad - r.noise);
    r.ok = true;
    return r;
}

}  // namespace hhsr
