// stress.cpp - GCam 6.3.017's alignment-corruption debug hook (CreateAlignTexture), exact. See stress.h.
// Bit-exactness: IEEE float, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#include "stress.h"

#include <cmath>
#include <cstring>

#include "stress_logf_hard.h"

// PC test hook: another double log (the platform's std::log by default)
#ifndef SB_STRESS_LOG
#define SB_STRESS_LOG(x) std::log(x)
#endif

namespace sabre63 {

static inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

float stress_logf(float s) {
    if (s == 1.0f) return 0.0f;   // log(1) = +0 exactly in every libm
    const double d = SB_STRESS_LOG((double)s);
    const float f = (float)d;
    // hard case: d within 2^-45 |d| of a float rounding midpoint -> the platform's last double bits could decide
    // the rounding; the table holds the ground truth's (UCRT) result for every such s (generated with margin 2^-44)
    if (d != 0.0 && std::isfinite(d)) {
        const uint32_t u = fbits(f);
        const float lo = bitsf(u - 1u), hi = bitsf(u + 1u);   // neighbours (f < 0, normal: magnitudes -1 / +1)
        const double m1 = ((double)f + (double)lo) * 0.5, m2 = ((double)f + (double)hi) * 0.5;   // exact
        const double tol = std::fabs(d) * 2.8421709430404007e-14;   // 2^-45
        if (std::fabs(d - m1) <= tol || std::fabs(d - m2) <= tol) {
            const uint32_t key = fbits(s);
            int a = 0, b = (int)(sizeof(kStressLogfHard) / sizeof(kStressLogfHard[0])) - 1;
            while (a <= b) {
                const int c = (a + b) / 2;
                if (kStressLogfHard[c][0] == key) return bitsf(kStressLogfHard[c][1]);
                if (kStressLogfHard[c][0] < key) a = c + 1;
                else b = c - 1;
            }
        }
    }
    return f;
}

static inline uint64_t minstd_next(StressRng &r) {
    r.x = (r.x * 48271ull) % 2147483647ull;
    return r.x;
}
static inline float unit(uint64_t x) { return (float)(x - 1ull) * 4.656612873077393e-10f; }   // 2^-31 (0x30000000)

float stress_normal(StressRng &r) {
    if (r.hot) {
        r.hot = false;
        return r.cached;
    }
    float a, b, s;
    for (;;) {
        a = unit(minstd_next(r));
        a = a + a;
        a = a + -1.0f;
        b = unit(minstd_next(r));
        b = b + b;
        b = b + -1.0f;
        const float aa = a * a, bb = b * b;
        s = aa + bb;
        if (s > 1.0f || s == 0.0f) continue;
        break;
    }
    const float l = stress_logf(s) * -2.0f;
    const float q = l / s;
    const float f = std::sqrt(q);
    r.cached = b * f;
    r.hot = true;
    return a * f;
}

void stress_corrupt(gcam63::Flow &fl, float p, float sigma, StressRng &r) {
    if (!(sigma > 0.0f) && !(p > 0.0f)) return;   // GCam: hook off unless p > 0 or sigma > 0
    gcam63::TileField &F = fl.field;
    const int W = F.w, H = F.h;
    for (int ty = 0; ty < H; ++ty)
        for (int tx = 0; tx < W; ++tx) {
            float &dx = F.p[0][(size_t)ty * W + tx];
            float &dy = F.p[1][(size_t)ty * W + tx];
            const float u = unit(minstd_next(r)) * 1.0f + 0.0f;
            if (u < p) {
                float n = stress_normal(r) * 1.0f + 0.0f;
                dx = n * 64.0f + dx;
                n = stress_normal(r) * 1.0f + 0.0f;
                dy = n * 64.0f + dy;
            }
            float n = stress_normal(r) * 1.0f + 0.0f;
            dx = sigma * n + dx;
            n = stress_normal(r) * 1.0f + 0.0f;
            dy = sigma * n + dy;
        }
}

}  // namespace sabre63
