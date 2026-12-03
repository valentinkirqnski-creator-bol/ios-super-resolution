// COPIED from C:/Users/valen/gcam84_repro/sabre/src/stress84.cpp (the reference program sabre84, our own clean-room C++,
// 2026-12-03) unchanged, for the app (Config::gcam84_stress -> EngineOptions::flow_hook in sabre84_app.cpp).
// stress84.cpp - GCam 8.4.167's alignment-corruption debug hook (ConvertAlignment), exact. See stress84.h.
// Bit-exactness: IEEE float, no contraction of a*b+c (PC: -ffp-contract=off; Apple clang: these pragmas).
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#include "stress84.h"

#include <cmath>
#include <cstring>
#include <memory>

#include "stress84_logf_hard.h"

// PC test hook: another double log (the platform's std::log by default)
#ifndef SB84_STRESS_LOG
#define SB84_STRESS_LOG(x) std::log(x)
#endif

namespace gcam84 {

namespace {
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint64_t minstd_next(Stress84Rng &r) {
    r.x = (r.x * 48271ull) % 2147483647ull;
    return r.x;
}
inline float unit(uint64_t x) { return (float)(x - 1ull) * 4.656612873077393e-10f; }   // 2^-31 (0x30000000)
}  // namespace

float stress84_logf(float s) {
    if (s == 1.0f) return 0.0f;   // log(1) = +0 in every libm
    const double d = SB84_STRESS_LOG((double)s);
    const float f = (float)d;
    // hard case: d within 2^-45 |d| of a float rounding midpoint -> the last bits of the platform's double log could
    // decide the rounding; the table holds the ground truth's (UCRT) result for every such s (margin 2^-44)
    if (d != 0.0 && std::isfinite(d)) {
        const uint32_t u = fbits(f);
        const float lo = bitsf(u - 1u), hi = bitsf(u + 1u);   // neighbours (f < 0, normal)
        const double m1 = ((double)f + (double)lo) * 0.5, m2 = ((double)f + (double)hi) * 0.5;   // exact
        const double tol = std::fabs(d) * 2.8421709430404007e-14;   // 2^-45
        if (std::fabs(d - m1) <= tol || std::fabs(d - m2) <= tol) {
            const uint32_t key = fbits(s);
            int a = 0, b = (int)(sizeof(kStress84LogfHard) / sizeof(kStress84LogfHard[0])) - 1;
            while (a <= b) {
                const int c = (a + b) / 2;
                if (kStress84LogfHard[c][0] == key) return bitsf(kStress84LogfHard[c][1]);
                if (kStress84LogfHard[c][0] < key) a = c + 1;
                else b = c - 1;
            }
        }
    }
    return f;
}

float stress84_normal(Stress84Rng &r) {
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
    const float l = stress84_logf(s) * -2.0f;
    const float q = l / s;
    const float f = std::sqrt(q);
    r.cached = b * f;
    r.hot = true;
    return a * f;
}

bool stress84_enabled(float p, float sigma) {
    // first gate: p > 0 runs it, else sigma <= 0 skips it; second gate: (p <= 0 and sigma <= 0) skips it
    return (p > 0.0f || !(sigma <= 0.0f)) && !(p <= 0.0f && sigma <= 0.0f);
}

void stress84_corrupt(Flow &fl, float p, float sigma, Stress84Rng &r) {
    if (!stress84_enabled(p, sigma)) return;
    TileField &F = fl.field;
    const int W = F.w, H = F.h;
    for (int ty = 0; ty < H; ++ty)
        for (int tx = 0; tx < W; ++tx) {
            float &dx = F.p[0][(size_t)ty * W + tx];
            float &dy = F.p[1][(size_t)ty * W + tx];
            const float u = unit(minstd_next(r)) + 0.0f;
            if (u < p) {
                float n = stress84_normal(r) + 0.0f;
                dx = dx + n * 64.0f;
                n = stress84_normal(r) + 0.0f;
                dy = dy + n * 64.0f;
            }
            float n = stress84_normal(r) + 0.0f;
            dx = dx + n * sigma;
            n = stress84_normal(r) + 0.0f;
            dy = dy + n * sigma;
        }
}

void stress84_skip(int w, int h, float p, float sigma, Stress84Rng &r) {
    if (!stress84_enabled(p, sigma)) return;
    for (long long i = 0, n = (long long)w * h; i < n; ++i) {
        const float u = unit(minstd_next(r)) + 0.0f;
        if (u < p) {
            stress84_normal(r);
            stress84_normal(r);
        }
        stress84_normal(r);
        stress84_normal(r);
    }
}

void Stress84Hook::operator()(int k, Flow &f) {
    if (k < 1) return;   // the base frame has no ConvertAlignment call
    Stress84Rng r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (start_.empty()) start_.assign(2, Stress84Rng());   // [0] unused, [1] = the fresh state
        while ((int)start_.size() <= k) {
            Stress84Rng t = start_.back();
            stress84_skip(f.field.w, f.field.h, p_, sigma_, t);
            start_.push_back(t);
        }
        r = start_[(size_t)k];
    }
    stress84_corrupt(f, p_, sigma_, r);
}

bool Stress84Hook::entry_state(int k, Stress84Rng &r) {
    std::lock_guard<std::mutex> lk(mu_);
    if (k < 1 || k >= (int)start_.size()) return false;
    r = start_[(size_t)k];
    return true;
}

std::function<void(int, Flow &)> make_stress84_hook(float p, float sigma) {
    if (!stress84_enabled(p, sigma)) return {};
    auto h = std::make_shared<Stress84Hook>(p, sigma);
    return [h](int k, Flow &f) { (*h)(k, f); };
}

}  // namespace gcam84
