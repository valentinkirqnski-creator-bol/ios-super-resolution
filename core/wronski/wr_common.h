// Shared types of the Wronski et al. port (Downloads/wronskietal: "Handheld Multi-Frame
// Super-Resolution", IPOL 460 implementation, Halide alignment + Slang shaders + Python).
// Everything under core/wronski/ is a port of that code only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

namespace wr {

// Row-major single-channel float image (Halide buffers are x-fastest, same layout).
struct Plane {
    int w = 0, h = 0;
    std::vector<float> d;
    Plane() = default;
    Plane(int w_, int h_, float v = 0.f) : w(w_), h(h_), d((size_t)w_ * h_, v) {}
    float& at(int x, int y) { return d[(size_t)y * w + x]; }
    float at(int x, int y) const { return d[(size_t)y * w + x]; }
    // Halide BoundaryConditions::repeat_edge
    float clamped(int x, int y) const {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return d[(size_t)y * w + x];
    }
};

// Halide::round: round half to even.
inline float round_even(float v) { return std::nearbyint(v); }

// Rows [0, n) split across hardware threads.
inline void parallel_for(int n, const std::function<void(int)>& body) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) body(i);
        return;
    }
    std::vector<std::thread> th;
    th.reserve(nt);
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for (int i = t; i < n; i += nt) body(i);
        });
    for (auto& x : th) x.join();
}

}  // namespace wr
