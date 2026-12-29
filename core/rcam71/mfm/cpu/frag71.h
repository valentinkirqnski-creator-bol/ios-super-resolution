// frag71.h - the texture coordinate of an output pixel as the reference's GPU interpolates it, and its zoomed version.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace rcam71m {

inline float rtz_f(double d) {   // double -> float, toward zero
    float f = (float)d;
    if (std::fabs((double)f) > std::fabs(d)) f = std::nextafter(f, 0.0f);
    return f;
}
// per 2x2 quad, truncating fp32
inline float frag_tc(int x, int n) {
    const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
    float i = rtz_f(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz_f((double)i + a);
    return i * 2.0f;
}
// m (tc - 0.5) + t + 0.5: the 2x grid's merge coordinate (output tile t of the picture)
inline float zoom_tc(float tc, float m, float t) {
    const float a = tc - 0.5f;
    const float b = m * a;
    const float c = b + t;
    return c + 0.5f;
}

}  // namespace rcam71m
