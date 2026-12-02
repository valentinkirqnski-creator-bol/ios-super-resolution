// Minimal functional stand-in for <metal_stdlib>, used only to compile core/gcam63/finish/gf63_kernels.metal as
// C++ and RUN its kernels on the CPU (gf63_cpu.cpp): the PC mirror and the app's CPU fallback. Only what the
// finishing kernels use: address-space keywords (dropped), scalar types, uint2, as_type and IEEE scalar math.
// fma must be a true fused multiply-add (hardware FMA with -mfma on x86 / always on arm64, else libm fmaf).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#define GF63_SHIM 1
#define kernel
#define device
#define constant const
#define thread

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
struct uint2 {
    uint x, y;
};

namespace gf63_msl {
template <class T, class U>
inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "as_type size");
    T t;
    std::memcpy(&t, &u, sizeof t);
    return t;
}
inline float fma(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float rint(float x) { return std::nearbyintf(x); }   // round half to even (default rounding mode)
inline float floor(float x) { return std::floor(x); }
inline float ceil(float x) { return std::ceil(x); }
inline float round(float x) { return std::round(x); }      // half away from zero
inline bool isnan(float x) { return std::isnan(x); }
inline float fabs(float x) { return std::fabs(x); }
inline float sqrt(float x) { return std::sqrt(x); }
}  // namespace gf63_msl
