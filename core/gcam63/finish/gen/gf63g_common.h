// GCam 6.3.017 finishing port: helpers shared by the parameter generators (gen/gf63g_*), namespace gf63g.
// Subset of gcam63_finish_repro/src/gf_common.h (the parts the pg_* generators use). AArch64 scalar FP semantics.
// Library access: Lib holds the md5-checked libgcam_jni.so image (loaded by gf63_lib_load_image for the duration of
// one parameter generation); at(vaddr) == file offset for every address the generators read.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gf63g {

inline float bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// AArch64 fcvtzs (float -> int32, round toward zero, saturating, NaN -> 0)
inline int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
// AArch64 fmin / fmax (NaN-propagating; -0 < +0)
inline float a_fmin(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float a_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
inline float fma_(float a, float b, float c) { return std::fmaf(a, b, c); }  // a*b+c, one rounding

struct Lib {
    std::vector<uint8_t> bytes;
    const uint8_t* at(uint64_t vaddr) const { return bytes.data() + vaddr; }
};

}  // namespace gf63g
