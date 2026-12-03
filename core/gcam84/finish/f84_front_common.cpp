#include "f84_front_common.h"

namespace f84 {
namespace fr {

// Halide's fast_log polynomial (public Halide runtime constants), evaluated as the strict-float pipelines of
// 8.4 do: separate multiplies and adds (no fusion), odd/even halves summed as ex*ln2 + (even + odd).
float halide_fast_log(float x) {
    const float xm = (x > 0.0f) ? x : 1.0f;
    const uint32_t b = f2bits(xm);
    const uint32_t m = b & 0x807fffffu;
    const int32_t e7 = 0x7f - ((int32_t)m >> 22);
    const uint32_t rb = (m & ~(0x7fu << 23)) | (((uint32_t)e7 & 0x7f) << 23);
    const float r = bits2f(rb) + -1.0f;
    const float r2 = r * r;
    float o = r2 * bits2f(0x3d5162f5);
    o = o + bits2f(0x3e19502f);
    o = r2 * o;
    o = o + bits2f(0x3e4c9a1f);
    o = r2 * o;
    o = o + bits2f(0x3eaaaacd);
    o = r2 * o;
    o = o + 1.0f;
    const float odd = r * o;
    float e = r2 * bits2f(0xbdf18a20);
    e = e + bits2f(0xbe2caabc);
    e = r2 * e;
    e = e + bits2f(0xbe7fe8f6);
    e = r2 * e;
    e = e + bits2f(0xbf000012);
    e = r2 * e;
    const int32_t ex = ((int32_t)b >> 23) - e7;
    const float t = (float)ex * bits2f(0x3f317218);
    float res = t + (e + odd);
    if (x < 0.0f) return std::nanf("");
    if (x <= 0.0f) return -INFINITY;
    return res;
}

}  // namespace fr
}  // namespace f84
