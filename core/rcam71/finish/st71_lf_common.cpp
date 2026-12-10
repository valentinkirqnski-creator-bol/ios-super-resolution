#include "st71_lf_common.h"
#include <cstdio>

namespace f71lf {

float halide_fast_log(float x) {
    float xm = (x > 0.0f) ? x : 1.0f;
    uint32_t b = f2bits(xm);
    uint32_t m = b & 0x807fffffu;
    int32_t e7 = 0x7f - ((int32_t)m >> 22);
    uint32_t rb = (m & ~(0x7fu << 23)) | (((uint32_t)e7 & 0x7f) << 23);
    float r = bits2f(rb) + -1.0f;
    float r2 = r * r;
    float a = fma_(r2, bits2f(0x3d5162f5), bits2f(0x3e19502f));
    a = fma_(r2, a, bits2f(0x3e4c9a1f));
    a = fma_(r2, a, bits2f(0x3eaaaacd));
    a = r2 * a;
    float res = fma_(a, r, r);
    float c = fma_(-r2, bits2f(0x3df18a20), bits2f(0xbe2caabc));   // fmsub
    c = fma_(r2, c, bits2f(0xbe7fe8f6));
    c = fma_(r2, c, bits2f(0xbf000012));
    res = fma_(r2, c, res);
    int32_t ex = ((int32_t)b >> 23) - e7;
    res = fma_((float)ex, bits2f(0x3f317218), res);
    if (x < 0.0f) return std::nanf("");
    if (x <= 0.0f) return -INFINITY;
    return res;
}


}  // namespace f71lf
