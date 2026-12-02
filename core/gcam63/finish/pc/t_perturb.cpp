// gf63_util.h compiled as on Metal (through the shim) with the hardware division / sqrt results perturbed by up to
// +-2 ulps: exercises the correctly-rounded fix-ups of gf_div / gf_sqrt (t_units.cpp checks them against IEEE).
#include "msl_shim/gf63_msl_shim.h"
#define GF63_TEST_PERTURB 1
#define __METAL_VERSION__ 230
#include "gf63_util.h"
#undef __METAL_VERSION__

static thread_local uint32_t s_rng = 12345u;
long long g_perturbed = 0;

float gf63_test_perturb(float v) {
    if (!gf_isfinite_bits(v) || v == 0.0f) return v;
    s_rng = s_rng * 1664525u + 1013904223u;
    const uint32_t r = (s_rng >> 16) % 5u;   // 0, +-1, +-2 ulps
    if (r == 0) return v;
    float w = r & 1u ? gf_next_up(v) : gf_next_down(v);
    if (r >= 3u && gf_isfinite_bits(w) && w != 0.0f) w = r & 1u ? gf_next_up(w) : gf_next_down(w);
    return w;
}
float t_metal_div(float a, float b) { return gf_div(a, b); }
float t_metal_sqrt(float x) { return gf_sqrt(x); }
float t_metal_frecpe(float x) { return gf_frecpe(x); }
