// CPU run of core/gcam84/wronski/Wronski84Kernels.metal through msl_shim -- the PC mirror of the Wronski Metal path. The
// .metal file (and with it the METAL branch of wr84_shared.h / sb84_*.h) is compiled inside namespace shimw, so its
// inline functions never mix with the C++-branch copies other TUs compile (and #pragma once cannot hide them: nothing
// else in this TU includes those headers). `double` is poisoned while it is included (Metal has no double). Each entry
// runs one kernel over one grid row; parameters arrive as bytes (the C++-branch struct, same layout; size checked).
#include <cstdint>
#include <cstdlib>

#include "msl_shim/metal_stdlib"

#define SB84_SHIM 1
#define __METAL_VERSION__ 240
#define double wr84_double_is_not_metal
namespace shimw {
#include "../../core/gcam84/wronski/Wronski84Kernels.metal"
}
#undef double
#undef __METAL_VERSION__

#include "wr84_shim_kernels.h"

namespace wr84shim {

template <class D> static D cvt(const void *s, size_t n) {
    if (n != sizeof(D)) std::abort();
    D d;
    std::memcpy(&d, s, sizeof d);
    return d;
}

void cov_row(const void *p0, size_t n, const uint16_t *raw, float *cov, int y) {
    const shimw::Wr84CovP p = cvt<shimw::Wr84CovP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimw::wr84_k_cov(p, raw, cov, metal::uint2((unsigned)x, (unsigned)y));
}
void comp_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const float *cov, const uint16_t *flow,
              const uint8_t *dil, const float *tox, const float *toy, float *nd, int y) {
    const shimw::Wr84MergeP p = cvt<shimw::Wr84MergeP>(p0, n);
    for (int x = 0; x < p.OW; ++x)
        shimw::wr84_k_comp(p, alu, raw, cov, flow, dil, tox, toy, nd, metal::uint2((unsigned)x, (unsigned)y));
}
void ref_row(const void *p0, size_t n, const uint16_t *raw, const float *cov, float *nd, int y) {
    const shimw::Wr84MergeP p = cvt<shimw::Wr84MergeP>(p0, n);
    for (int x = 0; x < p.OW; ++x) shimw::wr84_k_ref(p, raw, cov, nd, metal::uint2((unsigned)x, (unsigned)y));
}
void norm_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *accum, const float *tox, const float *toy, const float *nd,
              uint16_t *out, int y) {
    const shimw::Wr84NormP p = cvt<shimw::Wr84NormP>(p0, n);
    for (int x = 0; x < p.OW; ++x) shimw::wr84_k_norm(p, alu, accum, tox, toy, nd, out, metal::uint2((unsigned)x, (unsigned)y));
}

}  // namespace wr84shim
