// CPU run of core/rcam71/mfm/gpu/Mfm71Kernels.metal through the 8.4 msl_shim -- the PC mirror of the 7.1 Metal path.
// The .metal file (and with it the METAL branch of sb84_*.h and sb71_passes.h) is compiled inside namespace shimk71, so
// its inline functions never mix with the C++-branch copies other TUs compile. `double` is poisoned while it is
// included (Metal has no double). Each entry point runs one kernel over one grid row (shim71_device.cpp spreads the
// rows over threads). Parameters arrive as bytes (the C++-branch struct, same layout; the size is checked).
#include <cstdint>
#include <cstdlib>

#include "../rcam84_mfm/msl_shim/metal_stdlib"

#define SB84_SHIM 1
#define __METAL_VERSION__ 240
#define double sb84_double_is_not_metal
namespace shimk71 {
#include "../../core/rcam71/mfm/gpu/Mfm71Kernels.metal"
}
#undef double
#undef __METAL_VERSION__

#include "shim71_kernels.h"

namespace shim71 {

template <class D> static D cvt(const void *s, size_t n) {
    if (n != sizeof(D)) std::abort();
    D d;
    std::memcpy(&d, s, sizeof d);
    return d;
}

void guide_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const float *lut, const float *tcx,
               const float *tcy, uint16_t *guide, uint32_t *cov, int y) {
    const shimk71::Sb71GuideP p = cvt<shimk71::Sb71GuideP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk71::sb71_k_guide(p, alu, raw, lut, tcx, tcy, guide, cov, metal::uint2(x, y));
}
void baseref_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *guide0, const float *tcx, const float *tcy,
                 uint16_t *out, int y) {
    const shimk71::Sb71BaseRefP p = cvt<shimk71::Sb71BaseRefP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk71::sb71_k_baseref(p, alu, guide0, tcx, tcy, out, metal::uint2(x, y));
}
void reject_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *baseref, const uint16_t *alt, const uint16_t *flow,
                const uint8_t *unb, const float *lut, const float *tcx, const float *tcy, uint8_t *rej, int y) {
    const shimk71::Sb71RejectP p = cvt<shimk71::Sb71RejectP>(p0, n);
    for (int x = 0; x < p.GW; ++x)
        shimk71::sb71_k_reject(p, alu, baseref, alt, flow, unb, lut, tcx, tcy, rej, metal::uint2(x, y));
}
void dilate_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *rej, const float *tcx, const float *tcy, uint8_t *dil,
                int y) {
    const shimk71::Sb71DilateP p = cvt<shimk71::Sb71DilateP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk71::sb71_k_dilate(p, alu, rej, tcx, tcy, dil, metal::uint2(x, y));
}
void accum_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *dil, const float *tcx, const float *tcy,
               uint8_t *accum, int y) {
    const shimk71::Sb71AccumP p = cvt<shimk71::Sb71AccumP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk71::sb71_k_accum(p, alu, dil, tcx, tcy, accum, metal::uint2(x, y));
}
void merge_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const uint32_t *cov, const uint8_t *dil,
               const uint16_t *flow, const float *tcx, const float *tcy, uint16_t *acc, int y) {
    const shimk71::Sb71MergeP p = cvt<shimk71::Sb71MergeP>(p0, n);
    for (int x = 0; x < p.OW; ++x) shimk71::sb71_k_merge(p, alu, raw, cov, dil, flow, tcx, tcy, acc, metal::uint2(x, y));
}
void norm_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *accum, const float *tcx, const float *tcy,
              const uint16_t *acc, uint16_t *out, int y) {
    const shimk71::Sb71NormP p = cvt<shimk71::Sb71NormP>(p0, n);
    for (int x = 0; x < p.W; ++x) shimk71::sb71_k_norm(p, alu, accum, tcx, tcy, acc, out, metal::uint2(x, y));
}

}  // namespace shim71
