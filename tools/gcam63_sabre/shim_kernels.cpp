// CPU run of core/gcam63/sabre/gpu/Sabre63Kernels.metal through msl_shim -- the PC mirror of the Metal path.
// The .metal file (and with it the METAL branch of sb_base.h / sb_gpu_model.h / sb_passes.h) is compiled inside
// namespace shimk, so its inline functions never mix with the C++-branch copies the engine TU compiles.
// Each entry point runs one kernel over one grid row (shim_device.cpp spreads the rows over threads). Parameters
// arrive as bytes (the engine's C++-branch struct, same layout; the size is checked).
#include <cstdint>
#include <cstdlib>

#include "msl_shim/metal_stdlib"

#define SB_SHIM 1
#define __METAL_VERSION__ 240
namespace shimk {
#include "../../core/gcam63/sabre/gpu/Sabre63Kernels.metal"
}
#undef __METAL_VERSION__

#include "shim_kernels.h"

namespace shim {

template <class D> static D cvt(const void *s, size_t n) {
    if (n != sizeof(D)) std::abort();
    D d;
    std::memcpy(&d, s, sizeof d);
    return d;
}

void guide_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const float *lut, const float *tcx,
               const float *tcy, uint16_t *guide, uint32_t *cov, int y) {
    const shimk::SbGuideP p = cvt<shimk::SbGuideP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk::sb_k_guide(p, alu, raw, lut, tcx, tcy, guide, cov, metal::uint2(x, y));
}
void baseref_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *guide0, const float *tcx, const float *tcy,
                 uint16_t *out, int y) {
    const shimk::SbBaseRefP p = cvt<shimk::SbBaseRefP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk::sb_k_baseref(p, alu, guide0, tcx, tcy, out, metal::uint2(x, y));
}
void reject_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *baseref, const uint16_t *alt, const uint16_t *flow,
                const uint8_t *unb, const float *lut, const float *tcx, const float *tcy, uint8_t *rej, int y) {
    const shimk::SbRejectP p = cvt<shimk::SbRejectP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk::sb_k_reject(p, alu, baseref, alt, flow, unb, lut, tcx, tcy, rej, metal::uint2(x, y));
}
void dilate_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *rej, const float *tcx, const float *tcy, uint8_t *dil,
                int y) {
    const shimk::SbDilateP p = cvt<shimk::SbDilateP>(p0, n);
    for (int x = 0; x < p.GW; ++x) shimk::sb_k_dilate(p, alu, rej, tcx, tcy, dil, metal::uint2(x, y));
}
void accum_row(const void *p0, size_t n, int gw, const uint8_t *alu, const uint8_t *dil, uint8_t *accum, int y) {
    const shimk::SbAccumP p = cvt<shimk::SbAccumP>(p0, n);
    for (int x = 0; x < gw; ++x) shimk::sb_k_accum(p, alu, dil, accum, gw, metal::uint2(x, y));
}
void merge_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const uint32_t *cov, const uint8_t *dil,
               const uint16_t *flow, const float *tcx, const float *tcy, uint16_t *acc, int y) {
    const shimk::SbMergeP p = cvt<shimk::SbMergeP>(p0, n);
    for (int x = 0; x < p.OW; ++x) shimk::sb_k_merge(p, alu, raw, cov, dil, flow, tcx, tcy, acc, metal::uint2(x, y));
}
void norm_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *accum, const float *tcx, const float *tcy,
              const uint16_t *acc, uint16_t *out, int y) {
    const shimk::SbNormP p = cvt<shimk::SbNormP>(p0, n);
    for (int x = 0; x < p.OW; ++x) shimk::sb_k_norm(p, alu, accum, tcx, tcy, acc, out, metal::uint2(x, y));
}

}  // namespace shim
