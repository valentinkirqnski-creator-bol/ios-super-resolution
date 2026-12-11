// shim71_kernels.h - row entry points of Mfm71Kernels.metal compiled as C++ (shim71_kernels.cpp). p0 / n: the kernel's
// parameter struct (sb71_passes.h) as bytes and its size. (No sb71_passes.h here: the kernel TU compiles it inside
// its own namespace.)
#pragma once
#include <cstddef>
#include <cstdint>

namespace shim71 {
void guide_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const float *lut, const float *tcx,
               const float *tcy, uint16_t *guide, uint32_t *cov, int y);
void baseref_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *guide0, const float *tcx, const float *tcy,
                 uint16_t *out, int y);
void reject_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *baseref, const uint16_t *alt, const uint16_t *flow,
                const uint8_t *unb, const float *lut, const float *tcx, const float *tcy, uint8_t *rej, int y);
void dilate_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *rej, const float *tcx, const float *tcy, uint8_t *dil,
                int y);
void accum_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *dil, const float *tcx, const float *tcy,
               uint8_t *accum, int y);
void merge_row(const void *p0, size_t n, const uint8_t *alu, const uint16_t *raw, const uint32_t *cov, const uint8_t *dil,
               const uint16_t *flow, const float *tcx, const float *tcy, uint16_t *acc, int y);
void norm_row(const void *p0, size_t n, const uint8_t *alu, const uint8_t *accum, const float *tcx, const float *tcy,
              const uint16_t *acc, uint16_t *out, int y);
}  // namespace shim71
