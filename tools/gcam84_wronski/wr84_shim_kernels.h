// wr84_shim_kernels.h - row entry points of the Wronski Metal kernels compiled as C++ (wr84_shim_kernels.cpp).
#pragma once
#include <cstddef>
#include <cstdint>

namespace wr84shim {
void cov_row(const void *p, size_t n, const uint16_t *raw, float *cov, int y);
void comp_row(const void *p, size_t n, const uint8_t *alu, const uint16_t *raw, const float *cov, const uint16_t *flow,
              const uint8_t *dil, const float *tox, const float *toy, float *nd, int y);
void ref_row(const void *p, size_t n, const uint16_t *raw, const float *cov, float *nd, int y);
void norm_row(const void *p, size_t n, const uint8_t *alu, const uint8_t *accum, const float *tox, const float *toy, const float *nd,
              uint16_t *out, int y);
}  // namespace wr84shim
