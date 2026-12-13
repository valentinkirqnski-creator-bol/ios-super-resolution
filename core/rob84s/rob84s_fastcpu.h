// rob84s_fastcpu.h - the SB84_FAST robustness passes on the CPU (rob84s_fastcpu.cpp; PC builds with -DROB84S_FAST_CPU,
// not an app source). Uniform structs are passed as raw pointers (the Sb84GuideP / Sb84BaseRefP / Sb84RejectP /
// Sb84DilateP layout of sb84_passes.h).
#pragma once
#include <cstdint>

namespace rob84s_fast {
void guide(const void *P, const uint8_t *alu, const uint16_t *raw, const float *lut, const float *tx, const float *ty,
           uint16_t *g, uint32_t *cov);
void baseref(const void *P, const uint8_t *alu, const uint16_t *guide0, const float *tx, const float *ty, uint16_t *out);
void reject(const void *P, const uint8_t *alu, const uint16_t *baseref, const uint16_t *alt, const uint16_t *flow,
            const uint8_t *unb, const float *lut, const float *tx, const float *ty, uint8_t *rej);
void dilate(const void *P, const uint8_t *alu, const uint8_t *rej, const float *tx, const float *ty, uint8_t *dil);
}  // namespace rob84s_fast
