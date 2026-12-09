// rob63s_fastcpu.cpp - the SB_FAST variant of the GCam 6.3 robustness passes (sb_gpu_model.h SB_FAST: native math,
// float filtering, no ALU tables) on the CPU, row-parallel. It is the CPU twin of the fast Metal kernels
// (sabre63::make_metal_device(why, true)), used on the PC to check the fast path against the exact one; the app
// runs the Metal kernels. The pass code is sb_passes.h itself, compiled here in its own namespace with SB_FAST, so
// the exact (rob63s.cpp) and fast versions of the inline functions never meet in one translation unit.
#include "rob63s_fastcpu.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../parallel.h"

namespace rob63s_fast {
#define SB_FAST 1
#include "../gcam63/sabre/gpu/sb_passes.h"
#undef SB_FAST

void guide(const void *P_, const uint8_t *alu, const uint16_t *raw, const float *lut, const float *tx, const float *ty,
           uint16_t *g, uint32_t *cov) {
    SbGuideP p;
    std::memcpy(&p, P_, sizeof p);
    hhsr::parallel_rows(p.GH, 0, [&](int y) {
        for (int x = 0; x < p.GW; ++x) {
            sb_u32 g4[4], cc = 0;
            sb_guide_pixel(alu, p, raw, lut, tx[x], ty[y], g4, cc);
            const size_t i = (size_t)y * p.GW + x;
            for (int c = 0; c < 4; ++c) g[i * 4 + c] = (uint16_t)g4[c];
            cov[i] = cc;
        }
    });
}
void baseref(const void *P_, const uint8_t *alu, const uint16_t *guide0, const float *tx, const float *ty,
             uint16_t *out) {
    SbBaseRefP p;
    std::memcpy(&p, P_, sizeof p);
    hhsr::parallel_rows(p.GH, 0, [&](int y) {
        for (int x = 0; x < p.GW; ++x) {
            sb_u32 o4[4];
            sb_baseref_pixel(alu, p, guide0, tx[x], ty[y], o4);
            const size_t i = (size_t)y * p.GW + x;
            for (int c = 0; c < 4; ++c) out[i * 4 + c] = (uint16_t)o4[c];
        }
    });
}
void reject(const void *P_, const uint8_t *alu, const uint16_t *baseref, const uint16_t *alt, const uint16_t *flow,
            const uint8_t *unb, const float *lut, const float *tx, const float *ty, uint8_t *rej) {
    SbRejectP p;
    std::memcpy(&p, P_, sizeof p);
    hhsr::parallel_rows(p.GH, 0, [&](int y) {
        for (int x = 0; x < p.GW; ++x)
            rej[(size_t)y * p.GW + x] = (uint8_t)sb_reject_pixel(alu, p, baseref, alt, flow, unb, lut, tx[x], ty[y]);
    });
}
void dilate(const void *P_, const uint8_t *alu, const uint8_t *rej, const float *tx, const float *ty, uint8_t *dil) {
    SbDilateP p;
    std::memcpy(&p, P_, sizeof p);
    hhsr::parallel_rows(p.GH, 0, [&](int y) {
        for (int x = 0; x < p.GW; ++x) dil[(size_t)y * p.GW + x] = (uint8_t)sb_dilate_pixel(alu, p, rej, tx[x], ty[y]);
    });
}

}  // namespace rob63s_fast
