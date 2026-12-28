// Low-frequency stages of RCam 7.1.015's ProcessRaw that are bit-identical to 6.3.017 (verified on the burst12
// trace: ApplyColorMatrix 0x1187608, Apply3DLut 0x1185a8c, Begin/ContinueExposureFusion 0x123ab24 / 0x12482f8,
// fusion Fuse / PartialFuse / Collapse 0x124611c / End 0x1251478).  Our own C++ (from the 6.3 replica).
// All buffers planar, Halide order.
#pragma once
#include <cstdint>

namespace f71lf {

void apply_color_matrix(const int16_t* in, int W, int H, const float* m, const int16_t* lo, const int16_t* hi,
                        int16_t* out);
void apply_lut3d(const int16_t* in, int W, int H, const int16_t* lut, int16_t* out);

void pyr_down(const int16_t* in, int W, int H, int16_t* out, int OW, int OH);
void fusion_begin(const int16_t* rgb, int W, int H, const int16_t* tc, const int16_t* wc, int nexp, int lcf_on,
                  const uint8_t* lcf_map, int dhs_on, int16_t* lp_out, int16_t* g1_out, int GW, int GH);
void fusion_continue(const int16_t* g, int W, int H, int nexp, int lcf_on, const uint8_t* lcf_map, int dhs_on,
                     int16_t* lp_out, int16_t* g1_out, int GW, int GH);
void fusion_fuse(const int16_t* g, int W, int H, int nexp, int16_t* out);
void fusion_partial_fuse(const int16_t* g, int W, int H, int nexp, float amount, int16_t* out);
void fusion_collapse(const int16_t* coarse, int GW, int GH, const int16_t* l, int W, int H, int16_t* out);
void fusion_end(const int16_t* rgb, int W, int H, const int16_t* coarse, int GW, int GH, const int16_t* l0,
                const uint16_t* g2l, int16_t* out);
void fusion_run(const int16_t* rgb, int W, int H, const int16_t* tc, const int16_t* wc, int nexp, const uint16_t* g2l,
                const uint8_t* lcf_src, int Ws, int Hs, const float thr[4], int16_t* out);

}  // namespace f71lf
