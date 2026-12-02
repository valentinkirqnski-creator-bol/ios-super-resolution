// GCam 6.3.017 finishing port: the scalar / small-table code that runs once per shot on the CPU (what GCam's
// pipeline wrappers derive from their float arguments before the per-pixel loops). Plain C++, exact
// re-expressions of gcam63_finish_repro/src (and raisr/raisr.cpp); build with -ffp-contract=off.
#pragma once
#include <cstdint>
#include <vector>

#include "gf63_lib.h"

// RgbRawToYuv fixed-point gains (st_rgb2yuv.cpp rgb_gain_fixed)
void gf63_yuv_fixed(const float g[3], const float black[3], int shift[3], int mant[3], int bg[3]);
// LumaDenoise per-level fixed-point parameters (st_denoise.cpp)
void gf63_denoise_q(float shot, float read, const float strength[3], const float revert[3], int shot_q[3],
                    int read_q[3], unsigned rev_q[3]);
// ChromaDenoise per-level parameters (st_chroma.cpp)
void gf63_chroma_q(const float* shot3x3, const float* read3, const float strength[3], int shot_q[3], int read_q[3],
                   unsigned* rU, unsigned* rV);
// ApplyGainMapAndCcm: gain map upsampled along x ([c][gh][W]) and per-row (a, b) / (w0, fr)
void gf63_gainmap_tables(const float* gm, int gw, int gh, int W, int H, float rate_x, float rate_y,
                         std::vector<float>& gx, std::vector<int>& rab, std::vector<float>& rwf);
// exposure fusion: number of pyramid levels and the fractional part (log2(min(W, H) / 2))
void gf63_fusion_levels(int W, int H, int* nlev, float* frac);
uint32_t gf63_fusion_pfuse_q(float amount);
// gamma -> linear LUT extended to 4501 entries (st_fusion.cpp fusion_end)
void gf63_g2l_ext(const uint16_t* g2l, uint16_t ext[4501]);
// Dehaze: histogram (512 bins of R+G+B clamped) -> per-mean gain table; false if dehaze is off (strength <= 0)
bool gf63_dehaze_gain(const int32_t hist_in[512], int64_t npix, float strength, float haze, const Gf63LibConsts& k,
                      float gain[4096]);
// GuidedUpsample constants: 3x3 spatial kernel, range coefficient, sharpening curves
void gf63_gu_consts(float luma_sigma, float bil_sigma, int factor, const float* curves, float K[9], float* crange,
                    int scX[12], int scS[9], int scI[9]);
// exported for tests
float gf63_halide_fast_log(float x);
float gf63_gu_fast_exp(float x);
float gf63_gu_range_coef(float sigma);

// RAISR per-shot scalars and tables (raisr.cpp raisr_resample / kernel_table / resize_coords)
struct Gf63RaisrTabs {
    int angle_off, s_lo, s_hi, c_lo, c_hi;
    int amp_f, amp_m, amp_c;
    int n;                              // Lanczos taps (same for x and y in the 2x case)
    std::vector<int> ybase, yw, xbase, xw;   // Lanczos windows / Q20 weights
    std::vector<int> rsx, rsy;          // weight-map resize: [i0 | i1 | w0 | w1] per output column / row
};
bool gf63_raisr_tabs(const Gf63LibConsts& k, int iw, int ih, int ow, int oh, Gf63RaisrTabs& t);
