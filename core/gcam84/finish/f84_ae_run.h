// GCam 8.4 AE runner (ComputeAeResults 0x2981948 in re-exposure mode, as FinishImage runs it): see f84_ae_run.cpp.
//
// AeResults (26 floats, AeHelper results; index = byte offset / 4):
//   [0] short TET (AvgLdrValueToTet of the short target)   [1] final short TET (FinalizeAe)
//   [2] short ratio (0)        [3] short target T           [4] short max exemplar similarity
//   [5] short log brightness   [6] short residual (-1)
//   [7] long TET               [8] final long TET           [9] long ratio (portrait factor from the exemplars)
//   [10] long target T         [11] long max similarity     [12] long log brightness   [13] long residual
//   [14] portrait TET = [7] * [9]                           [15] final portrait TET
//   [16..20] defaults (0, -1, -1, -999, -1)
//   [21] TetToAvgLdrValue(final long, purpose 1): average LDR value of the final long exposure
//   [22] dark score (unweighted), [23] dark score (weight map 0) at the final long TET
//   [24] safe underexposure factor (inf: no clipped block; 1 when not needed)   [25] 0
#pragma once
#include <cstddef>
#include <cstdint>
#include "f84_ae_internal.h"

namespace f84 {
namespace ae {

struct AeParams {
    float tuning0 = 0;              // Tuning+0x000 (17.6108): TET scale of the AE features, FRP+0x9f0 factor
    float device_min = 0;           // ((10.974895 / tuning0) * 0.125) * 0.8
    float device_max = 0;           // Tuning+0x10c * Tuning+0x150 (102 * 200)
    float max_hdr_ratio = 0;        // 11.5
    float post_capture_gain[2] = {0, 0};   // Tuning+0x104 / +0x108 (26.5, 26.5)
    bool use_post_capture_gain1 = false;
    float max_overall_gain = 0;     // Tuning+0x10c (102)
    float saturation[2] = {0, 0};   // Tuning+0x2b8 / +0x2bc (1.0, 1.67): ExposeHq highlight / shadow saturation
    float safe_ue_headroom = 0;     // 1.1
    float hdr_adj_offset = 0, hdr_adj_scale = 0, highlight_min_ratio = 0, raise_tol = 0;
    float ev_offset = 0;            // AE options +0 (0 in FinishImage)
    // option bytes of this FinishImage AE (observed constant in the blueline flow)
    bool safe_ue = true;            // ReExposureOptions +0xc
    bool highlight = true;          // ReExposureOptions +0xd
    bool fine_search = false;       // AvgLdrValueToTet tolerance 0.5 / 32 iterations
    bool s0_flag = true;            // long-target chroma offset 18 (else 28)
};
bool ae_params_load(const Lib& lib, AeParams* p);

// Base-frame data the runner reads besides the metering input.
struct AeFrame {
    float exposure_ms = 0;          // FrameMetadata +0x00
    float gain = 1;                 // overall gain (analog x digital) used for the frame TET
    float tb_exposure_ms = 0;       // FrameMetadata +0x14 (tb AE exposure time; > 0 -> cube-root shot_max path)
    int tb_factor = 1;
    float wb[4] = {1, 1, 1, 1};     // R, Gr, Gb, B
    int bayer = 2;
    int white_level = 4095;         // raw white level (clipping threshold)
    const uint16_t* raw = nullptr;  // base raw crop (rect A)
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_stride = 0;
    const float* gain_map = nullptr;   // SpatialGainMap 4-ch interleaved; nullptr = unity
    int gm_w = 0, gm_h = 0;
};

struct AeTrace {
    float shot_min = 0, shot_max = 0, device_max = 0, highlight_param = 0;
    int n_evals[2] = {0, 0};
};

void shot_tet_range(const AeParams& P, const AeFrame& f, float* shot_min, float* shot_max);
int count_blocks(int extent);
// CountClippedPixelsRaw16: out[c][by][bx] = samples >= white in the 8x8 site block of Bayer plane c (mirrored edges)
void count_clipped_pixels_raw16(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int white, uint16_t* out,
                                int bw, int bh);
// ComputeSafeUnderexposure (0x2a66398): min over clipped 16x16 blocks of wb[perm c] * min gain-map corner, >= 1
float safe_underexposure(const AeFrame& f);
// The whole AE of FinishImage: fills ae[26] (layout above).
bool compute_ae(const Lib& lib, const AeParams& P, const MeterInput& in, const AeFrame& f, float ae[26],
                AeTrace* tr = nullptr);

}  // namespace ae
}  // namespace f84
