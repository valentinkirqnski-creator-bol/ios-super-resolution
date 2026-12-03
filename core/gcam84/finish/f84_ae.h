// GCam 8.4.167 finishing reproduction: everything FinishImage (0x13b02c8) computes before FinishRaw, our own
// re-implementation (clean room; Google data read from the library at run time).
//   * MeasureMeanSignalLevelNormalized (0x2b82dd8): FrameMetadata+0x1c (the oracle harness calls it first)
//   * GetTuning (blueline, module 17): only the values the blob / AE consume
//   * RunAe (0x13affc0 -> ae_runner.cc 0x29807bc -> ComputeAeResults 0x2981948): AeResults
//   * FinishRawParams builder (0x1fbcce4), Deinterleave (0x13b0dec), FrameMetadataToRgb (0x2c97b70) and the
//     oracle harness's 3-channel switch (finish84.py on_finish_raw)
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "f84_lib.h"
#include "f84_types.h"

namespace f84 {

// MeasureMeanSignalLevelNormalized over the whole raw rect (bayer: GCam enum 1..4; black: per CFA position).
float measure_mean_signal_level(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int bayer,
                                const float black_levels[4], int white_level);

// FinishRawParams ("FRP", 0xb10 bytes) at FinishRaw entry, after the harness's 3-channel switch.
// blob: every byte GCam leaves there, with pointer / heap fields zeroed and the bytes GCam never initialises
// (stack garbage) zero; mask[i] = 1 for the bytes this reproduction defines (all others are pointers, heap
// object contents or uninitialised in GCam too).
// Per-shot fields (FRP offsets):
//   +0x2e0, +0x2f4  exposure time (ms) = (float)(ExposureTime * 1000)          (FrameMetadata copy +0x00 / +0x14)
//   +0x2fc          mean signal level (MeasureMeanSignalLevelNormalized of the base raw)
//   +0x304..+0x310  AWB gains R, Gr, Gb, B = 1 / AsShotNeutral
//   +0x314..+0x334  AWB rgb2rgb (row-major), from ColorMatrix2 (or ForwardMatrix2), rows normalised
//   +0x340          timestamp (int64, 1e9 ns)
//   +0x618..+0x620  black level x3 (merge), +0x624 = -1;  +0x298 white level (merge), +0x29c = 5 (RGB)
//   +0x9e8          AeResults[5]  short log brightness
//   +0x9f0          TET(frame) * Tuning[0] (17.6108)
//   +0xa4c          AeResults[24] * 1.1  (safe underexposure; inf when no clipped block)
//   +0xa50          net gain  = final short TET / TET(frame)
//   +0xa54          HDR ratio = final long TET / final short TET
//   +0xa58          final portrait TET / final short TET
//   +0xae8          AeResults[22] dark score of the final long exposure
//   +0xaec          AeResults[10] long target T
//   +0xb00, +0xb04  merge width / height;  +0xb08 zoom 1.0;  +0xb0c SNR override -1.0
struct FinishRawParamsOut {
    static constexpr size_t kSize = 0xb10;
    uint8_t blob[kSize] = {};
    uint8_t mask[kSize] = {};
    float ae[26] = {};               // AeResults (see f84_ae_run.h for the layout)
    float msl = 0;
    float exposure_ms = 0;
    float wb[4] = {0, 0, 0, 0};
    float ccm[9] = {0};
    float black[3] = {0, 0, 0};
    int white = 0;
    float log_brightness_short = 0, tet_x_tuning0 = 0, safe_ue_x_headroom = 0, net_gain = 0, hdr_ratio = 0;
    float portrait_ratio = 0, dark_score = 0, long_target = 0, zoom = 0, snr_override = 0;
    double seconds = 0;              // wall time of build_finish_raw_params
};

// FrameMetadata rgb2rgb exactly as the oracle harness forms it from the DNG (double, rows normalised, to float).
bool frame_rgb2rgb(const ShotMeta& meta, float ccm[9]);

// Everything FinishImage computes before FinishRaw, for the oracle harness inputs (ShotMeta: DNG fields, base raw
// crop, merge size and levels).
bool build_finish_raw_params(const Lib& lib, const ShotMeta& meta, FinishRawParamsOut& out, std::string& err);

}  // namespace f84
