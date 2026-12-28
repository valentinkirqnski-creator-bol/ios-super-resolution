// RCam 7.1.015 AE as run by FinishImage for Low Light / Astro finishing: our own re-implementation, bit-exact
// with the reference's floats.  Every table, training example and constant is read at run time from the user's
// the 7.1 library (f71::Lib); nothing of the reference's is stored in these sources.
//
// the reference functions reproduced (ELF vaddr; Ghidra address = vaddr + 0x100000):
//   FinishImage RunAe 0xe47594 (finish_image.cc) -> AE params 0x1260180 (tuning -> runner config, flags from
//     0xe4952c), runner ctor 0x1262ebc, ComputeAeResults 0x12645bc (AeResults defaults)
//   AeRunnerImpl::RunAe 0x126325c (ae_runner_impl.cc): FrameMetadata AE overrides 0x12650c4, AdjustTetRanges
//     (shot_min 0x12630ac, GetExposureTimeMsForAe incl. TB factor + 0x128f9f8, shot_max 0x1263198, raising rules),
//     safe underexposure post-pass (FastCrop 0x1960d00, ResizeAndCrop 0x1993024, CountClippedPixels 0x1949388,
//     bilinear gain-map minimum over clipped 16x16 blocks)
//   AeHelper (ae_helper.cc): factory 0x1264e10 / ctor 0x1265110, BeginMeteringFrames 0x1265458,
//     AddMeteringFrame 0x1265538, EndMeteringFrames 0x1265e60 -> SplitHdrImage::CreateFromFrame 0x126ad4c
//     (ae71_meter.cpp), ComputeUnconstrainedAe 0x1266098 -> RunDualAe 0x1268d68 -> RunAe 0x1268f48 (kNN over the
//     AeTraining exemplars 0x128ddc8, AvgLdrValueToTet 0x1268974, TetToAvgLdrValue 0x126b804, Expose_HQ 0x1271c9c;
//     ae71_core.cpp, ae71_exposehq.cpp), FinalizeAe 0x12669e4 (HDR-ratio compression with the dark score
//     0x126b34c + its LUT 0x126fbb8 / smoothing 0x12716b0, final TetToAvgLdrValue 0x12668d4, Low Light check
//     0x127e7c8 -> AdjustAeForCuttlefish 0x127d280)
//   FinishRawParams AE fields, builder 0xe47764
// Tuning values (Tuning+0x000 / 0xb4 / 0xb8 / 0xbc / 0xc0 / 0xc8 / 0x100 / 0x104 / 0x270 / 0x274 / 0x2b0) are decoded
// from the MOVZ / MOVK / FMOV / ORR instructions and .rodata words that GetTuning 0xc02d78 executes for 'blueline'
// (located with an emulator write-watch; addresses in ae71_run.cpp).
// libm: exp2f / powf as the oracle's libm (double evaluation rounded to float); cbrtf (TB-factor exposure, 0x128f9f8)
// is bionic's (FreeBSD s_cbrtf.c) -- the emulator's numpy cbrtf stub differs from it in ~30% of inputs, so TB-factor
// oracle runs use harness/ae71_hk_cbrt.py.
// absl flags read by the AE (--clean_live_hdr, short/long TET overrides, Low Light switches, shot_min flag) are
// taken at their defaults (false / <= 0), as in the oracle.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {

struct AeInput {
    // ---- raw base frame: ComputeAeResults x1 = ImageView<u16> (+0x10 w, +0x14 h, +0x20 xs 1, +0x28 row stride,
    //      +0x40 data); view format 2 (16-bit) only (CountClippedPixels variants 0x194e900 / 0x1942f38 for formats
    //      4 / 0 are not reproduced)
    const uint16_t* raw = nullptr;
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_row_stride = 0;             // elements
    // ---- StaticMetadata (runner static copy: +0x188 = StaticMetadata+0x130, +0x18c = +0x134)
    int white_level = 0;                      // StaticMetadata+0x130
    int bayer_pattern = 0;                    // StaticMetadata+0x134: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    // ---- FrameMetadata (ComputeAeResults x2)
    float exposure_time_ms = 0;               // +0x00
    float analog_gain = 1;                    // +0x04
    float digital_gain = 1;                   // +0x08 (applied digital gain)
    float post_raw_digital_gain = 1;          // +0x0c (validated only)
    int32_t tb_factor = 1;                    // +0x10 temporal-binning factor
    float tb_exposure_time_ms = 0;            // +0x14 (used by GetExposureTimeMsForAe when tb_factor > 1 and > 0)
    uint8_t awb[0x3c] = {};                   // +0x24 AwbInfo: +0 colour temp, +4 gains R Gr Gb B, +0x14 ccm[9], +0x38
    int64_t timestamp_ns = 0;                 // +0x70 (copied into AeResults+0x18 through the SplitHdrImage; 0 invalid)
    bool has_faces = false;                   // +0x80 faces vector non-empty (faces are not supported: must be false)
    int32_t sensor_id = 0;                    // +0x98 (validated only: 0..7)
    float black_levels[4] = {0, 0, 0, 0};     // +0xc0 black levels in Bayer position order
    float ovr_max_hdr_ratio = 0;              // +0xdc  (FinalizeAe max_hdr_ratio override if > 0)
    float ovr_e0 = 0, ovr_e4 = 0;             // +0xe0 / +0xe4 (both > 0 required for the TET override)
    float ovr_touch_scale = -1;               // +0xe8  (ComputeUnconstrainedAe s0)
    float ovr_short_tet = 0, ovr_long_tet = 0;// +0x120 / +0x124
    float exposure_time_boost = -1;           // +0x358 (validated only: -1 or >= 1)
    // (geometric calibrations +0x360 and mesh warp +0x378 are assumed empty, as in the harness)
    // ---- SpatialGainMap (ComputeAeResults x3): gm_w x gm_h x 4 floats interleaved (+0x08 w, +0x0c h, +0x38 data,
    //      +0x51 vignetting already applied).  Required (RCam's "hallucinated" default map is not reproduced).
    const float* gain_map = nullptr;
    int gm_w = 0, gm_h = 0;
    bool gm_vignette_applied = false;
    // ---- AeShotParams (FinishImage RunAe -> runner ctor 0x1262ebc -> runner+0x08)
    float crop[4] = {0, 1, 0, 1};             // +0x00 normalised crop x0 x1 y0 y1 (FinishImage argument)
    float ev_offset = 0;                      // +0x3c log2 exposure offset (FinalizeAe)
    int32_t ux_mode = 4;                      // +0x48 (4 = Low Light; the oracle patches 0 -> 4)
    bool skip_safe_underexposure = false;     // +0x4c
};

// AeResults (0x68 bytes, +0x64 padding; ComputeAeResults sret x8; runner 0x126325c x6)
struct AeResults {
    float avg_ldr_long = 0;           // +0x00 TetToAvgLdrValue(final long TET, purpose 1) (after the Low Light adjust)
    float x04 = 0;                    // +0x04 999 (fewer than 3 metering frames)
    float short_tet = 0;              // +0x08 final short (base) TET
    float long_tet = 0;               // +0x0c final long TET
    float dark_score = 0;             // +0x10 FinalizeAe dark score at the (pre-compression) long TET, unweighted
    float dark_score_weighted = 0;    // +0x14 same with the short-exposure weight map (AeHelper+0xf0)
    std::vector<int64_t> timestamps_ns;   // +0x18 std::vector<int64> (metering frames' FrameMetadata+0x70)
    float safe_underexposure = 1;     // +0x30 (1 if the post-pass did not run; inf if no pixel clipped)
    float elapsed_s = 0;              // +0x34 RunDualAe wall-clock seconds: not reproducible, left 0
    float short_run[5] = {0};         // +0x38 RunAe(short): tet, T, max similarity, log brightness, residual
    float long_run[5] = {0};          // +0x4c RunAe(long)
    int32_t num_faces = -1;           // +0x60
};

// FinishRawParams fields written by the builder 0xe47764 from the AeResults
struct AeFrp {
    float x688 = 0;                   // Tuning[0] * TET(frame)                 (TET = (exposure * again) * dgain)
    uint32_t x6d0 = 0;                // Tuning+0x2b0 (4 bytes copied)
    float x6d4 = 0;                   // AeResults+0x30 safe underexposure
    float x6d8 = 0;                   // short / TET(frame)
    float x6dc = 0;                   // (short * (long / short)) / short
    float x6e0 = 0;                   // AeResults+0x10 dark score
};

// Runs the whole FinishImage AE.  Returns false (with *err) where RCam's AE fails -- then *out holds RCam's failure
// AeResults (ComputeAeResults defaults) -- or for unsupported input (*out untouched).  ComputeAeResults first runs the
// FrameMetadata check 0x1989b74 (exposure > 0, gains >= 1, tb factor > 0, timestamp != 0, AwbInfo valid 0x198243c,
// black levels in [-1, 65535], sensor id in [0, 7], exposure boost) like RCam.
bool compute_ae(const Lib& lib, const AeInput& in, AeResults* out, std::string* err);
bool ae_frp(const Lib& lib, const AeInput& in, const AeResults& r, AeFrp* out, std::string* err);

}  // namespace f71
