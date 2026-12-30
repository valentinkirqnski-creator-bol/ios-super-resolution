// sr71.h - public C++ API of our reproduction of RCam 7.1.015's shot stages between the captured payload frames and
// MergeRaw for a non-ZSL burst (Low Light ux_mode 4 on Pixel 3 "blueline"; also astro / tripod and Pixel 4 "flame",
// whose relevant tuning is identical): frame validation, per-frame sharpness, scores, base frame, hot pixels (base
// frame + long-exposure burst detector) and their suppression, merge method (MFM gate), blurry / least-sharp
// releases and the merge order.  Output frames are ready for the 7.1 merge.
//
// The constants are read from the 7.1.015 library at run time (select71 / n71_hotpix_lib).  Device tuning
// values (GetTuning: Tuning+0xd0, +0x108) and ShotParams set by the app are Options with their blueline values.
// See ../SPEC_select_rawprep.md.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "n71_hotpix.h"
#include "select71.h"

namespace sr71 {

// One captured frame (u16 mosaic + its DNG metadata); raw == nullptr: a dropped frame
struct Frame {
    const uint16_t* raw = nullptr;
    int width = 0, height = 0, stride = 0;   // stride 0 = width
    float black[4] = {0, 0, 0, 0};           // per CFA site, row-major 2 x 2
    int white = 1023;
    int bayer = 0;                           // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    double exposure_s = 0;
    int iso = 100;
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_s = 0, noise_o = 0;         // DNG NoiseProfile, first pair
    bool nz4 = false;                        // per-site noise instead
    float nz_s[4] = {0, 0, 0, 0}, nz_o[4] = {0, 0, 0, 0};
    bool has_awb = false;
    float awb_gains[4] = {1, 1, 1, 1};       // R Gr Gb B
};

struct Options {
    std::string lib_path;                    // the 7.1.015 library ("" = mfm71::find_library())
    int ux_mode = 4;                         // ShotParams.ae.ux_mode (4 = Low Light; astro is also ux 4)
    bool allow_mfm = true;                 // ShotParams +0x111 (app: MFM_ALLOWED && !portrait && (zoom >= 1.2 ||
                                             // night && MFM_UNZOOMED_NIGHTMODE) - true for NS on blueline / flame)
    int merge_method_override = 3;           // ShotParams +0x114 (3 = automatic)
    bool extended_base_frame_selection = true;   // ShotParams +0x139 (ShotParams() default; the app's value is a flag)
    int base_frame_override_index = -1;      // ShotParams +0x12c
    int tuning_base_candidates = 4;          // Tuning+0xd0 (GetTuning blueline / flame: 4)
    bool suppress_hot_pixels = true;         // Tuning+0x108 (blueline / flame: 1)
    float zoom = 1.0f;                       // crop zoom (ShouldUseMfm; irrelevant for ux 4)
    bool unzoomed_telephoto = false;         // ShouldUseMfm device check (false on Pixel 3)
    int blurry_extra = 0;                    // ReleaseBlurryFrames' second argument (EndPayloadFrames passes 0)
    // planned exposure of each frame (BurstSpec): exposure_ms, analog x digital gain.  Empty = the frames' own
    // values.  Used for the long-exposure hot-pixel mode (> 1000 ms) and the TET-mismatch invalidation.
    std::vector<float> requested_exposure_ms, requested_gain;
    float base_snr = -1;                     // EstimateSnr(base) for ReleaseLeastSharp (only ux != 4 with MFM;
                                             // mfm71's shot71.h estimate_snr reproduces it)
    bool keep_suppressed_copies = true;      // Result.suppressed: hot-pixel-suppressed copies of the merge frames
    // FuzeFrame (NOT RCam; Settings > Low Light > "Hot Pixels" Gentle): with suppress_hot_pixels, only the base
    // frame's detections that RCam's single-frame detector also flags in EVERY other valid frame (sensor defects are hot
    // in all of them, noise is not); no long-exposure burst detector.  false = RCam 7.1 (exact)
    bool gentle_hot_pixels = false;
    // app speed (NOT RCam): sharpness of an earlier run() on the same frames (Result.sharpness + Result.max_tet); reused
    // when the size and the max TET match (measure_sharpness reads only the raw + FrameMd, not the AWB)
    const std::vector<sel71::Sharpness>* sharpness_in = nullptr;
    float sharpness_in_max_tet = 0;
};

struct Result {
    int n = 0;
    std::vector<bool> valid_in;              // after the TET-mismatch invalidation (raw present)
    std::vector<sel71::Sharpness> sharpness;
    float max_tet = 0;                       // the max TET the sharpness was measured with
    int needed = 0;                          // frame count at which the base is chosen
    std::vector<float> score_at_base;        // scores over the first `needed` frames (NaN = none)
    std::vector<float> score;                // final rescoring at EndPayloadFrames (NaN = none)
    std::vector<bool> has_score_at_base, has_score;   // the scores' presence flags (a score itself can be NaN)
    int base = -1;
    int merge_method = 0;                    // 0 wiener_filter (raw_merge.cc tile merge), 1 average, 2 mfm
    int n_valid_at_gate = 0;
    std::vector<int> released_blurry, released_least_sharp;
    std::vector<bool> valid;                 // frames that reach MergeRaw
    std::vector<int> merge_order;            // capture indices, base first
    bool long_exposure = false;              // shot+0xae0 (any planned exposure > 1000 ms)
    std::vector<n71::HotPixel> hot_base, hot_burst, hot;   // base-frame list, burst-detector list, merged list used
    std::vector<std::vector<uint16_t>> suppressed;   // per capture index: suppressed raw (empty for released frames)
};

// frames: capture order (raw == nullptr = dropped).  Returns false with err on failure.
bool run(const std::vector<Frame>& frames, const Options& opt, Result& res, std::string& err);

// frames in merge order with raw pointing at res.suppressed (the input frames' other fields copied)
std::vector<Frame> merge_frames(const std::vector<Frame>& frames, const Result& res);

}  // namespace sr71
