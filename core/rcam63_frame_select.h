#pragma once
// RCam 6.3's frame selection for a ZSL MFM shot, as two independent options (Config::rcam63_base_select_enabled,
// Config::rcam63_blur_drop_enabled), with RCam 6.3.017's own rules and constants:
//
//  * Sharpness (sharpness.cc MeasureSharpnessRaw): for every 8th row pair of the frame's central 3/4 x 3/4 window,
//    each green g of the first row and the two diagonal greens a, b of the row below: sum (a-g)^2 + (b-g)^2 and
//    sum 2g + a + b over the triplets whose maximum is below the clip level, count the triplets at the white level.
//    v0 = mean squared diagonal gradient / gain^2, v1 = what the green noise model alone gives (offset x 4 +
//    0.9 x scale x signal) / gain^2, v2 = saturated fraction, v4 = camera-motion blur from gyro (none here: 0, so
//    the blur term drops out exactly as RCam does when a frame has no gyro samples). Score = v0 - v1 when every
//    measured frame has v1 <= v0, else v0.
//  * Base frame (shot_zsl.cc ChooseBaseFrame_BkgThread_Zsl, base_frame_selector.cc): required filters (valid data,
//    not blank), skippable filters (within 205 ms of the rough base frame; lens stationary, focused, AE locked:
//    no per-frame lens/AF/AE state here, so they pass), the num_base_frame_candidates (4) frames closest in time to
//    the rough base frame, then the highest score x (1 - saturated fraction) x (1 - 0.6667% per frame of distance
//    from the rough base frame). The rough base frame is the one nearest the shutter press (Config::rcam63_rough_index:
//    frame 0, or the newest frame of a ZSL ring).
//  * Blurry frames (shot.cc ReleaseBlurryFrames, MFM branch): with more than 9 valid frames, up to min(n - 9, 3)
//    frames, the blurriest first, among those scoring at most 0.85 x the base frame's (scores x the same distance
//    weight, from the base frame), are released; at most 9 valid frames: none.
#include "types.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hhsr {
namespace fs63 {

// One frame as RCam 6.3's FrameMetadata + raw view hold it.
struct RawFrame {
    const uint16_t* dn = nullptr;    // sensor values, h rows of `stride` pixels
    int w = 0, h = 0;
    size_t stride = 0;
    std::shared_ptr<const void> keep;   // owner of dn (may be empty for a borrowed view)
    int bayer = 0;                   // RCam enum: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG (5 = not Bayer)
    int white = 0;
    float black[4] = {0, 0, 0, 0};   // black_levels_bayer, per CFA site in raster order
    float noise_s[4] = {0, 0, 0, 0}; // dng_noise_model_bayer scale, per CFA site
    float noise_o[4] = {0, 0, 0, 0}; // dng_noise_model_bayer offset, per CFA site
    float exp_ms = 0.f, analog_gain = 1.f, digital_gain = 1.f;
    int64_t ts_ns = 0;
};

struct Sharpness {
    bool measured = false;   // FrameMetadata +0x3a0
    int status = 0;          // 1 ok, 2 all saturated, 3 no signal, 0 not measured
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v4 = 0.f;
    bool has_score = false;  // +0x3b8
    float score = 0.f;       // +0x3bc
};

// MeasureSharpnessRaw(max_gain, raw, static, frame, pool, clip_to_max_gain)
Sharpness measure_sharpness_raw(const RawFrame& f, float max_gain, bool clip_to_max_gain);

// Frame k's view; false if it cannot be read (then the frame counts as having no valid data).
using RawFrameFn = std::function<bool(int k, RawFrame& out)>;

struct Selection {
    bool ok = true;
    std::string why;                 // when !ok
    int base = 0;
    std::vector<int> dropped;        // released blurry frames, in release order
    std::vector<int> unreadable;     // frames the view could not give (they count as having no valid data)
    std::vector<int> order;          // base first, then the kept frames in burst order
    std::vector<Sharpness> sharp;
    std::vector<float> objective;    // base-frame objective per frame (-1 = not a candidate)
    std::string log;
};

// n frames; choose_base / drop_blurry = the two options; rough = zsl_rough_base_frame_index; num_candidates =
// Tuning::num_base_frame_candidates (RCam 6.3's default 4).
Selection select_frames(int n, const RawFrameFn& get, bool choose_base, bool drop_blurry, int rough = 0,
                        int num_candidates = 4);

// The RCam enum of a Config's CFA (rob63s::bayer_of), 0 if it is not an RGB Bayer pattern.
int bayer_enum(const Config& cfg);

// Fills a RawFrame's metadata from a loader-filled Config and the frame's EXIF exposure / ISO
// (exposure_time_ms = shutter x 1000, analog gain = ISO / the burst's lowest ISO, digital gain 1).
void fill_meta(RawFrame& f, const Config& cfg, double shutter_s, double iso, double min_iso);

}  // namespace fs63
}  // namespace hhsr
