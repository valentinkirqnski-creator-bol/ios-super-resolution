// night_plan.h - Night mode shot planner (Settings > Night mode).
//
// How many frames a Night mode shot takes and at which exposure time / ISO. The algorithm is RCam 8.4.167's
// Low Light planner (Shot::BuildPayloadBurstSpec, ux_mode 4), our own clean-room code (written from the observed
// behaviour of the library; no RCam code): the TET model (the exposure-time / gain schedule chosen from the scene
// motion), the TET factorisation (longest exposure first, log-interpolated between the schedule's waypoints), the
// frame count (11 frames, at least 6) and the fit of the frames into the maximum capture time (6 s).
//
// The planner's tuning values are written down in night_plan.cpp (one fixed device tuning; no library is read at
// run time). What is NOT RCam's: the metering. RCam meters with its own AE / AWB on a viewfinder frame; here the
// total exposure the camera's auto exposure wants (exposure x ISO, corrected by its exposure target offset) is the
// planner's TET, and the scene motion comes from the gyro.
//
// Pure functions: no state, no image data, microseconds per call.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nightmode {

// ------------------------------------------------------------------------------------------------ the planner
struct PlanTuning {
    float t0 = 17.6108112f;          // Tuning+0x000
    int motion_res[2] = {64, 48};    // motion metering resolution
    bool apply_dgain = false;        // digital gain forced to 1
    float max_gain = 102.0f;         // Tuning+0x10c
    float max_exp_ms = 200.0f;       // Tuning+0x150: longest frame
    bool fps_snap = true;            // Tuning+0x154
    float max_shot_ms = 6000.0f;     // Tuning+0x184: longest capture
    float motion_k = 10.9748955f;
    float eighth = 0.125f, k08 = 0.800000012f;
    float mm_blur_px = 4.0f, mm_gain_limit_exp = 40.0f, mm_gain_at_max_exp = 80.0f;
    std::vector<std::pair<float, float>> tripod_tbl, default_tbl;   // (exposure ms, gain) waypoints
    float inf_exp = 99999.0f, inf_gain = 256.0f;
    float tet_low_tol = 0.999899983f;
    float log_eps = 9.99999975e-05f;
    float fps_ms = 1000.0f;
    float fit_tol = 1.00000095f, fit_eps = 9.99999997e-07f;
    int keep_count[4] = {6, 11, 6, 8};   // frames kept per merge method
    float hyp_w = 4032.0f, hyp_h = 3024.0f;
};
// the written-down tuning (tables filled)
const PlanTuning& default_tuning();

struct TetModel {
    int n = 0;
    float e[16], g[16];              // waypoints (exposure time ms, overall gain)
};

struct PlanInput {
    float short_tet = 0, long_tet = 0;   // total exposure time (ms x gain, gain 1 = the sensor's lowest ISO)
    float md94 = 0, md98 = 0;            // frame-rate snapping inputs (0 = off)
    float md_exposure_ms = 0;            // the metering frame's exposure time
    float night_factor = -1;             // no viewfinder night factor
    float motion_speed = -1;             // px / ms at the 64 x 48 motion resolution; < 0 = unknown
    int ux_mode = 4;
    bool motion_ef_enabled = true, tripod = false;
    float tripod_max_total_ms = 6000;
    bool allow_mfm = true, allow_spatial_rgb = false;
    int merge_method_override = 4;
    float readout_ms = 0, max_analog_iso = 800, min_iso = 50;
    float opt_max_exp_ms = -1, opt_max_total_ms = -1;
    int opt_max_frames = -1, opt_min_short = 6, opt_min_brk = 0, opt_max_short = 12, opt_max_brk = 3;
    bool has_md70 = false;
    float zoom = 1;
};

struct PlanFrame {
    float exposure_ms = 0, analog_gain = 1, digital_gain = 1;
};

struct PlanResult {
    bool ok = false;
    TetModel model;
    float motion = -1;
    float max_capture_ms = 0;
    int keep = 0, merge_method = 0;
    std::vector<PlanFrame> frames;
    std::string note;
};

float scene_motion(const PlanTuning& t, const PlanInput& in);
TetModel payload_tet_model(const PlanTuning& t, float motion, int ux_mode, bool tripod);
double max_capture_time_ms(const PlanTuning& t, const PlanInput& in, int keep);
PlanResult plan(const PlanTuning& t, const PlanInput& in);

// ------------------------------------------------------------------------------------------------ the app side
struct Metering {
    double exposure_s = 0;       // the camera's current (auto) exposure time
    float iso = 0;               // and ISO
    float short_tet_ms = 0;      // exposure that keeps the bright lights (ms at the lowest ISO; 0 = not measured)
    float target_offset_ev = 0;  // AVCaptureDevice.exposureTargetOffset (negative = darker than the AE target)
};
struct Device {
    double min_exposure_s = 0, max_exposure_s = 0;   // activeFormat min / maxExposureDuration
    float min_iso = 0, max_iso = 0;                  // activeFormat min / maxISO
    float focal_px = 0;                              // focal length in pixels of a 4032-wide frame (gyro -> px / ms)
};
struct Shot {
    bool ok = false;
    std::string why, note;
    int frames = 0;              // frames to capture
    double exposure_s = 0;       // per frame (all frames equal)
    float iso = 0;
    float tet_ms = 0;            // what the metering asks for (ms at the lowest ISO)
    float under_ev = 0;          // stops the frames are darker than that (the highlights are protected)
    float motion = -1;           // the planner's motion input (px / ms, 64 x 48)
    float plan_exposure_ms = 0, plan_gain = 0;
    bool clamped = false;        // the device could not take the planned exposure / ISO
};
// Up to 15 frames; the longest frame is 333 ms handheld, 1 s on a tripod (both at most the device's longest); a shot
// takes at most 6 s handheld, 15 s on a tripod. These limits replace the tuning's 11 frames / 200 ms / gain 102.
constexpr int kNightMaxFrames = 15;
constexpr float kNightMaxIso = 10000.0f;   // instead of the tuning's 102 x the lowest ISO; reached only at the longest frame
constexpr float kSubjectMinPx = 8.0f;   // a subject that moved less than this (pixels of the frame) between the two metering frames does not count
constexpr float kNightHandheldMaxMs = 333.0f, kNightTripodMaxMs = 1000.0f, kNightTripodTotalMs = 15000.0f;
// gyro_rad_s: mean angular speed over the last ~0.5 s (< 0 = unknown). tripod: the phone has been still for a while.
// image: the picture's own motion (null or !ok = not measured). It counts with the gyro: the faster of the two decides. A
// moving subject also ends the tripod schedule (1 s frames would smear it).
struct ImageMotion;
Shot plan_shot(const Metering& m, const Device& dev, float gyro_rad_s, bool tripod, const ImageMotion* image = nullptr);

// The bright lights of a RAW frame (one Bayer plane, `stride` pixels per row, black per CFA site row-major 2x2): the
// level (0 .. 1 of the sensor's range) that all but 0.1 % of the picture stays below, measured on 8 x 8 pixel blocks so
// that noise and hot pixels do not count. A block's level is its strongest colour's. < 0: no usable frame.
float highlight_level(const uint16_t* raw, int w, int h, int stride, const float black[4], int white);
// The exposure (same unit as `metered`) at which that level lands at 90 % of the range, from a frame exposed at `frame`;
// between 1/8 of the metered exposure and the metered exposure itself.
double protected_exposure(double metered, double frame, float level);

// How fast the picture itself moves, from two RAW metering frames (same size, layout and exposure) taken `dt_ms` apart:
// both are reduced to brightness at 1/8 of their size, and every 16 x 16 block with enough structure is found again in the
// second one (half a pixel of the frame or better). hand: the motion most blocks share (hand shake, panning). subject: what the
// fastest part of the picture (at least 1.5 % of it, neighbouring blocks agreeing) moves beyond that -- people, cars. Pixels of
// the frame per millisecond.
struct ImageMotion {
    bool ok = false;
    std::string note;
    float hand = 0, subject = 0;       // px / ms of the full frame
    float lost_share = 0;              // of the measured blocks: not found again (faster than the search, or covered)
    float subject_share = 0;           // of the measured blocks: moving with the subject
    int blocks = 0;                    // blocks with structure
};
ImageMotion image_motion(const uint16_t* a, const uint16_t* b, int w, int h, int stride, const float black[4], int white,
                         double dt_ms);

}  // namespace nightmode
