// ns71_plan.h - RCam 7.1.015 shot planner (Low Light / astro capture plan), clean-room reproduction:
// metering-frame AE results + scene motion / gyro speed + ShotParams (tripod, caps, frame-count override) +
// the device Tuning -> the payload burst: frame count and every frame's exposure time / analog / digital gain.
//
// Where RCam runs it: plain CPU (rcam.cc StartShotCapture, shot.cc, tuning.cc, tet_model.cc, motion_model.cc),
// once per shot on the capture request path; no image data.  All functions here are pure.
//
// Stages (Google ELF vaddrs, libgcastartup.so 7.1.015):
//   per-shot Tuning   Rcam::StartShotCapture 0xc17968 (0xc18b5c..0xc18bec): copy of GetTuning 0xc02d78, then
//                       ShotParams.tripod_max_exposure_time_ms > 0 -> Tuning.physical_stability.tripod_max_exp
//                       0xce632c  ux-mode adjust (ux 4: max_overall_gain x2.5)
//                       0x125e1e8 max exposure from gyro speed (handheld) / 0x125e4d8 (tripod: gyro speed 0),
//                                 piecewise-linear (gyro rad/s -> ms) table, capped by exposure_time_range.max
//   scene motion      Shot ctor 0xc2a31c (0xc2ac58): !zsl && nonzsl_motion_ef_enabled -> max(motion, 0)
//   TetModel          0xc2e334: tripod && num_faces == 0 -> 0x125dd34 static tripod schedule; else
//                     GetPayloadBurstTetModel 0x125d850 (ux 4): motion >= 0 -> GenerateTetModelFromMotion 0x127d600,
//                     else the fixed ux-4 waypoint table
//   factorisation     options 0x126010c (Tuning, StaticMetadata); FactorizeTet 0x12886e0 / internal 0x128887c
//                     (log-interpolated waypoints, long-exposure-first, anti-banding snapping 10 / 8.33 ms,
//                     analog / digital split at max_analog_iso / iso_min)
//   frame count       0xc51114: Tuning noise model (std::function at Tuning+0x10; per-device functor) or the
//                     metering frame's DNG noise model -> variance x noise_variance_to_payload_frame_count x HDR
//                     ratio, rounded, clamped by InitParams.max_payload_frames, +1/6 margin;
//                     ShotParams.nonzsl_frame_count_override > 0 replaces it
//   build             Shot::BuildPayloadBurstSpec 0xc2e41c: max capture time (Tuning.max_handheld_shot_capture_
//                     time_ms or ShotParams.tripod_max_total_capture_time_ms), motion_ef: refit the count
//                     (>= 6) and refactorise with max exposure min(gyro max, capture time / n); digital gain = 1
//                     when Tuning.raw_payload_capture_params.allow_digital_gain_at_sensor == 0; n identical frames.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ns71plan {

// Tuning values the planner reads (read from libgcastartup.so at run time, see load_plan_tuning)
struct PlanTuning {
    std::string device;
    float t0 = 0;                    // Tuning+0x000 sensitivity (GetTuning per device)
    int lens_facing = 0;             // Tuning+0x08c (sensor 0)
    float allow_dgain = 0;           // Tuning+0x0b0 (raw_payload_capture_params.allow_digital_gain_at_sensor)
    float max_gain = 0;              // Tuning+0x0bc (max_overall_gain, ctor)
    float ux4_gain_scale = 0;        // 0xce632c: x2.5 for ux 4
    float noise_k = 0;               // Tuning+0x0c4 (noise_variance_to_payload_frame_count)
    float max_exp = 0;               // Tuning+0x0c8 (max_exposure_time_ms, GetTuning per device)
    bool antibanding = false;        // Tuning+0x0cc (apply_antibanding)
    float thr[4] = {0, 0, 0, 0};     // Tuning+0x0e8..0x0f4 physical_stability thresholds (rad/s)
    float max_handheld_ms = 0;       // Tuning+0x0f8 max_handheld_shot_capture_time_ms
    float tripod_max_exp = 0;        // Tuning+0x0fc tripod_max_exposure_time_ms
    // GetPayloadBurstTetModel / options constants
    float motion_k = 0, eighth = 0, k08 = 0;                 // min exposure = ((k / t0) * 0.125) * 0.8
    float mm_blur = 0, mm_gain_limit = 0, mm_gain_at_max = 0; // motion model (4, 40, 80)
    std::vector<std::pair<float, float>> ux4_tbl, tripod_tbl; // fixed waypoints
    float zero_one[2] = {0, 0};                               // (0, 1) first waypoint of the motion model
    float one = 0;                                            // 1.0 (motion model gain)
    float tripod_e4000 = 0, tripod_g4 = 0;                    // (fmaxnm(max_exp, 4000), 4)
    float inf_exp = 0, inf_gain = 0;                          // 99999, 256
    // FactorizeTet
    float tet_low_tol = 0, log_eps = 0, period_50 = 0, period_60 = 0;   // 0.9999, 1e-4, 10 ms, 8.333 ms
    // gyro max exposure 0x125e1e8
    float gy_k09 = 0, gy_1000 = 0, gy_e1000 = 0;
    float gy_exp[3][2] = {{0, 0}, {0, 0}, {0, 0}};           // (rear+OIS, rear, front) x (thr[2], thr[3])
    // frame count 0xc51114 / build 0xc2e41c
    float fc_signal = 0;             // 0.18
    int fc_min = 0;                  // 3
    int64_t fc_div6 = 0;             // magic multiplier of m / 6
    int min_frames = 0, min_frames_mfm = 0;   // 6, max(global 0x3edf54, 6)
    // noise model functor (Tuning+0x10 std::function): blueline-type constants or flame-type table
    int noise_kind = 0;              // 1: per-channel-pair constants, 2: per-channel doubles x ISO scale
    int ch_a[2] = {0, 0};            // channel ids selecting set A (0, 3)
    float nA[4] = {0, 0, 0, 0}, nB[4] = {0, 0, 0, 0};       // kind 1: (k5, k2, k4, k3) for set A / set B
    double fA[4] = {0}, fB[4] = {0}, fC[4] = {0}, fD[4] = {0};
    float fk = 0;
    bool ok = false;
};
// device: "blueline" / "crosshatch" (Pixel 3) or "flame" / "coral" (Pixel 4), main sensor (sensor_id 0).
bool load_plan_tuning(const std::string& lib_path, PlanTuning& t, std::string& err,
                      const std::string& device = "blueline");

struct TetModel {
    int n = 0;
    float e[16], g[16];              // waypoints (exposure time ms, overall gain)
};

struct PlanInput {
    // metering frame AeResults: final_tet[0] (+0x08, short), final_tet[1] (+0x0c, long); debug.num_faces (+0x60)
    float short_tet = 0, long_tet = 0;
    int num_faces = 0;
    // metering FrameMetadata: actual_analog_gain (+4), applied_digital_gain (+8), scene_flicker (+0x9c: 2 = 50 Hz,
    // 3 = 60 Hz), dng_noise_model_bayer (+0xa0: 4 x (scale, offset)) - the last only without a Tuning noise model
    float md_analog = 1, md_digital = 1;
    int scene_flicker = 0;
    float dng_noise[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // motion metering (StartShotCapture: caller-supplied or viewfinder analysis 0xc48368; -1 = unavailable)
    float motion_pix_per_ms = -1, gyro_rad_per_s = -1;
    // ShotParams (C++ defaults: motion_ef 0, tripod 0, total 6000, max exp 0, mfm 0, override 3, count -1)
    bool zsl = false;
    bool motion_ef = true;
    bool tripod = false;
    float tripod_max_total_ms = 6000;
    float tripod_max_exposure_ms = 0;
    bool allow_mfm = true;
    int merge_method_override = 3;
    int frame_count_override = 15;
    // InitParams.max_payload_frames (C++ default 16; the 7.1 app: rcam.max_burst_size, Pixel 3 5, Pixel 4 7)
    int max_payload_frames = 16;
    // StaticMetadata
    float exposure_range_max_ms = 0;  // exposure_time_range_ms.max (+0xa0)
    int iso_min = 50, max_analog_iso = 800;
    bool has_ois = true;
    int ux_mode = 4;                  // only Low Light (4) is reproduced
};

struct PlanFrame {
    float exposure_ms = 0, analog_gain = 1, digital_gain = 1;
};

struct PlanResult {
    bool ok = false;
    float max_exp_ms = 0;            // per-shot Tuning.max_exposure_time_ms (after the gyro / tripod stage)
    float max_gain = 0;              // per-shot Tuning.max_overall_gain (after the ux adjust)
    float motion = -1;               // scene motion given to the TetModel
    TetModel model;
    int noise_count = 0;             // frame-count rule result (before the override)
    float max_capture_ms = 0;
    bool refit = false;              // motion_ef capture-time refit happened
    std::vector<PlanFrame> frames;
    std::string note;
};

// stages (exposed for stage tests)
float gyro_max_exposure(const PlanTuning& t, float tripod_max_exp, float gyro, float cap, bool has_ois);
TetModel payload_tet_model(const PlanTuning& t, float max_exp, float max_gain, float motion, bool tripod_schedule);
int noise_frame_count(const PlanTuning& t, const PlanInput& in, float analog, float digital);

PlanResult plan(const PlanTuning& t, const PlanInput& in);

}  // namespace ns71plan
