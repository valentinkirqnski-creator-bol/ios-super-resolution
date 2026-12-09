// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src/ns84_plan.h (2026-12-09 21:1x; bit-exact vs Google / the JVM oracle) for
// the app's Night Sight / Astrophotography mode (core/nightsight84_app.h).
// ns84_plan.h - GCam 8.4.167 shot planner (Shot::BuildPayloadBurstSpec 0x1ecbb7c), clean-room reproduction:
// the metering frame's AE results + motion metering + ShotParams (ux_mode, tripod, capture-time caps) +
// BuildPayloadBurstSpecOptions -> the payload BurstSpec (per-frame exposure time, analog / digital gain, type).
//
// Where GCam runs it: plain CPU (shot.cc / burst_builder.cc / tet_model.cc / motion_model.cc), once per shot on the
// capture request path (microseconds); no image data.  All functions here are pure (inputs -> outputs, no state).
//
// Stages (Google vaddrs):
//   scene motion          0x1ecb9d4  LiveHdrMetadata filtered_motion_speed x hypot(4032,3024)/hypot(Tuning+0xd0/0xd4)
//   TetModel              0x1ecb8cc  tripod (ShotParams+0x121) -> 0x29735b8 static tripod schedule;
//                                    else GetPayloadBurstTetModel 0x2972f00(motion, Tuning, ux_mode):
//                                    ux 4 -> GenerateTetModelFromMotion 0x299d978 (or 0x297349c when no motion)
//   TET factorisation     0x2a5d280 / 0x2a5d408 (FactorizeTet / FactorizeTetInternal: log-interpolated waypoints,
//                                    long-exposure-first, frame-rate snapping), options 0x297425c (Tuning)
//   request               0x280b9ac  (exposure, analog = min(gain, max analog), digital = gain / analog)
//   frame list            0x2808690  (one payload request; shasta bracketing when ShotParams.shasta_enabled)
//   frame count ranges    0x28089a8  keep count (options.max_frame_count or per merge method 0x1ef4b44)
//   max capture time      0x280ac30  Tuning+0x184 or ShotParams.tripod_max_total_capture_time_ms, night_factor
//                                    blend in absl::Duration arithmetic
//   Build                 0x2807f08  fit the counts / max exposure into the capture time (0x2807ac0, 0x2807e00,
//                                    0x2807184), emit round-robin 0x29075c0
//   post                  0x1ecc5xx  +0x44 = 1, digital gain = 1 when Tuning+0x100 == 0
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ns84plan {

// Tuning values the planner reads (blueline; read from libgcastartup.so at run time, see load_plan_tuning)
struct PlanTuning {
    float t0 = 0;              // Tuning+0x000 (17.6108)  GetTuning blueline 0x297720c/0x2977210
    int motion_res[2] = {0, 0};// Tuning+0x0d0/0x0d4 (64, 48)  ctor 0x29742ec <- data 0x363430
    bool apply_dgain = false;  // Tuning+0x100 (blueline 0: digital gain forced to 1)  GetTuning 0x2976910 (wzr)
    float max_gain = 0;        // Tuning+0x10c (102)  ctor 0x2974340
    float max_exp_ms = 0;      // Tuning+0x150 (200)  GetTuning blueline 0x2977260
    bool fps_snap = false;     // Tuning+0x154 (blueline 1)  GetTuning 0x29767f8
    float max_shot_ms = 0;     // Tuning+0x184 (6000)  ctor 0x29743c0 <- data 0x36beb0
    float motion_k = 0;        // 10.9748955 (0x297427c area: movz/movk 0x2974260/0x2974264)
    float eighth = 0, k08 = 0; // 0.125 (fmov 0x297427c), 0.8 (movz/movk 0x297426c/0x2974280)
    // motion TetModel options for ux 4 (0x2972f00 case 4): (4, 40) data 0x364b58, 80 (mov 0x2973xxx)
    float mm_blur_px = 0, mm_gain_limit_exp = 0, mm_gain_at_max_exp = 0;
    // TetModel waypoint tables (8-byte (exposure ms, gain) pairs in .rodata)
    std::vector<std::pair<float, float>> tripod_tbl, default_tbl, ux136_tbl;
    float inf_exp = 0, inf_gain = 0;      // 99999, 256 (the last-waypoint floors)
    float tet_low_tol = 0;                // 0.9999 (FactorizeTetInternal)
    float log_eps = 0;                    // 1e-4
    float fps_ms = 0;                     // 1000 (frame period = 1000 / fps)
    float shasta_default = 0;             // 4 (0x28086fc)
    float fit_tol = 0, fit_eps = 0;       // 1.000001 (0x2807e00), 1e-6 (0x2807184)
    int keep_count[4] = {0, 0, 0, 0};     // per merge method 0x1ef4b44 (6, 11, 6, 8)
    float hyp_w = 0, hyp_h = 0;           // 4032, 3024 (motion normalisation, 0x1ecba5c)
    std::string device;
    bool ok = false;
};
// device: GetTuning module whose planner values are used: "blueline" / "crosshatch" (Pixel 3, default) or "flame" /
// "coral" (Pixel 4, main sensor: Tuning+0 = 18.28, Tuning+0x150 = 333 ms; every other planner value equal).
bool load_plan_tuning(const std::string& lib_path, PlanTuning& t, std::string& err,
                      const std::string& device = "blueline");

struct TetModel {
    int n = 0;
    float e[16], g[16];        // waypoints (exposure time ms, overall gain)
};

struct PlanInput {
    // metering frame AeResults (FrameMetadata+0x670): mode_result[0 short / 1 long].final_tet
    float short_tet = 0, long_tet = 0;
    // FrameMetadata+0x94 / +0x98 (frame-rate snapping inputs of FactorizeTet), +0x000 exposure time (ms)
    float md94 = 0, md98 = 0, md_exposure_ms = 0;
    // LiveHdrMetadata (FrameMetadata+0x354): night_factor +0xc, filtered_motion_speed_pix_per_ms +0x20
    float night_factor = -1, motion_speed = -1;
    // ShotParams
    int ux_mode = 4;
    bool motion_ef_enabled = true, tripod = false;
    float tripod_max_total_ms = 6000;
    bool allow_sabre = false, allow_spatial_rgb = false;
    int merge_method_override = 4;
    bool shasta_enabled = false, shasta_force = false;     // shasta paths: only "off" is reproduced
    float shasta_factor = 0;
    // StaticMetadata: frame_readout_time_ms (+0x178), max analog gain = max_analog_iso / iso_range.min
    float readout_ms = 0, max_analog_iso = 800, min_iso = 50;
    // BuildPayloadBurstSpecOptions
    float opt_max_exp_ms = -1, opt_max_total_ms = -1;
    int opt_max_frames = -1, opt_min_short = 6, opt_min_brk = 0, opt_max_short = 12, opt_max_brk = 3;
    bool opt_include_ultra_short = false;
    bool has_md70 = false;     // FrameMetadata+0x70 vector non-empty (forces the non-tripod model)
    float zoom = 1;            // only for the merge-method chooser with allow_spatial_rgb
};

struct PlanFrame {
    float exposure_ms = 0, analog_gain = 1, digital_gain = 1;
    int type = 1;              // BurstFrameType: 1 payload, 3 bracketing (shasta)
};

struct PlanResult {
    bool ok = false;
    TetModel model;
    float motion = -1;         // scene motion given to the TetModel (-1 = none)
    float max_capture_ms = 0;  // after the options cap
    int keep = 0, merge_method = 0;
    std::vector<PlanFrame> frames;
    std::string note;
};

// the stages (exposed for the stage oracles)
float scene_motion(const PlanTuning& t, const PlanInput& in);
TetModel payload_tet_model(const PlanTuning& t, float motion, int ux_mode, bool tripod);
double max_capture_time_ms(const PlanTuning& t, const PlanInput& in, int keep);

PlanResult plan(const PlanTuning& t, const PlanInput& in);

}  // namespace ns84plan
