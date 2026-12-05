#pragma once
//
// The app's settings and preview image for the one processing engine in FuzeFrame: our reproduction of
// Google Camera 8.4.167's SABRE (core/gcam84/sabre) and its GCam 8.4 finishing (core/gcam84/finish).
// Filled by Sources/Bridge/SRBridge.mm from the Swift tuning dictionary and the capture metadata, read by
// core/gcam84/sabre/sabre84_app.cpp. The engine itself (sabre84::EngineOptions) does not see this header.
//
#include <cstdint>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace hhsr {

// Row-major image with interleaved channels (the in-app preview: sRGB-encoded RGB, 0..1).
struct Image {
    int h = 0;
    int w = 0;
    int c = 1;
    std::vector<float> data;

    Image() = default;
    Image(int h_, int w_, int c_ = 1) : h(h_), w(w_), c(c_), data((size_t)h_ * w_ * c_, 0.f) {}

    inline float &at(int y, int x, int ch = 0) { return data[((size_t)y * w + x) * c + ch]; }
    inline const float &at(int y, int x, int ch = 0) const { return data[((size_t)y * w + x) * c + ch]; }
    inline size_t size() const { return data.size(); }
};

// Progress callback: (stage name, fraction 0..1). Called from the processing thread.
using ProgressFn = std::function<void(const std::string &, float)>;

struct Config {
    // Output mode: scale <= 1.5 -> SABRE on the raw grid (1x: 12 MP; 2x zoom: 3 MP), else SABRE on the 2x output grid
    // (1x: 48 MP; 2x zoom: 12 MP).
    float scale = 1.0f;

    // Capture metadata for the output DNG's IFD0 (captured raw buffers only; imported DNGs carry their own tags).
    std::string camera_make;
    std::string camera_model;
    int orientation = 1;
    bool has_color_matrix = false;
    float color_matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    // ---- GCam 8.4.167 SABRE (core/gcam84/sabre/sabre84_app.cpp; README.md there)
    // GCam's accumulated robustness mask over all frames beside the output (post84.py encoding):
    // <stem>_gcam84emu_fraction_of_frames_merged.png (the only mask the app writes)
    bool gcam84_sabre_save_mask = false;
    // JPEG output: the merge goes through the GCam 8.4 finishing port (core/gcam84/finish) -> <stem>.gcam84.jpg,
    // finished at the merge size (gcam84_raisr: + RAISR2020 x2 at the 12MP setting)
    bool gcam84_sabre_jpeg = false;
    // GCam's shot-level frame selection (base frame, merge order, drops) before the merge (GCam's own behaviour)
    bool gcam84_frame_selection = true;
    // Robustness on (GCam's exact rejection) / off (no rejection: every frame merges with weight 1, the rest exact)
    bool gcam84_robustness = true;
    // Robustness tuning: every value < 0 = GCam 8.4's own value (bit-exact default path).
    // core/gcam84/sabre/sabre84_engine.h RobustnessTuning84, README.md inventory.
    float gcam84_rob_mult_rgb = -1.f;
    float gcam84_rob_mult_green = -1.f;
    float gcam84_rob_boost = -1.f;
    float gcam84_rob_boost_var = -1.f;
    float gcam84_rob_motion_factor = -1.f;
    float gcam84_rob_unb_factor = -1.f;
    float gcam84_rob_unb_scale = -1.f;
    float gcam84_rob_unb_offset = -1.f;
    float gcam84_rob_fvs_green = -1.f;
    float gcam84_rob_fvs_rgb = -1.f;
    float gcam84_rob_green_ratio = -1.f;
    float gcam84_rob_dilate_bias = -1.f;
    float gcam84_rob_dilate_div = -1.f;
    float gcam84_rob_noise_mult = -1.f;
    float gcam84_rob_wscale_mult = -1.f;
    // "Robustness stress test": GCam 8.4.167's own alignment-corruption debug hook, exact (core/gcam84/sabre/cpu/
    // stress84.h; ConvertAlignment 0x282c328), applied through EngineOptions::flow_hook. The hook's RNG restarts every
    // engine run, so a robustness ON and a robustness OFF run of the same burst see bit-identical corrupted flows.
    bool gcam84_stress = false;
    float gcam84_stress_p = 0.2f;       // corrupted tile fraction (GCam flag object, vaddr 0x5ccbf90)
    float gcam84_stress_sigma = 1.0f;   // vector noise sigma in gray px (GCam flag object, vaddr 0x5ccbfe8)
    // GCam's 2x digital zoom: the centre crop of the sensor (2016 x 1512 of 4032 x 3024), as GCam 8.4 computes it.
    // scale <= 1.5 (12MP): merged on its raw grid -> 3 MP (Google's real zoom2x); scale > 1.5 (48MP): merged onto the 2x
    // grid -> 12 MP (Google's Run with the 7 size patches, gcam84_sabre.exe --mode zoom2x_2xgrid).
    bool gcam84_zoom2x = false;
    // JPEG at the 12MP setting (scale <= 1.5): finished at the merge size, then GCam 8.4's ResampleRAISR2020 x2 (1x: 12 ->
    // 48 MP; 2x zoom: 3 -> 12 MP = GCam 8.4's own 2x shot). Ignored at 48MP; the DNG is not affected.
    bool gcam84_raisr = false;
    // JPEG: GCam 8.4's Night Sight finishing (its own FFCC AWB on the base frame + the Night Sight AE / look) instead of
    // the normal HDR+ finishing. Default on (the user's choice). The DNG is not affected.
    bool gcam84_nightsight = true;
    // Global pre-alignment before SABRE's alignment (NOT Google's algorithm; outputs stamped "+ global prealign").
    bool gcam84_prealign = false;
    // "Alignment from 88759c3" (NOT Google's): the old app's alignment replaces GCam 8.4's aligner (core/legacy88).
    bool gcam84_align88 = false;
    // "Alignment from 88759c3, rob84s grid" (NOT Google's; EngineOptions::align88_grid): 88759c3's tile field used 1:1
    // as the flow texture (no GCam aligner, no grid jitter, no median), frames exposure-matched as 88759c3 does.
    bool gcam84_align88_grid = false;
    // NOT Google's: disable GCam's unblocker (its map is all zero, so it never caps a frame's weight).
    bool gcam84_unblocker_off = false;
    // NOT Google's: SABRE's whole robustness (rejection, unblocker, dilate) replaced by Algorithm 6 (IPOL / Wronski et
    // al. ComputeRobustness; core/gcam84/sabre/cpu/alg6_84.h) on GCam's white-balanced, exposure-equalised frames.
    bool gcam84_alg6 = false;
    // Capture OIS state (Swift): -1 not applicable (imported DNGs), 0 off, 1 requested and supported (burst taken as
    // bracketed captures with lens stabilisation), 2 requested but not supported by the camera / format.
    int gcam84_ois = -1;
    int gcam84_ois_active_frames = 0, gcam84_ois_frames = 0;
    // Merge-kernel parameters (SABRE params p0 / p1 / p4 / p5); < 0 = GCam's per-shot value (bit-exact default path).
    float gcam84_k_detail = -1.f, gcam84_k_denoise = -1.f, gcam84_k_stretch = -1.f, gcam84_k_shrink = -1.f;
    // "Wronski merge" (NOT Google's): only SABRE's merge + normalise are replaced by the Wronski et al. kernel regression of
    // the app's commit 88759c3 (core/gcam84/wronski); GCam's frame selection, alignment (+ prealign), robustness masks,
    // DNG and finishing are unchanged; GCam's resolve only with gcam84_wronski_resolve (below). Its kernel: k_detail /
    // k_denoise / k_stretch / k_shrink FIXED (no SNR auto-tune; 88759c3's own SNR lerp still sets D_th / D_tr). The SABRE kernel overrides above do not reach its output.
    bool gcam84_wronski = false;
    float gcam84_wronski_k_detail = 0.17f, gcam84_wronski_k_denoise = 1.0f, gcam84_wronski_k_stretch = 3.0f,
          gcam84_wronski_k_shrink = 1.0f;
    // "GCam resolve after Wronski": false (default) = the Wronski merge goes to the DNG as is (only GCam's output gain,
    // black / white level and rounding; 88759c3's DNG style); true = GCam's resolve runs on it (re-demosaic blend where
    // GCam merged few frames + green-imbalance averaging: softer / "denoised").
    bool gcam84_wronski_resolve = false;
    // Alignment tile size: 0 = GCam's SNR curve (exact path; 16 in daylight, 32 / 64 in low light), else forced 16 / 32 / 64.
    int gcam84_align_tile = 0;
    // JPEG look in the GCam 8.4 finishing (NOT GCam; 1 = GCam's own finishing byte for byte; JPEG only):
    float gcam84_look_saturation = 1.f;   // 0 .. 2, U / V of the 3D colour LUT about neutral
    float gcam84_look_contrast = 1.f;     // 0.5 .. 1.5, S-curve on Y through mid-grey
    float gcam84_nr_luma = 1.f;           // 0 .. 3, x LumaDenoise noise variances
    float gcam84_nr_chroma = 1.f;         // 0 .. 3, x ChromaDenoise noise variances
    std::string gcam84_lib_path;   // the user-imported libgcastartup.so (8.4.167 arm64, md5-checked; read at run time)
    std::string gcam84_alu_path;   // Resources: gcam84/sabre84_alu.bin (GPU-model tables, zlib-packed)
};

}  // namespace hhsr
