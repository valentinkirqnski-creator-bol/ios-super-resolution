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
    // Output mode: scale <= 1.5 -> SABRE 1x (12 MP merge; JPEG: finishing + RAISR 2x -> 48 MP),
    // else SABRE on the 2x output grid (48 MP).
    float scale = 1.0f;

    // Capture metadata for the output DNG's IFD0 (captured raw buffers only; imported DNGs carry their own tags).
    std::string camera_make;
    std::string camera_model;
    int orientation = 1;
    bool has_color_matrix = false;
    float color_matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    // ---- GCam 8.4.167 SABRE (core/gcam84/sabre/sabre84_app.cpp; README.md there)
    // GCam-style masks beside the output (post84.py encodings): <stem>_gcam84emu_frame<k>_rejection_weight.png,
    // _frame<k>_dilated_weight.png, _fraction_of_frames_merged.png, _merge_count_map.png
    bool gcam84_sabre_save_mask = false;
    // JPEG output: the merge goes through the GCam 8.4 finishing port (core/gcam84/finish) -> <stem>.gcam84.jpg
    // (1x: finishing at 12 MP + RAISR 2x -> 48 MP; 2x: the 48 MP merge as is)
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
    std::string gcam84_lib_path;   // the user-imported libgcastartup.so (8.4.167 arm64, md5-checked; read at run time)
    std::string gcam84_alu_path;   // Resources: gcam84/sabre84_alu.bin (GPU-model tables, zlib-packed)
};

}  // namespace hhsr
