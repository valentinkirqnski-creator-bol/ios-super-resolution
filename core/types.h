#pragma once
//
// The app's settings and preview image for the one processing engine left in FuzeFrame: our reproduction of
// Google Camera 6.3.017's SABRE (core/gcam63/sabre) and its GCam 6.3 finishing (core/gcam63/finish).
// Filled by Sources/Bridge/SRBridge.mm from the Swift tuning dictionary and the capture metadata, read by
// core/gcam63/sabre/sabre63_app.cpp. The engine itself (sabre63::EngineOptions) does not see this header.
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

    // GCam-style masks beside the output (post.py encoding): <stem>_gcam63emu_frame<k>_rejection_weight.png,
    // <stem>_gcam63emu_frame<k>_dilated_weight.png, <stem>_gcam63emu_fraction_of_frames_merged.png
    bool gcam63_sabre_save_mask = false;
    // JPEG output selected: the merge goes through the GCam 6.3 finishing port (core/gcam63/finish) and the engine
    // writes <stem>.gcam63.jpg beside the DNG (1x: + RAISR 2x -> 48 MP)
    bool gcam63_sabre_jpeg = false;
    // Robustness on (GCam's exact rejection) / off (no rejection: every frame merges with weight 1)
    bool gcam63_robustness = true;
    // Robustness tuning: every value < 0 = GCam 6.3's own value (bit-exact default path).
    // core/gcam63/sabre/sabre63_engine.h RobustnessTuning, README.md inventory.
    float gcam63_rob_mult_rgb = -1.f;
    float gcam63_rob_mult_green = -1.f;
    float gcam63_rob_green_ratio = -1.f;
    float gcam63_rob_boost = -1.f;
    float gcam63_rob_boost_var = -1.f;
    float gcam63_rob_motion_factor = -1.f;
    float gcam63_rob_unb_factor = -1.f;
    float gcam63_rob_unb_scale = -1.f;
    float gcam63_rob_unb_offset = -1.f;
    float gcam63_rob_dilate_div = -1.f;
    float gcam63_rob_noise_mult = -1.f;
    float gcam63_rob_wscale_mult = -1.f;
    // "Robustness stress test" (Settings): GCam 6.3's own alignment-corruption debug hook, exact (core/gcam63/sabre/
    // cpu/stress.h). SABRE runs twice on the same corrupted flow: <stem>_stress_robustON.dng (robustness on) and
    // <stem>_stress_robustOFF.dng (robustness off), + .gcam63.jpg each in JPEG mode, masks of the ON run.
    bool gcam63_stress = false;
    float gcam63_stress_p = 0.2f;       // corrupted tile fraction (GCam flag, vaddr 0x1ad11f8)
    float gcam63_stress_sigma = 1.0f;   // vector noise sigma in gray px (GCam flag, vaddr 0x1ad1270)
    std::string gcam63_lib_path;   // the user-imported libgcam_jni.so (6.3.017 arm64, md5-checked; read at run time)
    std::string gcam63_alu_path;   // Resources: sabre63_alu.bin (GPU-model tables)
};

}  // namespace hhsr
