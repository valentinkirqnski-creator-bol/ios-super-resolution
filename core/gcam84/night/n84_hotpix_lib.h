// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09; nightsight84.exe, bit-exact vs Google) for
// the app's Night Sight mode (core/nightsight84_app.h).
// n84_hotpix_lib.h - the hot-pixel constants GCam 8.4.167 uses, read from libgcastartup.so at run time.
#pragma once
#include <cstddef>
#include <functional>
#include <string>

namespace n84 {

struct HotPixelTuning {
    float t_lo = 0, t_hi = 0;         // DetectHotPixels params (ProcessCaptureBaseFrame: mov/movk x9 0x1ecab00/0x1ecab04)
    int kth_base = 0;                 // max_hot_pixels_in_neighborhood: 2 (mov w8 0x1ecab10), +1 when burst mode 2
    float burst_exp_ms[2] = {0, 0};   // BeginPayloadFrames shot+0x128: any frame exposure > [0] -> 2, > [1] -> 1
                                      // (data 0x3646f0 via adrp/ldr 0x1ecdacc/0x1ecdafc)
    float burst_t_lo = 0;             // burst detector t_lo (movz/movk 0x1fc5aa0/0x1fc5aa4: 1.3)
    float burst_t_hi_per_frame = 0;   // burst detector t_hi = N x this (fmov 0x1fc5ad4: 1.5)
    bool suppress_hot_pixels = true;  // Tuning+0x194 (GetTuning, blueline: 1 - an input, see README)
};

bool load_hotpix_tuning(const std::string& lib_path, HotPixelTuning& t, std::string& err);

// shot+0x128 (BeginPayloadFrames 0x1ecdab0..0x1ecdb88) from the BurstSpec frame exposure times (ms)
int hot_pixel_burst_mode(const HotPixelTuning& t, size_t n, const std::function<float(size_t)>& exposure_ms);

}  // namespace n84
