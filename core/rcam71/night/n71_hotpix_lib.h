// n71_hotpix_lib.h - the hot-pixel constants RCam 7.1.015 uses, read from libgcastartup.so at run time.
#pragma once
#include <cstddef>
#include <functional>
#include <string>

namespace n71 {

struct HotPixelTuning {
    float t_lo = 0, t_hi = 0;       // DetectHotPixels params (ProcessCaptureBaseFrame: adrp/ldr d0 0xc2d6ac/0xc2d6b0)
    int kth_base = 0;               // k = 2 (mov w8 0xc2d6d8), +1 when shot+0xae0 (cinc 0xc2d6dc)
    float burst_exp_ms = 0;         // BeginPayloadFrames: shot+0xae0 = any BurstSpec exposure > this (GOT 0x23c9260,
                                    // adrp/ldr 0xc2ff14/0xc2ff18; 1000 ms)
    float burst_t_lo = 0;           // burst detector t_lo (movz 0xcccaa0: 1.5)
    float burst_t_hi_per_frame = 0; // burst detector t_hi = N x this (fmov s0, wzr 0xcccac8: 0)
    int burst_kth = 0;              // burst detector k (mov w11 0xcccad0: 3)
};

bool load_hotpix_tuning(const std::string& lib_path, HotPixelTuning& t, std::string& err);

// shot+0xae0 from the BurstSpec frame exposure times (ms)
bool hot_pixel_burst_mode(const HotPixelTuning& t, size_t n, const std::function<float(size_t)>& exposure_ms);

}  // namespace n71
