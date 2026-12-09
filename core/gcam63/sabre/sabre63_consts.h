// sabre63_consts.h - the GCam 6.3.017 scalars the SABRE ROBUSTNESS path needs (core/rob63s), as named constants.
//
// The 6.3 engine this code comes from (git f2b29a7, core/gcam63/sabre) read them at run time from Google's
// libgcam_jni.so (6.3.017 arm64, md5 6e0c8ea2fa3a28e2f913458ea2b0bc16) by virtual address (cpu/libdata.h). They were
// read ONCE from that file (tools/gcam63_sabre/read_consts63.py) and are compiled in here, so the robustness needs no
// library at run time. Only these scalars: no tables, no alignment or finishing data.
// The float bit patterns are given so a reader can check them; every literal below rounds to exactly that pattern.
#pragma once

namespace sabre63 {
namespace consts {

// rejection: color_difference_multiplier (x = RGB distance, y = green-only distance)
constexpr float kColorDiffRgb = 0.15f;          // GCam 6.3.017 value (vaddr 0x16eda8, bits 0x3e19999a)
constexpr float kColorDiffGreen = 1.5f;         // GCam 6.3.017 value (vaddr 0x16edac, bits 0x3fc00000)
// rejection: extra_motion_robustness_boost and motion_robustness_boost_variance_threshold
constexpr float kMotionBoost = 6.0f;            // GCam 6.3.017 value (vaddr 0x16f1f0, bits 0x40c00000)
constexpr float kMotionBoostVar = 25.0f;        // GCam 6.3.017 value (vaddr 0x16f1f4, bits 0x41c80000)
// rejection: extra_motion_robustness_motion_threshold = (kFlowScaleRef / guide width) x kMotionThresh
constexpr float kMotionThresh = 1.0e-4f;        // GCam 6.3.017 value (vaddr 0x16f1f8, bits 0x38d1b717)
// rejection: unblocker_reduction_threshold = (kFlowScaleRef / guide width) x kUnblockerReduction
constexpr float kUnblockerReduction = 1.0e-4f;  // GCam 6.3.017 value (vaddr 0x1705e0, bits 0x38d1b717)
// reference guide width of the two flow-variation thresholds above
constexpr float kFlowScaleRef = 2016.0f;        // GCam 6.3.017 value (vaddr 0x170718, bits 0x44fc0000)
// unblocker (CPU): clamp(scale x (m - offset), 0, 1)
constexpr float kUnblockerScale = 0.2f;         // GCam 6.3.017 value (vaddr 0x170b60, bits 0x3e4ccccd)
constexpr float kUnblockerOffset = 0.45f;       // GCam 6.3.017 value (vaddr 0x170800, bits 0x3ee66666)
// guide: force_reference_color_rgb = (EstimateSnr <= this); "movz w, #0x4120, lsl #16" in the code
constexpr float kForceRgbSnr = 10.0f;           // GCam 6.3.017 value (vaddr 0x144c650, bits 0x41200000)
// EstimateSnr: signal level used when the mean signal level is missing (< 0; mean_signal_level never returns that)
constexpr float kMissingSignalLevel = 0.18f;    // GCam 6.3.017 value (vaddr 0x170700, bits 0x3e3851ec)

}  // namespace consts
}  // namespace sabre63
