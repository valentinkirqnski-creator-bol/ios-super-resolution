// mfm63_consts.h - the RCam 6.3.017 scalars the MFM ROBUSTNESS path needs (core/rob63s), as named constants.
//
// The 6.3 engine this code comes from (git f2b29a7, core/rcam63/mfm) read them at run time from Google's
// librcam_jni.so (6.3.017 arm64, md5 6e0c8ea2fa3a28e2f913458ea2b0bc16) by virtual address (cpu/libdata.h). They were
// read ONCE from that file (tools/rcam63_mfm/read_consts63.py) and are compiled in here, so the robustness needs no
// library at run time. Only these scalars: no tables, no finishing data; the alignment tile-size curve (4 points) for the 6.3 aligner.
// The float bit patterns are given so a reader can check them; every literal below rounds to exactly that pattern.
#pragma once

namespace mfm63 {
namespace consts {

// rejection: color_difference_multiplier (x = RGB distance, y = green-only distance)
constexpr float kColorDiffRgb = 0.15f;          // RCam 6.3.017 value (vaddr 0x16eda8, bits 0x3e19999a)
constexpr float kColorDiffGreen = 1.5f;         // RCam 6.3.017 value (vaddr 0x16edac, bits 0x3fc00000)
// rejection: extra_motion_robustness_boost and motion_robustness_boost_variance_threshold
constexpr float kMotionBoost = 6.0f;            // RCam 6.3.017 value (vaddr 0x16f1f0, bits 0x40c00000)
constexpr float kMotionBoostVar = 25.0f;        // RCam 6.3.017 value (vaddr 0x16f1f4, bits 0x41c80000)
// rejection: extra_motion_robustness_motion_threshold = (kFlowScaleRef / guide width) x kMotionThresh
constexpr float kMotionThresh = 1.0e-4f;        // RCam 6.3.017 value (vaddr 0x16f1f8, bits 0x38d1b717)
// rejection: unblocker_reduction_threshold = (kFlowScaleRef / guide width) x kUnblockerReduction
constexpr float kUnblockerReduction = 1.0e-4f;  // RCam 6.3.017 value (vaddr 0x1705e0, bits 0x38d1b717)
// reference guide width of the two flow-variation thresholds above
constexpr float kFlowScaleRef = 2016.0f;        // RCam 6.3.017 value (vaddr 0x170718, bits 0x44fc0000)
// unblocker (CPU): clamp(scale x (m - offset), 0, 1)
constexpr float kUnblockerScale = 0.2f;         // RCam 6.3.017 value (vaddr 0x170b60, bits 0x3e4ccccd)
constexpr float kUnblockerOffset = 0.45f;       // RCam 6.3.017 value (vaddr 0x170800, bits 0x3ee66666)
// guide: force_reference_color_rgb = (EstimateSnr <= this); "movz w, #0x4120, lsl #16" in the code
constexpr float kForceRgbSnr = 10.0f;           // RCam 6.3.017 value (vaddr 0x144c650, bits 0x41200000)
// EstimateSnr: signal level used when the mean signal level is missing (< 0; mean_signal_level never returns that)
constexpr float kMissingSignalLevel = 0.18f;    // RCam 6.3.017 value (vaddr 0x170700, bits 0x3e3851ec)

// ---- "RCam 6.3 Alignment (exact)" (Config::rcam63_align_enabled): the alignment tile-size curve (AlignOptions tile,
// mfm_align_tile_size), piecewise linear over the EstimateSnr value: 4 points (x, tile). Read once from the same
// library (git f2b29a7 cpu/libdata.h kTile* addresses; rob63_test/align63/consts/rd.cpp, md5 checked). x0 and x2 are
// the engine's nextafterf(value, 0) of the stored 0.5 / 2.7.
constexpr float kAlignTileX0 = 0.49999997f;     // nextafterf(fmov #0.5 at 0x148f56c, 0), bits 0x3effffff
constexpr int kAlignTileY0 = 32;                // RCam 6.3.017 value (vaddr 0x171a20)
constexpr float kAlignTileX1 = 0.5f;            // RCam 6.3.017 value (vaddr 0x171a24, bits 0x3f000000)
constexpr int kAlignTileY1 = 64;                // RCam 6.3.017 value (mov w8 at 0x148f588)
constexpr float kAlignTileX2 = 2.69999981f;     // nextafterf(2.7f at 0x17071c, 0), bits 0x402ccccc
constexpr int kAlignTileY2 = 64;                // RCam 6.3.017 value (vaddr 0x170d40)
constexpr float kAlignTileX3 = 2.70000005f;     // RCam 6.3.017 value (vaddr 0x170d44, bits 0x402ccccd)
constexpr int kAlignTileY3 = 16;                // RCam 6.3.017 value (mov w8 at 0x148f5b0)

}  // namespace consts
}  // namespace mfm63
