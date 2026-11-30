// SPDX-License-Identifier: Apache-2.0
// RawLens MFSR (Wronski 2019 / IPOL handheld multi-frame super-resolution, Vulkan compute):
// plain C++ port of the desktop CLI's default ("--tune app") path, i.e. RawLens
// tools/sr-pipeline cli/Main.kt merge() + stages/VulkanPipeline.run + stages/MobileMerge.
// The GPU work is the vendored srp Vulkan layer (core/rawlens/srp) running the unchanged
// RawLens GLSL compute shaders; only the Kotlin orchestration and the Kotlin-side CPU
// stages are re-implemented (core/rawlens/mfsr/*.cpp, same arithmetic and order). On the
// desktop it reproduces the CLI's merged.dng byte for byte (1x and 2x).
//
// Output mapping to the CLI's merged.dng (srp::DngWriteLinearRgb16, srp_dng.cpp):
//   code = lround(min(max(4096.f + v * 61439.f, 0.f), 65535.f))   (float arithmetic, v = rgb[i])
// with BlackLevel 4096 / WhiteLevel 65535, PhotometricInterpretation LinearRaw, plus the
// reference frame's ColorMatrix1 / AsShotNeutral / CalibrationIlluminant1 / Make / Model /
// Orientation (tools/rawlens_pc/mfsr_run.cpp shows the exact call). `rgb` already carries the
// CLI tail: NaN pixels zeroed (all three channels) and the RGGB normalisation flips undone,
// so writing it with that call reproduces merged.dng. Values are linear camera RGB,
// 0 = black level, 1 = white level, NOT white balanced (the colour-difference merge uses the
// AsShotNeutral gains internally and mfsr_finish.comp maps back to camera RGB), minus the
// per-burst black pedestal when one is detected; values may be < 0 or > 1.
//
// SPIR-V modules requested through SpirvFn (tools/rawlens_pc/gen_mfsr_spv.sh compiles them into
// core/rawlens/srp/spv/<name>.spv with the same -D variants as RawLens host/CMakeLists.txt;
// byte-identical to the RawLens desktop build's modules):
//   always:   raw_image colour_diff kern_pre kern_cov ref_stats ref_hf motion_field rob_means
//             rob_test rob_window unblocker noise_acc_img grey_fir_img merge_app merge_app_ref
//             mfsr_finish mfsr_divide pyr_img hess_img flow_up align_l2_img align_l2_tie
//             align_l2_tie64 align_l1_img align_l1_tie ica_img noise_even ca_warp
//   fp16 set (all 8 present + device stores R16F/RGBA16F => fp16 intermediates, the CLI default):
//             raw_image_h rob_means_h rob_test_h rob_window_h kern_pre_h kern_cov_h ref_stats_h ref_hf_h
//             (raw_image_h is only probed, never dispatched, as in the CLI)
//   packed fp16 accumulators (used with the fp16 set): merge_app_a merge_app_ref_a mfsr_divide_a
//   1x only:  rexture_fit green_gather green_normal_resident
//   masks:    img_dump (only with Params::keep_masks)
// (43 files in core/rawlens/srp/spv. If a twin set is missing the fp32 path runs instead,
// exactly like the CLI, but that changes the output: ship the whole folder.)
//
// Vulkan requirements: one compute queue; srp::Create enables no optional features or device
// extensions. Used: storage buffers (<= 12 bindings/dispatch), combined image samplers and
// storage images r32f / rgba32f, plus r16f / rgba16f for the fp16 set (r16f is a
// StorageImageExtendedFormats format; desktop drivers and MoltenVK accept it, the format is
// probed with vkGetPhysicalDeviceFormatProperties and the fp32 path is taken if unsupported),
// 128-byte push constants, GL_EXT_control_flow_attributes (no SPIR-V capability). Not used:
// atomics of any width, shaderFloat16 arithmetic, 16-bit storage, subgroup ops, 64-bit types.
// Every buffer is HOST_VISIBLE|HOST_COHERENT (HOST_CACHED preferred); images are device local.
// Under MoltenVK the instance is created with VK_KHR_portability_enumeration (srp_context.cpp);
// srp::Create does not enable VK_KHR_portability_subset on the device (MoltenVK tolerates it).
//
// Memory (12 MP burst, AMD iGPU / Windows, process working set peak): 1x ~1.0-1.1 GB,
// 2x ~1.3 GB. The design's big blocks (all unified memory on iOS): 1x frame loop ~1.19 GB of
// GPU allocations (rexturation fit planes 0.40 GB, packed accumulator 0.15 GB, green fit
// 0.12 GB, two upload slots + two RAW images 0.20 GB, pyramids 0.12 GB, ...); 2x finish =
// two full fp32 RGB output buffers (2 x 0.585 GB) + the 0.585 GB Result::rgb at download
// (img + rgb). srp pools freed resident buffers up to SRP_POOL_CAP_MB (getenv, default 512 MB
// off Android, 64 MB on Android); set SRP_POOL_CAP_MB=64 (or less) on iOS before calling Merge.
// Values do not depend on it.
//
// Threading / reentrancy: Merge creates and destroys its own srp::Context (VkInstance + device)
// per call and keeps no global state, so it may be called repeatedly in one process (verified
// bit-identical, no growth); do not run two Merges concurrently (memory budget; untested).
// FrameFn is called on the calling thread (reference, hot-pixel verification frames 1 and 2)
// and then for the comparisons on one worker thread at a time, never concurrently.
// ProgressFn is called on the calling thread only. All Vulkan calls are on the calling thread.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rawlens::mfsr {

struct BurstMeta {               // all frames share it (reference frame's DNG metadata)
  int width = 0, height = 0;     // raw sensor samples (even sizes recommended; odd sizes behave like
                                 // the CLI: the RGGB flip shifts the CFA phase and 1x skips the green fit)
  int cfa[4] = {0, 1, 1, 2};     // LibRaw colour codes of the 2x2 cell, row-major: 0 R, 1 G, 2 B
                                 // (RGGB, BGGR, GBRG, GRBG; iPhone 15 = BGGR)
  float black[4] = {0, 0, 0, 0}; // per CFA cell, same order (BlackLevel, fractional allowed;
                                 // the CLI reads the integer BlackLevel: pass that for parity).
                                 // Like DngRead / SrpReadDngNormalized, black[] is applied by position
                                 // AFTER the RGGB flip ((0,0)->black[0], (0,1)->black[1], (1,0)->black[3],
                                 // (1,1)->black[2]); identical when the four are equal.
  float white = 65535.f;
  double as_shot_neutral[3] = {1, 1, 1}; bool has_as_shot_neutral = false;  // colour-difference gains
                                 // G/R, G/B; missing/invalid -> (1, 1) like the CLI
};

// index 0 = reference; 1..n-1 comparisons in burst order. Fills width*height uint16 raw samples
// (row-major, sensor orientation, CFA as in BurstMeta). May be called more than once for the same
// index (hot-pixel verification reads frames 1 and 2 before the merge reads them again).
using FrameFn = std::function<bool(int index, std::vector<uint16_t>& raw)>;
// Returns the SPIR-V words of a module by base name (e.g. "merge_app_ref_a"), empty on failure.
using SpirvFn = std::function<std::vector<uint32_t>(const std::string& name)>;
// Stages: read, noise, merge (fraction = frames done / comparisons), finish, lateral_ca,
// download, tail, done.
using ProgressFn = std::function<void(const std::string& stage, float fraction)>;

struct Params {
  float scale = 1.f;             // 1 or 2 (any value >= 1 the CLI accepts); output = (int)(size * scale)
  bool keep_masks = false;       // fill Result::masks (adds one GPU sync per frame; values unchanged)
  // Everything else = CLI defaults (--tune app, Vulkan, Wronski, FIR7 grey, --lut auto, colour
  // difference auto, continuous motion, blur gamma 1, black pedestal, ghost grow, lateral CA,
  // noise evening, detail reconstruction, S.3, align v1, grain retention 0.5, rexturation and
  // resident green fit at 1x).
  //
  // Noise LUT Monte Carlo (NoiseLutGen.generate, splitmix64 + polar Gaussian, seed 0): the CLI
  // splits its trials into 4 * availableProcessors() RNG blocks, so the LUT (and therefore the
  // output, slightly) depends on the logical CPU count. 0 = std::thread::hardware_concurrency()
  // (the CLI's behaviour on the same machine); set a fixed value (e.g. 12 = the 12-thread
  // desktop the parity runs used) for device-independent output. Runs on min(lut_threads, cores).
  int lut_threads = 0;
  int lut_trials = 2000000;      // NoiseLutGen.DEFAULT_TRIALS (the CLI's SRP_LUT_TRIALS)
};

struct Result {
  int width = 0, height = 0;     // output = (int)(sensor size * scale), as the CLI
  std::vector<float> rgb;        // width*height*3 interleaved, TOP row first, sensor orientation (same
                                 // geometry as merged.dng); see the mapping to DNG codes above
  // Per comparison frame (masks[i] = frame i+1) robustness map, exactly the CLI's SRP_R_DUMP
  // r_XX files (the map BEFORE the blurry-frame weight: img_dump with 1/weight), flipped back to
  // the sensor orientation of `rgb`. mask_width = sensor width / 2, mask_height = sensor height / 2:
  // mask (x, y) covers sensor samples (2x..2x+1, 2y..2y+1) whatever the scale. Only if keep_masks.
  std::vector<std::vector<float>> masks; int mask_width = 0, mask_height = 0;
  std::string log;               // the CLI's console lines (noise, snr, tile, sharpness, pedestal, CA...)
};

bool Merge(int frame_count, const BurstMeta& meta, const FrameFn& frames, const SpirvFn& spirv,
           const Params& params, Result* out, std::string* err, const ProgressFn& progress = {});

}  // namespace rawlens::mfsr
