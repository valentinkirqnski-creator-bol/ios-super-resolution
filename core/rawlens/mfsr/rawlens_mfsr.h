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
  // Alignment tile size override (FuzeFrame addition): 16 / 32 / 64 replaces the SNR choice (64 at SNR <= 14 dB,
  // 32 at <= 22, else 16); 0 = RawLens's SNR rule. The pyramid keeps RawLens's [T, T, T, T/2] plan; the kernel
  // shaping still follows the SNR.
  int tile_size = 0;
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

// ======================================================================================
// Analysis-only entry point: RawLens's registration + rejection without its merge.
//
// Analyze runs exactly Merge's front end (ingest, hot pixels, SceneNoise, noise LUT, SNR / tile
// size, reference stats, GPU alignment, MotionField regularisation, rob_means / rob_test (S.3,
// unblocker, ghost seed), ghost grow, 5x5 min with ghost cap, blurry-frame weight) in the same
// order with the same shaders, and skips everything that only builds the image (colour diff,
// kernel covariances, merge_app accumulation, green fit, rexturation, noise evening, the final
// reference gather, divide/finish, lateral CA, download). The flows and weights it returns
// are bit-identical to what Merge feeds merge_app.comp for the same burst (verified against
// the CLI's SRP_R_DUMP flow_XX / r_XX and against Merge). They do not depend on Params::scale.
//
// GEOMETRY, all in SENSOR orientation (the raster FrameFn delivers; RawLens works on an
// RGGB-flipped copy and this API undoes that flip, see "flip" below). Continuous raw
// coordinates: sample (x, y) covers [x, x+1) x [y, y+1), its centre is (x + 0.5, y + 0.5).
//
// Flow (FrameAnalysis::flow), one vector per tile, in RAW sensor pixels (full resolution, not
// guide/half-res units):
//   * tile size T = Analysis::tile_size (16 / 32 / 64 from the SNR), stride T (no overlap),
//     grid tiles_x = ceil(W / T), tiles_y = ceil(H / T) (RawLens pads the frame to a multiple of T).
//   * tile (i, j) (column i, row j; flow[(j * tiles_x + i) * 2 + {0, 1}]) has its centre at sensor
//       x = (i + 0.5) * T - grid_offset_x,   y = (j + 0.5) * T - grid_offset_y
//     grid_offset_* = Analysis::grid_offset_x/y = (tiles * T - size) on an axis RawLens flips for
//     this CFA, else 0 (the padding lies past the far edge of RawLens's flipped frame, i.e. before
//     sensor 0 on a flipped axis). iPhone BGGR flips both axes; 4032x3024 has grid_offset_y = 16
//     at T = 32 and 48 at T = 64 (3024 is not a multiple of either), none at T = 16; x is 0.
//   * sign: the reference position p maps to the comparison-frame position  m = p + F(p).
//   * interpolation (merge_app.comp and rob_test.comp): F(p) is the uniform cubic B-spline
//     (weights ((1-t)^3, 4-6t^2+3t^3, 1+3t+3t^2-3t^3, t^3)/6) of the 4x4 tiles around
//       g = (p.x + grid_offset_x) / T - 0.5,  (p.y + grid_offset_y) / T - 0.5,
//     base = floor(g), taps base-1..base+2 with indices CLAMPED to [0, tiles-1] (edge repeat),
//     t = g - base. Not point sampling, not bilinear: it is an approximating spline, so F at a
//     tile centre is not the tile's vector. The vectors are already regularised (MotionField:
//     5x5 median start + 160 Jacobi iterations of the Charbonnier-weighted smoothness against
//     the Hessian-confidence data term), exactly what RawLens merges with.
//   * flip: on a flipped axis RawLens's internal flow is the negative and its tile order reversed;
//     both are undone here (internal tile k -> sensor tile tiles-1-k, component -> -component).
//
// Weight (FrameAnalysis::weight), the robustness map the merge multiplies the frame's samples
// by, one value per guide pixel = per sensor 2x2 CFA cell: r_width = W/2, r_height = H/2,
// weight[gy * r_width + gx] belongs to sensor samples (2gx..2gx+1, 2gy..2gy+1), centre
// (2gx + 1, 2gy + 1) in continuous raw coordinates. Value = blur_weight * min(min5x5(R),
// 1 - ghost) where R = rob_test (Wronski Eq. 6-8 with the noise LUT correction, s1/s2 by
// motion strength, S.3, unblocker cap) and ghost = the grown ghost mask (open + dilate by
// T/2 + 3 guide px); it is stored as fp16 on the GPU (values are fp16-representable) and is
// in [0, blur_weight]. blur_weight (FrameSharpness, gamma 1) is included in `weight` and
// also reported alone.
//   How merge_app.comp applies it, per output pixel (hx, hy) at scale s (sensor terms):
//     p = ((hx + 0.5) / s, (hy + 0.5) / s)                       raw position in the REFERENCE
//     q = clamp(p / 2 - 0.5, 0, (r_width-1, r_height-1)); lo = floor(q); hi = min(lo + 1, size - 1);
//     r = bilinear(weight at lo/hi, fract(q))                       (sampled at p, not at m)
//     if r <= 0 the frame adds nothing at this output pixel; m = p + F(p); if m is outside
//     [0, W) x [0, H) it adds nothing either.
//     R and B: every kernel tap weight is multiplied by r (numerator and denominator).
//     G: weight = pi * sqrt(det(frame kernel covariance)) * r * green_weight, value = that
//     weight * the frame's interpolated green at m. So green carries one extra PER-FRAME SCALAR,
//     green_weight (LumaFrameWeights, grain retention 0.5: 0.5 + 0.5 * n / min(n, 6) for the
//     <= 6 evenly spaced "kept" frames, 0.5 for the others); R/B do not.
//   The reference frame is merged with r = 1 everywhere (green x reference_green_weight); where
//   the bilinear `coverage` (sum over comparisons of the weight BEFORE blur_weight, kept in fp32,
//   Analysis::coverage, same grid) is < 4, the reference's kernel covariance is halved
//   (inv = 0.5 / det, i.e. a wider kernel). Other per-frame consumers of `weight` in Merge (not
//   needed by an independent merge): noise evening (weight x green_weight), the 1x green fit and
//   rexturation statistics.
struct FrameAnalysis {
  int tiles_x = 0, tiles_y = 0;
  std::vector<float> flow;       // tiles_y * tiles_x * 2 (dx, dy), raw sensor px, see above
  int r_width = 0, r_height = 0;
  std::vector<float> weight;     // r_height * r_width, robustness x blur_weight, see above
  float blur_weight = 1.f;       // FrameSharpness weight min(1, E / E_ref) (already inside `weight`)
  float green_weight = 1.f;      // per-frame factor on the green channel only (LumaFrameWeights)
};

struct Analysis {
  int width = 0, height = 0;     // sensor
  int tile_size = 0;             // T
  int tiles_x = 0, tiles_y = 0;  // flow grid (same for every frame)
  int grid_offset_x = 0, grid_offset_y = 0;
  int r_width = 0, r_height = 0; // weight grid (W/2 x H/2)
  std::vector<FrameAnalysis> frames;  // comparison frames 1..n-1 in order
  std::vector<float> coverage;   // r_height * r_width, sum of the pre-blur weights (reference fallback)
  float reference_green_weight = 1.f;
  float snr = 0.f;               // estimated reference SNR in dB (before the [6, 30] clip)
  // Also read by RawLens's merge (listed for completeness, not needed by another merge):
  float wb[2] = {1.f, 1.f};      // colour-difference gains G/R, G/B (AsShotNeutral)
  double noise_alpha[4] = {}, noise_beta[4] = {};  // SceneNoise var = a x + b, order R, G1, B, G2
  float k_detail = 0, k_denoise = 0, d_th = 0, d_tr = 0;  // RawLens kernel shaping (app tuning)
  std::string log;
};

// Params::scale and keep_masks are ignored (the analysis is scale independent).
bool Analyze(int frame_count, const BurstMeta& meta, const FrameFn& frames, const SpirvFn& spirv,
             const Params& params, Analysis* out, std::string* err, const ProgressFn& progress = {});

}  // namespace rawlens::mfsr
