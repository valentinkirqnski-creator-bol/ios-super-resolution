#pragma once
// RCam 6.1 MFM (core/rcam61): the app's only merge engine. Every capture (normal photos, night mode, astro; 12 / 48 MP
// sensors; RGGB / BGGR / GRBG / GBRG) goes through it: the burst's frames in, a linear DNG out. Own code end to end:
// shot setup, the 6.1 tile aligner, noise LUT, unblocker, guide + kernel covariance, rejection, dilate, accumulated
// weights, per-frame merge, base-frame merge, two bilateral denoise passes and the final pass; every tuning number is
// embedded (core/rcam61/mfm/cpu/tuning61.h), no library is read. Output scale 1x or 2x (Config::scale >= 1.5 -> 2x: the
// merge grid is twice the raw grid); Config::input_crop_zoom > 1 merges the centred crop (digital zoom). Frame 0 of the
// burst is the base frame; at most kRcam61MaxFrames frames are merged (the first ones).
//
// Outputs beside dng_path:
//   <dng_path>                    linear DNG (LinearRaw, 3 x 16 bit): the merged camera RGB. DNG input: the base DNG's
//                                 own camera / colour tags; captured frames: Make / Model / Orientation / ColorMatrix1 /
//                                 AsShotNeutral from the capture.
//   <stem>_robustness_fraction_of_frames_merged.png
//                                 with Config::robustness_save_mask (one 8-bit grey PNG at the guide size = half the
//                                 merged raw size): the accumulated weights as the fraction of the other frames merged
//                                 (white = every frame merged, black = reference only).
//   <stem>_reference.dng          with Config::rcam61_save_reference: the base frame alone through the same engine and
//                                 settings (no other frame merged). A stale file from an earlier run is removed first.
// Config::rcam61_enabled off: the output itself is the base frame alone through the engine (as the reference DNG).
// Device: Metal on Apple, the CPU elsewhere. Config::rcam61_exact: the exact path (the CPU, bit-identical to the
// reference implementation; needs Resources/rcam61/mfm61_alu.bin = Config::rcam61_alu_path); off = the GPU, mask exact, merges fast.
// Config::rcam61_grid_offset: per-frame tile-grid offset of the aligner (off = the reference behaviour).
// Config::rcam61_sharp_base: the sharpest of the burst's first 4 frames is the base frame (it is also the one
// <stem>_reference.dng, the output's metadata and tags come from); off = frame 0.
// Config::rcam61_prealign: one global shift + roll per frame before the tile aligner.
// Config::rcam61_rigid_flow: every flow tile carries a rotation as well (off = the reference's translation).
// Config::rcam61_centred_lookup: every flow lookup takes the tile whose centre is nearest (off = the reference lookup).
// Config::rcam61_hhsr_merge: the Wronski kernel merge (k_detail 0.17, k_denoise 1.0, k_stretch 3, k_shrink 1) replaces
// the per-frame merge, base merge and denoise passes; alignment and robustness stay the engine's (mfm/gpu/mfm61_wronski.h).
// Also for the reference pass. Its kernels are compiled into the Metal device only when it is on.
// No fallback: on failure an empty Image, the reason in *why.
#include "../pipeline.h"

#include <string>
#include <vector>

namespace hhsr {

constexpr int kRcam61MaxFrames = 15;

// the last burst's timing report as text (the app's debug log), then cleared; also after a failed burst
std::string rcam61_take_report();
// the reference of the last burst: its index in the burst as it was handed in (0 unless Config::rcam61_sharp_base)
int rcam61_last_base_index();
// how many frames the last burst's merge used (the saved reference frame does not count; 0 = none yet)
int rcam61_last_frames();
// the same burst's frame count map: how many of the other frames were merged, over the whole picture, gw x gh values.
// Empty (0 x 0) unless the 7.1 merge made the photo.
void rcam61_last_counts(std::vector<float>& others, int& gw, int& gh);

// DNG burst (the files themselves, capture order)
Image process_burst_rcam61_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why);
// captured frames (the app's loader: each frame's sensor values Image::dn, exposure time and ISO; the first call fills
// the Config with the burst's metadata: black / white levels, CFA, AsShotNeutral, NoiseProfile, camera tags)
Image process_burst_rcam61_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why);

}  // namespace hhsr
