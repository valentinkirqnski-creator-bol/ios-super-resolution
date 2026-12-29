// RCam 8.4.167 finishing, our own clean-room reproduction: MFM merge + burst DNG metadata -> JPEG, byte-identical
// to RCam's own finishing (the reference device's tuning) run in the ARM64 emulator (finish84.py / rcam84_mfm.exe).
//
//   FinishImage: MSL + AE + FinishRawParams (f84_ae) -> stage parameters (f84_params)
//   ProcessRaw (CPU path): front stages (f84_front) -> back stages (f84_back) -> u8 RGB at the merge size
//   optional ResampleRAISR2020 2x (f84_raisr) -> WriteJpgToMemory (f84_jpeg)
//
// All RCam data (tuning, AE training data, filters, tables) is read from the 8.4.167 library
// (md5 f5e5c600084a1f5cbd2214ad9884e179) at run time.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "f84_types.h"

namespace f84 {

// How the merge relates to the sensor (as rcam84_mfm.exe's modes):
//   kZoom2x      : MFM on the centre crop (sensor / 2) on its raw grid -> finish at crop size -> RAISR 2x
//   kZoom2x2xGrid: the same crop merged onto a 2x grid (merge = 2 x crop) -> finish at merge size, no upscale
//   k1x          : full frame -> finish at merge size, no upscale
//   kFull2x      : full frame merged onto a 2x grid (merge = 2 x sensor, mfm84 --mode full2x) -> finish at merge
//                  size, no upscale
enum class MergeMode { kZoom2x, kZoom2x2xGrid, k1x, kFull2x };

struct FinishStats {
    double ms_ae = 0, ms_params = 0, ms_processraw = 0, ms_raisr = 0, ms_jpeg = 0, ms_total = 0;
    int out_w = 0, out_h = 0;          // JPEG size
    bool raisr = false;                // enlarged with RAISR
    std::string note;                  // provenance / key per-shot values
};

// Fills ShotMeta from the burst directory (first DNG by name = base frame; raw decoded and cropped to the merge
// region of `mode`). raw_storage keeps the cropped base raw alive (ShotMeta::base_raw points into it).
// merge_w/merge_h: size of the merge that will be finished (used to check the mode).
bool shot_meta_from_burst(const std::string& burst_dir, MergeMode mode, int merge_w, int merge_h, ShotMeta& meta,
                          std::vector<uint16_t>& raw_storage, std::string& err);
// The same from an explicit base-frame DNG: RCam's frame selection (mfm84) may pick a base other than the first DNG
// by name, and RCam's finishing (AE, metadata) uses the SELECTED base frame.
bool shot_meta_from_dng(const std::string& base_dng, MergeMode mode, int merge_w, int merge_h, ShotMeta& meta,
                        std::vector<uint16_t>& raw_storage, std::string& err);

// The whole finishing. merge_rgb: interleaved RGB u16 (merge_w x merge_h, stride 3*merge_w), MFM levels
// (black meta.merge_black, white meta.merge_white). meta.final_w/h = 0: no upscale; else enlarged to that size.
bool finish84_to_jpeg(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                      std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats = nullptr,
                      std::vector<uint8_t>* rgb8_out = nullptr /* optional: final RGB before JPEG */,
                      const int16_t* luma_override = nullptr /* TEST ONLY: RCam's LumaDenoise output (padded
                                                                yuv_w x yuv_h i16) while LumaDenoise is open */,
                      std::vector<uint16_t>* release_merge = nullptr /* the vector merge_rgb points into: freed as
                                                                        soon as the finishing has its own copy */);

}  // namespace f84
