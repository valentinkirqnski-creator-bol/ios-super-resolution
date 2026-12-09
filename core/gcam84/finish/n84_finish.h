// GCam 8.4.167 Night Sight finishing, our own clean-room reproduction: SABRE merge + burst DNGs -> the JPEG GCam's
// own code produces for a Night Sight shot (Pixel 3 "blueline" tuning) in the ARM64 emulator (harness/night84.py).
//
//   GCam AWB (FFCC, n84_awb) on the base frame -> FrameMetadata AWB (ChooseWbGains)
//   -> FinishImage with the Night Sight AeShotParams (ux_mode 4, relighting off: n84_ae_run / n84_ae_blob)
//   -> the shared finishing of gcam84_repro/finish (ProcessRaw, RAISR2020, JPEG).
//
// All Google data (AWB model JSON + tables, calibration, tuning, AE exemplars, filters...) is read from
// libgcastartup.so 8.4.167 (md5 f5e5c600084a1f5cbd2214ad9884e179) at run time.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "f84_finish.h"
#include "f84_types.h"

namespace f84 {

// GCam's AwbInfo for the base frame (AwbHdrPlusHelper::Run 0x1efb974) + its log scene brightness.
struct NightAwb {
    bool ok = false;
    float gains[4] = {1, 1, 1, 1};     // R, Gr, Gb, B (min-normalised to 1)
    float ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // rgb2rgb, row-major
    int method = 1;
    float log_scene_brightness = 0;
};

// GCam AWB (our FFCC reproduction) on meta.base_raw (the harness's 10-bit view of the base frame: raw >> shift,
// black / 2^shift, white 1023), unity lens-shading map, golden per-unit calibration (see README).
bool night84_awb(const std::string& lib_path, const ShotMeta& meta, NightAwb& awb, std::string& err);

// The whole Night Sight finishing. awb_override: use these AWB values instead of computing them (tests).
bool night84_to_jpeg(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                     std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats = nullptr,
                     NightAwb* awb_out = nullptr, const NightAwb* awb_override = nullptr,
                     std::vector<uint8_t>* rgb8_out = nullptr);

// finish84_to_jpeg of gcam84_repro/finish with GCam's sky stages when night_options().sky (n84_finish84.cpp; the
// shared finish/src/f84_finish.cpp stays linked and untouched).
bool finish84_to_jpeg_night(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                            std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats = nullptr,
                            std::vector<uint8_t>* rgb8_out = nullptr, const int16_t* luma_override = nullptr);

// TEST: the Night Sight FinishRawParams blob (0xb10) + the mask of the bytes we define.
bool night84_frp(const std::string& lib_path, const ShotMeta& meta, const NightAwb& awb, uint8_t blob[0xb10],
                 uint8_t mask[0xb10], std::string& err);

}  // namespace f84
