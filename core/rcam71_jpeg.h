#pragma once
//
// RCam 7.1.015's Low Light / Astrophotography finishing (core/rcam71/finish, f71::night71_to_jpeg) for this app's
// Low Light and Astrophotography modes (core/lowlight84_app.h LowLightOptions::lib71_path): the app's merge (RCam 8.4
// MFM, unchanged) -> the JPEG RCam 7.1.015's own finishing code makes from the same merge and base frame, byte for
// byte (the 7.1 reproduction's emulator oracle, harness/night71.py, runs Google's libgcastartup.so 7.1.015 on its
// CPU path; our C++ matches it on every test burst).
//
// What 7.1 runs (the same for its Low Light and Astro modes: the finishing differs only by the sky gate
// ux_mode 4 && optimize_sky && enable_sky_optimization, which holds in both; Pixel 3 "blueline" tuning):
//   MeasureMeanSignalLevelNormalized on the base frame -> RCam's AWB (AwbHdrPlusHelper) on its 10-bit view ->
//   FinishImage AE (ux_mode 4) -> FinishRaw / ProcessRaw: denoise, exposure fusion, dehaze, sky segmentation
//   network + sky darkening, global curve, 3D LUT, sky luma denoise + composite, guided upsample -> libjpeg q95.
// Nothing of the app's own finishing options applies (the Low Light noise-reduction slider is RCam 8.4 only).
//
// Every Google table / weight / network is read at run time from the user-imported libgcastartup.so 7.1.015
// (md5 7c27ee64010d96106f4673ebcb68b5b1; the .so, the 7.1.015 APK or an .apkm, mfm84_libimport.h); nothing of
// Google's is in this code.
#include <cstdint>
#include <string>
#include <vector>

#include "rcam84/finish/f84_types.h"

namespace hhsr {

// md5 of the one build of libgcastartup.so (7.1.015, arm64) the finishing reads by address.
extern const char* const kRcam71LibMd5;

// Installs the 7.1.015 library (from a .so, APK or .apkm) to dst_path; status as mfm84::import_rcam84_library.
bool rcam71_import_library(const std::string& src_path, const std::string& dst_path, std::string* status);
// "installed (md5 OK)" / "not installed" / "wrong file (md5 ...)"
std::string rcam71_library_status(const std::string& path, bool* ok = nullptr);

struct Rcam71Result {
    float msl = 0;                        // MeasureMeanSignalLevelNormalized of the base frame
    float awb_gains[4] = {0, 0, 0, 0};    // RCam 7.1's AwbInfo gains (R, Gr, Gb, B)
    float short_tet = 0, long_tet = 0, hdr_ratio = 0, net_gain = 0;
    bool sky = false;                     // the sky network ran
    float sky_fraction = 0;               // sky mask fraction
    double ms = 0;
    std::string note;                     // one-line summary
};

// meta: the base frame as the RCam 8.4 Low Light finishing takes it (lowlight84_app.cpp Prefix::base.meta: DNG
// fields, rect-A raw BEFORE hot-pixel suppression, merge size and levels); merge_rgb: interleaved RGB u16 of
// meta.merge_w x meta.merge_h at meta.merge_black / merge_white (the MFM output). sky = false: TEST only (7.1 runs
// the sky stages in both modes). jpeg: the finishing's bytes (no Exif). false + why when it cannot run (white level
// not 1023 / 4095 / 16383, library missing or wrong, ...).
bool rcam71_lowlight_jpeg(const std::string& lib71_path, const f84::ShotMeta& meta, const uint16_t* merge_rgb,
                          std::vector<uint8_t>& jpeg, std::string* why, Rcam71Result* res = nullptr, bool sky = true);

}  // namespace hhsr
