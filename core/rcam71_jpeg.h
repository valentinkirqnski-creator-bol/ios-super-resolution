#pragma once
//
// RCam 7.1 Night Finishing for JPG export: our reproduction of the 7.1.015 night finishing (core/rcam71/finish) applied
// to this app's merged DNG. It meters on the base frame itself, takes the camera's white balance and colour matrix (its own are
// calibrated for the reference phone's sensor; they are used only when the frame has none), then
// denoises, fuses exposures, dehazes, finds and treats the sky (a small network) and writes a quality 95 JPEG. The same
// base frame and DNG -> merge mapping as the 8.4 finishing (core/rcam84_jpeg.h); any crop zoom, 1x and 2x grid.
//
// Every table, weight and the network is read at run time from the 7.1.015 library the user imports
// (core/rcam84/rcam84_libimport.h import_library71; never bundled).
#include <cstdint>
#include <string>
#include <vector>

#include "rcam84_jpeg.h"

namespace hhsr {

// size (optional): full_w / full_h / raisr_max_pixels as in RcamJpegOptions; RAISR needs lib84 (the 8.4 library's
// path; empty or unreadable = Lanczos-3).
struct Rcam71Stats {
    int out_w = 0, out_h = 0;
    double ms_total = 0;
    std::string note;   // one line: the values this shot was finished with
};

// The finishing on a merge at MFM levels (interleaved RGB u16, meta.merge_w x meta.merge_h). merge_free (optional): the
// vector holding `rgb`, freed as soon as the finishing has its own copy. jpeg: the finishing's bytes, no Exif.
bool rcam71_finish_merge(const std::string& lib_path, const f84::ShotMeta& meta, const uint16_t* rgb,
                         std::vector<uint8_t>& jpeg, Rcam71Stats* stats, std::string* why,
                         std::vector<uint16_t>* merge_free = nullptr, float look_vibrance = 1.f,
                         float look_contrast = 1.f, const RcamJpegOptions* size = nullptr);

// 7.1's night metering of one RAW frame (its shot planner's input): the exposure for the bright and for the dark parts, in
// ms at gain 1. gain: the frame's own over the lowest one. White balance and matrix as for the finishing.
bool rcam71_meter(const std::string& lib_path, const f84::ShotMeta& meta, float gain, float* short_tet, float* long_tet,
                  std::string* why);

// Reads the merged LinearRaw DNG, converts it and runs the finishing. opt: nr_luma / nr_chroma (1 = its own strength),
// full_w / full_h, Exif fields (the quality is the finishing's own 95).
bool rcam71_finish_linear_dng(const std::string& lib_path, const RcamBaseFrame& base, const std::string& dng_path,
                              const RcamJpegOptions& opt, std::vector<uint8_t>& jpeg, Rcam71Stats* stats,
                              std::string* why);

}  // namespace hhsr
