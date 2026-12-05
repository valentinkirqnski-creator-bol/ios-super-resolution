// fz84_finish.h - JPEG output of this app through the GCam 8.4.167 finishing reproduction (core/gcam84/finish, the
// same finishing the FuzeFrame GCam 8.4 SABRE replica uses), instead of finish_hdr / render_isp.
//
// Input: this app's merged LinearRaw DNG (dng_writer: camera RGB, 0..65535 = (raw - black) / (white - black), pixels
// possibly pre-white-balanced with the gains in AnalogBalance) and the merge's REFERENCE frame (frame 0) -- either its
// DNG file or the captured raw buffer + its metadata. The merge is turned back into what the GCam finishing reads from
// SABRE: interleaved RGB u16, camera-native (not white-balanced), SABRE output levels (g = max(16384 / (white + 1), 1);
// black = round(g * black[0]); white = g * white). The base frame supplies the shot metadata and the raw the
// finishing's auto exposure reads. 12 MP merge on a 12 MP sensor = GCam's 1x (k1x); 2x grid = kFull2x. Other sizes
// (digital-zoom crops) are not supported: the caller keeps its own JPEG then.
//
// Night Sight (night = true): GCam's Night Sight finishing (its FFCC white balance + night AE), as the replica's
// default; falls back to the normal finishing when the AWB cannot run. All Google data is read from the user-imported
// libgcastartup.so 8.4.167 at run time.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fz84 {

struct BaseFrame {
    // raw Bayer of the reference frame, full sensor (tight rows)
    std::vector<uint16_t> raw;
    int w = 0, h = 0;
    double exposure_s = 0;            // EXIF ExposureTime
    int iso = 0;                      // EXIF ISO
    double neutral[3] = {1, 1, 1};    // AsShotNeutral
    double noise_s = 0, noise_o = 0;  // NoiseProfile (first plane)
    double color_matrix[9] = {0};     // ColorMatrix2 (ColorMatrix1 when absent), row-major
    float black[4] = {0, 0, 0, 0};    // per CFA position, row-major 2x2
    int white = 4095;
    int cfa[4] = {0, 1, 1, 2};        // colour per CFA position (0 R, 1 G, 2 B), row-major 2x2
};

struct Result {
    std::vector<uint8_t> jpeg;
    int w = 0, h = 0;
    std::string note;                 // what ran (mode, Night Sight AWB values, times)
};

// base_dng: the reference frame's DNG (DNG input). Exactly one of base_dng / base is used (base_dng when not empty).
bool finish_merged_dng(const std::string &merged_dng, const std::string &base_dng, const BaseFrame *base,
                       const std::string &lib_path, bool night, int orientation, const std::string &software,
                       Result &out, std::string *why);

}  // namespace fz84
