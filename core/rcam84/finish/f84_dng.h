// DNG input for the finishing CLI: the burst's base frame (metadata + raw Bayer, lossless-JPEG tiles or uncompressed)
// and the MFM merge as written by rcam84_mfm.exe (LinearRaw 3 x u16, uncompressed strips).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f84 {

struct DngFrame {
    std::string file;
    int width = 0, height = 0;
    std::vector<uint16_t> raw;          // Bayer, width*height (empty unless loaded)
    double exposure_time_s = 0;
    int iso = 0;
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_profile[2] = {0, 0};
    bool has_cm2 = false, has_fm2 = false;
    double color_matrix[9] = {0};       // ColorMatrix2 (or ColorMatrix1)
    double color_matrix_lamp[9] = {0};  // ColorMatrix1 when there is a ColorMatrix2 too, else 0
    double forward_matrix[9] = {0};     // ForwardMatrix2 (or ForwardMatrix1)
    float black_level[4] = {0, 0, 0, 0};    // per CFA position (row-major 2x2)
    int white_level = 0;
    int cfa[4] = {0, 1, 1, 2};          // CFAPattern colours (0 R, 1 G, 2 B), row-major 2x2
    int bayer = 0;                      // RCam enum 1 RGGB 2 BGGR 3 GRBG 4 GBRG
};

// Reads the DNG's main raw image (NewSubfileType 0 CFA). load_raw: decode the pixels too.
bool dng_read_frame(const std::string& path, bool load_raw, DngFrame& out, std::string& err);

// The first DNG of a directory by file name (case-insensitive *.dng), as the oracle's load_burst() sorts them.
bool dng_first_in_dir(const std::string& dir, std::string& path, std::string& err);

// LinearRaw merged DNG (3 samples/pixel, 16-bit, uncompressed): interleaved RGB u16 (w*h*3).
bool dng_read_linear(const std::string& path, std::vector<uint16_t>& rgb, int& w, int& h, std::string& err);

}  // namespace f84
