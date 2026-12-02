// Raw input exactly as Downloads/wronskietal reads it (utils_dng.load_dng_burst / get_raw_arrays,
// noise_profile.noise_profile_from_tags): rawpy is LibRaw, so LibRaw's raw_image, per-channel black
// levels (color.black + cblack[i], channel order R G1 B G2), white level (color.maximum) and CFA
// (COLOR(row, col), G2 = 3); the DNG NoiseProfile tag (0xC761, IFD0) read as doubles.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "wr_common.h"

namespace wr {

struct RawInfo {
    int width = 0, height = 0;
    int pattern[2][2] = {{0, 1}, {3, 2}};   // LibRaw colour per site: 0 R, 1 G1, 2 B, 3 G2
    double black[4] = {0, 0, 0, 0};         // R, G1, B, G2
    double white = 65535;
    bool has_noise = false;
    double alpha[4] = {0, 0, 0, 0}, beta[4] = {0, 0, 0, 0};   // R, G1, B, G2
    // as-shot white balance R, G1, B, G2, G-normalised: LibRaw cam_mul (= 1 / AsShotNeutral for DNGs,
    // what rawpy's camera_whitebalance returns), a zero G2 replaced by G1
    float wb[4] = {1.f, 1.f, 1.f, 1.f};
    // shutter (s) x ISO from the EXIF (0 = unknown): the app's Image::exposure
    float exposure = 0.f;
    // CFA colour indices (G2 -> 1), as the reference's CFA array
    void cfa(int out[2][2]) const {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) out[i][j] = pattern[i][j] == 3 ? 1 : pattern[i][j];
    }
};

// DNG file -> raw16 + info (LibRaw). False on any failure.
bool read_dng(const std::string& path, std::vector<uint16_t>& raw, RawInfo& info);

// NoiseProfile (0xC761) of a DNG/TIFF file, expanded to R G1 B G2 (1, 3 or 4 planes).
bool read_noise_profile(const std::string& path, double alpha[4], double beta[4]);

// get_raw_arrays: (v - black) / (white - black) per site, computed in float64 and stored as float32,
// with the reference's black-level mapping (it normalizes AFTER flipping to RGGB and indexes the
// black levels by RGGB position: (0,0) -> [0], (0,1) -> [1], (1,0) -> [3], (1,1) -> [2]).
// The result stays in the CFA orientation (process_burst flips it). No clipping, no white balance.
void normalize_raw(const uint16_t* raw, int w, int h, size_t row_stride_px, const RawInfo& info, Plane& out);

}  // namespace wr
