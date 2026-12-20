// Own clean-room C++ of the RCam 6.1 MFM merge.
// rawio.h - DNG burst input (LibRaw for the mosaic, a tiny TIFF reader for the exact rational tags)
// and the per-shot parameters MFM derives from the frame metadata.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mfm61 {

struct RawFrame {
    int w = 0, h = 0;
    std::vector<uint16_t> px;
    float black[4] = {0, 0, 0, 0};   // per CFA site (row-major 2x2)
    int white = 0;
    double exp_s = 0;                // ExposureTime (rational)
    int iso = 0;
    double neutral[3] = {1, 1, 1};   // AsShotNeutral
    double noise_s = 0, noise_o = 0; // NoiseProfile (first plane)
    int noise_pairs = 0;             // NoiseProfile: planes stored (the first 3 kept in noise_prof as S, O pairs)
    double noise_prof[6] = {0, 0, 0, 0, 0, 0};
    int cfa[2][2] = {{0, 0}, {0, 0}};// 0 R, 1 G, 2 B
    // the camera metadata the Wronski merge's DNG carries, as LibRaw reports it (core/raw_io.cpp decode_raw_file takes
    // the same fields): make / model, cam_mul (the white balance it merges and stores with), cam_xyz (ColorMatrix),
    // rgb_cam, orientation (flip 3 / 5 / 6 -> 3 / 8 / 6, else 1)
    std::string make, model;
    float cam_mul[3] = {0, 0, 0};
    float cam_xyz[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float rgb_cam[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool has_cam_xyz = false, has_rgb_cam = false;
    int orientation = 1;
};

// the noise model (S, O) of CFA site k (row-major 2x2), as float: the DNG NoiseProfile's first pair for every site
inline float site_noise_s(const RawFrame &f, int) { return (float)f.noise_s; }
inline float site_noise_o(const RawFrame &f, int) { return (float)f.noise_o; }
// the green model: the same pair
inline void green_noise(const RawFrame &f, float &S, float &O) { S = (float)f.noise_s; O = (float)f.noise_o; }

struct ShotParams {
    float exp_gain[16];
    float wb[4];                     // R, G, G, B  = f32(1 / neutral) (AwbInfo gains)
    float wbn[4];                    // R, G, G, B  = 1 / f32(neutral) in float (from the float neutral point)
    float gains[16][4], blt[16][4];  // per frame, uniform order R, G, G, B
};

bool read_raw_frame(const std::string &path, RawFrame &f);

// RCam's per-channel noise model: the DNG pair (S, O) of a CFA channel scaled by that
// channel's AwbInfo gain g, in double from float inputs:
//   gg = f32(g * g);  scale = f32(S * (gg / g));  offset = f32(O * gg)
inline void rcam_noise_model(float S, float O, float g, float &scale, float &offset) {
    const float gg = g * g;
    scale = (float)((double)S * ((double)gg / (double)g));
    offset = (float)((double)O * (double)gg);
}

inline ShotParams compute_shot_params(const std::vector<RawFrame> &fr) {
    ShotParams s{};
    int min_iso = fr[0].iso;
    for (auto &f : fr) min_iso = std::min(min_iso, f.iso);
    auto P = [&](const RawFrame &f) {
        float ms = (float)(f.exp_s * 1000.0);
        float an = (float)((double)f.iso / (double)min_iso);
        return (ms * an) * 1.0f;
    };
    const float p0 = P(fr[0]);
    for (size_t k = 0; k < fr.size(); ++k) {
        float g = p0 / P(fr[k]);
        if (std::max(g, 1.0f / g) >= 4.0f) g = 1.0f;
        s.exp_gain[k] = g;
    }
    // white balance of the BASE frame, used for every frame
    s.wb[0] = (float)(1.0 / fr[0].neutral[0]);
    s.wb[1] = s.wb[2] = (float)(1.0 / fr[0].neutral[1]);
    s.wb[3] = (float)(1.0 / fr[0].neutral[2]);
    s.wbn[0] = 1.0f / (float)fr[0].neutral[0];
    s.wbn[1] = s.wbn[2] = 1.0f / (float)fr[0].neutral[1];
    s.wbn[3] = 1.0f / (float)fr[0].neutral[2];
    for (size_t k = 0; k < fr.size(); ++k)
        for (int c = 0; c < 4; ++c) {
            // black level of the CFA site holding channel c (all equal for these frames)
            float bl = fr[k].black[0];
            float g = s.exp_gain[k] * s.wb[c] / ((float)fr[k].white - bl);
            s.gains[k][c] = g;
            s.blt[k][c] = -g * bl;
        }
    return s;
}

}  // namespace mfm61
