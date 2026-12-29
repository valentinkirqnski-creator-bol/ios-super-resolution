// rawio.h - DNG burst input (LibRaw for the mosaic, a tiny TIFF reader for the exact rational tags)
// and the per-shot parameters MFM derives from the frame metadata.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct RawFrame {
    int w = 0, h = 0;
    std::vector<uint16_t> px;
    const uint16_t *view = nullptr;  // app: the samples elsewhere (w x h, no padding) instead of px
    const uint16_t *data() const { return view ? view : px.data(); }
    float black[4] = {0, 0, 0, 0};   // per CFA site (row-major 2x2)
    int white = 0;
    double exp_s = 0;                // ExposureTime (rational)
    int iso = 0;
    double neutral[3] = {1, 1, 1};   // AsShotNeutral
    double noise_s = 0, noise_o = 0; // NoiseProfile (first plane)
    int cfa[2][2] = {{0, 0}, {0, 0}};// 0 R, 1 G, 2 B
    // Settings > Noise Model (core/devnoise.h): the device's calibrated model per CFA site (row-major 2x2). false:
    // noise_s / noise_o for every site (RCam's reading of the DNG; every result unchanged).
    bool nz4 = false;
    float nz_s[4] = {0, 0, 0, 0}, nz_o[4] = {0, 0, 0, 0};
};

// the noise model (S, O) of CFA site k (row-major 2x2), as float
inline float site_noise_s(const RawFrame &f, int k) { return f.nz4 ? f.nz_s[k] : (float)f.noise_s; }
inline float site_noise_o(const RawFrame &f, int k) { return f.nz4 ? f.nz_o[k] : (float)f.noise_o; }
// CFA site of channel c in RCam's channel order R, G, G, B (the second G = the later green site in raster order)
inline int channel_site(const RawFrame &f, int c) {
    int r = 0, b = 3, g[2] = {1, 2}, ng = 0;
    for (int k = 0; k < 4; ++k) {
        const int col = f.cfa[k >> 1][k & 1];
        if (col == 0) r = k;
        else if (col == 2) b = k;
        else if (ng < 2) g[ng++] = k;
    }
    return c == 0 ? r : c == 3 ? b : g[c - 1];
}
// the green model (mean of the two green sites; noise_s / noise_o without a device model)
inline void green_noise(const RawFrame &f, float &S, float &O) {
    if (!f.nz4) { S = (float)f.noise_s; O = (float)f.noise_o; return; }
    const int a = channel_site(f, 1), b = channel_site(f, 2);
    S = (f.nz_s[a] + f.nz_s[b]) * 0.5f;
    O = (f.nz_o[a] + f.nz_o[b]) * 0.5f;
}

struct ShotParams {
    float exp_gain[16];
    float wb[4];                     // R, G, G, B  = f32(1 / neutral) (AwbInfo gains)
    float wbn[4];                    // R, G, G, B  = 1 / f32(neutral) in float (from the float neutral point)
    float gains[16][4], blt[16][4];  // per frame, uniform order R, G, G, B
};

// app: DNG reading is the app's own (mfm84::read_raw_frame); the reference's rawio.cpp is not part of the app

// RCam's per-channel noise model (0x149030c -> 0x1650b64): the DNG pair (S, O) of a CFA channel scaled by that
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

}  // namespace rcam71m
