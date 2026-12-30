// area71.h - noise reduction where the merge had few frames (NOT RCam's; an addition of this app before the finishing).
// The finishing is told one noise level for the whole picture, that of the full merge. Where something moved, the merge
// kept one or a few frames only: there the noise is several times that, and shows as coloured blotches. These places alone
// are smoothed down towards the full merge's level: colour over a wide neighbourhood, brightness by comparing patches, both
// guided by the brightness so that edges stay. Everything else is left exactly as it is.
#pragma once
#include <cstdint>
#include <vector>

namespace f71 {

struct AreaDenoise {
    int frames = 0;                      // in the merge, the reference included
    std::vector<float> others;           // GW x GH over the whole picture: how many other frames were merged there
    int gw = 0, gh = 0;
    float black = 0, white = 65535;      // levels of the samples
    float gain[3] = {1, 1, 1};           // white balance (green 1)
    double noise_s = 0, noise_o = 0;     // of one frame, per raw sample (values 0 .. 1)
    float strength = 1.0f;               // 0 .. 1
};
// rgb: interleaved, w x h, in place. Returns the share of the picture it worked on (0 .. 1).
float denoise_few_frames(uint16_t* rgb, int w, int h, const AreaDenoise& p);

}  // namespace f71
