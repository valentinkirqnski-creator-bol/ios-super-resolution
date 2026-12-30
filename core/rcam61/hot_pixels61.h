// hot_pixels61.h - hot pixels of long exposures (Night mode, Astrophotography), found in the burst and taken out of every
// frame before the merge. A sensor pixel that glows by itself lies at the same place in every frame: on a still phone the
// merge adds it up instead of averaging it away, as a blue, red or green dot.
//
// The rule: over the summed frames the pixel stands above its same-colour neighbours by far more than the noise model
// allows and by a large part of their value; it does so in nearly every frame; and the pixels beside it, of the other
// colours, do not follow -- a small light, however sharp the lens, also reaches them. Own code; what makes it differ from a
// plain "brighter than its neighbours" test is that noise in dark frames does not count as hot.
#pragma once
#include <cstdint>
#include <vector>

namespace hhsr {

struct HotPixelInput {
    std::vector<uint16_t*> frames;       // Bayer mosaics, w samples per row
    int w = 0, h = 0;
    float black[4] = {0, 0, 0, 0};       // per site of the 2 x 2 layout, row by row
    int white = 1023;
    int cfa[4] = {0, 1, 1, 2};           // colour of the site: 0 red, 1 green, 2 blue
    float gain[3] = {1, 1, 1};           // white balance (green 1)
    double noise_s = 0, noise_o = 0;     // DNG NoiseProfile of one frame (values 0 .. 1)
};

// positions (y * w + x) of the hot pixels; empty with fewer than 4 frames
std::vector<uint32_t> find_hot_pixels(const HotPixelInput& in);
// each of them becomes the median of its four nearest same-colour neighbours
void remove_hot_pixels(uint16_t* raw, int w, int h, const std::vector<uint32_t>& list);

}  // namespace hhsr
