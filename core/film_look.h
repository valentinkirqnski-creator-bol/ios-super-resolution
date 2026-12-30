#pragma once
//
// Film presets of the JPG export (Settings > Presets): turn the finished picture of the photo look (shadows already
// lifted, highlights already pulled down) into one with the character of colour film. They run on the display sRGB, at
// the size the JPEG is saved in, so the photo look itself stays as it is.
//
//   1. light grain in the brightness, strongest in the mid-tones, its size in proportion to the picture
//   2. the preset's colours, mixed in at 80 %
//
#include <cstdint>

namespace hhsr {

constexpr int kFilmPresets = 3;

// rgb: interleaved 8-bit sRGB (W*H*3), changed in place. preset: 1 ... kFilmPresets = Film1 ... Film3; anything else
// leaves the picture as it is.
void film_look_rgb8(uint8_t* rgb, int W, int H, int preset);

}  // namespace hhsr
