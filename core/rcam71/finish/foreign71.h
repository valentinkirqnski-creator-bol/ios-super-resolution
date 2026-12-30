// foreign71.h - additions of this app to the 7.1 night finishing (NOT RCam's; each is off unless NightShot71 asks for it):
// the finishing's white balance on another camera's raw, and a sharpening of the finished picture.
#pragma once
#include <string>

#include "awb71.h"

namespace f71 {
namespace foreign {

// The AWB knows one phone's sensor. in: this camera's raw; xyz_a / xyz_d65: its XYZ -> camera matrices for lamp light and
// daylight (row-major; a zero lamp matrix = the daylight one). The raw's colours (every other Bayer quad) are converted
// to the reference sensor's through the two cameras' matrices, mixed for the light's colour temperature; the AWB estimates
// the light there, twice, the second time with the matrices of the first estimate. gains (R, Gr, Gb, B) and rgb2rgb: that
// light and the AWB's own colour matrix, converted back, for this camera's raw. false (both untouched, *why set) when the
// matrices are unusable, the AWB fails or its light is implausible.
bool light_and_matrix(const Lib& lib, const AwbInput& in, const double xyz_a[9], const double xyz_d65[9], float gains[4],
                      float rgb2rgb[9], std::string* why);

// interleaved 8-bit RGB: out = in + amount x fine brightness detail (Gaussian, sigma 1). Detail of a few levels, mostly
// noise, is taken in part only, and a pixel leaves the range of its 3 x 3 neighbourhood by at most 15 % of that range.
void sharpen_rgb8(unsigned char* rgb, int w, int h, float amount);

}  // namespace foreign
}  // namespace f71
