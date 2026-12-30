#pragma once
//
// The photo look: merged LinearRaw DNG -> finished display sRGB. The render behind the JPG export, the DNG's embedded
// Photos preview and the in-app preview.
//
// What it does, in this order:
//   1. white balance (AsShotNeutral) and, for the lens it is known for, the dark corners; every channel limited to where the
//      first one clips, so blown areas are white
//   2. a brightness map in stops: the exposure (0 = half a stop over the stored samples), plus a strong local lift of the shadows and pull on the highlights.
//      It is looked up from the picture split into large steps and fine detail at three strengths (local Laplacian
//      pyramids), so it follows strong edges and draws no halos. Computed on a picture of about 1000 pixels and brought
//      back to full size along the edges of the full-size brightness. A small network (48 + 48) refines it from the
//      surroundings of each pixel and the dark, middle and bright ends of the whole picture.
//   3. a light clean-up of colour noise (5 x 5, guided by brightness; brightness itself is not touched)
//   4. colour: matrix, tone curve and a small smooth correction table
// The numbers (photo_look_tables.h) are fitted on the iPhone 15 main camera in daylight; other cameras and lamp light
// are rendered with the same ones.
//
#include "dng_writer.h"   // LinearDngColorInfo

#include <cstdint>
#include <string>
#include <vector>

namespace hhsr {

struct PhotoLookParams {
    float exposure_ev = -1.f;   // stops, applied before the shadows / highlights, like an exposure slider
    // Brighten the corners the lens leaves dark (the fall-off is measured on the iPhone 15 main camera, 5.96 mm).
    // 0: off. 1: the picture is the whole sensor. z > 1: it is a centred crop, 1/z of the sensor's width.
    float corner_zoom = 0.f;
};

// Interleaved 8-bit sRGB (W*H*3) of a LinearRaw DNG; `orientation_out` is its TIFF orientation. False when the file
// cannot be read.
bool photo_look_from_dng(const std::string& dng_path, const PhotoLookParams& p, std::vector<uint8_t>& out_rgb8, int& W, int& H,
                         int& orientation_out);

// The same for camera-space linear RGB16 in memory (black subtracted, white at 65535).
bool photo_look_from_rgb16(const uint16_t* rgb, int W, int H, const LinearDngColorInfo& info, const PhotoLookParams& p,
                           std::vector<uint8_t>& out_rgb8);

// Reduces a finished picture (interleaved 8-bit, W*H*3) of more than max_pixels to that size, same shape (Lanczos-2, widened
// to the step so nothing aliases). A smaller picture is left as it is. W and H become the new size.
void shrink_rgb8(std::vector<uint8_t>& rgb8, int& W, int& H, size_t max_pixels);

}  // namespace hhsr
