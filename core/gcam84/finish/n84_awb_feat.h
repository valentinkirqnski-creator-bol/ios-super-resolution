// GCam 8.4.167 Night Sight AWB (FFCC): the two featurization Halide pipelines, clean-room C++ reproduction
// (bit-exact vs Google's code in the emulator). Library: libgcastartup.so 8.4.167.
//
// Google's code (ELF vaddrs), both with the signature
//   int f(void* user_context, halide_buffer_t* image /*f32 [3][h][w]*/, halide_buffer_t* mask /*u8 [h][w]*/,
//         halide_buffer_t* out /*f32 [2][64][64]*/, float first_bin_boundary, float bin_size)
// (no further argument: x0 is Halide's user_context = Awb object + 0x500):
//   FeaturizeImageHalideSoftF 0x1f47edc  (FFCC inference 0x1efdfa0 calls it through a GOT pointer at 0x1efe2c8 when
//                                         the model's soft-splat flag is set, else FeaturizeImageHalideF)
//   FeaturizeImageHalideF     0x1f41480  (hard splat; also the face histograms at 0x1efe6cc, with the face mask)
// Both: channel 0 of out = log-chroma histogram of the masked image, channel 1 = the same of the image's local
// absolute deviation (3x3, mask-weighted); each normalised to sum 1 over the 64 x 64 bins.
// Every constant (Halide log polynomial, eps, bin wrap) is read from the library at run time (feat_load).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f84_lib.h"

namespace f84 {
namespace awb {

struct FeatConsts {
    float lc[8];          // Halide log polynomial: even part lc[0..3], odd part lc[4..7] (as compiled)
    float ln2;
    uint32_t mant_mask;   // 0x807fffff
    float eps;            // 2^-23: zero inputs of log, floor of the normalisers / deviation weight
    float one, mone;      // 1.0 (negative-input substitute, 1 - frac), -1.0
    uint32_t nan_bits;    // NaN result of log(x < 0)
    int bins;             // 64 (histogram wrap: index & (bins - 1))
};

bool feat_load(const Lib& lib, FeatConsts& k, std::string& err);

// Soft (bilinear) variant, FeaturizeImageHalideSoftF 0x1f47edc.
//   img: planar [3][h][w] (R, G, B), mask: [h][w], out: [2][bins][bins] (out[c][u][v], v fastest).
//   dev (optional, [3][h][w]): the deviation image (intermediate, for tests).
void feat_soft(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float first, float bin,
               float* out, float* dev = nullptr);

// Hard (nearest bin, integer counts) variant, FeaturizeImageHalideF 0x1f41480. Same arguments.
void feat_hard(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float first, float bin,
               float* out, float* dev = nullptr);

}  // namespace awb
}  // namespace f84
