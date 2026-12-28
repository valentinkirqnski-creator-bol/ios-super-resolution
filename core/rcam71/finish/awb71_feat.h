// RCam 7.1.015 Low Light AWB (FFCC): the featurization Halide pipeline, clean-room C++ reproduction (bit-exact vs
// the reference's code in the emulator). Library: the 7.1 library 7.1.015. 7.1 entry points: FeaturizeImageHalideF
// 0xca68fc (hard splat; FFCC 0xc5edc0 calls it for the image histograms with an all-ones mask and for the face
// histograms with the face mask), FeaturizeImageHalideSoftF 0xcae344 (not used by the blueline model: soft splat
// off; not reproduced). Ported from the 8.4.167 replica - the 8.4 description follows (addresses 0x1f..... = 8.4);
// 7.1 differences: tu = ((lG - lR) - first) / bin (8.4: (lG - (lR + first)) / bin), see awb71_feat.cpp.
//
// the reference's code (8.4 ELF vaddrs), both with the signature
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
#include "f71_lib.h"

namespace f71 {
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

// Hard (nearest bin, integer counts) variant, FeaturizeImageHalideF 0xca68fc (7.1). Same arguments.
void feat_hard(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float first, float bin,
               float* out, float* dev = nullptr);

}  // namespace awb
}  // namespace f71
