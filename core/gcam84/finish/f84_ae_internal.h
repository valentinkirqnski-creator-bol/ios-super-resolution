// GCam 8.4.167 AE reproduction: internal building blocks (exposed for function-by-function tests).
// Our own re-implementation; every GCam constant is read from the library (f84::Lib) at run time by address or decoded
// from the instruction immediates of the shipped code (addresses documented where they are read).
// Float semantics follow the shipped AArch64 code: no fused multiply-add anywhere in the AE code (checked per function),
// round-half-away conversions where GCam uses fcvtas, truncation where it uses fcvtzs, libm float functions evaluated
// as the double function rounded to float (what the oracle emulator does).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "f84_lib.h"

namespace f84 {
namespace ae {

// ---------------------------------------------------------------------------------------------------------------
// SplitHdrImage (split_hdr_image.cc, 0x1f8 bytes in 8.4): four 15-bit RGB thumbnails + a blend mask.
//   view[0] (+0x000) bright-part means x view_scale, view[1] (+0x058) dark-part means x view_scale,
//   view[2] (+0x0b0) = T * bright, view[3] (+0x108) = T * dark  (T = CCM * diag(wb) * view_scale),
//   mask (+0x160) u8 = 255 * #bright / #pixels of the metering block (128 if the block is uniform),
//   +0x1b0 tet, +0x1b4 has_faces (u8), +0x1b8 fraction_pixels_clipped, +0x1bc AwbInfo copy (0x3c bytes:
//   int colour temperature, float gains[4] R Gr Gb B, float ccm[9]) and the float after it.
struct SplitHdr {
    int w = 0, h = 0;
    std::vector<uint16_t> view[4];   // interleaved RGB, index (y*w + x)*3 + c
    std::vector<uint8_t> mask;       // y*w + x
    float tet = 0;
    uint8_t has_faces = 0;
    float fraction_clipped = 0;
    int32_t awb_ct = 0;
    float awb_gains[4] = {1, 1, 1, 1};
    float awb_ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    // diagnostics
    float view_scale = 0, T[9] = {0}, rms[3] = {0, 0, 0};
};

// Metering inputs (AeInput 0x29864f0 / ResampleBayerToRgb 0x2989ce8 / CreateFromFrame 0x29869a4).
struct MeterInput {
    const uint16_t* raw = nullptr;   // base-frame Bayer raw (u16), already cropped (FastCrop of the AE crop rect)
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_stride = 0;        // elements
    int white_level = 4095;
    int bayer = 2;                   // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    float black[4] = {0, 0, 0, 0};   // per CFA position (row-major 2x2)
    float tet = 0;                   // FrameMetadata TET = exposure_ms * analog gain * digital gain
    float wb[4] = {1, 1, 1, 1};      // AwbInfo gains R, Gr, Gb, B
    float ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int32_t awb_ct = 0;
    bool has_faces = false;
    // SpatialGainMap, 4-ch interleaved (R, Gr, Gb, B), gw x gh; nullptr = unity (as the harness passes)
    const float* gain_map = nullptr;
    int gm_w = 0, gm_h = 0;
};

// Metering pieces.
void halfres_size(int w, int h, int* hw, int* hh);
// Bayer -> half-res float planar RGB (3 x hh x hw) in raw units, quad clip count; returns fraction clipped.
float bayer_to_rgb(const MeterInput& in, int hw, int hh, std::vector<float>* rgb);
struct MeterFrame {
    int tw = 0, th = 0;
    std::vector<float> f1, f2;       // bright / dark block means, interleaved RGB
    std::vector<uint8_t> m1;         // 255 * #bright / #pixels (0x80 uniform)
    float fraction = 0;
    int white_minus_black = 0;       // (int)((float)white - max black RGB)
};
void block_stats(const std::vector<float>& rgb, int hw, int hh, MeterFrame* fr);
void normalize_frame(MeterFrame* fr, const float black_rgb[3], const float* gm, int gw, int gh);
// SpatialGainMap bilinear sample (0x2ca176c): gm 4-ch interleaved gw x gh, normalised (u, v), channel c.
float gm_sample(const float* gm, int gw, int gh, float u, float v, int c);
bool create_split_hdr(const MeterFrame& fr, const MeterInput& in, SplitHdr* out);
bool build_split_hdr(const Lib& lib, const MeterInput& in, SplitHdr* out);

// ---------------------------------------------------------------------------------------------------------------
// Weighted histogram (weighted_histogram.cc): up to 256 bins of {sum v*w, sum w} -> compacted {mean, weight}.
struct WHist {
    float lo = 0, scale = 0;
    int n = 0;                       // bins (after finalize: number of non-empty bins)
    float bin[256][2] = {};
    void init(float lo_, float hi_, int nbins);
    void add(float v, float w);
    void finalize();
};

float fast_log(float x);             // GCam's polynomial log (constants decoded from 0x2984910..0x2984924)

// Weight map (0x2a660b4): 2-channel interleaved float w x h; channel 0 = weight in [0,1].
bool weight_map(const Lib& lib, int which, int w, int h, std::vector<float>* map2);
// AE features (HdrImageToWeightedAeSamples 0x2984584 + 0x2984e28)
struct Feature {                     // AE exemplar layout (0x50 bytes)
    float T;                         // +0x00
    float log_brightness;            // +0x04
    float mean_log;                  // +0x08
    float fraction_clipped;          // +0x0c
    int32_t flag;                    // +0x10 has_faces
    float f14;                       // +0x14 (training: long/short ratio data; query: 0)
    int16_t hist[28];                // +0x18
};
static_assert(sizeof(Feature) == 0x50, "Feature must be 0x50 bytes");
bool weighted_samples(const Lib& lib, float tet_scale, const SplitHdr& s, const float* wmap2, WHist H[3],
                      float* mean_log, float* log_brightness);
void hist_features(const Lib& lib, const WHist H[3], int16_t hist[28]);
float compare_exemplars(const Lib& lib, const Feature& a, const Feature& b, int which);
void blur3x3_121(uint16_t* rgb, int w, int h);   // Blur3x3Halide (0x298c054): [1 2 1]^2 / 16, edge clamp

// Training set (AeTrainingDatabase, 0x2a64d9c)
struct TrainingMode {
    int count = 0;
    const Feature* inst = nullptr;   // into the library image (sorted by log_brightness)
    const uint8_t* tags = nullptr;   // count x 0x8c or nullptr
};
struct Training {
    TrainingMode mode[2];
};
bool training_load(const Lib& lib, Training* t);

// ExposeHq (ae_finish.cc 0x298bb64): render a 15-bit thumbnail to 8-bit sRGB-like RGB
bool expose_hq(const Lib& lib, float exposure_scale, const uint16_t* in, int w, int h, const float awb_gains[4],
               const float awb_ccm[9], const float saturation[2], uint8_t* out);
// ExposeHqHalide (0x2993c8c), interleaved RGB rows of width*3
void exposehq_halide_k(const Lib& lib, const uint16_t* in, int width, int height, const float rgb_scales[3],
                       const float ccm[9], const int16_t* punch, const int16_t* satc, float white_level, float hs,
                       float ss, uint8_t* out);
bool exposehq_curves(const Lib& lib, int16_t* punch4096, int16_t* sat4096);

}  // namespace ae
}  // namespace f84
