// FuzeFrame port of gcam63_finish_repro/src/gf_shot.{h,cpp} (generate_shot_params), split in two so that the app can
// run the AE on the base frame BEFORE the SABRE engine frees the raw frames:
//   shot_compute_ae      FinishImage's AE (ComputeAeResults) on the base frame raw  -> ShotAe
//   shot_finish_params   tone / weight curves, haze, constant tables from the AE    -> ShotParams
//   generate_shot_params both (= the reference's single entry point).
// Inputs mirror exactly what the oracle (harness/finish63.py + run_sabre.Inputs) gives GCam:
//   * base frame = DNG frame 0 (sorted by file name), raw cropped to the SABRE rect A (app 1x / full2x: the whole
//     sensor);
//   * FrameMetadata: exposure_time_ms = ExposureTime * 1000, analog gain 1, digital gains 1, tb 1, AwbInfo colour
//     temperature 5000, WB gains 1 / AsShotNeutral (R, G, G, B), rgb2rgb = rows-normalised inverse of
//     (rows-normalised ColorMatrix2 x sRGB->XYZ), black levels (per CFA position), DNG NoiseProfile (S, O);
//   * StaticMetadata: white level, CFA pattern.
// Doubles where the harness computes in Python doubles, rounded to float once. Namespace gf63g.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gf63g_common.h"
#include "gf63g_hdrcurves.h"
#include "gf63g_tables.h"

namespace gf63g {

struct ShotDng {
    double exposure_s = 0;              // EXIF ExposureTime (num / den)
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_S = 0, noise_O = 0;    // DNG NoiseProfile (first pair)
    double color_matrix2[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // ColorMatrix2 (ColorMatrix1 if absent), num / den
    float black[4] = {0, 0, 0, 0};      // black level per CFA position (row-major 2x2)
    int white = 4095;
    int bayer = 2;                      // 1 rggb, 2 bggr, 3 grbg, 4 gbrg
};

struct ShotInput {
    ShotDng dng;
    const uint16_t* base_raw = nullptr; // DNG frame 0 raw, cropped to SABRE rect A (w x h, row stride in elements)
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_stride = 0;
    int in_w = 0, in_h = 0;             // SABRE merge crop handed to FinishRaw (= rect A at the output scale)
};

// FinishRawParams values of the AE
struct ShotAe {
    float x628 = 0, net_gain = 0, hdr_ratio = 0, short_tet = 0, long_tet = 0;
};

struct ShotParams {
    // AE (FinishRawParams)
    float x628 = 0, net_gain = 0, hdr_ratio = 0, short_tet = 0, long_tet = 0;
    float haze = 0;                     // ProcessRawParams+0x1cc = (x628 * net_gain) * hdr_ratio
    float wb[3] = {1, 1, 1};            // finishing WB gains R, G, B = 1 / AsShotNeutral
    double noise_S = 0, noise_O = 0;
    HdrCurves curves;                   // tone / weight curves (hdr_raw.cc)
    FinishTables tables;                // constant tables (CCM, colour matrices, LUTs, strengths, ...)
};

// WB gains exactly as the reference: (float)(1.0 / neutral) per channel
void shot_wb(const ShotDng& d, float wb[3]);

// Returns false (with a reason in *err) if the AE rejects the input (e.g. GCam's own CHECKs).
bool shot_compute_ae(const Lib& lib, const ShotInput& in, ShotAe* out, const char** err);
// Everything after the AE: in.in_w / in.in_h and in.dng are used (not the raw).
bool shot_finish_params(const Lib& lib, const ShotInput& in, const ShotAe& ae, ShotParams* out, const char** err);
// Both (the reference's generate_shot_params).
bool generate_shot_params(const Lib& lib, const ShotInput& in, ShotParams* out, const char** err);

}  // namespace gf63g
