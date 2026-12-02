// GCam 6.3.017 finishing port: the stage parameters of one shot, and where they come from.
//
// PARAMETER GENERATION (gf63_params.cpp + gen/): every parameter is GCam's, generated from the base frame + its DNG
// metadata + the library by our port of gcam63_finish_repro's generators (byte-identical JPEGs on the reference
// matrix, README "PC results"):
//   * AE (FinishImage ComputeAeResults: metering frame, kNN AE, Expose_HQ trial renders, safe underexposure,
//     FinalizeAe) -> net gain, HDR ratio, x628 (gen/gf63g_aerun*, aemeter, aecore, exposehq);
//   * tone / weight curves from the HDR ratio (gen/gf63g_hdrcurves), Dehaze haze = x628 * net gain * HDR ratio;
//   * constant tables (CCM, gain map, strengths, colour matrices, g2l, global curve, 3D LUT, lcf map, sharpen
//     curves, GuidedUpsample sigmas: gen/gf63g_tables);
//   * gains + luma / chroma noise from WB, net gain and the DNG NoiseProfile (gf63_derive_gains_noise).
// STUB FALLBACK (clearly marked in gf63_params.cpp, reported in Gf63Params::source): when GCam's AE cannot run (no
// base raw / metadata, or GCam's AE rejects the input) the AE values are placeholders; when the library tables
// cannot be generated, textbook tables. gf63_params_load_dir reads GCam's own values (dev override / tests).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gf63_finish.h"
#include "gf63_lib.h"

struct Gf63Params {
    // crop of the merged buffer (FinishRaw input) and the padded YUV size (multiple of 128 x 16)
    int crop_x0 = 0, crop_y0 = 0, crop_x1 = 0, crop_y1 = 0;
    int yuv_ow = 0, yuv_oh = 0;
    // 1 RgbRawToYuv
    float yuv_black[4] = {0}, yuv_gains[4] = {0};
    // 2 LumaDenoise
    float luma_shot = 0, luma_read = 0, luma_strength[3] = {0}, luma_revert[3] = {0};
    // 3 BoxDownsample
    int box_log2 = 2;
    // 4 ChromaDenoise
    float chroma_shot[9] = {0}, chroma_read[3] = {0}, chroma_strength[3] = {0};
    // 5 / 11 ApplyColorMatrix: m[k*3 + c] = weight of input channel k for output channel c
    float cm1[9] = {0}, cm2[9] = {0};
    int cm1_lo[3] = {0}, cm1_hi[3] = {0}, cm2_lo[3] = {0}, cm2_hi[3] = {0};
    // 6 ApplyGainMapAndCcm: gain map [3][gm_h][gm_w]
    std::vector<float> gainmap;
    int gm_w = 0, gm_h = 0;
    float ccm[9] = {0};
    float gm_white = 0, gm_rate_x = 0, gm_rate_y = 0, gm_pgain = 0;
    // 7 / 8 exposure fusion: tone curves [nexp][4096], weight curves [>= nexp-1][4096], gamma->linear LUT, lcf map
    int nexp = 0;
    std::vector<int16_t> tc, wc;
    std::vector<uint16_t> g2l;
    std::vector<uint8_t> lcf;
    int lcf_w = 0, lcf_h = 0;
    // 9 Dehaze + global curve
    float dehaze_strength = 0, dehaze_haze = 0;
    std::vector<uint16_t> gcurve;
    // 10 3D LUT [3][17][17][17]
    std::vector<int16_t> lut3d;
    // 12 GuidedUpsample
    float gu_curves[24] = {0};
    int gu_factor = 4;
    float gu_luma_sigma = 0, gu_bil_sigma = 0;
    // output
    int final_w = 0, final_h = 0, jpeg_quality = 95;
    // provenance (for logs): "dir:<path>", "generated (GCam AE / curves / tables): ..." or "STUB FALLBACK (...)"
    std::string source;
};

// st_params.cpp: ProcessRaw gains / noise -> RgbRawToYuv gains, luma and chroma denoise noise (exact).
void gf63_derive_gains_noise(const float wb[3], float net_gain, double S, double O, const Gf63LibConsts& k,
                             float yuv_gain[4], float* luma_shot, float* luma_read, float chroma_shot[9],
                             float chroma_read[3]);

// export_params.py directory (scalars.txt + .npy). As gfinish.exe: when 'net_gain' is present the gains and noise
// are derived (gf63_derive_gains_noise) from wb_*, net_gain, noise_S / noise_O.
bool gf63_params_load_dir(const std::string& dir, const Gf63LibConsts& k, Gf63Params& P, std::string& err);

// The parameter generator: metadata (+ meta.ae / meta.base_raw) -> parameters for a w x h merged buffer and the
// requested final size. lib_path: libgcam_jni.so (md5-checked; its image is read for this call only).
// merged (optional): the merged buffer (interleaved RGB u16), used only by the STUB FALLBACK net gain.
bool gf63_params_generate(const Gcam63FinishMeta& meta, const Gf63LibConsts& k, const std::string& lib_path,
                          int merged_w, int merged_h, int final_w, int final_h, Gf63Params& P, std::string& err,
                          const uint16_t* merged = nullptr);
