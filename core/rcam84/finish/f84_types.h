// RCam 8.4.167 finishing reproduction: shared input description (what the oracle harness finish84.py gives RCam).
// Everything here comes from the burst's DNGs (base frame = first DNG by name) and the MFM merge.
#pragma once
#include <cstdint>
#include <vector>

namespace f84 {

// Base frame raw (Bayer u16), already cropped to the merge region (meta.json "crop" = MFM rect A on the sensor).
struct RawView {
    const uint16_t* data = nullptr;
    int w = 0, h = 0;
    int stride = 0;        // in elements
};

struct ShotMeta {
    // ---- DNG (base frame) metadata, exactly the values finish84.py / run84.py read
    double exposure_time_s = 0;      // EXIF ExposureTime
    int iso = 0;                     // EXIF ISO (static metadata base ISO in the harness)
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_profile[2] = {0, 0};          // DNG NoiseProfile (S, O) of the first plane
    double color_matrix1[9] = {0};              // ColorMatrix1 for lamp light (0 = none; only the 7.1 night finishing's reference colours)
    double color_matrix2[9] = {0};              // DNG ColorMatrix2 (ColorMatrix1 if CM2 absent), row-major
    double forward_matrix2[9] = {0};            // only used with colour mode "fm"
    bool use_forward_matrix = false;            // finish84.py --ccm fm
    float black_level[4] = {0, 0, 0, 0};        // raw, per CFA position (row-major 2x2)
    int white_level = 4095;                     // raw
    int bayer = 2;                              // RCam enum: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    int sensor_w = 4032, sensor_h = 3024;       // full sensor size (StaticMetadata)
    RawView base_raw;                           // base frame raw crop (= rect A)
    // ---- the merge handed to FinishRaw (MFM output): planar or interleaved RGB u16
    int merge_w = 0, merge_h = 0;
    int merge_black = 2112, merge_white = 16380;   // MFM output levels for 12-bit input (g = 4: black*g, white*g)
    // ---- output
    int final_w = 0, final_h = 0;               // 0 = no upscale (finish at merge size); else enlarged to this (enlarge_rgb8)
    bool final_raisr = true;                    // false: Lanczos-3 only
    int jpeg_quality = 95;
    // ---- FuzeFrame JPEG look (NOT RCam; every value 1 = RCam's finishing byte for byte)
    float look_saturation = 1.0f;   // U / V of the 3D colour LUT scaled about neutral (0 = grey, 2 = double)
    float look_contrast = 1.0f;     // S-curve on the LUT's Y through mid-grey, slope at mid-grey (0.5 .. 1.5)
    float nr_luma = 1.0f;           // x LumaDenoise's shot / read noise variances (0 = off)
    float nr_chroma = 1.0f;         // x ChromaDenoise's shot / read noise variances (0 = off)
    bool look_is_default() const { return look_saturation == 1.0f && look_contrast == 1.0f && nr_luma == 1.0f && nr_chroma == 1.0f; }
};

}  // namespace f84
