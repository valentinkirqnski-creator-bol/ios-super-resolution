// shot_meta_from_burst (see f84_finish.h): the inputs the oracle harness (finish84.py / run84.py) builds from the DNGs.
#include <algorithm>
#include <cmath>

#include "f84_dng.h"
#include "f84_finish.h"

namespace f84 {

bool shot_meta_from_burst(const std::string& burst_dir, MergeMode mode, int merge_w, int merge_h, ShotMeta& m,
                          std::vector<uint16_t>& raw_storage, std::string& err) {
    std::string path;
    if (!dng_first_in_dir(burst_dir, path, err)) return false;
    return shot_meta_from_dng(path, mode, merge_w, merge_h, m, raw_storage, err);
}

bool shot_meta_from_dng(const std::string& path, MergeMode mode, int merge_w, int merge_h, ShotMeta& m,
                        std::vector<uint16_t>& raw_storage, std::string& err) {
    DngFrame f;
    if (!dng_read_frame(path, true, f, err)) return false;
    if (f.bayer < 1 || f.bayer > 4) { err = "unsupported CFA pattern in " + path; return false; }
    m = ShotMeta();
    m.exposure_time_s = f.exposure_time_s;
    m.iso = f.iso;
    for (int i = 0; i < 3; i++) m.as_shot_neutral[i] = f.as_shot_neutral[i];
    m.noise_profile[0] = f.noise_profile[0];
    m.noise_profile[1] = f.noise_profile[1];
    for (int i = 0; i < 9; i++) { m.color_matrix1[i] = f.color_matrix_lamp[i]; m.color_matrix2[i] = f.color_matrix[i]; m.forward_matrix2[i] = f.forward_matrix[i]; }
    for (int i = 0; i < 4; i++) m.black_level[i] = f.black_level[i];
    m.white_level = f.white_level;
    m.bayer = f.bayer;
    m.sensor_w = f.width;
    m.sensor_h = f.height;
    // MFM rect A on the sensor: run84.py (zoom 2 for the zoom modes, 1 for 1x), multiples of 4, origin even
    const double zoom = (mode == MergeMode::k1x || mode == MergeMode::kFull2x) ? 1.0 : 2.0;
    const int cw = (int)std::nearbyint(f.width / zoom / 4) * 4, ch = (int)std::nearbyint(f.height / zoom / 4) * 4;
    const int cx0 = (f.width - cw) / 4 * 2, cy0 = (f.height - ch) / 4 * 2;
    const int scale = (mode == MergeMode::kZoom2x2xGrid || mode == MergeMode::kFull2x) ? 2 : 1;
    if (merge_w != cw * scale || merge_h != ch * scale) {
        err = "merge size " + std::to_string(merge_w) + "x" + std::to_string(merge_h) + " does not match the mode (expected " +
              std::to_string(cw * scale) + "x" + std::to_string(ch * scale) + ")";
        return false;
    }
    raw_storage.resize((size_t)cw * ch);
    for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++) raw_storage[(size_t)y * cw + x] = f.raw[(size_t)(cy0 + y) * f.width + cx0 + x];
    m.base_raw.data = raw_storage.data();
    m.base_raw.w = cw;
    m.base_raw.h = ch;
    m.base_raw.stride = cw;
    m.merge_w = merge_w;
    m.merge_h = merge_h;
    // MFM output levels (run84.py): g = max(16384 / (white + 1), 1); black = round(g * black[0]); white = g * white
    const int g = std::max(0x4000 / (f.white_level + 1), 1);
    m.merge_black = (int)std::nearbyint(g * (double)f.black_level[0]);
    m.merge_white = g * f.white_level;
    m.final_w = mode == MergeMode::kZoom2x ? 2 * merge_w : 0;
    m.final_h = mode == MergeMode::kZoom2x ? 2 * merge_h : 0;
    return true;
}

}  // namespace f84
