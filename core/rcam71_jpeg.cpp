// See rcam71_jpeg.h.
#include "rcam71_jpeg.h"

#include <chrono>
#include <cstdio>

#include "rcam71/finish/f71_finish.h"
#include "rcam71/finish/f71_lib.h"

namespace hhsr {

namespace {
bool set_why(std::string* why, const std::string& s) {
    if (why) *why = s;
    return false;
}
}  // namespace

bool rcam71_finish_merge(const std::string& lib_path, const f84::ShotMeta& meta, const uint16_t* rgb,
                         std::vector<uint8_t>& jpeg, Rcam71Stats* stats, std::string* why,
                         std::vector<uint16_t>* merge_free) {
    jpeg.clear();
    if (!rgb || meta.merge_w <= 0 || meta.merge_h <= 0) return set_why(why, "no merge");
    if (!meta.base_raw.data || meta.base_raw.w <= 0 || meta.base_raw.h <= 0) return set_why(why, "no base frame");
    const auto t0 = std::chrono::steady_clock::now();
    f71::Lib lib;   // read and md5-checked per shot (37.5 MB), freed when the finishing returns
    std::string err;
    if (!lib.open(lib_path, err)) return set_why(why, "7.1 library: " + err);
    f71::NightShot71 s;
    s.base_raw = meta.base_raw.data;
    s.raw_w = meta.base_raw.w;
    s.raw_h = meta.base_raw.h;
    s.raw_stride = meta.base_raw.stride;
    s.bayer = meta.bayer;
    for (int i = 0; i < 4; ++i) s.black[i] = meta.black_level[i];
    s.white = meta.white_level;
    s.exposure_s = meta.exposure_time_s;
    for (int i = 0; i < 3; ++i) s.as_shot_neutral[i] = meta.as_shot_neutral[i];
    s.noise_S = meta.noise_profile[0];
    s.noise_O = meta.noise_profile[1];
    s.merge = rgb;
    s.merge_w = meta.merge_w;
    s.merge_h = meta.merge_h;
    s.merge_free = merge_free;
    s.merge_black = (float)meta.merge_black;
    s.merge_white = meta.merge_white;
    s.nr_luma = meta.nr_luma;
    s.nr_chroma = meta.nr_chroma;
    f71::NightInfo71 info;
    if (!f71::night71_to_jpeg(lib, s, &jpeg, &err, &info)) {
        jpeg.clear();
        return set_why(why, "7.1 finishing: " + (err.empty() ? std::string("failed") : err));
    }
    if (stats) {
        stats->out_w = meta.merge_w;
        stats->out_h = meta.merge_h;
        stats->ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char b[200];
        std::snprintf(b, sizeof b, "MSL %.4f, AWB R %.3f B %.3f, net gain %.2f, HDR %.2f, sky %s (%.1f%%)", (double)info.msl,
                      (double)info.awb_gains[0], (double)info.awb_gains[3], (double)info.net_gain, (double)info.hdr_ratio,
                      info.sky_ok ? "on" : "off", 100.0 * (double)info.sky_ratio);
        stats->note = b;
    }
    return true;
}

bool rcam71_finish_linear_dng(const std::string& lib_path, const RcamBaseFrame& base, const std::string& dng_path,
                              const RcamJpegOptions& opt, std::vector<uint8_t>& jpeg, Rcam71Stats* stats,
                              std::string* why) {
    jpeg.clear();
    if (!base.valid()) return set_why(why, "no base frame");
    std::vector<uint16_t> rgb;
    int W = 0, H = 0;
    LinearDngColorInfo info;
    if (!load_linear_dng_rgb16_info(dng_path, rgb, W, H, info)) return set_why(why, "cannot read the merged DNG");
    float sb[3], sw[3];
    const bool levels = rcam_dng_stored_levels(dng_path, sb, sw);
    if (!rcam_merge_from_linear_dng16(rgb, W, H, info, base.meta, why, levels ? sb : nullptr, levels ? sw : nullptr))
        return false;
    f84::ShotMeta meta = base.meta;
    meta.nr_luma = opt.nr_luma;
    meta.nr_chroma = opt.nr_chroma;
    if (!rcam71_finish_merge(lib_path, meta, rgb.data(), jpeg, stats, why, &rgb)) return false;
    if (opt.exif) {
        RcamJpegExif e = opt.exif_fields;
        if (e.orientation == 0) e.orientation = info.orientation;
        if (e.software.empty()) e.software = "RCam 7.1 night finishing";
        rcam_jpeg_add_exif(jpeg, e);
    }
    return true;
}

}  // namespace hhsr
