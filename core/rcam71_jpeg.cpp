// See rcam71_jpeg.h.
#include "rcam71_jpeg.h"

#include <chrono>
#include <cstdio>

#include "rcam71/finish/f71_finish.h"
#include "rcam71/finish/f71_lib.h"
#include "rcam84/mfm/mfm84_libimport.h"

namespace hhsr {

const char* const kRcam71LibMd5 = "7c27ee64010d96106f4673ebcb68b5b1";

bool rcam71_import_library(const std::string& src_path, const std::string& dst_path, std::string* status) {
    return mfm84::import_library_md5(src_path, dst_path, kRcam71LibMd5, "GCam 7.1.015", status) ==
           mfm84::LibImportResult::Installed;
}

std::string rcam71_library_status(const std::string& path, bool* ok) {
    return mfm84::library_status_md5(path, kRcam71LibMd5, ok);
}

bool rcam71_lowlight_jpeg(const std::string& lib71_path, const f84::ShotMeta& meta, const uint16_t* merge_rgb,
                          std::vector<uint8_t>& jpeg, std::string* why, Rcam71Result* res, bool sky) {
    jpeg.clear();
    auto set_why = [&](const std::string& s) {
        if (why) *why = s;
        return false;
    };
    if (lib71_path.empty()) return set_why("the Google Camera 7.1 library is not imported");
    if (!merge_rgb || meta.merge_w <= 0 || meta.merge_h <= 0) return set_why("no merge");
    if (!meta.base_raw.data || meta.base_raw.w <= 0 || meta.base_raw.h <= 0) return set_why("no base frame");
    const auto t0 = std::chrono::steady_clock::now();
    // the library: read and md5-checked per shot (37.5 MB), freed when the finishing returns
    f71::Lib lib;
    std::string err;
    if (!lib.open(lib71_path, err)) return set_why("GCam 7.1 library: " + err);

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
    s.merge = merge_rgb;
    s.merge_w = meta.merge_w;
    s.merge_h = meta.merge_h;
    s.merge_planar = false;
    s.merge_black = (float)meta.merge_black;
    s.merge_white = meta.merge_white;
    s.sky = sky;
    s.jpeg_quality = 95;
    s.device = "blueline";
    s.nr_luma = meta.nr_luma;       // Settings > Night Sight Noise Reduction (1 = GCam 7.1's own denoise)
    s.nr_chroma = meta.nr_chroma;

    f71::NightInfo71 info;
    if (!f71::night71_to_jpeg(lib, s, &jpeg, &err, &info)) {
        jpeg.clear();
        return set_why("GCam 7.1 finishing: " + (err.empty() ? std::string("failed") : err));
    }
    if (res) {
        res->msl = info.msl;
        for (int c = 0; c < 4; ++c) res->awb_gains[c] = info.awb_gains[c];
        res->short_tet = info.short_tet;
        res->long_tet = info.long_tet;
        res->hdr_ratio = info.hdr_ratio;
        res->net_gain = info.net_gain;
        res->sky = info.sky_ok;
        res->sky_fraction = info.sky_ratio;
        res->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char b[320];
        std::snprintf(b, sizeof b,
                      "GCam 7.1.015 finishing: MSL %.4f, AWB R %.3f B %.3f, TET short %.3f long %.3f, HDR %.2f, "
                      "sky %s (%.1f%%), %.0f ms",
                      (double)info.msl, (double)info.awb_gains[0], (double)info.awb_gains[3], (double)info.short_tet,
                      (double)info.long_tet, (double)info.hdr_ratio, info.sky_ok ? "on" : "off",
                      100.0 * (double)info.sky_ratio, res->ms);
        res->note = b;
    }
    return true;
}

}  // namespace hhsr
