// See rcam71_jpeg.h.
#include "rcam71_jpeg.h"
#include "rcam71/finish/ae71_ae.h"
#include "rcam71/finish/area71.h"
#include "rcam71/finish/awb71.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "rcam71/finish/f71_finish.h"
#include "rcam71/finish/f71_lib.h"
#include "rcam84/finish/f84_lib.h"
#include "rcam84/finish/f84_raisr.h"

namespace hhsr {

namespace {
bool set_why(std::string* why, const std::string& s) {
    if (why) *why = s;
    return false;
}

// The camera's own colours from its AsShotNeutral and ColorMatrix (XYZ D65 -> camera): gains = green / neutral, matrix
// = the inverse of (linear sRGB -> camera) with white kept white. false: no usable values (the finishing's own AWB runs).
bool camera_colours(const f84::ShotMeta& m, float gains[3], float a[9]) {
    static const double kXyz[9] = {0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522, 0.0721750, 0.0193339, 0.1191920, 0.9503041};
    const double* n = m.as_shot_neutral;
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(n[c]) || !(n[c] > 0.02) || n[c] > 50.0) return false;
    if (n[0] == 1.0 && n[1] == 1.0 && n[2] == 1.0) return false;   // not set
    double p[9];
    for (int i = 0; i < 3; ++i) {
        double s = 0;
        for (int j = 0; j < 3; ++j) {
            p[3 * i + j] = 0;
            for (int k = 0; k < 3; ++k) p[3 * i + j] += m.color_matrix2[3 * i + k] * kXyz[3 * k + j];
            s += p[3 * i + j];
        }
        if (!std::isfinite(s) || !(s > 0.05)) return false;
        for (int j = 0; j < 3; ++j) p[3 * i + j] /= s;
    }
    const double c0 = p[4] * p[8] - p[5] * p[7], c1 = p[5] * p[6] - p[3] * p[8], c2 = p[3] * p[7] - p[4] * p[6];
    const double det = p[0] * c0 + p[1] * c1 + p[2] * c2;
    if (!std::isfinite(det) || std::fabs(det) < 0.02) return false;
    const double q[9] = {c0, p[2] * p[7] - p[1] * p[8], p[1] * p[5] - p[2] * p[4],
                         c1, p[0] * p[8] - p[2] * p[6], p[2] * p[3] - p[0] * p[5],
                         c2, p[1] * p[6] - p[0] * p[7], p[0] * p[4] - p[1] * p[3]};
    for (int i = 0; i < 9; ++i) a[i] = (float)(q[i] / det);
    for (int c = 0; c < 3; ++c) gains[c] = (float)(n[1] / n[c]);
    return true;
}
}  // namespace

bool rcam71_finish_merge(const std::string& lib_path, const f84::ShotMeta& meta, const uint16_t* rgb,
                         std::vector<uint8_t>& jpeg, Rcam71Stats* stats, std::string* why,
                         std::vector<uint16_t>* merge_free, float look_vibrance, float look_contrast,
                         const RcamJpegOptions* size) {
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
    s.merged_frames = size ? size->merged_frames : 0;
    s.nr_luma = meta.nr_luma;
    s.nr_chroma = meta.nr_chroma;
    s.look_vibrance = look_vibrance;
    s.look_contrast = look_contrast;
    s.camera_colours = camera_colours(meta, s.camera_gains, s.camera_rgb2rgb);
    if (size) {
        s.look_sharpness = size->look_sharpness;
        s.look_brightness = size->look_brightness;
        s.corner_zoom = size->corner_zoom;
        s.analog_gain = size->analog_gain;
        s.foreign_awb = s.camera_colours ? size->pixel_colours : 0.f;
        for (int i = 0; i < 9; ++i) { s.camera_xyz_a[i] = meta.color_matrix1[i]; s.camera_xyz_d65[i] = meta.color_matrix2[i]; }
    }
    if (size && size->enlarges(meta.merge_w, meta.merge_h)) {
        s.resize = [size](std::vector<uint8_t>& p, int& w, int& h) {
            std::vector<uint8_t> up;
            std::string e;
            const f84::Lib* l84 = nullptr;
            const bool raisr = !size->lib84.empty() && size->full_w >= 2 * w && size->full_h >= 2 * h &&
                               (size_t)w * 2 * (size_t)h * 2 <= size->raisr_max_pixels;
            if (raisr) l84 = f84::lib_get(size->lib84, e);
            if (!f84::enlarge_rgb8(l84, raisr, p.data(), w, h, size->full_w, size->full_h, up, e) &&
                !f84::enlarge_rgb8(nullptr, false, p.data(), w, h, size->full_w, size->full_h, up, e))
                return;
            p.swap(up);
            w = size->full_w;
            h = size->full_h;
        };
    }
    f71::NightInfo71 info;
    if (!f71::night71_to_jpeg(lib, s, &jpeg, &err, &info)) {
        jpeg.clear();
        return set_why(why, "7.1 finishing: " + (err.empty() ? std::string("failed") : err));
    }
    if (stats) {
        stats->out_w = info.out_w;
        stats->out_h = info.out_h;
        stats->ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char b[260];
        std::snprintf(b, sizeof b, "%d frames, noise 1/%.1f 1/%.1f 1/%.1f of one, MSL %.4f, %s R %.3f B %.3f, net gain %.2f, HDR %.2f, sky %s (%.1f%%)", std::max(1, s.merged_frames), (double)info.noise_div[0], (double)info.noise_div[1], (double)info.noise_div[2], (double)info.msl, info.foreign_awb ? "own colours" : s.camera_colours ? "camera WB" : "AWB",
                      (double)info.awb_gains[0], (double)info.awb_gains[3], (double)info.net_gain, (double)info.hdr_ratio,
                      info.sky_ok ? "on" : "off", 100.0 * (double)info.sky_ratio);
        stats->note = b;
    }
    return true;
}

bool rcam71_meter(const std::string& lib_path, const f84::ShotMeta& meta, float gain, float* short_tet, float* long_tet,
                  std::string* why) {
    if (!meta.base_raw.data || meta.base_raw.w <= 0 || meta.base_raw.h <= 0) return set_why(why, "no metering frame");
    const int sh = meta.white_level == 4095 ? 2 : meta.white_level == 1023 ? 0 : meta.white_level == 16383 ? 4 : -1;
    if (sh < 0) return set_why(why, "white level must be 1023, 4095 or 16383");
    std::string err;
    const f71::Lib* lib = f71::lib_get(lib_path, err);
    if (!lib) return set_why(why, "7.1 library: " + err);
    const int w = meta.base_raw.w, h = meta.base_raw.h;
    std::vector<uint16_t> r10((size_t)w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) r10[(size_t)y * w + x] = (uint16_t)(meta.base_raw.data[(size_t)y * meta.base_raw.stride + x] >> sh);
    const float exp_ms = (float)(meta.exposure_time_s * 1000.0);
    f71::AwbInput ai;
    ai.raw = r10.data();
    ai.width = ai.stride = w;
    ai.height = h;
    ai.white_level = meta.white_level >> sh;
    ai.bayer = meta.bayer;
    ai.exposure_ms = exp_ms;
    ai.analog_gain = gain;
    for (int i = 0; i < 4; ++i) ai.black[i] = (float)((double)meta.black_level[i] / (double)(1 << sh));
    f71::AwbResult awb;
    if (!f71::run_awb(*lib, ai, &awb, &err)) return set_why(why, "AWB: " + err);
    float g[3], m[9];
    if (camera_colours(meta, g, m)) {
        const float g4[4] = {g[0], g[1], g[1], g[2]};
        std::memcpy(awb.awb_info + 0x04, g4, sizeof g4);
        std::memcpy(awb.awb_info + 0x14, m, sizeof m);
    }
    const std::vector<float> gm((size_t)17 * 13 * 4, 1.0f);
    f71::AeInput ae;
    ae.raw = meta.base_raw.data;
    ae.raw_w = w;
    ae.raw_h = h;
    ae.raw_row_stride = meta.base_raw.stride;
    ae.white_level = meta.white_level;
    ae.bayer_pattern = meta.bayer;
    ae.exposure_time_ms = ae.tb_exposure_time_ms = exp_ms;
    ae.analog_gain = gain;
    ae.digital_gain = ae.post_raw_digital_gain = 1.0f;
    ae.tb_factor = 1;
    std::memcpy(ae.awb, awb.awb_info, 0x3c);
    ae.timestamp_ns = 1000000000;
    ae.has_faces = false;
    ae.sensor_id = 0;
    for (int i = 0; i < 4; ++i) ae.black_levels[i] = meta.black_level[i];
    ae.gain_map = gm.data();
    ae.gm_w = 17;
    ae.gm_h = 13;
    ae.gm_vignette_applied = false;
    ae.ux_mode = 4;
    f71::AeResults r;
    if (!f71::compute_ae(*lib, ae, &r, &err)) return set_why(why, "AE: " + err);
    if (!(r.short_tet > 0.f) || !(r.long_tet > 0.f)) return set_why(why, "AE: no exposure");
    if (short_tet) *short_tet = r.short_tet;
    if (long_tet) *long_tet = r.long_tet;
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
    float few = 0.f;
    if (!opt.others.empty() && opt.merged_frames > 1) {
        f71::AreaDenoise a;
        a.frames = opt.merged_frames;
        a.others = opt.others;
        a.gw = opt.others_w;
        a.gh = opt.others_h;
        a.black = (float)meta.merge_black;
        a.white = (float)meta.merge_white;
        for (int c = 0; c < 3; ++c) a.gain[c] = meta.as_shot_neutral[c] > 0.0 ? (float)(meta.as_shot_neutral[1] / meta.as_shot_neutral[c]) : 1.f;
        a.noise_s = meta.noise_profile[0];
        a.noise_o = meta.noise_profile[1];
        few = f71::denoise_few_frames(rgb.data(), W, H, a);
    }
    if (!rcam71_finish_merge(lib_path, meta, rgb.data(), jpeg, stats, why, &rgb, opt.look_vibrance, opt.look_contrast, &opt)) return false;
    if (stats && few > 0.f) {
        char b[80];
        std::snprintf(b, sizeof b, ", few-frame areas %.0f%%", 100.0 * few);
        stats->note += b;
    }
    if (opt.exif) {
        RcamJpegExif e = opt.exif_fields;
        if (e.orientation == 0) e.orientation = info.orientation;
        if (e.software.empty()) e.software = "RCam 7.1 night finishing";
        rcam_jpeg_add_exif(jpeg, e);
    }
    return true;
}

}  // namespace hhsr
