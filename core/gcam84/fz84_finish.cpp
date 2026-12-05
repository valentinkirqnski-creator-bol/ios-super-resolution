// fz84_finish.cpp - this app's merged DNG -> GCam 8.4.167 finishing (see fz84_finish.h). Our own glue code.
#include "fz84_finish.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "../dng_writer.h"
#include "finish/f84_finish.h"
#include "finish/n84_finish.h"

namespace fz84 {

namespace {

void put16(std::vector<uint8_t> &v, uint32_t x) { v.push_back((uint8_t)(x & 0xff)); v.push_back((uint8_t)(x >> 8)); }
void put32(std::vector<uint8_t> &v, uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back((uint8_t)((x >> (8 * i)) & 0xff)); }

// APP1 Exif (IFD0: Orientation, Software) + COM, inserted after SOI (+ JFIF APP0); the finishing's bytes stay.
void add_jpeg_exif(std::vector<uint8_t> &jpeg, const std::string &software, int orientation) {
    if (jpeg.size() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) return;
    size_t at = 2;
    if (jpeg.size() >= 6 && jpeg[2] == 0xFF && jpeg[3] == 0xE0) at = 4 + (((size_t)jpeg[4] << 8) | jpeg[5]);
    if (at > jpeg.size()) return;
    const std::string sw = software.substr(0, 4000);
    std::vector<uint8_t> tiff = {'I', 'I', 0x2A, 0x00};
    put32(tiff, 8);
    const uint32_t n = orientation >= 1 && orientation <= 8 ? 2u : 1u;
    put16(tiff, n);
    const uint32_t str_off = 8 + 2 + 12 * n + 4;
    if (n == 2) { put16(tiff, 274); put16(tiff, 3); put32(tiff, 1); put16(tiff, (uint32_t)orientation); put16(tiff, 0); }
    put16(tiff, 305); put16(tiff, 2); put32(tiff, (uint32_t)sw.size() + 1); put32(tiff, str_off);
    put32(tiff, 0);
    tiff.insert(tiff.end(), sw.begin(), sw.end());
    tiff.push_back(0);
    std::vector<uint8_t> seg = {0xFF, 0xE1};
    const size_t app1_len = 2 + 6 + tiff.size();
    seg.push_back((uint8_t)(app1_len >> 8)); seg.push_back((uint8_t)(app1_len & 0xff));
    const uint8_t exif_id[6] = {'E', 'x', 'i', 'f', 0, 0};
    seg.insert(seg.end(), exif_id, exif_id + 6);
    seg.insert(seg.end(), tiff.begin(), tiff.end());
    seg.push_back(0xFF); seg.push_back(0xFE);
    const size_t com_len = 2 + sw.size();
    seg.push_back((uint8_t)(com_len >> 8)); seg.push_back((uint8_t)(com_len & 0xff));
    seg.insert(seg.end(), sw.begin(), sw.end());
    jpeg.insert(jpeg.begin() + (long)at, seg.begin(), seg.end());
}

// GCam's enum: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
int bayer_of(const int cfa[4]) {
    static const int pat[4][4] = {{0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};
    for (int b = 0; b < 4; ++b)
        if (std::equal(cfa, cfa + 4, pat[b])) return b + 1;
    return 0;
}

}  // namespace

bool finish_merged_dng(const std::string &merged_dng, const std::string &base_dng, const BaseFrame *base,
                       const std::string &lib_path, bool night, int orientation, const std::string &software,
                       Result &out, std::string *why) {
    auto fail = [&](const std::string &m) { if (why) *why = m; return false; };
    const auto t0 = std::chrono::steady_clock::now();
    out = Result();
    if (lib_path.empty()) return fail("the Google Camera 8.4 library is not imported (Settings > Import Google Camera 8.4 library)");
    // ---- the merge
    std::vector<uint16_t> rgb;
    int W = 0, H = 0;
    hhsr::LinearDngColorInfo info;
    if (!hhsr::load_linear_dng_rgb16_info(merged_dng, rgb, W, H, info) || W <= 0 || H <= 0 ||
        rgb.size() != (size_t)W * H * 3)
        return fail("could not read the merged DNG");
    // ---- base frame + mode
    int sw = 0, sh = 0;
    if (!base_dng.empty()) {
        // read below by f84::shot_meta_from_dng (needs the mode first: try 1x, then the 2x grid)
    } else if (!base || base->raw.size() != (size_t)base->w * base->h || base->w <= 0) {
        return fail("no reference frame raw");
    } else {
        sw = base->w; sh = base->h;
    }
    f84::ShotMeta meta;
    std::vector<uint16_t> raw_storage;
    f84::MergeMode mode = f84::MergeMode::k1x;
    if (!base_dng.empty()) {
        std::string e1, e2;
        if (f84::shot_meta_from_dng(base_dng, f84::MergeMode::k1x, W, H, meta, raw_storage, e1)) {
            mode = f84::MergeMode::k1x;
        } else if (f84::shot_meta_from_dng(base_dng, f84::MergeMode::kFull2x, W, H, meta, raw_storage, e2)) {
            mode = f84::MergeMode::kFull2x;
        } else {
            return fail("merge size " + std::to_string(W) + "x" + std::to_string(H) +
                        " is neither the sensor nor the 2x grid (digital zoom crop?): " + e1);
        }
    } else {
        if (W == sw && H == sh) mode = f84::MergeMode::k1x;
        else if (W == 2 * sw && H == 2 * sh) mode = f84::MergeMode::kFull2x;
        else
            return fail("merge size " + std::to_string(W) + "x" + std::to_string(H) + " is neither the sensor (" +
                        std::to_string(sw) + "x" + std::to_string(sh) + ") nor the 2x grid (digital zoom crop?)");
        const int bayer = bayer_of(base->cfa);
        if (bayer < 1) return fail("unsupported CFA pattern");
        meta = f84::ShotMeta();
        meta.exposure_time_s = base->exposure_s;
        meta.iso = base->iso;
        for (int i = 0; i < 3; ++i) meta.as_shot_neutral[i] = base->neutral[i];
        meta.noise_profile[0] = base->noise_s;
        meta.noise_profile[1] = base->noise_o;
        for (int i = 0; i < 9; ++i) meta.color_matrix2[i] = base->color_matrix[i];
        meta.use_forward_matrix = false;
        for (int i = 0; i < 4; ++i) meta.black_level[i] = base->black[i];
        meta.white_level = base->white;
        meta.bayer = bayer;
        meta.sensor_w = sw;
        meta.sensor_h = sh;
        meta.base_raw.data = base->raw.data();
        meta.base_raw.w = sw;
        meta.base_raw.h = sh;
        meta.base_raw.stride = sw;
        meta.merge_w = W;
        meta.merge_h = H;
        // SABRE output levels (run84.py): g = max(16384 / (white + 1), 1); black = round(g * black[0]); white = g * white
        const int g = std::max(0x4000 / (base->white + 1), 1);
        meta.merge_black = (int)std::nearbyint(g * (double)base->black[0]);
        meta.merge_white = g * base->white;
    }
    meta.final_w = 0;   // finished at the merge size (12 MP or 48 MP), no RAISR
    meta.final_h = 0;
    meta.jpeg_quality = 95;
    // ---- the merge as SABRE hands it to the finishing: camera-native (AnalogBalance divided out), SABRE levels
    float ab[3] = {1.f, 1.f, 1.f};
    if (info.has_analog_balance)
        for (int c = 0; c < 3; ++c) ab[c] = (std::isfinite(info.analog_balance[c]) && info.analog_balance[c] > 0.f) ? info.analog_balance[c] : 1.f;
    const double mb = meta.merge_black, span = (double)meta.merge_white - (double)meta.merge_black;
    const double k[3] = {span / (65535.0 * ab[0]), span / (65535.0 * ab[1]), span / (65535.0 * ab[2])};
    for (size_t i = 0; i < rgb.size(); ++i) {
        const double v = mb + (double)rgb[i] * k[i % 3];
        rgb[i] = (uint16_t)std::min(65535.0, std::max(0.0, std::nearbyint(v)));
    }
    // ---- GCam 8.4 finishing (Night Sight or normal)
    std::string err;
    f84::FinishStats st;
    bool ok = false;
    std::string what;
    if (night) {
        f84::NightAwb awb;
        std::string aerr;
        if (f84::night84_awb(lib_path, meta, awb, aerr) && awb.ok) {
            ok = f84::night84_to_jpeg(lib_path, meta, rgb.data(), out.jpeg, err, &st, nullptr, &awb);
            char b[200];
            std::snprintf(b, sizeof b, "GCam 8.4 Night Sight finishing (GCam AWB gains R %.5f B %.5f, log scene brightness %.4f)",
                          (double)awb.gains[0], (double)awb.gains[3], (double)awb.log_scene_brightness);
            what = b;
        } else {
            ok = f84::finish84_to_jpeg(lib_path, meta, rgb.data(), out.jpeg, err, &st);
            what = "GCam 8.4 finishing (Night Sight AWB unavailable: " + (aerr.empty() ? std::string("no result") : aerr) + ")";
        }
    } else {
        ok = f84::finish84_to_jpeg(lib_path, meta, rgb.data(), out.jpeg, err, &st);
        what = "GCam 8.4 finishing";
    }
    if (!ok) return fail(err.empty() ? std::string("GCam 8.4 finishing failed") : err);
    out.w = st.out_w;
    out.h = st.out_h;
    char line[160];
    std::snprintf(line, sizeof line, ", %s %dx%d, %.1f s", mode == f84::MergeMode::k1x ? "1x" : "2x grid", W, H,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    out.note = what + line + (st.note.empty() ? std::string() : "; " + st.note);
    add_jpeg_exif(out.jpeg, software + "; " + out.note, orientation >= 1 && orientation <= 8 ? orientation : info.orientation);
    return true;
}

}  // namespace fz84
