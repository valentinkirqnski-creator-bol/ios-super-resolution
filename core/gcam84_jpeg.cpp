// See gcam84_jpeg.h.
#include "gcam84_jpeg.h"

#include "ffinish/ff_finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "gcam84/finish/f84_dng.h"
#include "gcam84/finish/n84_finish.h"

namespace hhsr {

namespace {

bool set_why(std::string* why, const std::string& s) {
    if (why) *why = s;
    return false;
}

std::string base_name(const std::string& p) {
    const size_t k = p.find_last_of("/\\");
    return k == std::string::npos ? p : p.substr(k + 1);
}

// GCam bayer enum (f84_dng.cpp): the CFA colours as "rggb" / "bggr" / "grbg" / "gbrg" -> 1 / 2 / 3 / 4, else 0.
int bayer_enum(const int cfa[4]) {
    char s[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 4; i++) s[i] = "rgb?"[std::min(std::max(cfa[i], 0), 3)];
    return !std::strcmp(s, "rggb") ? 1 : !std::strcmp(s, "bggr") ? 2 : !std::strcmp(s, "grbg") ? 3
         : !std::strcmp(s, "gbrg") ? 4 : 0;
}

// rect A of `mode` on the sensor, exactly f84_shot.cpp (shot_meta_from_dng)
void rect_a(f84::MergeMode mode, int w, int h, int& cx0, int& cy0, int& cw, int& ch, int& scale) {
    const double zoom = (mode == f84::MergeMode::k1x || mode == f84::MergeMode::kFull2x) ? 1.0 : 2.0;
    cw = (int)std::nearbyint(w / zoom / 4) * 4;
    ch = (int)std::nearbyint(h / zoom / 4) * 4;
    cx0 = (w - cw) / 4 * 2;
    cy0 = (h - ch) / 4 * 2;
    scale = (mode == f84::MergeMode::kZoom2x2xGrid || mode == f84::MergeMode::kFull2x) ? 2 : 1;
}

// Colour (0 R, 1 G, 2 B) of each CFA position of GCam's bayer enum.
void cfa_colours(int bayer, int c[4]) {
    static const int k[5][4] = {{0, 1, 1, 2}, {0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};
    const int b = (bayer >= 1 && bayer <= 4) ? bayer : 0;
    for (int i = 0; i < 4; i++) c[i] = k[b][i];
}

} // namespace

bool gcam_merge_geometry(int sensor_w, int sensor_h, float scale, float crop_zoom, f84::MergeMode& mode,
                         int& merge_w, int& merge_h, std::string* why) {
    if (sensor_w <= 0 || sensor_h <= 0) return set_why(why, "no sensor size");
    const bool zoom1 = !(crop_zoom > 1.0001f);
    const bool zoom2 = std::fabs(crop_zoom - 2.f) < 1e-3f;
    if (std::fabs(scale - 1.f) < 1e-3f && zoom1) mode = f84::MergeMode::k1x;
    else if (std::fabs(scale - 2.f) < 1e-3f && zoom1) mode = f84::MergeMode::kFull2x;
    else if (std::fabs(scale - 2.f) < 1e-3f && zoom2) mode = f84::MergeMode::kZoom2x2xGrid;
    else {
        char b[128];
        std::snprintf(b, sizeof b, "no GCam merge mode for scale %.2f at %.2fx zoom", scale, crop_zoom);
        return set_why(why, b);
    }
    int cx0, cy0, cw, ch, s;
    rect_a(mode, sensor_w, sensor_h, cx0, cy0, cw, ch, s);
    if (mode == f84::MergeMode::kZoom2x2xGrid) {
        // the pipeline's centre crop (raw_io.cpp / SRBridge DecodeRawFrameDictionary) must be GCam's rect A
        const int tch = (int)((float)sensor_h / crop_zoom + 1e-4f) & ~1;
        const int tcw = (int)((float)sensor_w / crop_zoom + 1e-4f) & ~1;
        const int ty0 = ((sensor_h - tch) / 2) & ~1, tx0 = ((sensor_w - tcw) / 2) & ~1;
        if (tch != ch || tcw != cw || ty0 != cy0 || tx0 != cx0)
            return set_why(why, "the 2x crop is not GCam's centre crop for this sensor size");
    } else if (cw != sensor_w || ch != sensor_h) {
        return set_why(why, "sensor size is not a multiple of 4");
    }
    merge_w = cw * s;
    merge_h = ch * s;
    return true;
}

bool gcam_base_from_dng(const std::string& dng_path, float scale, float crop_zoom, GcamBaseFrame& out,
                        std::string* why) {
    out.clear();
    f84::DngFrame hdr;
    std::string err;
    if (!f84::dng_read_frame(dng_path, false, hdr, err)) return set_why(why, "base DNG: " + err);
    f84::MergeMode mode;
    int mw = 0, mh = 0;
    if (!gcam_merge_geometry(hdr.width, hdr.height, scale, crop_zoom, mode, mw, mh, why)) return false;
    if (!f84::shot_meta_from_dng(dng_path, mode, mw, mh, out.meta, out.raw, err)) {
        out.clear();
        return set_why(why, "base DNG: " + err);
    }
    out.mode = mode;
    out.source = "DNG " + base_name(dng_path);
    return true;
}

bool gcam_base_from_raw(const uint16_t* raw, int w, int h, size_t stride, const GcamRawMeta& md, float scale,
                        float crop_zoom, const std::string& source, GcamBaseFrame& out, std::string* why) {
    out.clear();
    if (!raw || w <= 0 || h <= 0 || stride < (size_t)w) return set_why(why, "no base raw");
    const int bayer = bayer_enum(md.cfa);
    if (bayer < 1 || bayer > 4) return set_why(why, "unsupported CFA pattern");
    if (md.white_level <= 0) return set_why(why, "no white level");
    f84::MergeMode mode;
    int mw = 0, mh = 0;
    if (!gcam_merge_geometry(w, h, scale, crop_zoom, mode, mw, mh, why)) return false;
    // From here on f84_shot.cpp shot_meta_from_dng, with the DngFrame fields taken from the capture metadata.
    f84::ShotMeta& m = out.meta;
    m = f84::ShotMeta();
    m.exposure_time_s = md.exposure_time_s;
    m.iso = md.iso;
    for (int i = 0; i < 3; i++) m.as_shot_neutral[i] = md.as_shot_neutral[i];
    m.noise_profile[0] = md.noise_profile[0];
    m.noise_profile[1] = md.noise_profile[1];
    for (int i = 0; i < 9; i++) { m.color_matrix2[i] = md.color_matrix[i]; m.forward_matrix2[i] = md.forward_matrix[i]; }
    for (int i = 0; i < 4; i++) m.black_level[i] = md.black_level[i];
    m.white_level = md.white_level;
    m.bayer = bayer;
    m.sensor_w = w;
    m.sensor_h = h;
    int cx0, cy0, cw, ch, s;
    rect_a(mode, w, h, cx0, cy0, cw, ch, s);
    out.raw.resize((size_t)cw * ch);
    for (int y = 0; y < ch; y++)
        std::memcpy(&out.raw[(size_t)y * cw], raw + (size_t)(cy0 + y) * stride + cx0, sizeof(uint16_t) * (size_t)cw);
    m.base_raw.data = out.raw.data();
    m.base_raw.w = cw;
    m.base_raw.h = ch;
    m.base_raw.stride = cw;
    m.merge_w = mw;
    m.merge_h = mh;
    const int g = std::max(0x4000 / (md.white_level + 1), 1);
    m.merge_black = (int)std::nearbyint(g * (double)md.black_level[0]);
    m.merge_white = g * md.white_level;
    m.final_w = 0;
    m.final_h = 0;
    out.mode = mode;
    out.source = source;
    return true;
}

namespace {
// Per output channel: B_c (the merge level of the channel's black) and the u16 -> merge scale.
struct ChannelMap {
    double black[3];      // B_c = g * black_c (exactly merge_black when black_c == black[0])
    double gain[3];       // merge units per DNG unit
    int lo = 0, hi = 65535;   // clamp of the merge values
};

bool channel_map(const f84::ShotMeta& meta, const LinearDngColorInfo* info, ChannelMap& cm, std::string* why) {
    if (meta.white_level <= 0 || meta.merge_white <= meta.merge_black) return set_why(why, "bad merge levels");
    const int g = std::max(0x4000 / (meta.white_level + 1), 1);
    int col[4];
    cfa_colours(meta.bayer, col);
    // pre-whitened DNG (AnalogBalance present, Config::dng_store_unwhitened off): undo wb[c] / wb[G]
    double unwb[3] = {1.0, 1.0, 1.0};
    if (info && info->has_analog_balance) {
        const double ag = info->analog_balance[1];
        for (int c = 0; c < 3; c++) {
            const double a = info->analog_balance[c];
            if (!(a > 0.0) || !(ag > 0.0)) return set_why(why, "bad AnalogBalance in the merged DNG");
            unwb[c] = ag / a;
        }
    }
    for (int c = 0; c < 3; c++) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < 4; i++)
            if (col[i] == c) { sum += meta.black_level[i]; n++; }
        const double bc = n ? sum / n : meta.black_level[0];
        cm.black[c] = (bc == (double)meta.black_level[0]) ? (double)meta.merge_black : g * bc;
        cm.gain[c] = unwb[c] * ((double)meta.merge_white - cm.black[c]) / 65535.0;
    }
    // Camera space never exceeds sensor white (the DNG encoder clipped it there); only a pre-whitened channel whose
    // gain is below green's could map past it, and GCam's merge saturates at its white.
    cm.lo = 0;
    cm.hi = meta.merge_white;
    return true;
}
} // namespace

bool gcam_merge_from_linear_dng16(std::vector<uint16_t>& rgb, int W, int H, const LinearDngColorInfo& info,
                                  const f84::ShotMeta& meta, std::string* why) {
    if (W != meta.merge_w || H != meta.merge_h) {
        char b[160];
        std::snprintf(b, sizeof b, "merged image %dx%d is not the size GCam's finishing expects (%dx%d)", W, H,
                      meta.merge_w, meta.merge_h);
        return set_why(why, b);
    }
    if (rgb.size() != (size_t)W * H * 3) return set_why(why, "merged DNG is not 3-channel");
    ChannelMap cm;
    if (!channel_map(meta, &info, cm, why)) return false;
    // A table per channel: 3 x 64K entries, then one lookup per sample.
    std::vector<uint16_t> lut((size_t)3 * 65536);
    for (int c = 0; c < 3; c++)
        for (int s = 0; s < 65536; s++) {
            const double v = std::nearbyint(cm.black[c] + (double)s * cm.gain[c]);
            lut[(size_t)c * 65536 + s] = (uint16_t)std::min<double>(cm.hi, std::max<double>(cm.lo, v));
        }
    const size_t n = (size_t)W * H;
    for (size_t i = 0; i < n; i++) {
        uint16_t* p = &rgb[i * 3];
        p[0] = lut[p[0]];
        p[1] = lut[(size_t)65536 + p[1]];
        p[2] = lut[(size_t)2 * 65536 + p[2]];
    }
    return true;
}

void gcam_linear_dng16_from_merge(std::vector<uint16_t>& rgb, const f84::ShotMeta& meta) {
    ChannelMap cm;
    if (!channel_map(meta, nullptr, cm, nullptr)) return;
    for (size_t i = 0; i < rgb.size(); i++) {
        const int c = (int)(i % 3);
        // u = (m - B_c) / (white - B_c), clipped to [0, 1] as the pipeline's DNG encoder does
        double u = ((double)rgb[i] - cm.black[c]) / ((double)meta.merge_white - cm.black[c]);
        u = std::min(1.0, std::max(0.0, u));
        rgb[i] = (uint16_t)(u * 65535.0 + 0.5);
    }
}

namespace {
struct TiffEntry {
    uint16_t tag = 0, type = 0;
    uint32_t count = 0;
    std::vector<uint8_t> data;   // little-endian value bytes
};
void le16(std::vector<uint8_t>& v, uint32_t x) { v.push_back((uint8_t)x); v.push_back((uint8_t)(x >> 8)); }
void le32(std::vector<uint8_t>& v, uint32_t x) { le16(v, x & 0xffff); le16(v, x >> 16); }
TiffEntry t_ascii(uint16_t tag, const std::string& s0) {
    const std::string s = s0.substr(0, 1000);
    TiffEntry e;
    e.tag = tag; e.type = 2; e.count = (uint32_t)s.size() + 1;
    e.data.assign(s.begin(), s.end());
    e.data.push_back(0);
    return e;
}
TiffEntry t_short(uint16_t tag, uint32_t v) {
    TiffEntry e;
    e.tag = tag; e.type = 3; e.count = 1;
    le16(e.data, v);
    return e;
}
TiffEntry t_long(uint16_t tag, uint32_t v) {
    TiffEntry e;
    e.tag = tag; e.type = 4; e.count = 1;
    le32(e.data, v);
    return e;
}
// positive value as a RATIONAL: num / den with den a power of ten, reduced
TiffEntry t_rational(uint16_t tag, double v, uint32_t den) {
    uint64_t num = (uint64_t)std::llround(v * den), d = den;
    // an exposure like 1/120 s reads better as 1/120 than as 8333/1000000
    if (v > 0 && v < 1 && std::fabs(1.0 / v - std::nearbyint(1.0 / v)) < 1e-3 * (1.0 / v)) {
        num = 1;
        d = (uint64_t)std::llround(1.0 / v);
    }
    uint64_t a = num, b = d;
    while (b) { const uint64_t t = a % b; a = b; b = t; }
    if (a > 1) { num /= a; d /= a; }
    TiffEntry e;
    e.tag = tag; e.type = 5; e.count = 1;
    le32(e.data, (uint32_t)std::min<uint64_t>(num, 0xffffffffu));
    le32(e.data, (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(d, 0xffffffffu)));
    return e;
}
} // namespace

void gcam_jpeg_add_exif(std::vector<uint8_t>& jpeg, const GcamJpegExif& x) {
    if (jpeg.size() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) return;
    size_t at = 2;   // after SOI, and after a JFIF APP0 if the encoder wrote one
    if (jpeg.size() >= 6 && jpeg[2] == 0xFF && jpeg[3] == 0xE0) at = 4 + (((size_t)jpeg[4] << 8) | jpeg[5]);
    if (at > jpeg.size()) return;
    // entries in ascending tag order per IFD (TIFF requirement)
    std::vector<TiffEntry> ifd0, exif;
    if (!x.make.empty()) ifd0.push_back(t_ascii(271, x.make));
    if (!x.model.empty()) ifd0.push_back(t_ascii(272, x.model));
    if (x.orientation >= 1 && x.orientation <= 8) ifd0.push_back(t_short(274, (uint32_t)x.orientation));
    if (!x.software.empty()) ifd0.push_back(t_ascii(305, x.software));
    if (!x.datetime.empty()) ifd0.push_back(t_ascii(306, x.datetime));
    if (x.exposure_s > 0.f) exif.push_back(t_rational(33434, x.exposure_s, 1000000));
    if (x.f_number > 0.f) exif.push_back(t_rational(33437, x.f_number, 100));
    if (x.iso > 0.f) exif.push_back(t_short(34855, (uint32_t)std::min(65535.f, x.iso + 0.5f)));
    if (!x.datetime.empty()) exif.push_back(t_ascii(36867, x.datetime));
    if (x.focal_mm > 0.f) exif.push_back(t_rational(37386, x.focal_mm, 100));
    if (!x.lens_model.empty()) exif.push_back(t_ascii(42036, x.lens_model));
    const uint32_t n0 = (uint32_t)ifd0.size() + (exif.empty() ? 0u : 1u), n1 = (uint32_t)exif.size();
    if (n0 == 0) return;
    const uint32_t ifd0_size = 2 + 12 * n0 + 4, ifd1_size = n1 ? 2 + 12 * n1 + 4 : 0;
    if (n1) ifd0.push_back(t_long(34665, 8 + ifd0_size));   // ExifIFD pointer (largest IFD0 tag: stays last)
    const uint32_t data_base = 8 + ifd0_size + ifd1_size;
    std::vector<uint8_t> tiff = {'I', 'I', 0x2A, 0x00};
    le32(tiff, 8);
    std::vector<uint8_t> data;
    auto emit_ifd = [&](const std::vector<TiffEntry>& es) {
        le16(tiff, (uint32_t)es.size());
        for (const TiffEntry& e : es) {
            le16(tiff, e.tag);
            le16(tiff, e.type);
            le32(tiff, e.count);
            if (e.data.size() <= 4) {
                for (size_t k = 0; k < 4; k++) tiff.push_back(k < e.data.size() ? e.data[k] : 0);
            } else {
                le32(tiff, data_base + (uint32_t)data.size());
                data.insert(data.end(), e.data.begin(), e.data.end());
                if (data.size() & 1) data.push_back(0);   // word-aligned values
            }
        }
        le32(tiff, 0);   // no next IFD
    };
    emit_ifd(ifd0);
    if (n1) emit_ifd(exif);
    tiff.insert(tiff.end(), data.begin(), data.end());
    if (tiff.size() + 8 > 65535) return;
    std::vector<uint8_t> seg = {0xFF, 0xE1};
    const size_t len = 2 + 6 + tiff.size();
    seg.push_back((uint8_t)(len >> 8));
    seg.push_back((uint8_t)(len & 0xff));
    const uint8_t exif_id[6] = {'E', 'x', 'i', 'f', 0, 0};
    seg.insert(seg.end(), exif_id, exif_id + 6);
    seg.insert(seg.end(), tiff.begin(), tiff.end());
    jpeg.insert(jpeg.begin() + (long)at, seg.begin(), seg.end());
}

bool gcam_finish_linear_dng(const std::string& lib_path, const GcamBaseFrame& base, const std::string& dng_path,
                            const GcamJpegOptions& opt, std::vector<uint8_t>& jpeg, f84::FinishStats* stats,
                            std::string* why, GcamFinishInfo* finfo) {
    jpeg.clear();
    if (finfo) *finfo = GcamFinishInfo();
    if (!base.valid()) return set_why(why, "no base frame");
    std::vector<uint16_t> rgb;
    int W = 0, H = 0;
    LinearDngColorInfo info;
    if (!load_linear_dng_rgb16_info(dng_path, rgb, W, H, info)) return set_why(why, "cannot read the merged DNG");
    if (!gcam_merge_from_linear_dng16(rgb, W, H, info, base.meta, why)) return false;
    f84::ShotMeta meta = base.meta;
    meta.final_w = 0;    // finished at the merge size, no RAISR
    meta.final_h = 0;
    meta.nr_luma = opt.nr_luma;
    meta.nr_chroma = opt.nr_chroma;
    meta.jpeg_quality = opt.quality;
    std::string err;
    bool night = false;
    if (opt.night_sight) {
        // 868d09e (sabre84::finish_jpeg(..., night)): GCam's AWB on the base frame; the Night Sight finishing with it,
        // or the normal finishing when the AWB cannot run on this shot
        f84::NightAwb awb;
        std::string aerr;
        if (f84::night84_awb(lib_path, meta, awb, aerr) && awb.ok) {
            night = true;
            if (finfo) {
                finfo->night_sight = true;
                for (int c = 0; c < 4; c++) finfo->awb_gains[c] = awb.gains[c];
                finfo->log_scene_brightness = awb.log_scene_brightness;
            }
            if (!f84::night84_to_jpeg(lib_path, meta, rgb.data(), jpeg, err, stats, nullptr, &awb)) {
                jpeg.clear();
                return set_why(why, err.empty() ? std::string("GCam Night Sight finishing failed") : err);
            }
        } else if (finfo) {
            finfo->night_fallback = "GCam AWB: " + (aerr.empty() ? std::string("no result") : aerr);
        }
    }
    if (!night && !f84::finish84_to_jpeg(lib_path, meta, rgb.data(), jpeg, err, stats)) {
        jpeg.clear();
        return set_why(why, err.empty() ? std::string("GCam finishing failed") : err);
    }
    if (opt.exif) {
        GcamJpegExif e = opt.exif_fields;
        if (e.orientation == 0) e.orientation = info.orientation;
        if (e.software.empty()) {
            char sw[160];
            std::snprintf(sw, sizeof sw, "FuzeFrame merge + GCam 8.4.167 %sfinishing (luma NR %g, chroma NR %g)",
                          night ? "Night Sight " : "", (double)opt.nr_luma, (double)opt.nr_chroma);
            e.software = sw;
        }
        gcam_jpeg_add_exif(jpeg, e);
    }
    return true;
}

bool ff_finish_linear_dng(const GcamBaseFrame& base, const std::string& dng_path, const GcamJpegOptions& opt,
                          std::vector<uint8_t>& jpeg, std::string* stats_note, double* ms_total, int* out_w,
                          int* out_h, std::string* why) {
    jpeg.clear();
    if (!base.valid()) return set_why(why, "no base frame");
    std::vector<uint16_t> rgb;
    int W = 0, H = 0;
    LinearDngColorInfo info;
    if (!load_linear_dng_rgb16_info(dng_path, rgb, W, H, info)) return set_why(why, "cannot read the merged DNG");
    if (!gcam_merge_from_linear_dng16(rgb, W, H, info, base.meta, why)) return false;
    ff::Params p;
    p.jpeg_quality = opt.quality;
    ff::Stats st;
    std::string err;
    if (!ff::finish_jpeg(base.meta, rgb.data(), p, jpeg, &st, err)) {
        jpeg.clear();
        return set_why(why, err.empty() ? std::string("FuzeFrame finishing failed") : err);
    }
    std::vector<uint16_t>().swap(rgb);
    if (opt.exif) {
        GcamJpegExif e = opt.exif_fields;
        if (e.orientation == 0) e.orientation = info.orientation;
        if (e.software.empty()) e.software = "FuzeFrame merge + FuzeFrame finishing";
        gcam_jpeg_add_exif(jpeg, e);
    }
    if (stats_note) *stats_note = st.note;
    if (ms_total) *ms_total = st.ms_total + st.ms_jpeg;
    if (out_w) *out_w = st.out_w;
    if (out_h) *out_h = st.out_h;
    return true;
}

} // namespace hhsr
