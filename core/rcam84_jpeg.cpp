// See rcam84_jpeg.h.
#include "rcam84_jpeg.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "rcam84/finish/f84_dng.h"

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

// The finishing's bayer enum (f84_dng.cpp) of the 2x2 colours c (row-major): RGGB / BGGR / GRBG / GBRG -> 1 / 2 / 3 / 4.
int bayer_enum(const int c[4]) {
    if (c[0] == 0 && c[1] == 1 && c[2] == 1 && c[3] == 2) return 1;
    if (c[0] == 2 && c[1] == 1 && c[2] == 1 && c[3] == 0) return 2;
    if (c[0] == 1 && c[1] == 0 && c[2] == 2 && c[3] == 1) return 3;
    if (c[0] == 1 && c[1] == 2 && c[2] == 0 && c[3] == 1) return 4;
    return 0;
}

// colours of the 2x2 starting at (x, y) of a layout whose origin colours are cfa
void cfa_at(const int cfa[4], int x, int y, int out[4]) {
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) out[i * 2 + j] = cfa[((y + i) & 1) * 2 + ((x + j) & 1)];
}

// Colour (0 R, 1 G, 2 B) of each CFA position of the bayer enum.
void cfa_colours(int bayer, int c[4]) {
    static const int k[5][4] = {{0, 1, 1, 2}, {0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};
    const int b = (bayer >= 1 && bayer <= 4) ? bayer : 0;
    for (int i = 0; i < 4; i++) c[i] = k[b][i];
}

// RCam 6.1 MFM's merged region of a w x h frame (mfm61_engine.cpp): centred crop of round(size / zoom / 4) * 4,
// origin (size - crop) / 4 * 2, one column in when that origin reads GRBG / GBRG.
bool engine_view(int w, int h, const int cfa[4], double zoom, int& x0, int& y0, int& cw, int& ch, std::string* why) {
    zoom = std::max(1.0, zoom);
    cw = (int)std::nearbyint(w / zoom / 4.0) * 4;
    ch = (int)std::nearbyint(h / zoom / 4.0) * 4;
    while (cw > w) cw -= 4;
    while (ch > h) ch -= 4;
    x0 = (w - cw) / 4 * 2;
    y0 = (h - ch) / 4 * 2;
    int c[4];
    cfa_at(cfa, x0, y0, c);
    int vb = bayer_enum(c);
    if (vb == 3 || vb == 4) {
        x0 += 1;
        if (x0 + cw > w) cw -= 4;
        cfa_at(cfa, x0, y0, c);
        vb = bayer_enum(c);
    }
    if (vb != 1 && vb != 2) return set_why(why, "the sensor's CFA is not a 2x2 Bayer layout");
    if (cw <= 0 || ch <= 0) return set_why(why, "empty merge region");
    return true;
}

} // namespace

bool rcam_merge_view(int sensor_w, int sensor_h, int win_x0, int win_y0, int win_w, int win_h, const int cfa[4],
                     float window_zoom, float pre_crop_zoom, float engine_zoom, float scale, RcamMergeView& v,
                     std::string* why) {
    v = RcamMergeView();
    if (sensor_w <= 0 || sensor_h <= 0 || win_w <= 0 || win_h <= 0) return set_why(why, "no sensor size");
    if (win_x0 < 0 || win_y0 < 0 || win_x0 + win_w > sensor_w || win_y0 + win_h > sensor_h)
        return set_why(why, "the frame is not inside the sensor");
    const float zoom = std::max(1.f, window_zoom) * std::max(1.f, pre_crop_zoom) * std::max(1.f, engine_zoom);
    const int S = scale >= 1.5f ? 2 : 1;   // rcam61_pipeline.cpp out_scale
    if (!(zoom > 1.0001f)) v.mode = S == 2 ? f84::MergeMode::kFull2x : f84::MergeMode::k1x;
    else v.mode = S == 2 ? f84::MergeMode::kZoom2x2xGrid : f84::MergeMode::kZoom2x;   // any crop zoom
    // the bridge's centre crop of the window (SRBridge DecodeRawFrameDictionary): extents and origin even
    int px0 = 0, py0 = 0, pw = win_w, ph = win_h;
    if (pre_crop_zoom > 1.f) {
        const int ch = (int)((float)win_h / pre_crop_zoom + 1e-4f) & ~1;
        const int cw = (int)((float)win_w / pre_crop_zoom + 1e-4f) & ~1;
        if (ch > 0 && cw > 0) {
            py0 = ((win_h - ch) / 2) & ~1;
            px0 = ((win_w - cw) / 2) & ~1;
            ph = ch;
            pw = cw;
        }
    }
    int ccfa[4];
    cfa_at(cfa, px0, py0, ccfa);
    int ex0, ey0, ew, eh;
    if (!engine_view(pw, ph, ccfa, engine_zoom, ex0, ey0, ew, eh, why)) return false;
    v.sensor_w = sensor_w;
    v.sensor_h = sensor_h;
    v.win_x0 = win_x0;
    v.win_y0 = win_y0;
    v.x0 = win_x0 + px0 + ex0;
    v.y0 = win_y0 + py0 + ey0;
    v.w = ew;
    v.h = eh;
    v.scale = S;
    return true;
}

bool rcam_base_from_raw(const uint16_t* raw, size_t stride, const RcamRawMeta& md, const RcamMergeView& v,
                        const std::string& source, RcamBaseFrame& out, std::string* why) {
    out.clear();
    if (!raw || v.w <= 0 || v.h <= 0) return set_why(why, "no base raw");
    if (md.white_level <= 0) return set_why(why, "no white level");
    const int lx = v.x0 - v.win_x0, ly = v.y0 - v.win_y0;   // the merged region in the frame buffer
    if (lx < 0 || ly < 0 || (size_t)(lx + v.w) > stride) return set_why(why, "the merged region is outside the frame");
    int c[4];
    cfa_at(md.cfa, lx, ly, c);
    const int bayer = bayer_enum(c);
    if (bayer < 1 || bayer > 4) return set_why(why, "unsupported CFA pattern");
    // From here on f84_shot.cpp shot_meta_from_dng, with the DngFrame fields taken from the metadata and rect A = the
    // merged region (the same region for the whole sensor or the 2x lens crop on RGGB / BGGR sensors)
    f84::ShotMeta& m = out.meta;
    m = f84::ShotMeta();
    m.exposure_time_s = md.exposure_time_s;
    m.iso = md.iso;
    for (int i = 0; i < 3; i++) m.as_shot_neutral[i] = md.as_shot_neutral[i];
    m.noise_profile[0] = md.noise_profile[0];
    m.noise_profile[1] = md.noise_profile[1];
    for (int i = 0; i < 9; i++) { m.color_matrix1[i] = md.color_matrix_lamp[i]; m.color_matrix2[i] = md.color_matrix[i]; m.forward_matrix2[i] = md.forward_matrix[i]; }
    // black levels per CFA position of the merged region's origin
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) m.black_level[i * 2 + j] = md.black_level[((ly + i) & 1) * 2 + ((lx + j) & 1)];
    m.white_level = md.white_level;
    m.bayer = bayer;
    m.sensor_w = v.sensor_w;
    m.sensor_h = v.sensor_h;
    out.raw.resize((size_t)v.w * v.h);
    for (int y = 0; y < v.h; y++)
        std::memcpy(&out.raw[(size_t)y * v.w], raw + (size_t)(ly + y) * stride + lx, sizeof(uint16_t) * (size_t)v.w);
    m.base_raw.data = out.raw.data();
    m.base_raw.w = v.w;
    m.base_raw.h = v.h;
    m.base_raw.stride = v.w;
    m.merge_w = v.w * v.scale;
    m.merge_h = v.h * v.scale;
    const int g = std::max(0x4000 / (md.white_level + 1), 1);
    m.merge_black = (int)std::nearbyint(g * (double)m.black_level[0]);
    m.merge_white = g * md.white_level;
    m.final_w = 0;
    m.final_h = 0;
    out.mode = v.mode;
    out.source = source;
    return true;
}

bool rcam_base_from_dng(const std::string& dng_path, float scale, float crop_zoom, RcamBaseFrame& out,
                        std::string* why) {
    out.clear();
    f84::DngFrame f;
    std::string err;
    if (!f84::dng_read_frame(dng_path, true, f, err)) return set_why(why, "base DNG: " + err);
    if (f.raw.size() != (size_t)f.width * f.height) return set_why(why, "base DNG: no raw");
    RcamRawMeta md;
    md.exposure_time_s = f.exposure_time_s;
    md.iso = f.iso;
    for (int i = 0; i < 3; i++) md.as_shot_neutral[i] = f.as_shot_neutral[i];
    md.noise_profile[0] = f.noise_profile[0];
    md.noise_profile[1] = f.noise_profile[1];
    for (int i = 0; i < 9; i++) { md.color_matrix[i] = f.color_matrix[i]; md.color_matrix_lamp[i] = f.color_matrix_lamp[i]; md.forward_matrix[i] = f.forward_matrix[i]; }
    for (int i = 0; i < 4; i++) { md.black_level[i] = f.black_level[i]; md.cfa[i] = f.cfa[i]; }
    md.white_level = f.white_level;
    RcamMergeView v;
    if (!rcam_merge_view(f.width, f.height, 0, 0, f.width, f.height, md.cfa, 1.f, 1.f, crop_zoom, scale, v, why))
        return false;
    return rcam_base_from_raw(f.raw.data(), (size_t)f.width, md, v, "DNG " + base_name(dng_path), out, why);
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
    // pre-whitened DNG (AnalogBalance present): undo wb[c] / wb[G]. AnalogBalance 1 (RCam 6.1's DNG) changes nothing.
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
    // Camera space never exceeds sensor white (the DNG writer clipped it there); only a pre-whitened channel whose
    // gain is below green's could map past it, and the merge saturates at its white.
    cm.lo = 0;
    cm.hi = meta.merge_white;
    return true;
}
} // namespace

bool rcam_dng_stored_levels(const std::string& dng_path, float black[3], float white[3]) {
    for (int c = 0; c < 3; c++) { black[c] = 0.f; white[c] = 65535.f; }
    FILE* f = std::fopen(dng_path.c_str(), "rb");
    if (!f) return false;
    auto rd = [&](uint64_t off, void* dst, size_t n) {
        return std::fseek(f, (long)off, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n;
    };
    auto u16 = [](const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; };
    auto u32 = [&](const uint8_t* p) { return u16(p) | u16(p + 2) << 16; };
    struct Ifd { uint32_t subfile = 0, sub_ifd = 0; std::vector<double> bl, wl; };
    // one IFD's NewSubfileType, first SubIFD, BlackLevel and WhiteLevel (SHORT / LONG / RATIONAL, 1 or 3 values)
    auto parse = [&](uint32_t off, Ifd& d) -> bool {
        uint8_t n2[2];
        if (!rd(off, n2, 2)) return false;
        const uint32_t n = u16(n2);
        if (n == 0 || n > 1000) return false;
        std::vector<uint8_t> e((size_t)n * 12);
        if (!rd(off + 2, e.data(), e.size())) return false;
        for (uint32_t i = 0; i < n; i++) {
            const uint8_t* p = &e[(size_t)i * 12];
            const uint32_t tag = u16(p), type = u16(p + 2), cnt = u32(p + 4);
            if (tag == 254 && cnt == 1) d.subfile = type == 3 ? u16(p + 8) : u32(p + 8);
            if (tag == 330 && cnt >= 1 && (type == 4 || type == 13)) {
                if (cnt == 1) d.sub_ifd = u32(p + 8);
                else { uint8_t b4[4]; if (rd(u32(p + 8), b4, 4)) d.sub_ifd = u32(b4); }
            }
            if ((tag == 50714 || tag == 50717) && cnt >= 1 && cnt <= 3 && (type == 3 || type == 4 || type == 5)) {
                const size_t esz = type == 3 ? 2 : type == 4 ? 4 : 8;
                std::vector<uint8_t> v(esz * cnt);
                if (esz * cnt <= 4) std::memcpy(v.data(), p + 8, v.size());
                else if (!rd(u32(p + 8), v.data(), v.size())) continue;
                std::vector<double>& dst = tag == 50714 ? d.bl : d.wl;
                for (uint32_t k = 0; k < cnt; k++) {
                    const uint8_t* q = &v[k * esz];
                    dst.push_back(type == 3 ? (double)u16(q) : type == 4 ? (double)u32(q)
                                  : (u32(q + 4) ? (double)u32(q) / (double)u32(q + 4) : 0.0));
                }
            }
        }
        return true;
    };
    uint8_t h[8];
    bool ok = rd(0, h, 8) && h[0] == 'I' && h[1] == 'I' && u16(h + 2) == 42;
    Ifd d0, d1;
    ok = ok && parse(u32(h + 4), d0);
    const Ifd* img = &d0;
    if (ok && (d0.subfile & 1) && d0.sub_ifd && parse(d0.sub_ifd, d1)) img = &d1;   // reduced-resolution IFD0
    std::fclose(f);
    if (!ok || (img->bl.empty() && img->wl.empty())) return false;
    for (int c = 0; c < 3; c++) {
        if (!img->bl.empty()) black[c] = (float)img->bl[img->bl.size() >= 3 ? (size_t)c : 0];
        if (!img->wl.empty()) white[c] = (float)img->wl[img->wl.size() >= 3 ? (size_t)c : 0];
    }
    return true;
}

bool rcam_merge_from_linear_dng16(std::vector<uint16_t>& rgb, int W, int H, const LinearDngColorInfo& info,
                                  const f84::ShotMeta& meta, std::string* why, const float* stored_black,
                                  const float* stored_white) {
    if (W != meta.merge_w || H != meta.merge_h) {
        char b[160];
        std::snprintf(b, sizeof b, "merged image %dx%d is not the size the 8.4 finishing expects (%dx%d)", W, H,
                      meta.merge_w, meta.merge_h);
        return set_why(why, b);
    }
    if (rgb.size() != (size_t)W * H * 3) return set_why(why, "merged DNG is not 3-channel");
    ChannelMap cm;
    if (!channel_map(meta, &info, cm, why)) return false;
    // A table per channel: 3 x 64K entries, then one lookup per sample.
    std::vector<uint16_t> lut((size_t)3 * 65536);
    for (int c = 0; c < 3; c++) {
        for (int s = 0; s < 65536; s++) {
            const double v = std::nearbyint(cm.black[c] + (double)s * cm.gain[c]);
            lut[(size_t)c * 65536 + s] = (uint16_t)std::min<double>(cm.hi, std::max<double>(cm.lo, v));
        }
        // stored levels other than 0 / 65535: every stored level l maps to the 16-bit sample the reader made of it
        // (dng_writer.cpp: lround(clamp((l - b) * (65535 / (w - b)), 0, 65535)) in float, injective for w - b < 65535)
        // and that entry gets l's own merge value: u = (l - b) / (w - b)
        const float b = stored_black ? stored_black[c] : 0.f, w = stored_white ? stored_white[c] : 65535.f;
        if ((b != 0.f || w != 65535.f) && w > b && w <= 65535.f && b >= 0.f) {
            const float sc = 65535.f / (w - b);
            for (int l = (int)std::ceil(b); l <= (int)w; l++) {
                const float r = ((float)l - b) * sc;
                const long s16 = std::lround(std::min(65535.f, std::max(0.f, r)));
                const double u = ((double)l - b) / ((double)w - b);
                const double v = std::nearbyint(cm.black[c] + u * 65535.0 * cm.gain[c]);
                lut[(size_t)c * 65536 + (size_t)s16] = (uint16_t)std::min<double>(cm.hi, std::max<double>(cm.lo, v));
            }
        }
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

void rcam_linear_dng16_from_merge(std::vector<uint16_t>& rgb, const f84::ShotMeta& meta) {
    ChannelMap cm;
    if (!channel_map(meta, nullptr, cm, nullptr)) return;
    for (size_t i = 0; i < rgb.size(); i++) {
        const int c = (int)(i % 3);
        // u = (m - B_c) / (white - B_c), clipped to [0, 1] as the DNG writers do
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

void rcam_jpeg_add_exif(std::vector<uint8_t>& jpeg, const RcamJpegExif& x) {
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

bool rcam_finish_linear_dng(const std::string& lib_path, const RcamBaseFrame& base, const std::string& dng_path,
                            const RcamJpegOptions& opt, std::vector<uint8_t>& jpeg, f84::FinishStats* stats,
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
    // finished at the merge size; RAISR doubles it when asked for
    const size_t up = (size_t)W * 2 * (size_t)H * 2;
    const bool raisr = opt.raisr && up <= opt.raisr_max_pixels;
    const bool full = opt.enlarges(W, H);
    meta.final_w = full ? opt.full_w : raisr ? 2 * W : 0;
    meta.final_h = full ? opt.full_h : raisr ? 2 * H : 0;
    // RAISR itself makes the 2x picture, so that is the size its memory limit counts
    meta.final_raisr = up <= opt.raisr_max_pixels;
    meta.nr_luma = opt.nr_luma;
    meta.nr_chroma = opt.nr_chroma;
    meta.jpeg_quality = opt.quality;
    std::string err;
    if (!f84::finish84_to_jpeg(lib_path, meta, rgb.data(), jpeg, err, stats, nullptr, nullptr, &rgb)) {
        jpeg.clear();
        return set_why(why, err.empty() ? std::string("the 8.4 finishing failed") : err);
    }
    std::vector<uint16_t>().swap(rgb);
    if (stats && opt.raisr && !full) stats->note = (raisr ? "RAISR 2x; " : "RAISR skipped (the picture is too large for it); ") + stats->note;
    if (opt.exif) {
        RcamJpegExif e = opt.exif_fields;
        if (e.orientation == 0) e.orientation = info.orientation;
        if (e.software.empty()) {
            char sw[160];
            std::snprintf(sw, sizeof sw, "RCam 8.4 finishing (luma NR %g, chroma NR %g)", (double)opt.nr_luma,
                          (double)opt.nr_chroma);
            e.software = sw;
        }
        rcam_jpeg_add_exif(jpeg, e);
    }
    return true;
}

} // namespace hhsr
