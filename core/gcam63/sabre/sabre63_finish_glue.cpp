// sabre63_finish_glue.cpp - see sabre63_finish_glue.h
#include "sabre63_finish_glue.h"

#include <cstring>

namespace sabre63 {

namespace {
const DngTag *find_tag(const std::vector<DngTag> &tags, uint16_t code) {
    for (const DngTag &t : tags) if (t.code == code) return &t;
    return nullptr;
}
// value i of a numeric tag (SHORT, LONG, (S)RATIONAL, FLOAT, DOUBLE), little-endian bytes
double tag_num(const DngTag &t, size_t i) {
    const uint8_t *p = t.data.data();
    auto u32 = [&](size_t o) { return (uint32_t)p[o] | (uint32_t)p[o + 1] << 8 | (uint32_t)p[o + 2] << 16 | (uint32_t)p[o + 3] << 24; };
    switch (t.type) {
    case 3: return i * 2 + 2 <= t.data.size() ? (double)(p[2 * i] | p[2 * i + 1] << 8) : 0.0;
    case 4: return i * 4 + 4 <= t.data.size() ? (double)u32(4 * i) : 0.0;
    case 9: return i * 4 + 4 <= t.data.size() ? (double)(int32_t)u32(4 * i) : 0.0;
    case 5: case 10: {
        if (i * 8 + 8 > t.data.size()) return 0.0;
        const double n = t.type == 5 ? (double)u32(8 * i) : (double)(int32_t)u32(8 * i);
        const double d = t.type == 5 ? (double)u32(8 * i + 4) : (double)(int32_t)u32(8 * i + 4);
        return d != 0.0 ? n / d : 0.0;
    }
    case 11: { if (i * 4 + 4 > t.data.size()) return 0.0; float f; uint32_t b = u32(4 * i); std::memcpy(&f, &b, 4); return f; }
    case 12: { if (i * 8 + 8 > t.data.size()) return 0.0; double d; std::memcpy(&d, p + 8 * i, 8); return d; }
    default: return 0.0;
    }
}
// 3x3 matrix tag, num / den in double (exactly as the reference's make_shot.py reads ColorMatrix2)
void mat9(const std::vector<DngTag> &tags, uint16_t code, double *m) {
    if (const DngTag *t = find_tag(tags, code))
        if (t->count >= 9)
            for (int i = 0; i < 9; ++i) m[i] = tag_num(*t, (size_t)i);
}
// RawFrame CFA (0 R, 1 G, 2 B per 2x2 site) -> GCam's Bayer enum (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG; 0 unknown)
int bayer_of(const RawFrame &f) {
    const int a = f.cfa[0][0], b = f.cfa[0][1], c = f.cfa[1][0], d = f.cfa[1][1];
    if (a == 0 && b == 1 && c == 1 && d == 2) return 1;
    if (a == 2 && b == 1 && c == 1 && d == 0) return 2;
    if (a == 1 && b == 0 && c == 2 && d == 1) return 3;
    if (a == 1 && b == 2 && c == 0 && d == 1) return 4;
    return 0;
}
// the base frame's DNG fields + the IFD0 colour tags (no AE, nothing from the merge)
void fill_dng_fields(const RawFrame &base, const std::vector<DngTag> &tags, Gcam63FinishMeta &m) {
    m.merged_black = 1024.f;
    m.merged_white = 16383.f;
    for (int c = 0; c < 3; ++c) m.as_shot_neutral[c] = base.neutral[c];
    mat9(tags, 50721, m.color_matrix1);
    mat9(tags, 50722, m.color_matrix2);
    mat9(tags, 50964, m.forward_matrix1);
    mat9(tags, 50965, m.forward_matrix2);
    if (const DngTag *t = find_tag(tags, 50778)) m.calibration_illuminant1 = (int)tag_num(*t, 0);
    if (const DngTag *t = find_tag(tags, 50779)) m.calibration_illuminant2 = (int)tag_num(*t, 0);
    if (const DngTag *t = find_tag(tags, 50730)) m.baseline_exposure = (float)tag_num(*t, 0);
    m.noise_profile[0] = base.noise_s;
    m.noise_profile[1] = base.noise_o;
    m.noise_profile_count = 2;
    m.iso = (float)base.iso;
    m.exposure_time_s = base.exp_s;
    for (int s = 0; s < 4; ++s) m.black_level[s] = base.black[s];
    m.white_level = (float)base.white;
    m.bayer = bayer_of(base);
    m.jpeg_quality = 95;
}
// the AE's raw input: SABRE rect A of the base frame = the whole frame in the app's 1x / full2x modes (no copy)
bool set_base_raw(const RawFrame &base, Gcam63FinishMeta &m) {
    m.base_raw = Gcam63FinishBaseRaw();
    if (base.w <= 0 || base.h <= 0 || base.px.size() != (size_t)base.w * base.h) return false;
    m.base_raw.data = base.px.data();
    m.base_raw.w = base.w;
    m.base_raw.h = base.h;
    m.base_raw.row_stride = base.w;
    return true;
}
}  // namespace

bool prepare_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const std::string &lib_path,
                         Gcam63FinishMeta &m, std::string *why) {
    m = Gcam63FinishMeta();
    fill_dng_fields(base, tags, m);
    std::string err;
    bool ok = false;
    if (!set_base_raw(base, m)) err = "base frame raw not decoded";
    else ok = gcam63_finish_compute_ae(m, lib_path.c_str(), m.ae, err);
    if (!ok && m.ae.note.empty()) m.ae.note = err;
    m.base_raw = Gcam63FinishBaseRaw();   // the engine frees the frames: never keep the pointer
    if (why) *why = ok ? std::string() : err;
    return ok;
}

void fill_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const EngineResult &res, Gcam63FinishMeta &m) {
    const Gcam63FinishAe ae = m.ae;   // from prepare_finish_meta (before the engine freed the raw): kept
    m = Gcam63FinishMeta();
    fill_dng_fields(base, tags, m);
    m.ae = ae;
    // res.rgb is rect A already: the whole buffer is the crop. Exact: GCam's finishing reads nothing outside the
    // crop of its rect-B merge buffer (core/gcam63/finish/README.md "Crop").
    m.crop_x0 = m.crop_y0 = m.crop_x1 = m.crop_y1 = 0;
    m.mean_signal_level = res.msl;
    if (!m.ae.valid) set_base_raw(base, m);   // raw still decoded (caller kept it): the finishing runs the AE itself
    m.net_gain = 0.f;   // GCam's AE; the finishing's STUB FALLBACK only when no AE is possible
}

bool finish_jpeg(const EngineResult &res, Mode mode, const Gcam63FinishMeta &meta, const std::string &lib_path, int backend,
                 std::vector<uint8_t> &jpeg, std::string *why, Gcam63FinishStats *stats) {
    if (res.rgb.size() != (size_t)res.OW * res.OH * 3) { if (why) *why = "no merged image kept"; return false; }
    // app 1x: the 12 MP merge through RAISR 2x (48 MP JPEG); app 2x: the 48 MP merge as is
    const int fw = mode == Mode::X1 ? 2 * res.OW : 0, fh = mode == Mode::X1 ? 2 * res.OH : 0;
    std::string err;
    const bool ok = gcam63_finish_to_jpeg_ex(res.rgb.data(), res.OW, res.OH, meta, lib_path.c_str(), fw, fh, backend, jpeg, err, stats);
    if (!ok && why) *why = err;
    return ok;
}

}  // namespace sabre63
