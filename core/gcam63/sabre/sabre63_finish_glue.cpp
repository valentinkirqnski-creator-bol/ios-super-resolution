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
void mat9(const std::vector<DngTag> &tags, uint16_t code, float *m) {
    if (const DngTag *t = find_tag(tags, code))
        if (t->count >= 9)
            for (int i = 0; i < 9; ++i) m[i] = (float)tag_num(*t, (size_t)i);
}
}  // namespace

void fill_finish_meta(const RawFrame &base, const std::vector<DngTag> &tags, const EngineResult &res, Gcam63FinishMeta &m) {
    m = Gcam63FinishMeta();
    m.crop_x0 = m.crop_y0 = m.crop_x1 = m.crop_y1 = 0;   // res.rgb is rect A already: the whole buffer
    m.merged_black = 1024.f;
    m.merged_white = 16383.f;
    for (int c = 0; c < 3; ++c) m.as_shot_neutral[c] = (float)base.neutral[c];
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
    m.exposure_time_s = (float)base.exp_s;
    for (int s = 0; s < 4; ++s) m.black_level[s] = base.black[s];
    m.white_level = (float)base.white;
    m.mean_signal_level = res.msl;
    m.net_gain = 0.f;   // unknown: the finishing port's AE generator decides
    m.jpeg_quality = 95;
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
