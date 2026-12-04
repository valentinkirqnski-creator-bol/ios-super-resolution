// sabre84_finish_glue.cpp - see sabre84_finish_glue.h
#include "sabre84_finish_glue.h"

#include <cstdio>
#include <cstring>

namespace sabre84 {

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
// 3x3 matrix: the first of the codes present (f84_dng.cpp: ColorMatrix2 else ColorMatrix1, the same for ForwardMatrix)
void mat9(const std::vector<DngTag> &tags, uint16_t first, uint16_t second, double *m) {
    const DngTag *t = find_tag(tags, first);
    if (!t) t = find_tag(tags, second);
    if (t && t->count >= 9)
        for (int i = 0; i < 9; ++i) m[i] = tag_num(*t, (size_t)i);
}
}  // namespace

bool fill_finish_meta(const EngineResult &res, Mode mode, const std::vector<DngTag> &tags, f84::ShotMeta &m, std::string *why,
                      bool raisr) {
    m = f84::ShotMeta();
    const RawFrame &b = res.base;
    if (res.bayer < 1 || res.bayer > 4) { if (why) *why = "unsupported CFA pattern"; return false; }
    if (b.px.size() != (size_t)res.W * res.H || res.W <= 0) { if (why) *why = "the base frame's raw was not kept (keep_base_raw)"; return false; }
    m.exposure_time_s = b.exp_s;
    m.iso = b.iso;
    for (int i = 0; i < 3; ++i) m.as_shot_neutral[i] = b.neutral[i];
    m.noise_profile[0] = b.noise_s;
    m.noise_profile[1] = b.noise_o;
    mat9(tags, 50722, 50721, m.color_matrix2);
    mat9(tags, 50965, 50964, m.forward_matrix2);
    m.use_forward_matrix = false;
    for (int i = 0; i < 4; ++i) m.black_level[i] = b.black[i];
    m.white_level = b.white;
    m.bayer = res.bayer;
    m.sensor_w = res.sensor_w;
    m.sensor_h = res.sensor_h;
    // base raw = SABRE rect A on the sensor (the whole frame in the app's modes)
    m.base_raw.data = b.px.data();
    m.base_raw.w = res.W;
    m.base_raw.h = res.H;
    m.base_raw.stride = res.W;
    m.merge_w = res.OW;
    m.merge_h = res.OH;
    m.merge_black = res.black;
    m.merge_white = res.white;
    // Every mode is finished at its merge size; RAISR2020 x2 afterwards only on request in the raw-grid modes
    // (1x: 12 -> 48 MP; zoom2x: 3 -> 12 MP, which is GCam 8.4's own 2x shot).
    const bool up = raisr && raisr_allowed(mode);
    m.final_w = up ? 2 * res.OW : 0;
    m.final_h = up ? 2 * res.OH : 0;
    m.jpeg_quality = 95;
    return true;
}

bool finish_jpeg(const EngineResult &res, const f84::ShotMeta &meta, const std::string &lib_path, std::vector<uint8_t> &jpeg,
                 std::string *why, f84::FinishStats *stats, bool night) {
    if (res.rgb.size() != (size_t)res.OW * res.OH * 3) { if (why) *why = "no merged image kept"; return false; }
    std::string err;
    if (night) {
        f84::NightAwb awb;
        std::string aerr;
        if (f84::night84_awb(lib_path, meta, awb, aerr) && awb.ok) {
            const bool ok = f84::night84_to_jpeg(lib_path, meta, res.rgb.data(), jpeg, err, stats, nullptr, &awb);
            if (ok && stats) {
                char b[160];
                std::snprintf(b, sizeof b, "Night Sight finishing; GCam AWB gains R %.5f B %.5f, log scene brightness %.4f",
                              (double)awb.gains[0], (double)awb.gains[3], (double)awb.log_scene_brightness);
                stats->note = stats->note.empty() ? std::string(b) : std::string(b) + "; " + stats->note;
            }
            if (!ok && why) *why = err.empty() ? std::string("Night Sight finishing failed") : err;
            return ok;
        }
        const bool ok = f84::finish84_to_jpeg(lib_path, meta, res.rgb.data(), jpeg, err, stats);
        if (stats) stats->note = "Night Sight AWB unavailable (" + (aerr.empty() ? std::string("no result") : aerr) +
                                 "): normal finishing" + (stats->note.empty() ? std::string() : "; " + stats->note);
        if (!ok && why) *why = err.empty() ? std::string("finishing failed") : err;
        return ok;
    }
    const bool ok = f84::finish84_to_jpeg(lib_path, meta, res.rgb.data(), jpeg, err, stats);
    if (!ok && why) *why = err.empty() ? std::string("finishing failed") : err;
    return ok;
}

}  // namespace sabre84
