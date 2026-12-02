// FuzeFrame port of gcam63_finish_repro/src/gf_shot.cpp (see gf63g_shot.h): AE (aerun / aemeter / aecore), tone
// curves (hdrcurves), constant tables (tables), haze (FinishRaw prep: x628 * x678 * x67c).
#include "gf63g_shot.h"

#include "gf63g_aerun.h"

namespace gf63g {

void shot_wb(const ShotDng& d, float wb[3]) {
    wb[0] = (float)(1.0 / d.as_shot_neutral[0]);
    wb[1] = (float)(1.0 / d.as_shot_neutral[1]);
    wb[2] = (float)(1.0 / d.as_shot_neutral[2]);
}

bool shot_compute_ae(const Lib& lib, const ShotInput& in, ShotAe* o, const char** err) {
    const char* dummy;
    if (!err) err = &dummy;
    const ShotDng& d = in.dng;
    if (!in.base_raw || in.raw_w <= 0 || in.raw_h <= 0 || in.raw_stride < in.raw_w) { *err = "no base raw"; return false; }
    // rgb2rgb exactly as the harness computes it (double, then float32), row major
    float rgb2rgb[9];
    double ccm_d[9];
    tables_ccm_from_cm2(d.color_matrix2, rgb2rgb, ccm_d);
    float wb[3];
    shot_wb(d, wb);
    // ---- AE (FinishImage -> ComputeAeResults) on the base frame raw crop
    aerun::AeShotInput ai;
    ai.raw.data = in.base_raw;
    ai.raw.w = in.raw_w;
    ai.raw.h = in.raw_h;
    ai.raw.row_stride = in.raw_stride;
    aerun::AeFrameMeta& f = ai.frame;
    f = aerun::AeFrameMeta{};
    f.exposure_time_ms = (float)(d.exposure_s * 1000.0);
    f.analog_gain = 1.0f;
    f.applied_digital_gain = 1.0f;
    f.tb_factor = 1;
    f.wb_gains[0] = wb[0]; f.wb_gains[1] = wb[1]; f.wb_gains[2] = wb[1]; f.wb_gains[3] = wb[2];
    f.ovr_max_hdr_ratio = 0; f.ovr_d8 = 0; f.ovr_dc = 0; f.ovr_e0 = 0; f.ovr_short_tet = 0; f.ovr_long_tet = 0;
    f.awb_color_temp = 5000;
    for (int i = 0; i < 9; i++) f.ccm[i] = rgb2rgb[i];
    f.fm_0x54 = 0;
    for (int i = 0; i < 4; i++) f.black_levels[i] = d.black[i];
    f.has_faces = false;
    f.int_0x94 = 0;
    ai.stat.white_level = d.white;
    ai.stat.bayer_pattern = d.bayer;
    aerun::AeOutput ae;
    if (!aerun::compute_ae(lib, ai, &ae)) { *err = "AE failed"; return false; }
    o->x628 = ae.x628;
    o->net_gain = ae.net_gain;
    o->hdr_ratio = ae.hdr_ratio;
    o->short_tet = ae.short_tet;
    o->long_tet = ae.long_tet;
    return true;
}

bool shot_finish_params(const Lib& lib, const ShotInput& in, const ShotAe& ae, ShotParams* o, const char** err) {
    const char* dummy;
    if (!err) err = &dummy;
    const ShotDng& d = in.dng;
    o->x628 = ae.x628;
    o->net_gain = ae.net_gain;
    o->hdr_ratio = ae.hdr_ratio;
    o->short_tet = ae.short_tet;
    o->long_tet = ae.long_tet;
    // ---- Dehaze haze (FinishRaw prep 0xb8a8c8): FinishRawParams +0x628 * +0x678 * +0x67c
    o->haze = (o->x628 * o->net_gain) * o->hdr_ratio;
    shot_wb(d, o->wb);
    o->noise_S = d.noise_S;
    o->noise_O = d.noise_O;
    // ---- tone / weight curves (hdr_raw.cc 0xc1e02c): FinishRawParams +0x67c, +0x680 = 0, empty vector
    if (hdr_curves(lib, o->hdr_ratio, 0.0f, false, o->curves) < 1) { *err = "hdr_curves failed"; return false; }
    // ---- constant tables
    ShotMeta m;
    for (int i = 0; i < 9; i++) m.color_matrix2[i] = d.color_matrix2[i];
    m.black[0] = m.black[1] = m.black[2] = 1024.f;   // SABRE merge black level
    m.in_w = in.in_w; m.in_h = in.in_h;
    m.out_w = in.in_w; m.out_h = in.in_h;            // FinishRaw output = input size (RAISR handles the zoom)
    if (!build_finish_tables(lib, m, &o->tables)) { *err = "tables failed"; return false; }
    return true;
}

bool generate_shot_params(const Lib& lib, const ShotInput& in, ShotParams* o, const char** err) {
    ShotAe ae;
    if (!shot_compute_ae(lib, in, &ae, err)) return false;
    return shot_finish_params(lib, in, ae, o, err);
}

}  // namespace gf63g
