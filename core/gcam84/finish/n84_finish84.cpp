// finish84_to_jpeg (see f84_finish.h): FinishImage (AE + FinishRawParams) -> ProcessRaw (front + back) ->
// [ResampleRAISR2020] -> WriteJpgToMemory, all our own code.
// NIGHT copy of gcam84_repro/finish/src/f84_finish.cpp as finish84_to_jpeg_night (n84_finish.h; called by
// night84_to_jpeg; the shared f84_finish.cpp is still linked, unchanged): identical unless
// night_options().sky, which inserts GCam's sky stages (n84_sky.h) into ProcessRaw:
//   ProcessLowFrequency: RunLocalTonemapping -> Dehaze -> SegmentSky + DarkenSky -> tone curve -> 3D LUT;
//   then Sky SNR -> DenoiseSky (LumaDenoise with the sky tuning) -> CompositeWithSkyMask on the full-res luma
//   -> GuidedUpsampleTo8Bit.
#include "f84_finish.h"

#include <chrono>
#include <cstdio>
#include <cstring>

#include "f84_ae.h"
#include "f84_back.h"
#include "f84_front.h"
#include "f84_jpeg.h"
#include "f84_lib.h"
#include "f84_params.h"
#include "f84_raisr.h"
#include "f84_npy.h"
#include "n84_finish.h"
#include "n84_opts.h"
#include "n84_sky.h"

namespace f84 {

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

void dump_npy(const char* name, const char* descr, std::vector<size_t> shape, const void* data, size_t nbytes) {
    const char* dir = night_options().sky_dump_dir;
    if (!dir) return;
    npy_write(std::string(dir) + "/" + name + ".npy", descr, shape, data, nbytes);
}

// run_back (f84_back.cpp) with the sky stages inserted (see the header comment).
bool run_back_sky(const Lib& lib, const BackConsts& k, const BackParams& p, const StageParams& sp, FrontOutputs& fo,
                  const int16_t* box_y, uint8_t* out, int OW, int OH, FinishStats& st, std::string& err) {
    const int w = fo.low_w, h = fo.low_h;
    const size_t N = (size_t)w * h;
    std::vector<int16_t> lin(3 * N), yuv(3 * N);
    run_local_tonemapping(k, fo.rgb_low.data(), w, h, p.ltm, lin.data());
    dehaze(k, lin.data(), w, h, p.dehaze_haze, p.dehaze_strength);    // SegmentSky sees the dehazed image
    dump_npy("segment_in", "<i2", {3, (size_t)h, (size_t)w}, lin.data(), lin.size() * 2);
    // ---- SegmentSky
    static sky::Model model;
    static bool model_ok = false;
    if (!model_ok) {
        if (!sky::load_model(lib, model, err)) return false;
        model_ok = true;
    }
    sky::SkyConsts kc;
    if (!sky::sky_consts_load(lib, kc, err)) return false;
    sky::SkySegment seg;
    if (!sky::sky_segment(model, kc, lin.data(), w, h, seg, err)) return false;
    dump_npy("sky_mask", "<f4", {(size_t)h, (size_t)w}, seg.mask.data(), seg.mask.size() * 4);
    dump_npy("sky_net_out", "<f4", {256, 256}, seg.front.net_out.data(), seg.front.net_out.size() * 4);
    dump_npy("sky_mask_raw", "<f4", {(size_t)h, (size_t)w}, seg.front.mask_raw.data(), seg.front.mask_raw.size() * 4);
    if (seg.refined) {
        dump_npy("sky_confidence", "<f4", {(size_t)h, (size_t)w}, seg.confidence.data(), seg.confidence.size() * 4);
        dump_npy("sky_gf_out", "<f4", {(size_t)h, (size_t)w}, seg.gf_out.data(), seg.gf_out.size() * 4);
    }
    {
        std::vector<float> nin(seg.front.net_in_u8.size());
        for (size_t i = 0; i < nin.size(); ++i) nin[i] = (float)seg.front.net_in_u8[i] / 128.f + -1.f;
        dump_npy("sky_net_in", "<f4", {1, 256, 256, 3}, nin.data(), nin.size() * 4);
    }
    char note[256];
    std::snprintf(note, sizeof note, "  sky: ratio %.6g brightness %.6g %.6g %.6g refined %d", seg.front.sky_ratio,
                  seg.front.brightness[0], seg.front.brightness[1], seg.front.brightness[2], (int)seg.refined);
    st.note += note;
    // ---- DarkenSky (ChangeSkyTone): see n84_sky.h (no-op when the tone parameters are neutral)
    if (seg.front.brightness_valid) {
        sky::DarkenParams dp;
        sky::darken_sky(lib, sp.prp_484, sp.snr, sp.norm_exposure, seg.front.brightness, seg.mask.data(), lin.data(),
                        w, h, 4095, &dp);
        std::snprintf(note, sizeof note, "  DarkenSky: brightness bias %.7g contrast bias %.7g applied %d",
                      dp.brightness_bias, dp.contrast_bias, (int)dp.applied);
        st.note += note;
        dump_npy("darken_out", "<i2", {3, (size_t)h, (size_t)w}, lin.data(), lin.size() * 2);
    }
    // ---- ProcessLowFrequency tail
    global_tonemap(lin.data(), 3 * N, p.global_curve);
    apply_lut3d(lin.data(), w, h, p.lut3d, yuv.data());
    // ---- Sky SNR + DenoiseSky + CompositeWithSkyMask on the full-resolution denoised luma
    if (seg.front.sky_ratio > kc.min_sky_ratio) {
        const float ssnr = sky::sky_snr(box_y, w, h, seg.mask.data(), w, h, sp.nm_shot[0], sp.nm_read[0]);
        float lv[5][3];
        sky::sky_denoise_levels(kc, ssnr, sp.snr, sp.norm_exposure, lv);
        DenoiseLevel dl[5];
        float x5[5], x6[5];
        for (int l = 0; l < 5; ++l) { dl[l].strength = lv[l][0]; dl[l].f2 = lv[l][1]; dl[l].f3 = lv[l][2]; x5[l] = lv[l][2]; x6[l] = lv[l][1]; }
        float shot[2][4], read[2][4];
        params_luma_noise(lib, sp.nm_read, sp.nm_shot, dl, shot, read);
        std::vector<int16_t> sky_dn((size_t)fo.yuv_w * fo.yuv_h);
        if (!luma_denoise(fo.yuv.data(), fo.yuv_w, fo.yuv_h, fo.smap.data(), w, h, &shot[0][0], &read[0][0], x5, x6,
                          sky_dn.data())) {
            err = "sky LumaDenoise failed";
            return false;
        }
        dump_npy("sky_luma_dn", "<i2", {(size_t)fo.yuv_h, (size_t)fo.yuv_w}, sky_dn.data(), sky_dn.size() * 2);
        sky::composite_with_sky_mask(seg.mask.data(), w, h, sky_dn.data(), fo.luma_dn.data(), fo.yuv_w, fo.yuv_h, 4,
                                     kc.dn[3]);
        dump_npy("luma_composited", "<i2", {(size_t)fo.yuv_h, (size_t)fo.yuv_w}, fo.luma_dn.data(), fo.luma_dn.size() * 2);
        std::snprintf(note, sizeof note, "  Sky SNR %.7g", ssnr);
        st.note += note;
        if (night_options().sky_dump_dir) {
            std::vector<float> a;
            a.push_back(ssnr);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) a.push_back(shot[i][j]);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) a.push_back(read[i][j]);
            for (int i = 0; i < 5; ++i) a.push_back(x5[i]);
            for (int i = 0; i < 5; ++i) a.push_back(x6[i]);
            dump_npy("sky_luma_args", "<f4", {a.size()}, a.data(), a.size() * 4);
        }
    }
    const int rc = guided_upsample_8bit(k, fo.luma_dn.data(), fo.yuv_w, fo.yuv_h, box_y, yuv.data(), w, h,
                                        p.guided_factor, p.sharpen_curves, out, OW, OH);
    if (rc != 0) { err = "guided upsample failed (" + std::to_string(rc) + ")"; return false; }
    return true;
}
}  // namespace

bool finish84_to_jpeg_night(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                      std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats, std::vector<uint8_t>* rgb8_out,
                      const int16_t* luma_override) {
    FinishStats st_local;
    FinishStats& st = stats ? *stats : st_local;
    const auto t_all = std::chrono::steady_clock::now();
    const Lib* lib = lib_get(lib_path, err);
    if (!lib) return false;
    const int W = meta.merge_w, H = meta.merge_h;
    if (W <= 0 || H <= 0 || !merge_rgb) { err = "empty merge"; return false; }

    // ---- FinishImage: MSL, AE, FinishRawParams
    auto t = std::chrono::steady_clock::now();
    FinishRawParamsOut frp;
    if (!build_finish_raw_params(*lib, meta, frp, err)) { err = "AE / FinishRawParams: " + err; return false; }
    st.ms_ae = ms_since(t);

    // ---- stage parameters
    t = std::chrono::steady_clock::now();
    StageParams sp;
    if (!derive_stage_params(*lib, frp.blob, meta, sp, err)) { err = "stage params: " + err; return false; }
    std::vector<uint16_t> planar((size_t)W * H * 3);
    for (size_t i = 0, n = (size_t)W * H; i < n; i++)
        for (int c = 0; c < 3; c++) planar[(size_t)c * n + i] = merge_rgb[i * 3 + c];
    FrontParams fp;
    GlueStorage gs;
    if (!fill_front_params(*lib, frp.blob, meta, sp, planar.data(), W, H, fp, gs, err)) { err = "front params: " + err; return false; }
    fp.luma_override = luma_override;
    st.ms_params = ms_since(t);

    // ---- ProcessRaw
    t = std::chrono::steady_clock::now();
    FrontOutputs fo;
    if (!run_front(fp, fo, &err)) { err = "ProcessRaw front: " + err; return false; }
    BackParams bp;
    const auto tp = std::chrono::steady_clock::now();
    if (!fill_back_params(*lib, frp.blob, meta, sp, fp, fo, bp, gs, err)) { err = "back params: " + err; return false; }
    st.ms_params += ms_since(tp);
    BackConsts k;
    if (!back_load_consts(*lib, k, err)) return false;
    std::vector<int16_t> box_y(fo.yuv_low.begin(), fo.yuv_low.begin() + (size_t)fo.low_w * fo.low_h);
    std::vector<uint8_t> rgb8((size_t)W * H * 3);
    if (!night_options().sky) {
        if (!run_back(k, bp, fo.rgb_low.data(), fo.low_w, fo.low_h, fo.luma_dn.data(), fo.yuv_w, fo.yuv_h, box_y.data(),
                      rgb8.data(), W, H, err)) {
            err = "ProcessRaw back: " + err;
            return false;
        }
    } else if (!run_back_sky(*lib, k, bp, sp, fo, box_y.data(), rgb8.data(), W, H, st, err)) {
        err = "ProcessRaw back (sky): " + err;
        return false;
    }
    st.ms_processraw = ms_since(t);
    { std::vector<uint16_t>().swap(planar); }
    FrontOutputs().yuv.swap(fo.yuv);

    // ---- ResampleRAISR2020 (FinishShot resampling method 2)
    int ow = W, oh = H;
    if (meta.final_w > 0 && meta.final_h > 0 && (meta.final_w != W || meta.final_h != H)) {
        t = std::chrono::steady_clock::now();
        std::vector<uint8_t> up;
        ow = meta.final_w;
        oh = meta.final_h;
        if (!resample_raisr2020(*lib, rgb8.data(), W, H, ow, oh, up, err)) { err = "RAISR2020: " + err; return false; }
        rgb8.swap(up);
        st.ms_raisr = ms_since(t);
    }

    // ---- WriteJpgToMemory
    t = std::chrono::steady_clock::now();
    if (!encode_jpeg(*lib, rgb8.data(), ow, oh, meta.jpeg_quality, jpeg, err)) { err = "JPEG: " + err; return false; }
    st.ms_jpeg = ms_since(t);
    st.out_w = ow;
    st.out_h = oh;
    char note[512];
    std::snprintf(note, sizeof note,
                  "msl %.7g  net gain %.7g  HDR ratio %.7g (x stray factor %.7g)  exposures %d  SNR %.6g%s",
                  frp.msl, frp.net_gain, frp.hdr_ratio, gs.stray_factor, gs.fusion.curves.n, sp.snr,
                  luma_override ? "  [LumaDenoise OVERRIDE from GCam]" : "");
    st.note = note + st.note;
    if (rgb8_out) rgb8_out->swap(rgb8);
    st.ms_total = ms_since(t_all);
    return true;
}

}  // namespace f84
