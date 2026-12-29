// finish84_to_jpeg (see f84_finish.h): FinishImage (AE + FinishRawParams) -> ProcessRaw (front + back) ->
// [ResampleRAISR2020] -> WriteJpgToMemory, all our own code.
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

namespace f84 {

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

bool finish84_to_jpeg(const std::string& lib_path, const ShotMeta& meta, const uint16_t* merge_rgb,
                      std::vector<uint8_t>& jpeg, std::string& err, FinishStats* stats, std::vector<uint8_t>* rgb8_out,
                      const int16_t* luma_override, std::vector<uint16_t>* release_merge) {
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
    // the interleaved merge is not read again: the caller's copy goes now (48 MP: 290 MB less at the peak)
    if (release_merge) { std::vector<uint16_t>().swap(*release_merge); merge_rgb = nullptr; }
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
    if (!run_back(k, bp, fo.rgb_low.data(), fo.low_w, fo.low_h, fo.luma_dn.data(), fo.yuv_w, fo.yuv_h, box_y.data(),
                  rgb8.data(), W, H, err)) {
        err = "ProcessRaw back: " + err;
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
        if (!enlarge_rgb8(lib, meta.final_raisr, rgb8.data(), W, H, ow, oh, up, err, &st.raisr)) { err = "enlarging: " + err; return false; }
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
                  luma_override ? "  [LumaDenoise OVERRIDE from RCam]" : "");
    st.note = note;
    if (rgb8_out) rgb8_out->swap(rgb8);
    st.ms_total = ms_since(t_all);
    return true;
}

}  // namespace f84
