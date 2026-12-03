// PARAMS glue: the stray-light HDR-ratio factor (part of the stray-light C++ 0x1ff80bc) and the fillers of the
// FRONT / BACK data-path parameter structs. Our own code; Google constants read from libgcastartup.so at run time.
#include "f84_params.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "f84_ae_internal.h"
#include "f84_front.h"

namespace f84 {

namespace {
float movf2(const Lib& lib, uint64_t z, uint64_t k) {
    const uint32_t u = (uint32_t)lib.mov_seq({z, k});
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float powf_d(float x, float y) { return (float)std::pow((double)x, (double)y); }

// recursive smoothing of the stray-light low-res map (same as FRONT's stray_light): forward then backward
void iir_line(float* p, int n, std::ptrdiff_t st, float A, float B, std::vector<float>& tmp) {
    tmp.resize(n);
    float f = p[0];
    for (int k = 0; k < n; ++k) { f = f * A + p[(std::ptrdiff_t)k * st] * B; tmp[k] = f; }
    f = tmp[n - 1];
    for (int k = n - 1; k >= 0; --k) { f = f * A + tmp[k] * B; p[(std::ptrdiff_t)k * st] = f; }
}
}  // namespace

// The stray-light stage multiplies the HDR ratio (FRP+0xa54) used by the local tone mapping by
// powf(S_orig / S_sub, 1.1) where, over the 32-wide low-resolution grid (row sums first, then summed over rows,
// 2-lane float accumulation as in 0x1ff98a4..0x1ff9984):
//   S_orig = sum_px sum_c w * low_c,  S_sub = sum_px sum_c w * max(low_c - ls * sm_c, 0)
// low = the Prep image resampled to the grid, sm = its recursive smoothing (the stray-light map), w = the AE
// weight map 0x2a660b4 (which = 1) of the grid, ls = SubtractStrayLight's luma strength. Only when ls + cs > 0.
float stray_light_hdr_factor(const Lib& lib, const int16_t* rgb_low, int W, int H, const StrayLightResult& sr,
                             std::string& err, StrayFactorDebug* dbg) {
    if (!(sr.luma_strength + sr.chroma_strength > 0.0f)) return 1.0f;
    const int shift = sr.prep_shift, LW = sr.low_w, LH = sr.low_h;
    const int MW = W >> shift, MH = H >> shift;
    std::vector<int16_t> med((size_t)3 * MW * MH), low((size_t)3 * LW * LH), sm((size_t)3 * LW * LH);
    prep_for_stray_light(rgb_low, W, H, shift, med.data(), MW, MH);
    resample_tri_i16(med.data(), MW, MH, 3, low.data(), LW, LH);
    {
        const float A = movf2(lib, 0x1ff8d08, 0x1ff8d3c), B = movf2(lib, 0x1ff8cf8, 0x1ff8d1c);   // 0.777, 0.223
        std::vector<float> f((size_t)3 * LW * LH), tmp;
        for (size_t i = 0; i < f.size(); ++i) f[i] = (float)low[i];
        for (int c = 0; c < 3; ++c) {
            float* pl = f.data() + (size_t)c * LW * LH;
            for (int y = 0; y < LH; ++y) iir_line(pl + (size_t)y * LW, LW, 1, A, B, tmp);
            for (int x = 0; x < LW; ++x) iir_line(pl + x, LH, LW, A, B, tmp);
        }
        for (size_t i = 0; i < f.size(); ++i) sm[i] = (int16_t)std::lround(f[i]);
    }
    std::vector<float> wm;
    if (!ae::weight_map(lib, 1, LW, LH, &wm)) { err = "weight map"; return 1.0f; }
    const float k = sr.luma_strength;
    const size_t np = (size_t)LW * LH;
    float t0 = 0.0f, t1 = 0.0f;
    for (int y = 0; y < LH; ++y) {
        float r0 = 0.0f, r1 = 0.0f;
        for (int x = 0; x < LW; ++x) {
            const size_t i = (size_t)y * LW + x;
            const float w = wm[2 * i];
            for (int c = 0; c < 3; ++c) {
                const float b = (float)low[c * np + i];
                float m = b - k * (float)sm[c * np + i];
                m = m > 0.0f ? m : 0.0f;
                r0 = r0 + m * w;
                r1 = r1 + b * w;
            }
        }
        t0 = t0 + r0;
        t1 = t1 + r1;
    }
    if (dbg) {
        dbg->low = low; dbg->sm = sm; dbg->w.resize(np);
        for (size_t i = 0; i < np; ++i) dbg->w[i] = wm[2 * i];
        dbg->sum_sub = t0; dbg->sum_orig = t1;
    }
    if (!(t0 > 0.0f)) return 1.0f;
    return powf_d(t1 / t0, movf2(lib, 0x1ff9990, 0x1ff9998));   // 1.1
}

}  // namespace f84

#include "f84_back.h"

namespace f84 {

bool fill_front_params(const Lib& lib, const uint8_t* b, const ShotMeta& meta, const StageParams& sp,
                       const uint16_t* merge, int W, int H, FrontParams& fp, GlueStorage& st, std::string& err) {
    (void)meta;
    fp = FrontParams();
    fp.merge = merge;
    fp.W = W;
    fp.H = H;
    for (int c = 0; c < 4; ++c) { fp.black[c] = sp.black4[c]; fp.yuv_gains[c] = sp.yuv_gain4[c]; }
    fp.yuv_w = (W + 127) / 128 * 128;     // RgbRawToYuv1x output padded to multiples of 128 x 16
    fp.yuv_h = (H + 15) / 16 * 16;
    st.gain_map.assign((size_t)17 * 13 * 3, 1.0f);
    fp.gain_map = st.gain_map.data();
    fp.gw = 17;
    fp.gh = 13;
    fp.rate_full_x = sp.gm_rate_x; fp.rate_full_y = sp.gm_rate_y;
    fp.rate_low_x = sp.sm_rate_x; fp.rate_low_y = sp.sm_rate_y;
    st.strength_row.assign((size_t)std::max(W >> 2, 1), 256);
    fp.strength_row = st.strength_row.data();
    std::memcpy(fp.luma_shot, sp.luma_shot, sizeof fp.luma_shot);
    std::memcpy(fp.luma_read, sp.luma_read, sizeof fp.luma_read);
    std::memcpy(fp.luma_x5, sp.luma_x5, sizeof fp.luma_x5);
    std::memcpy(fp.luma_x6, sp.luma_x6, sizeof fp.luma_x6);
    fp.box_log2 = 2;
    fp.chroma_shot = sp.chroma_shot;
    std::memcpy(fp.chroma_read, sp.chroma_read, sizeof fp.chroma_read);
    std::memcpy(fp.chroma_strength, sp.chroma_x5, sizeof fp.chroma_strength);
    fp.chroma_dec = 0;
    // FuzeFrame noise-reduction controls (not GCam; 1 = untouched): the denoisers' noise variances scaled together
    if (meta.nr_luma != 1.0f)
        for (int i = 0; i < 8; ++i) { fp.luma_shot[i] *= meta.nr_luma; fp.luma_read[i] *= meta.nr_luma; }
    if (meta.nr_chroma != 1.0f) {
        fp.chroma_shot *= meta.nr_chroma;
        for (int c = 0; c < 3; ++c) fp.chroma_read[c] *= meta.nr_chroma;
    }
    std::memcpy(fp.yuv2rgb, sp.yuv2rgb, sizeof fp.yuv2rgb);
    std::memcpy(fp.cm_lo, sp.cm_min, sizeof fp.cm_lo);
    std::memcpy(fp.cm_hi, sp.cm_max, sizeof fp.cm_hi);
    std::memcpy(fp.ccm, sp.ccm, sizeof fp.ccm);
    fp.highlight_recovery = true;
    fp.log_linear = true;
    fp.white = sp.gmccm_white;
    fp.min_channel_gain = sp.gmccm_min_gain;
    fp.precision_gain = sp.gmccm_precision;
    // stray-light C++ (0x1ff80bc): s0 = PRP+0x484 (FRP+0x9e8), *x3 = the HDR ratio FRP+0xa54, no regions
    std::memcpy(&fp.stray_log_sb, b + 0x9e8, 4);
    std::memcpy(&fp.stray_p5, b + 0xa54, 4);
    fp.stray_regions = false;
    (void)lib;
    (void)err;
    return true;
}

bool fill_back_params(const Lib& lib, const uint8_t* b, const ShotMeta& meta, const StageParams& sp,
                      const FrontParams& fp, const FrontOutputs& fo, BackParams& bp, GlueStorage& st,
                      std::string& err) {
    (void)meta;
    bp = BackParams();
    // stray-light input = ApplyColorMatrix -> ApplyGainMapAndCcm of the low-res YUV (as run_front computes it)
    const int LW = fo.low_w, LH = fo.low_h;
    std::vector<int16_t> rgb((size_t)LW * LH * 3);
    apply_color_matrix(fo.yuv_low.data(), LW, LH, fp.yuv2rgb, fp.cm_lo, fp.cm_hi, rgb.data());
    apply_gain_map_and_ccm(rgb.data(), LW, LH, fp.gain_map, fp.gw, fp.gh, fp.ccm, fp.highlight_recovery, fp.log_linear,
                           rgb.data(), fp.white, fp.rate_low_x, fp.rate_low_y, fp.min_channel_gain, fp.precision_gain);
    st.stray_factor = stray_light_hdr_factor(lib, rgb.data(), LW, LH, fo.stray, err);
    if (!err.empty()) return false;
    if (!derive_fusion_params(lib, b, st.stray_factor, st.fusion, err)) return false;
    st.hdr_ratio = st.fusion.hdr_ratio;
    params_static_luts(lib, st.lut_s6, st.global_curve);
    if (!params_lut3d(lib, b, st.lut3d, err, meta.look_saturation, meta.look_contrast)) return false;
    // lcf map (BuildLcfLerpMap in FinishRaw): size from the image aspect, 255 everywhere without faces
    {
        const int mx = std::max(sp.merge_w, sp.merge_h);
        int lw = mx ? ((mx >> 1) + sp.merge_w * 64) / mx : 0, lh = mx ? ((mx >> 1) + sp.merge_h * 64) / mx : 0;
        lw = std::max(lw, 1);
        lh = std::max(lh, 1);
        st.lcf_map.assign((size_t)lw * lh, 255);
        bp.ltm.lcf_map = st.lcf_map.data();
        bp.ltm.lcf_w = lw;
        bp.ltm.lcf_h = lh;
    }
    bp.ltm.hce_param = st.hdr_ratio;
    bp.ltm.n = st.fusion.curves.n;
    bp.ltm.tonemap = st.fusion.curves.tc.data();
    bp.ltm.weight = st.fusion.curves.wc.data();
    bp.ltm.se_index = st.fusion.curves.gain_lut.data();
    bp.ltm.gamma_to_linear = st.lut_s6.data();
    bp.dehaze_haze = params_dehaze_strength(lib, sp.norm_exposure);   // PRP+0x5c8
    bp.dehaze_strength = 1.0f;                                         // PRP+0x5cc (1 in every run)
    bp.global_curve = st.global_curve.data();
    bp.lut3d = st.lut3d.data();
    bp.sharpen_curves = &sp.sharpen[0][0][0];
    bp.guided_factor = 4;
    return true;
}

}  // namespace f84
