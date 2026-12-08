// FRONT chain: ProcessRaw from the SABRE merge to the stray-light-subtracted low-resolution image (our own code).
#include "f84_front.h"

#include <cstring>

namespace f84 {

bool run_front(const FrontParams& p, FrontOutputs& o, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (!p.merge || p.W <= 0 || p.H <= 0 || !p.gain_map) return fail("front: missing input");
    const int W = p.W, H = p.H;
    const int OW = p.yuv_w > 0 ? p.yuv_w : (W + 127) / 128 * 128;
    const int OH = p.yuv_h > 0 ? p.yuv_h : (H + 15) / 16 * 16;
    const int LW = W >> p.box_log2, LH = H >> p.box_log2;
    o.yuv_w = OW; o.yuv_h = OH; o.low_w = LW; o.low_h = LH;
    // strength maps (low resolution)
    o.smap.assign((size_t)LW * LH * 2, 0);
    std::vector<uint16_t> srow((size_t)LW, 256);
    if (p.strength_row) std::memcpy(srow.data(), p.strength_row, sizeof(uint16_t) * LW);
    compute_denoise_strength_maps(srow.data(), 0, p.gain_map, p.gw, p.gh, 3, p.rate_low_x, p.rate_low_y,
                                  o.smap.data(), LW, LH);
    // RGB -> YUV (full resolution, padded)
    o.yuv.assign((size_t)OW * OH * 3, 0);
    rgb_raw_to_yuv_1x(p.merge, W, H, p.black, p.yuv_gains, p.gain_map, p.gw, p.gh, p.rate_full_x, p.rate_full_y,
                      o.yuv.data(), OW, OH);
    // luma denoise
    o.luma_dn.assign((size_t)OW * OH, 0);
    if (p.luma_override) {
        std::memcpy(o.luma_dn.data(), p.luma_override, sizeof(int16_t) * OW * OH);
    } else if (!luma_denoise(o.yuv.data(), OW, OH, o.smap.data(), LW, LH, p.luma_shot, p.luma_read, p.luma_x5,
                             p.luma_x6, o.luma_dn.data())) {
        return fail("front: LumaDenoise not available (no override given)");
    }
    // box downsample (Y from the denoised luma, U/V from the YUV image) + chroma denoise in place
    o.yuv_low.assign((size_t)LW * LH * 3, 0);
    box_downsample(o.luma_dn.data(), o.yuv.data(), OW, OH, p.box_log2, o.yuv_low.data(), LW, LH);
    std::vector<int16_t> uv((size_t)LW * LH * 2);
    chroma_denoise(o.yuv_low.data(), LW, LH, o.smap.data(), LW, LH, p.chroma_dec, p.chroma_shot, p.chroma_read,
                   p.chroma_strength, uv.data());
    std::memcpy(o.yuv_low.data() + (size_t)LW * LH, uv.data(), sizeof(int16_t) * uv.size());
    // YUV -> RGB, gain map + CCM (+ highlight recovery, log-linear codes), stray light
    o.rgb_low.assign((size_t)LW * LH * 3, 0);
    apply_color_matrix(o.yuv_low.data(), LW, LH, p.yuv2rgb, p.cm_lo, p.cm_hi, o.rgb_low.data());
    apply_gain_map_and_ccm(o.rgb_low.data(), LW, LH, p.gain_map, p.gw, p.gh, p.ccm, p.highlight_recovery,
                           p.log_linear, o.rgb_low.data(), p.white, p.rate_low_x, p.rate_low_y, p.min_channel_gain,
                           p.precision_gain);
    o.stray = stray_light(o.rgb_low.data(), LW, LH, p.stray_log_sb, p.stray_p5, p.stray_regions, o.rgb_low.data());
    return true;
}

}  // namespace f84
