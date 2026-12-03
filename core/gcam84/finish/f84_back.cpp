// GCam 8.4 finishing reproduction: back-half chain (see f84_back.h).
#include "f84_back.h"

#include <vector>

namespace f84 {

bool run_back(const BackConsts& k, const BackParams& p, const int16_t* stray, int w, int h, const int16_t* full_luma,
              int GW, int GH, const int16_t* box_y, uint8_t* out, int OW, int OH, std::string& err) {
    if (!p.ltm.tonemap || !p.ltm.weight || !p.ltm.se_index || !p.ltm.gamma_to_linear || !p.ltm.lcf_map ||
        !p.global_curve || !p.lut3d || !p.sharpen_curves || p.ltm.n < 1) {
        err = "run_back: missing parameter tables";
        return false;
    }
    const size_t N = (size_t)w * h;
    std::vector<int16_t> lin(3 * N), yuv(3 * N);
    // RunLocalTonemapping (exposure fusion + dimming) -> linear 12-bit RGB
    run_local_tonemapping(k, stray, w, h, p.ltm, lin.data());
    // ProcessLowFrequency tail: Dehaze, global tone curve, 3D LUT (RGB -> YUV)
    dehaze(k, lin.data(), w, h, p.dehaze_haze, p.dehaze_strength);
    global_tonemap(lin.data(), 3 * N, p.global_curve);
    apply_lut3d(lin.data(), w, h, p.lut3d, yuv.data());
    // GuidedUpsampleTo8Bit: low-res YUV + full-res luma guide -> u8 RGB
    const int rc = guided_upsample_8bit(k, full_luma, GW, GH, box_y, yuv.data(), w, h, p.guided_factor,
                                        p.sharpen_curves, out, OW, OH);
    if (rc != 0) {
        err = "run_back: guided upsample failed (" + std::to_string(rc) + ")";
        return false;
    }
    return true;
}

}  // namespace f84
