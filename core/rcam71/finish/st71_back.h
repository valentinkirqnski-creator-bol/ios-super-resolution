// Back-end finishing stages of our RCam 7.1.015 reproduction (namespace f71):
//   ApplyGainMapAndCcm   (the 7.1 library 7.1.015, pipeline 0x1189424, worker 0x118b2a8)
//   GuidedUpsampleTo8Bit (pipeline 0x11bfa98, worker 0x11c2e9c)
// All image buffers are planar in Halide order (x fastest, then y, then channel), origin (0, 0).
// Constants the reference's code keeps in the library (rodata tables, immediates materialised in code) are read from the
// .so at run time through f71::Lib (see f71_lib.h); none is stored in these sources.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>

namespace f71 {

class Lib;

// ---------------------------------------------------------------- ApplyGainMapAndCcm
struct GainMapCcmConsts {
    float fwd[9];     // "b0": RGB -> (lightness, chroma a, chroma b) applied to the unclipped input
    float fwd_c[9];   // "b1": same transform applied to the clipped input
    float inv[9];     // "b2": inverse transform
    float eps;        // added to chroma norms; also the saturation floor
    float knee;       // highlight compression knee
    float knee_c;     // 1 - knee (compression range)
    float ka, kb, kc, kd, ke;   // knee polynomial (see st71_gainmap_ccm.cpp)
    float log2e, ln2, e0, e1, e2, e3;   // fast exp
    float sat_bias;   // 1 + eps
    float sat_max;    // max saturation ratio
    float out_max;    // 32767
    bool load(const Lib& lib, std::string& err);
};

// in, out: int16 (3, H, W).  gm: float (3, gh, gw).  ccm: float (3, 3), ccm[i + 3 j] = weight of input channel j
// in output channel i.  Scalars in the reference's order (x4 = highlight_compress, s0..s4).
void apply_gain_map_ccm(const int16_t* in, int W, int H, const float* gm, int gw, int gh, const float* ccm,
                        bool highlight_compress, float white, float rate_x, float rate_y, float clip,
                        float out_scale, int16_t* out, const GainMapCcmConsts& k);

// ---------------------------------------------------------------- GuidedUpsampleTo8Bit
struct GuidedConsts;   // tables / constants read from the library (see st71_guided.cpp)
bool guided_consts_load(const Lib& lib, GuidedConsts*& out, std::string& err);   // allocated once, caller owns
void guided_consts_free(GuidedConsts* k);

// guide: int16 (GH, GW) full-res luma; dsg: int16 (h, w) low-res luma; dsy: int16 (3, h, w) low-res YUV;
// curves: float (2, 3, 4) [xy][band][knot].  out: uint8, element (c, y, x) at out[c*osc + y*osy + x*osx]
// (the reference's output is interleaved: osx = 3, osy = 3*OW, osc = 1).  Returns 0 on success, -2 for factor < 1.
int guided_upsample_to_8bit(const int16_t* guide, int GW, int GH, const int16_t* dsg, const int16_t* dsy, int w,
                            int h, int factor, const float* curves, uint8_t* out, int OW, int OH, ptrdiff_t osx,
                            ptrdiff_t osy, ptrdiff_t osc, const GuidedConsts& k);

}  // namespace f71
