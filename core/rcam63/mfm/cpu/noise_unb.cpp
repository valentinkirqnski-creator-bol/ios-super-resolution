// noise_unb.cpp - see noise_unb.h. VENDORED from git f2b29a7 core/rcam63/mfm/cpu/noise_unb.cpp (itself from
// scratchpad/mfm63_repro/src/noise_unb.cpp); noise_lut and unblocker are unchanged except that the two unblocker
// constants are mfm63_consts.h's (the values the engine read from librcam_jni.so).
#include "noise_unb.h"

#include <cmath>
#include <cstring>

#include "../mfm63_consts.h"
#include "noise_z.h"
#include "unblocker.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm63 {

// RCam 6.3 CreateNoiseEstimatesImage: per column i (s = i/9 in the sqrt domain) a 4096-sample float Monte-Carlo
// of Var[sqrt(max(z*sd_c + s^2, 0)) - s] with sd_c = sqrt(O*wb_c^2 + s^2*S*wb_c) (gain-scaled noise model);
// z: the reference's normal draws (identical for every column), tabulated in noise_z.h.
std::vector<float> noise_lut(const RawFrame &base, const ShotParams &shot) {
    const int cols = 10, samples = 4096;
    std::vector<float> lut((size_t)cols * 4, 0.f);
    for (int i = 0; i < cols; ++i) {
        const float s = (float)i / 9.0f, lin = s * s;
        float sd[4];
        for (int c = 0; c < 4; ++c) {
            float sc, off;
            const int k = channel_site(base, c);
            rcam_noise_model(site_noise_s(base, k), site_noise_o(base, k), shot.wb[c], sc, off);
            sd[c] = std::sqrt(off + lin * sc);
        }
        float acc[4] = {0, 0, 0, 0};
        for (int k = 0; k < samples; ++k) {
            float z;
            std::memcpy(&z, &kNoiseZBits[k], 4);
            for (int c = 0; c < 4; ++c) {
                const float v = std::sqrt(std::fmax(z * sd[c] + lin, 0.0f));
                const float d = v - s;
                acc[c] += d * d;
            }
        }
        float var[4];
        for (int c = 0; c < 4; ++c) var[c] = acc[c] * 0.000244140625f;
        lut[(size_t)i * 4 + 0] = var[0];
        lut[(size_t)i * 4 + 1] = (var[1] + var[2]) * 0.25f;
        lut[(size_t)i * 4 + 2] = var[3];
        lut[(size_t)i * 4 + 3] = 0.f;
    }
    return lut;
}

std::vector<uint8_t> unblocker(const std::vector<RawFrame> &fr, const ShotParams &shot, int &OW, int &OH, float scale_override,
                               float offset_override) {
    const RawFrame &b = fr[0];
    UnblockerParams p;
    p.tile = 8;                                              // quads (16 raw px)
    p.green_on_even = b.cfa[0][0] == 1;
    p.scale = consts::kUnblockerScale;                       // the engine: LIB.f32(libaddr::kUnblockerScale)
    p.offset = consts::kUnblockerOffset;                     // the engine: LIB.f32(libaddr::kUnblockerOffset)
    if (scale_override >= 0.0f) p.scale = scale_override;
    if (offset_override >= 0.0f) p.offset = offset_override;
    const int gx = p.green_on_even ? 0 : 1;
    const float black = b.black[gx];
    const float range = (float)b.white - black;
    p.noise_scale = site_noise_s(b, gx) * range;             // the green site of row 0 (noise_s without a device model)
    p.noise_offset = (site_noise_o(b, gx) * range) * range;
    p.black = black;
    std::vector<uint8_t> out;
    unblocker_core(b.px.data(), b.w, b.h, p, out, OW, OH);
    (void)shot;
    return out;
}

}  // namespace mfm63
