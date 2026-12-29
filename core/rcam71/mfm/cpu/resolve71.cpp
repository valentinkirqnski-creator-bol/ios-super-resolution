// resolve71.cpp - the parameters of RCam 7.1's resolve (the resolve itself: gpu/sb71_resolve.h).
#include "resolve71.h"
#include "lib71.h"

#include <cmath>

namespace rcam71m {

namespace rcam71 {

bool load_resolve71_tuning(const LibData& lib, ResolveTuning71* t, std::string& err) {
    *t = ResolveTuning71();
    try {
        for (int k = 0; k < 2; ++k) {
            t->curve_x[k] = lib.f32(va71::kResGreenCurve + 8 * k);
            t->curve_y[k] = lib.f32(va71::kResGreenCurve + 8 * k + 4);
        }
        t->blend_start = lib.f32(va71::kResBlendRange);
        t->blend_end = lib.f32(va71::kResBlendRange + 4);
        t->noise_scale = lib.f32(va71::kResNoiseScale);
        t->black = (int)lib.mov_imm_u32(va71::kResBlackMov);
        t->white = (int)lib.mov_imm_u32(va71::kResWhiteMov);
    } catch (...) {
        err = "resolve71 tuning: library read failed";
        return false;
    }
    if (!(t->curve_x[1] > t->curve_x[0]) || !(t->blend_end > t->blend_start) || !(t->noise_scale > 0) ||
        t->black < 0 || t->white <= t->black || t->white > 32767) {
        err = "resolve71 tuning: unexpected values (wrong library?)";
        return false;
    }
    t->ok = true;
    return true;
}

float resolve71_curve(const ResolveTuning71& t, float x) {
    if (x <= t.curve_x[0]) return t.curve_y[0];
    if (t.curve_x[1] <= x) return t.curve_y[1];
    const float f = (x - t.curve_x[0]) / (t.curve_x[1] - t.curve_x[0]);
    const float a = t.curve_y[0] * (1.0f - f);
    const float b = t.curve_y[1] * f;
    return b + a;
}

float resolve71_safe_gain(bool ae_valid, float ae_f8, float exp_ms, float again, float dgain) {
    if (!ae_valid) return 1.0f;
    float tet = exp_ms * again;
    tet = tet * dgain;
    return std::fmin(ae_f8 / tet, 1.0f);  // minNum
}

namespace {
// NoiseModel scaling by a gain g (0x19856e8): shot * (g^2 / g), read * g^2, in double from float(g * g)
void scale_noise(float& S, float& O, float g) {
    const float gg = g * g;
    const double ratio = ((double)gg + 0.0) / ((double)g + 0.0);
    S = (float)(ratio * (double)S);
    O = (float)(((double)gg + 0.0) * (double)O);
}
}  // namespace

bool resolve71_params_from_shot(const ResolveShot71& s, const ResolveTuning71& t, ResolveParams71* p, std::string& err) {
    if (!t.ok) { err = "resolve71: tuning not loaded"; return false; }
    ResolveParams71 q;
    q.bayer = s.bayer;
    const float R = s.wb_gains_rggb[0], Gr = s.wb_gains_rggb[1], Gb = s.wb_gains_rggb[2], B = s.wb_gains_rggb[3];
    // final gains (0x1132f64)
    q.final_gains[0] = 1.0f / R;
    q.final_gains[1] = 1.0f / ((Gr + Gb) * 0.5f);
    q.final_gains[2] = 1.0f / B;
    // base-frame noise models per readout position, scaled by the AWB gain of the colour there (0x1132f8c),
    // then by the noise scale (MfmResolve wrapper)
    float gpos[4];
    switch (s.bayer) {
        case 2: gpos[0] = B; gpos[1] = Gb; gpos[2] = Gr; gpos[3] = R; break;   // BGGR
        case 3: gpos[0] = Gr; gpos[1] = R; gpos[2] = B; gpos[3] = Gb; break;   // GRBG
        case 4: gpos[0] = Gb; gpos[1] = B; gpos[2] = R; gpos[3] = Gr; break;   // GBRG
        default: gpos[0] = R; gpos[1] = Gr; gpos[2] = Gb; gpos[3] = B; break;  // RGGB
    }
    for (int i = 0; i < 4; ++i) {
        float S = s.noise_s[i], O = s.noise_o[i];
        scale_noise(S, O, gpos[i]);
        scale_noise(S, O, t.noise_scale);
        q.shot_noise[i] = S;
        q.read_noise[i] = O;
    }
    const float range = t.blend_end - t.blend_start;
    q.blend_scale = -(range * (float)s.num_frames);
    q.blend_bias = t.blend_end / range;
    q.green_imbalance = resolve71_curve(t, s.snr);
    q.safe_gain = s.safe_gain;
    q.black = t.black;
    q.white = t.white;
    *p = q;
    return true;
}

}  // namespace rcam71

}  // namespace rcam71m
