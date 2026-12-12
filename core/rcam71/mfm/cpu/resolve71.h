// resolve71.h - reproduction of the CPU resolve of RCam 7.1.015's MFM (MfmResolve 0x11112e0 ->
// ResolveMfmHalide 0x1113624 (task 0x1114e8c), DecimateMergeMaskHalide 0x111239c): normalised merge texture
// (RGBA half floats, rgb = merged colour, a = blend alpha) -> 3-channel camera RGB uint16 + quarter-res
// merged-frame-count map. See SPEC.md in this directory (section "7.1").
//
// Relation to the 8.4 resolve (resolve84.*, copied): the integer demosaic is 8.4's except the green step at G
// sites, which adds a noise-adaptive pull-back toward the raw green (per-call int noise constants); the output
// stage is fused (fma) and uses one integer black / white for all channels.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct LibData;  // src/lib71.h

namespace rcam71 {

struct ResolveParams71 {
    int bayer = 2;                  // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG (other: as 1)
    float green_imbalance = 0.5f;   // s0: w = trunc(clamp(g * 65536, 0, 65535))
    float blend_scale = -3.0f;      // s1: b = clamp(fma(blend_scale, alpha, blend_bias), 0, 1)
    float blend_bias = 4.0f;        // s2
    float safe_gain = 1.0f;         // s3
    float shot_noise[4] = {0, 0, 0, 0};   // shot_noise_factor (float[4], CFA readout order; [1], [2] used)
    float read_noise[4] = {0, 0, 0, 0};   // read_noise_var (float[4])
    float final_gains[3] = {1, 1, 1};     // per output channel R, G, B
    int black = 1024;               // int16 (w6)
    int white = 16383;              // int16 (w7); demosaic scale = float(white) * safe_gain
};

// RCam shot data the parameters are derived from (base frame = frames[0]).
struct ResolveShot71 {
    int bayer = 2;                            // StaticMetadata bayer_pattern (+0x134)
    int num_frames = 3;                       // frames handed to Run (before any rejection)
    float wb_gains_rggb[4] = {1, 1, 1, 1};    // base FrameMetadata AwbInfo gains (R, Gr, Gb, B) (+0x28)
    // base FrameMetadata noise model (+0xa0): (S, O) per CFA readout position (0,0) (0,1) (1,0) (1,1)
    float noise_s[4] = {0, 0, 0, 0}, noise_o[4] = {0, 0, 0, 0};
    float snr = 0;                            // EstimateSnr(base FrameMetadata, bayer, -1)
    float safe_gain = 1.0f;                   // see resolve71_safe_gain
};
// Google data the parameters depend on, read from libgcastartup.so 7.1.015 by address (src/lib71.h, va71::kRes*).
struct ResolveTuning71 {
    float curve_x[2] = {0, 0}, curve_y[2] = {0, 0};   // green_imbalance vs SNR
    float blend_start = 0, blend_end = 0;
    float noise_scale = 0;
    int black = 0, white = 0;
    bool ok = false;
};
bool load_resolve71_tuning(const LibData &lib, ResolveTuning71 *t, std::string &err);
// RCam's driver + MfmResolve wrapper arithmetic (SPEC.md section 7.1-resolve)
bool resolve71_params_from_shot(const ResolveShot71 &s, const ResolveTuning71 &t, ResolveParams71 *p, std::string &err);
// tuning-curve lookup as the driver does it (clamped ends, (x - x0)/(x1 - x0), v1*t + v0*(1-t), unfused)
float resolve71_curve(const ResolveTuning71 &t, float x);
// safe_gain: 1 unless the AeResults pass RCam's check (0x199c7e0); then minNum(ae[+8] / ((exp_ms * again) * dgain), 1)
float resolve71_safe_gain(bool ae_valid, float ae_f8, float exp_ms, float again, float dgain);

// tex: RGBA half bits, pixel (x, y) at tex[y * tex_row_stride + x * 4]; out: out[y*ors + x*ops + c*ocs]
void resolve71(const uint16_t *tex, int W, int H, ptrdiff_t tex_row_stride, const ResolveParams71 &p, uint16_t *out,
               ptrdiff_t ops, ptrdiff_t ors, ptrdiff_t ocs, int threads = 0);
// App (NOT RCam; Settings > Night Sight > "Save Raw Before Resolve"): the merge as resolve71 writes it with the resolve
// blend switched off (b = 0 everywhere): the normalised merge at the same pixel offset, final gains and output levels,
// so it equals resolve71's output wherever the resolve left the merge alone. No demosaic runs.
void unresolved71(const uint16_t *tex, int W, int H, ptrdiff_t tex_row_stride, const ResolveParams71 &p, uint16_t *out,
                  ptrdiff_t ops, ptrdiff_t ors, ptrdiff_t ocs, int threads = 0);
// int16 demosaic only (R G B interleaved), for tests
void resolve71_demosaic(const uint16_t *tex, int W, int H, ptrdiff_t tex_row_stride, const ResolveParams71 &p,
                        int16_t *dem, int threads = 0);
// merge-count map: out (MCW x MCH), 256 per merged frame
void merge_count71(const uint16_t *tex, int W, int H, uint16_t *out, int MCW, int MCH);

}  // namespace rcam71

}  // namespace rcam71m
