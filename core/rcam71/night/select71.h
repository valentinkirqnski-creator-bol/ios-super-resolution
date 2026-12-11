// select71.h - clean-room reproduction of RCam 7.1.015's shot-level frame selection for a non-ZSL burst (Low Light
// ux_mode 4 on Pixel 3 "blueline"; the same code serves every ux mode): per-frame raw sharpness, sharpness scores,
// base-frame choice, merge-method decision (MFM gate), blurry / least-sharp frame releases, TET-mismatch
// invalidation and the merge order.  CPU, deterministic, single-threaded.  See ../SPEC_select_rawprep.md.
//
// Google's constants are NOT in this source: load_select71_tuning() reads them from libgcastartup.so 7.1.015 (ELF
// vaddrs) at run time.  Structural integers (window = central 3/4 at 1/8 margins, 8-row task stride, the /6 of the
// non-MFM blurry count) are code structure and stay in the code.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace sel71 {

struct Tuning {
    bool ok = false;
    // MeasureSharpnessRaw 0xce4c9c
    float green_noise_scale = 0;      // S' = ((S_g1 + S_g2) * 0.5) * this (0x253388: 0.9)
    int ftab_samples = 0, ftab_size = 0;   // noise-variance table: Gaussian samples, table entries (mov 0xce4fc4/0xce4fc8: 64, 32)
    float radical_scale = 0;          // 2^-32: quasi-random u32 -> [0, 1) (0x25377c)
    double two_pi = 0;                // 0x179f98
    float gyro_blur_exposure_ms = 0;  // gyro motion blur only measured above this exposure (fmov 0xce4144: 5)
    // scores 0xce5624
    float interval_lo = 0, interval_hi = 0;   // sq + noise * {lo, hi} (0x25338c -1.03, 0x25388c -0.97)
    float consensus_half = 0;         // fmov 0xce5750 (0.5)
    float blur_floor = 0;             // fmov 0xce5754 (4.0)
    float blur_exponent = 0;          // 0x253680 (-0.2)
    // temporal weight 0xc52c28 / FindSharpest 0xc52ff0: (float)d * a * b + 1
    float temporal_a = 0, temporal_b = 0;     // 0x2537c0 (-0.6666667), 0x2536f8 (0.01)
    // ReleaseBlurryFrames 0xc2c9ac
    float mfm_blurry_ratio = 0;     // threshold = weighted sharpness of the base * this (0x25362c: 0.85)
    int mfm_blurry_keep = 0;        // discard only beyond this many valid frames (sub 0xc2cae4: 9)
    int mfm_blurry_max = 0;         // at most this many discards (mov 0xc2caf0: 3)
    float other_blurry_threshold = 0; // non-MFM, non-night threshold (0x253554: FLT_MAX)
    // ReleaseLeastSharp 0xc2ce7c -> keep count 0x1133658 (table 0x17c130: SNR -> frames)
    float keep_snr[2] = {0, 0};
    int keep_frames[2] = {0, 0};
    // ShouldUseMfm 0xc367fc
    int night_ux_mode = 0;            // cmp 0xc36820 (4)
    int mfm_min_valid = 0, mfm_min_valid_night = 0;   // mov 0xc36824 / 0xc36828 (4, 6)
    float mfm_min_zoom = 0;         // 0x2533c4 (1.2)
    // InvalidateInconsistentFrame_NonZsl 0xc31d04
    float tet_mismatch = 0;           // 0x253514 (0.02)
};
bool load_select71_tuning(const std::string& lib_path, Tuning& t, std::string& err);

// FrameMetadata fields the stages read.
struct FrameMd {
    float exposure_ms = 0, analog_gain = 1, digital_gain = 1;   // TET = (exposure * analog) * digital (0xce7dc0)
    float noise[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // (scale, offset) per raster CFA site (FrameMetadata +0xa0)
    float black[4] = {0, 0, 0, 0};               // per raster CFA site (+0xc0)
};

// MeasureSharpnessRaw result (RCam layout).
struct Sharpness {
    int status = 0;          // 0 not measured / empty window / non-Bayer, 1 ok, 2 all samples at white, 3 no unclipped signal
    float sqr_gradient = 0;  // sum of squared sqrt-domain green gradients / TET / unclipped samples
    float noise_term = 0;    // expected noise contribution (same normalisation)
    float saturated = 0;     // white samples / all samples
    float motion_blur = 0;   // gyro motion blur (input; 0 without gyro samples)
};

// bayer: StaticMetadata enum (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG, 5 = not Bayer -> zeros).  use_tet_clip / max_tet: the
// shot passes 0 / max over the BurstSpec of exposure * gain.  gyro_blur: what RCam's gyro estimator 0xce4154 returns
// for this frame (not reproduced; 0 without gyro samples, used only when exposure > 5 ms).
Sharpness measure_sharpness(const uint16_t* raw, int W, int H, int stride, int white, int bayer, const FrameMd& md,
                            bool use_tet_clip, float max_tet, const Tuning& t, float gyro_blur = 0);

// Per-frame selection state (shot frame fields).
struct FrameState {
    bool valid = true;       // raw present (not released / dropped)
    bool measured = false;   // +0x3cc
    Sharpness s;             // +0x3b8
    bool has_score = false;  // +0x3d4
    float score = 0;         // +0x3d0
    bool pd = false;         // PD data present (+0x6e8)
    int burst_type = 0;      // BurstSpec frame request type (+0x4c): only 0 / 1 are base candidates
};

// 0xce5624: recomputes every valid measured status-1 frame's score (clears has_score of every frame first).
void compute_scores(std::vector<FrameState>& f, const Tuning& t);

// base-frame candidate count (0xc52ccc): absl flag > 0 ? flag : (extended && !zsl ? INT_MAX : tuning_d0)
int base_candidates(int tuning_d0, bool nonzsl_extended_base_frame_selection, bool zsl, int absl_flag = 0);
// ChooseBaseFrameNonZsl 0xc52ccc (FindSharpestImageIndex 0xc52ff0 + its retries; may release PD data).  -1 = none.
int choose_base_frame(std::vector<FrameState>& f, int candidates, const Tuning& t);

// IsNightMode 0x127e760 (absl flags at their defaults)
inline bool is_night_mode(int ux_mode) { return ux_mode == 4; }

// zoom of a crop (0xc20434): max(active_w / crop_w, active_h / crop_h)
float crop_zoom(int x0, int x1, int y0, int y1, int active_w, int active_h);
// ShouldUseMfm 0xc367fc.  unzoomed_telephoto = the device check 0x199ba04 && sensor id 4 (false on Pixel 3).
bool should_use_mfm(int n_valid, int ux_mode, float zoom, bool unzoomed_telephoto, const Tuning& t);
// merge method 0xc2e0dc: 0 wiener_filter (raw_merge.cc tile merge), 1 average, 2 mfm; override 3 = automatic
int merge_method(int override_method, bool allow_mfm, int n_valid, int ux_mode, float zoom, bool unzoomed_telephoto,
                 const Tuning& t);

// ReleaseBlurryFrames 0xc2c9ac(shot, extra, method): returns the released frames in order (f updated)
std::vector<int> release_blurry(std::vector<FrameState>& f, int base, int ux_mode, int method, int extra, const Tuning& t);
// keep count of ReleaseLeastSharp (0x1133658, absl flags at defaults)
int least_sharp_keep(float base_snr, const Tuning& t);
// ReleaseLeastSharp 0xc2ce7c(shot, method): base_snr = EstimateSnr of the base frame (0x198b4e0)
std::vector<int> release_least_sharp(std::vector<FrameState>& f, int base, int ux_mode, int method, float base_snr,
                                     const Tuning& t);

// InvalidateInconsistentFrame_NonZsl 0xc31d04: frame invalid when TET(frame) / TET(request) - 1 > 0.02
bool tet_mismatch(float tet_frame, float tet_request, const Tuning& t);

// merge order (the MergeRaw caller in 0xc387f0..0xc3b518): valid frames in capture order, rotated so the base is first
std::vector<int> merge_order(const std::vector<FrameState>& f, int base);

}  // namespace sel71
