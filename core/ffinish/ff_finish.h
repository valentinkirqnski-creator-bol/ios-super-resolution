// FuzeFrame finishing ("FF"): merged linear RAW -> display RGB / JPEG with NO Google data.
//
// Same stage structure as an HDR+-style finishing (Hasinoff et al. 2016, "Burst photography for high dynamic range
// and low-light imaging on mobile cameras"): our own auto-exposure picks a short exposure (highlights) and an HDR
// ratio (shadows); n synthetic exposures of the image are fused (Mertens-style Laplacian-pyramid exposure fusion)
// at 1/4 resolution into a local gain map; the gain map is carried to full resolution with a fast guided filter
// (log gain vs log brightness, edge aware); then a global tone curve, a colour look and three-band sharpening.
// Every number in here is our own (chosen / tuned by comparing renders by eye and by colour difference); the JPEG
// writer uses the standard tables of the JPEG specification (ITU-T T.81 Annex K).
//
// Input: the merge as interleaved u16 RGB in camera space (NOT white balanced) at meta.merge_black ..
// meta.merge_white (exactly what f84::finish84_to_jpeg takes), plus the base frame's DNG metadata in f84::ShotMeta
// (AsShotNeutral, ColorMatrix, NoiseProfile). The base raw in ShotMeta is not needed.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../rcam84/finish/f84_types.h"

namespace ff {

struct Params {
    // ---- auto-exposure (on the 1/4-resolution image, brightness key = 0.75 max + 0.25 min of linear RGB)
    float ae_hi_pct = 0.995f;      // percentile of the key that the short exposure maps to ae_hi_target
    float ae_hi_target = 0.8268f;
    float ae_short_min = 0.5f, ae_short_max = 4.0f;
    float ae_mid_target = 0.2557f;   // the long exposure maps the (weighted) log-mean key to this
    float ae_hdr_max = 6.0f;
    float ae_hdr_min = 1.0f;
    float ae_gain = 1.0f;          // overall exposure multiplier on top (EV bias = log2)
    float override_short = 0.f;    // > 0: use this short gain (tests)
    float override_hdr = 0.f;      // > 0: use this HDR ratio (tests)
    // ---- exposure fusion (local tone mapping)
    int n_exp = 5;
    float fuse_mu = 0.7455f, fuse_sigma = 0.1454f;   // well-exposedness weight centre / width (display units)
    float fuse_shadow = 0.0f;      // extra weight towards the long exposures in the darkest regions (0 = off)
    float local_contrast = 0.9923f;   // gain on the fused pyramid's coarse detail levels (>= 4; 1 = plain fusion)
    float lc_fine = 1.91f;          // gain on fused detail levels 0-1 (1/4-res pixels 1-4)
    float lc_mid = 1.081f;           // gain on fused detail levels 2-3
    int gf_radius = 4;             // guided filter radius (1/4-res pixels)
    float gf_eps = 1e-06f;          // guided filter regulariser (log units squared)
    // ---- global tone curve (linear -> display), applied per channel
    float tc_knee = 0.999f;         // linear value where the highlight shoulder starts
    float tc_gamma = 1.112f;         // display = oetf(x)^tc_gamma
    float tc_contrast = 0.04675f;     // S-curve amount in display space (0 = none)
    float tc_pivot = 0.95f;         // S-curve pivot (display)
    float tc_black = 0.01301f;       // display black point (subtracted, rescaled)
    float tc_white = 1.0f;         // display value at "infinity"
    // ---- display curve (linear after the local gain -> display), per channel: monotone cubic through 8 knots at
    // log2(x) = kTdLog2[i]; below the first knot a straight line to 0, above the last flat. Fitted (sRGB would be 0.0252 0.0659 0.1314 0.2326 0.3887 0.629 1 1).
    // knots log2(x): -9, -7.5, -6, -4.5, -3, -1.5, 0, 1
    static constexpr int kTd = 8;
    float td[kTd] = {0.01804f, 0.03667f, 0.09721f, 0.2084f, 0.3803f, 0.6119f, 0.9087f, 1.0f};
    // ---- colour
    float saturation = 1.447f;      // chroma gain in display space (Y'CbCr), mid-tones
    float sat_shadow = 0.9819f;      // chroma gain factor at display black (blended with luma)
    float sat_highlight = 0.7456f;   // chroma gain factor at display white
    // per-hue chroma gain (hs) and lightness change (hl, display units at full chroma) for the 6 hue sectors
    // R, Y, G, C, B, M (smoothly interpolated by hue angle)
    float hs[6] = {0.939f, 0.978f, 1.069f, 1.249f, 0.9873f, 0.9025f};
    float hl[6] = {0.0f, 0.0f, 0.0f, 0.0f, -0.003086f, 0.0f};
    float clip_desat = 1.0f;       // desaturation of pixels near the sensor's clip level (0..1)
    // ---- sharpening (display luma, three bands; blur = [1 4 6 4 1]/16 both axes)
    float sharp_fine = 2.27f;       // gain on Y - b1           (b1 = blur(Y))
    float sharp_mid = 0.7f;        // gain on b1 - b2          (b2 = blur(b1))
    float sharp_coarse = 0.17f;     // gain on b2 - b4          (b4 = blur(blur(b2)))
    float sharp_core = 1.0f;       // coring threshold (8-bit levels): smaller details are left alone
    float sharp_limit = 24.0f;      // max |change| (8-bit levels) per pixel
    // ---- output
    int jpeg_quality = 95;
};

extern const float kTdLog2[Params::kTd];
// Sets one parameter by name (tuning / tests). false if the name is unknown.
bool set_param(Params& p, const std::string& name, float v);
std::string params_to_string(const Params& p);

struct Stats {
    float short_gain = 0, hdr_ratio = 0, key_hi = 0, key_logmean = 0;
    double ms_low = 0, ms_full = 0, ms_sharpen = 0, ms_jpeg = 0, ms_total = 0;
    int out_w = 0, out_h = 0;
    std::string note;
};

// merge_rgb: interleaved u16 RGB merge_w x merge_h (stride 3 * merge_w). rgb8: interleaved u8 RGB, same size.
bool finish_rgb8(const f84::ShotMeta& meta, const uint16_t* merge_rgb, const Params& p, std::vector<uint8_t>& rgb8,
                 Stats* st, std::string& err);
// finish_rgb8 + baseline JPEG (standard Annex K tables, 4:2:0).
bool finish_jpeg(const f84::ShotMeta& meta, const uint16_t* merge_rgb, const Params& p, std::vector<uint8_t>& jpeg,
                 Stats* st, std::string& err, std::vector<uint8_t>* rgb8_out = nullptr);
// The JPEG writer alone (standard tables), interleaved u8 RGB.
void encode_jpeg_std(const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out);

// ---- low-resolution path (tuning): the 1/4-res linear image and its display rendering (no sharpening)
struct LowImage {
    int w = 0, h = 0;
    std::vector<float> rgb;    // interleaved linear RGB (white balanced, sRGB primaries, 1 = sensor white)
    std::vector<float> clip;   // per pixel 0..1: how close the camera channels are to clipping
};
bool make_low(const f84::ShotMeta& meta, const uint16_t* merge_rgb, int factor, LowImage& out, std::string& err);
// display RGB (interleaved float 0..1) of the low image with the full pipeline's exposure / fusion / tone / colour
void render_low(const LowImage& low, const Params& p, std::vector<float>& disp, Stats* st);

}  // namespace ff
