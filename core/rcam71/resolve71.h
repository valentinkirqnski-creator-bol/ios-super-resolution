// resolve71.h - RCam 7.1's merge resolve, as an optional last step of this app's burst merge
// (Config::resolve71_enabled, Settings "Resolve Low-Frame Areas").
//
// What RCam 7.1 does after its merge (MfmResolve -> ResolveMfmHalide): every output pixel knows how many frames
// were merged into it (the reference plus the sum of the robustness masks). Where 4 or more frames went in it
// keeps the merged colour; where 3 or fewer did it replaces it with an integer demosaic of the merged image
// re-sampled to a Bayer mosaic; between 3 and 4 it blends linearly. The demosaic is RCam 7.1's (edge-directed
// green with a noise-adaptive pull-back toward the own green, colour-difference R/B).
//
// Our code; RCam 7.1.015's constants are written down here (no library import): green-imbalance curve
// (SNR 1 -> 0, SNR 10 -> 0.5), blend range 3..4 frames, demosaic scale 16383 (its integer white level).
// Differences from RCam: the input is this app's merge (camera RGB, white-balanced, 0..1) instead of RCam's half
// float texture; the re-mosaic is RGGB at the output's (0, 0) (RCam reads its texture one pixel diagonally off on
// BGGR sensors, which would shift the image); the output is float, so pixels with a blend weight of 0 stay
// exactly as merged.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rcam71 {

// RCam 7.1.015 resolve tuning (written down)
constexpr float kResolveGreenCurveX[2] = {1.0f, 10.0f};   // SNR
constexpr float kResolveGreenCurveY[2] = {0.0f, 0.5f};    // green imbalance weight
constexpr float kResolveBlendStart = 3.0f, kResolveBlendEnd = 4.0f;   // effective frames
constexpr float kResolveScale = 16383.0f;                // demosaic integer scale (white level)

struct ResolveParams {
    float green_imbalance = 0.5f;          // own-green weight of the G-site smoothing
    float shot_noise[2] = {0, 0};          // green noise (integer scale): [0] G on R rows, [1] G on B rows
    float read_noise[2] = {0, 0};
    float scale = kResolveScale;
};

// RCam's green-imbalance curve (clamped ends, linear between)
float resolve_green_curve(float snr);
// Blend weight of the demosaic for a pixel with n_eff frames merged into it: RCam's
// clamp(fma(-(range * N), n_eff / N, end / range), 0, 1) = clamp(4 - n_eff, 0, 1) at RCam's constants.
float resolve_blend(float n_eff);
// Parameters from the reference frame's SNR and its green noise model (variance = S x + O, x in 0..1, after the
// white balance the merge works in).
ResolveParams resolve_params(float snr, float green_S, float green_O);
// Mean signal level of a normalized Bayer frame the way RCam measures it (central 3/4 of the frame, every 8th
// row, one green site per quad, mean of sqrt then squared) and RCam's SNR from it.
float resolve_mean_signal_level(const float* bayer, int W, int H, int green_col_on_even_rows);
float resolve_snr(float msl, float green_S, float green_O);

// int16 demosaic (R, G, B interleaved) of rows [ys, ye) of an RGB float image (W x H, 3 floats per pixel,
// row stride W * 3) re-sampled to RGGB. Reads up to 8 rows beyond [ys, ye) (clamped to the image).
void resolve_demosaic_rows(const float* rgb, int W, int H, int ys, int ye, const ResolveParams& p, int16_t* dem,
                           int threads);

// Row filter in front of the DNG writer. Takes the merge's 16-bit RGB rows top to bottom (values 0..65535 =
// 0..1, multiplied by row_gains per channel, the writer's un-white-balance), keeps the rows it still needs as
// context (8), and hands resolved rows on in order. neff(y, x) gives the effective frame count of output pixel
// (y, x). Pixels whose blend weight is 0 are passed through unchanged.
class RowResolver {
public:
    using Emit = std::function<bool(const uint16_t* rows, int n)>;
    using NeffRow = std::function<void(int y, float* out_W)>;
    RowResolver(int W, int H, const ResolveParams& p, const float row_gains[3], NeffRow neff, Emit emit,
                int threads);
    bool push(const uint16_t* rows, int n);
    bool finish();   // resolves and emits the remaining rows; true if every emit succeeded
    double resolved_fraction() const { return total_ ? (double)resolved_ / (double)total_ : 0.0; }
    double ms() const { return ms_; }

private:
    bool process(int upto, bool last);
    int W_, H_, threads_;
    ResolveParams p_;
    float g_[3], ig_[3];
    NeffRow neff_;
    Emit emit_;
    int base_ = 0;      // image row of buf_ row 0
    int in_ = 0;        // rows received
    int out_ = 0;       // rows emitted
    std::vector<uint16_t> buf_;   // rows [base_, in_), 3 x uint16 per pixel
    bool ok_ = true;
    long long resolved_ = 0, total_ = 0;
    double ms_ = 0;
};

}  // namespace rcam71
