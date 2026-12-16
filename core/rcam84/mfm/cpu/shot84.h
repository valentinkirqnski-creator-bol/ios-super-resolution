// COPIED from C:/Users/valen/rcam84_repro/mfm/src/shot84.h (the reference program mfm84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/rcam84/mfm/README.md "Changes to the copied files".
// shot84.h - CPU-side shot setup of RCam 8.4.167's MFM (everything MfmProcessor::Run and MfmBurstMerge derive
// before / around the GPU passes): geometry, mean signal level, SNR, render params, per-frame gains, noise models,
// noise-estimate LUTs, unblocker inputs, flow-grid jitter and the uniforms of every draw.
#pragma once
#include <array>
#include <map>
#include <string>
#include <vector>

#include "rawio.h"

namespace mfm84 {

struct TileLayout { int tw, th, tile, stride, ox, oy; };
TileLayout make_tile_layout(int gray_w, int gray_h, int tile, int stride);

// MeasureMeanSignalLevelNormalized (green histogram mean over the central window), EstimateSnr.
float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white);
float estimate_snr(float msl, float noise_scale_g, float noise_offset_g);

// Piecewise-linear tuning curve (std::map upper_bound semantics, clamped ends).
float curve_lookup(const std::vector<std::pair<float, float>> &c, float x);

// Noise model per CFA site (row-major 2x2): var = read[s] + shot[s] * signal  (signal normalised to [0,1]).
struct NoiseModel84 { float shot[4], read[4]; };

struct DrawUniforms84 { int prog = 0; std::map<std::string, std::vector<double>> u; };

struct Shot84 {
    // geometry
    int SW = 0, SH = 0, cx0 = 0, cy0 = 0;   // sensor size, crop origin (raw px)
    int W = 0, H = 0, GW = 0, GH = 0;       // raw view (crop) and half-res guide size
    int S = 1, OW = 0, OH = 0;              // output grid scale and merge framebuffer (rect A in output px) = S x view
    int bayer = 2;                          // RCam enum: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    int site[4] = {3, 2, 1, 0};             // CFA site (row-major) of R, G (R row), G (B row), B
    int white = 4095;
    TileLayout layout{};
    int merge_tile = 16;                    // MergeRaw's TileLayout tile (MergeOptions merge-tile curve)
    int rectA[4] = {0, 0, 0, 0}, rectB[4] = {0, 0, 0, 0};
    int N = 0;
    // per shot
    float msl = 0, snr = 0, snr_merged = 0;
    float p[24] = {};                       // MFM merge params block (driver A -> MfmBurstMerge)
    int align_tile = 16, flow_stride = 8;
    bool force_rgb = false;
    float weight_scale = 15;                // accumulated_weight_scale(N)
    // per frame (index = merge order, 0 = reference)
    std::vector<float> X;                   // exposure product exp_ms * analog * digital
    std::vector<std::array<float, 4>> gains, blt;  // uniform order R, G(R row), G(B row), B
    std::vector<float> clip;                // green_clipping_point
    std::vector<int> jx, jy;                // flow-grid jitter (gray px)
    std::vector<NoiseModel84> nm_ref, nm_cur;      // gain-scaled noise models used for each frame's LUT
    float wb[4] = {1, 1, 1, 1};             // AwbInfo gains of frame 0 (R, Gr, Gb, B)
    // unblocker
    float unb_scale = 0.2f, unb_offset = 0.45f;
    std::vector<DrawUniforms84> draws;      // RCam's draw order (for checking against a GL trace)
};

// frames: decoded, in merge order (frame 0 = reference), already cropped to the view. zoom: 1 or 2.
// mo: the MergeOptions MergeRaw gets (merge-tile curve -> TileLayout); nullptr = tile 16.
// out_scale: 1 = merge on the raw grid; 2 = rects A / B in 2x output pixels (full2x; the Bayer-grid buffers and the
// flow normalisation stay on the raw grid, as Run with the reference tool's 2x-grid register patches): the merge,
// normalise and resolve run on S W x S H and the frame_border_padded uniforms come from the output size.
struct MergeOptions84;
// snr_scale (APP, NOT RCam; 1 = exact): the base frame's EstimateSnr x this before RCam derives the merge tile, the merge
// kernel curves (over snr x sqrt(N / 12)), the alignment tile and force_reference_color_rgb from it. Lets a burst of short
// frames pick the parameters RCam uses for longer frames of the same scene (e.g. sqrt(16 s / 1 s) = 4 for 1 s astro frames
// standing in for a Pixel's 16 s ones). The noise models (rejection) stay the frames' own.
Shot84 setup_shot84(const std::vector<RawFrame> &fr, int SW, int SH, int cx0, int cy0, int bayer,
                    const MergeOptions84 *mo = nullptr, int out_scale = 1, float snr_scale = 1.0f);
void mode_crop84(int SW, int SH, double zoom, int &cx0, int &cy0, int &cw, int &ch);
int bayer_enum(const RawFrame &f);

// APP (streaming merge): the per-frame part of setup_shot84. shot84_exposure_product = s.X[k] (exposure ms x ISO /
// min ISO); shot84_frame sets gains / blt / clip / nm_ref / nm_cur of frame k from the reference frame b and frame fk
// (s.X[0] and s.X[k] set first). setup_shot84 uses exactly these for every frame.
float shot84_exposure_product(const RawFrame &f, int min_iso);
void shot84_frame(Shot84 &s, const RawFrame &b, const RawFrame &fk, int k);

// noise-estimates LUT for one frame: 10 x 2 RGBA32F (row 0 = reference model, row 1 = current model)
std::vector<float> noise_lut84(const Shot84 &s, int k);

}  // namespace mfm84
