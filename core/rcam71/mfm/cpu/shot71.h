// shot71.h - CPU-side shot setup of RCam 7.1.015's MFM (what MfmProcessor::Run and its GL driver derive before /
// around the GPU passes): geometry, mean signal level, SNR, render params, per-frame gains, noise LUT, unblocker
// inputs, flow-grid jitter, flow_scale_offset and the uniforms of every draw.  Started from the 8.4 replica's shot84;
// the differences are listed in ../SPEC.md.
#pragma once
#include <array>
#include <map>
#include <string>
#include <vector>

#include "rawio71.h"

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct TileLayout { int tw, th, tile, stride, ox, oy; };
TileLayout make_tile_layout(int gray_w, int gray_h, int tile, int stride);

// MeasureMeanSignalLevelNormalized (green histogram mean over the central window), EstimateSnr (as 8.4.167).
float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white);
float estimate_snr(float msl, float noise_scale_g, float noise_offset_g);

// Piecewise-linear tuning curve (upper_bound semantics, clamped ends).
float curve_lookup(const std::vector<std::pair<float, float>> &c, float x);

struct DrawUniforms71 { int prog = 0; std::map<std::string, std::vector<double>> u; };

struct Shot71 {
    // geometry
    int SW = 0, SH = 0, cx0 = 0, cy0 = 0;   // sensor size, crop origin (raw px)
    int W = 0, H = 0, GW = 0, GH = 0;       // raw view (crop) and half-res guide size
    int bayer = 2;                          // RCam enum: 1 RGGB, 2 BGGR (7.1 MFM supports only these)
    int site[4] = {3, 2, 1, 0};             // CFA site (row-major) of R, G (R row), G (B row), B
    int white = 4095;
    TileLayout layout{};
    int merge_tile = 16;                    // MergeRaw's TileLayout tile size
    int rectA[4] = {0, 0, 0, 0}, rectB[4] = {0, 0, 0, 0};
    int N = 0;
    // per shot
    float msl = 0, snr = 0;
    float p[24] = {};                       // merge params block (p0..p13 render params, p14..p18 rejection)
    float force_thr = 10.0f;
    int align_tile = 16, flow_stride = 8;
    bool force_rgb = false;
    float weight_scale = 15;                // accumulated_weight_scale(N)
    float fso_scale[2] = {1, 1};            // flow_scale_offset.xy (0x110e1c0)
    // per frame (index = merge order, 0 = reference)
    std::vector<float> X;                   // exposure product exp_ms * analog * digital
    std::vector<std::array<float, 4>> gains, blt;  // uniform order R, G(R row), G(B row), B
    std::vector<int> jx, jy;                // flow-grid jitter (gray px)
    std::vector<std::array<float, 4>> fso;  // flow_scale_offset per frame
    float wb[4] = {1, 1, 1, 1};             // AwbInfo gains used (R, Gr, Gb, B)
    // unblocker
    float unb_scale = 0.2f, unb_offset = 0.45f;
    float unb_uv_scale[2] = {1, 1};         // unblocker_scale uniform
    std::vector<DrawUniforms71> draws;      // RCam's draw order (for checking against a GL trace)
};

// frames: decoded, in merge order (frame 0 = reference), already cropped to the view.
// merge_tile: MergeRaw's TileLayout tile (from MergeOptions' merge-tile curve at the base SNR).
// wb: AwbInfo gains (R, Gr, Gb, B) of the reference frame's metadata; nullptr = float(1 / AsShotNeutral).
// App additions (defaults = the reference exactly):
//   snr_scale: FuzeFrame "Merge Sharpness" (NOT RCam), the base SNR x this before anything reads it (as setup_shot84)
//   planned_n: > 0 = the streaming merge (mfm71_stream): N of RCam's N-dependent values (SNR-curve abscissa,
//              accumulated_weight_scale(N)) is the planned frame count, fr holds only the frames known at begin
//              (fr[0] = reference); per-frame values of later frames come from shot71_frame
//   min_iso:   > 0 = ISO of analog gain 1 in the exposure products (the batch: min over fr)
Shot71 setup_shot71(const std::vector<RawFrame> &fr, int SW, int SH, int cx0, int cy0, int bayer, int merge_tile,
                    const float *wb = nullptr, float snr_scale = 1.0f, int planned_n = 0, int min_iso = 0);
// App (streaming merge): exposure product, gains, black-times-gains, jitter and flow_scale_offset of merge-order frame
// k (the loop of setup_shot71, same arithmetic; X[0] must be set first, i.e. k = 0 before any other k)
void shot71_frame(Shot71 &s, int k, const RawFrame &f, int min_iso);
void mode_crop71(int SW, int SH, double zoom, int &cx0, int &cy0, int &cw, int &ch);
int bayer_enum(const RawFrame &f);
// alignment tile size from the tuning curve at the base SNR (0x1132930)
int align_tile_size71(float snr);

// noise-estimates LUT: 10 x 1 RGBA32F of the reference frame's noise model (7.1 CreateNoiseEstimates: the 6.3
// generator, 4096 normal samples per column from mt19937(0))
std::vector<float> noise_lut71(const RawFrame &ref, const float wb[4]);

}  // namespace rcam71m
