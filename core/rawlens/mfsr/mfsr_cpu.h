// SPDX-License-Identifier: Apache-2.0
// CPU stages of the RawLens MFSR default path, ported from the Kotlin originals in
// RawLens tools/sr-pipeline/src/main/kotlin/com/rawlens/srpipeline/stages (one function per
// Kotlin object/method, same float/double types and evaluation order) and from the native
// helpers in tools/sr-pipeline/src/main/cpp/srp_host.cpp (MotionField / LateralCa).
// Frames are RGGB-normalised rows (DngRead.readNormalized): row-major float, w x h.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rawlens::mfsr::detail {

// ---- DngRead.flipToRggb + normalize (srp_dng.cpp SrpReadDngNormalized) ----
// Returns false on an unsupported CFA. `black` indexed by post-flip position like the CLI.
bool NormalizeFrame(const uint16_t* raw, int w, int h, const int cfa[4], const float black[4],
                    float white, float* out);
// CfaFlips.rggbFlips: (flipX, flipY) of the RGGB normalisation.
bool RggbFlips(const int cfa[4], bool* flip_x, bool* flip_y);

// ---- HotPixels (C18) ----
std::vector<int32_t> HotPixelCandidates(const float* rows, int h, int w);
// Keeps candidates that are outliers in `frame` (one verification frame; call once per frame).
std::vector<int32_t> HotPixelConfirm(const std::vector<int32_t>& cands, int h, int w, const float* frame);
void HotPixelCorrect(float* rows, int h, int w, const std::vector<int32_t>& defects);

// ---- SceneNoise.estimate: alpha/beta in R,G1,B,G2 order; false + message on failure ----
bool SceneNoiseEstimate(const float* image, int h, int w, double alpha[4], double beta[4], std::string* err);

// ---- NoiseLutGen.generate (bins 1001, seed 0) ----
bool NoiseLutGenerate(const double alpha[4], const double beta[4], int trials, int threads_param,
                      std::vector<float>* sigma_sq, std::vector<float>* d_sq, std::string* err);

// ---- BurstConfig ----
double EstimateSnr(const float* image, int h, int w, const double alpha[4], const double beta[4]);
struct BurstFinal {
  double snr; int tile_size; int tile_sizes[4]; double k_detail, k_denoise, d_th, d_tr;
};
BurstFinal BurstFinalize(double snr);
bool BurstSanitize(float scale, int base_tile, const int* factors, const int* tile_sizes, int levels,
                   int h, int w, std::string* err);

// ---- BlackPedestal.estimate ----
struct PedestalEstimate { float pedestal = 0; double r = 0, g = 0, b = 0, sigma = 0; int blocks = 0; bool neutral = false; };
PedestalEstimate BlackPedestalEstimate(const float* f, int h, int w, const float a[4], const float b[4]);

// ---- FrameSharpness ----
double FrameSharpnessEnergy(const float* f, int h, int w, float a, float b, int row_step = 4);
float FrameSharpnessWeight(double e, double e_ref, float gamma);

// ---- LumaFrameWeights.forBurst ----
std::vector<float> LumaFrameWeights(int frames, float retention);

// ---- Grey.halfBandTaps folded to grey_fir push layout, Resample helpers ----
std::vector<float> HalfBandTaps(int radius);
std::vector<float> PyramidKernel(int factor);   // non-binomial (sampled gaussian)
// Coarse-first (rows, cols) of the padded frame pyramid (Resample.pyramidShapes).
std::vector<std::pair<int, int>> PyramidShapes(int h, int w, const std::vector<int>& factors);

// ---- MotionField: data weights from the finest-level reference Hessians, regularisation ----
std::vector<float> MotionFieldWeights(int width, int height, const float* hessian);
void MotionRegularize(float* flow, const float* weight, int width, int height, float threshold);

// ---- LateralCa.estimate (srp_host.cpp FitLateralCa) ----
struct CaFit { float kR = 0, kB = 0, nR = 0, nB = 0; int points = 0; };
CaFit FitLateralCa(const float* rgb, int w, int h, float scale);
float CaCornerShift(const CaFit& f, int w, int h);

}  // namespace rawlens::mfsr::detail
