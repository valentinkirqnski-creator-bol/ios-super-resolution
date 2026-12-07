#pragma once
// Blurry-frame drop (Config::blur_drop_enabled), in the spirit of GCam's frame selection (MeasureSharpnessRaw):
// our own implementation and our own numbers, no Google data.
//
// Sharpness of a frame = the energy of its finest green detail in the central part of the frame: for every green
// sample g0 and the two diagonal greens below it (gl, gr), d1 = gl - g0 and d2 = gr - g0; the mean of d1^2 + d2^2
// over all unclipped triplets, minus what sensor noise alone would give at the window's mean level (4 x the DNG
// noise-profile variance, scaled for the loader's exposure gain). Camera shake or a missed focus removes exactly this
// pixel-scale detail, so a blurred frame scores clearly lower than a sharp frame of the same scene.
//
// A comparison frame is dropped (not aligned, not merged) when its score is below blur_drop_ratio x the reference's.
// When the reference's own detail is too weak against its noise (flat or very dark scenes) nothing is judged.
#include "types.h"

namespace hhsr {

struct FrameSharpness {
    bool ok = false;
    double grad = 0.0;     // mean d1^2 + d2^2 (normalised units^2)
    double noise = 0.0;    // its expected value from noise alone
    double score = 0.0;    // max(grad - noise, 0)
    double mean = 0.0;     // mean green level of the window
    long long samples = 0;
    // detail relative to brightness^2: the same for a frame whether or not the loader's exposure gain was applied
    double rel() const { return mean > 1e-9 ? score / (mean * mean) : 0.0; }
};

// raw: a normalised single-plane Bayer frame (host pixels). gain: the exposure gain the loader applied to it (1 = none).
FrameSharpness measure_frame_sharpness(const Image& raw, const Config& cfg, float gain);

// The reference is reliable enough to judge against: its detail clearly above its noise.
inline bool sharpness_judgeable(const FrameSharpness& ref) {
    return ref.ok && ref.score > 0.0 && ref.grad > 2.0 * ref.noise;
}

}  // namespace hhsr
