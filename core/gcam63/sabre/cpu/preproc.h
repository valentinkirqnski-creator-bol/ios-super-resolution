// preproc.h - the CPU stages GCam 6.3 runs before the GPU passes that decide force_reference_color_rgb:
// mean signal level and the SNR estimate.
// VENDORED from git f2b29a7 core/gcam63/sabre/cpu/preproc.h (scratchpad/sabre63_repro/src/preproc.h) for the GCam
// robustness (core/rob63s): only these two functions (the render params, tile layout and alignment tile-size curve,
// which read tables from the library, are not part of the robustness); the missing-signal constant is
// sabre63_consts.h's.
#pragma once
#include <cstdint>

namespace sabre63 {

// MeasureMeanSignalLevelNormalized, mode 0 (mean): histogram of one green CFA column phase on every 8th row of
// the central 3/4 x 3/4 window; values >= 1024 binned with a shift so 2048 bins cover the white level.
// rect = (x0, x1, y0, y1); bayer = GCam enum (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG); black = per CFA site (row-major 2x2).
float mean_signal_level(const uint16_t *raw, int W, int H, const int rect[4], int bayer, const float black[4], int white);

// EstimateSnr: snr = s / sqrt(offset_g + scale_g * s), s = mean signal level, (scale, offset) = green noise model
// (average of the two green CFA channels' DNG noise-model pairs).
float estimate_snr(float msl, const float noise_scale[4], const float noise_offset[4], int bayer);

}  // namespace sabre63
