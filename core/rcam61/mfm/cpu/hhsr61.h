// hhsr61.h - CPU setup of the Handheld MFSR merge option of the RCam 6.1 MFM engine (gpu/mfm61_hhsr.h; MIT, see
// core/rcam61/mfm/LICENSE-handheld-mfsr): the merge's own per-shot parameters, value for value the earlier port's
// (numpy / float32 semantics of the reference program):
//   * SNR of the base frame (normalised, not white-balanced, merge domain; numpy pairwise float32 sums, streamed so no
//     full-frame copy is made) and the per-SNR fusion parameters (D_th, D_tr; k_stretch 3, k_shrink 1.5), with
//     k_detail (sigma_detail) 0.17 and k_denoise 1.0 fixed for every shot instead of the SNR / frame-count values;
//   * the DN table: per merge-domain site and sensor value, the normalised white-balanced value (x the frame's exposure
//     gain when it is not 1);
//   * the Monte-Carlo noise LUT (numpy Generator(MT19937(0)).standard_normal draws, 10 points, 4096 samples).
// Merge-domain sites: s = (y & 1) * 2 + (x & 1) of the RGGB merge domain: 0 R, 1 G (row 0), 2 G (row 1), 3 B.
#pragma once
#include <cstddef>
#include <cstdint>

namespace mfm61 {
namespace hh61 {

constexpr double kKDetail = 0.17;    // sigma_detail, every shot (and the reference-alone pass)
constexpr double kKDenoise = 1.0;    // k_denoise, every shot
constexpr int kLutPoints = 10;
constexpr int kLutRows = 3;

struct Params {
    double sigma_detail = 0, k_denoise = 0, D_th = 0, D_tr = 0, k_stretch = 0, k_shrink = 0;
};
// the merge's parameters for this SNR and frame count, then k_detail / k_denoise fixed (kKDetail, kKDenoise)
Params resolve(double snr, int n_frames);

// table[s * 65536 + d] = f32(f32((d - black[s]) / (white - black[s])) * wb[s]), then x gain when gain != 1
void dn_table(const double black[4], double white, const double wb[4], float gain, float *table /* 4 * 65536 */);

// the merge's SNR of a frame: view = W x H sensor values (view orientation), flip = 1: merge domain rotated by 180
// degrees; black / alpha / beta per merge-domain site
double estimate_snr(const uint16_t *view, int W, int H, int flip, const double black[4], double white, const double alpha[4],
                    const double beta[4]);

// the noise LUT (3 rows x 10 points x RGBA, rows 0-1 zero, row 2 = R, averaged green, B); alpha_wb / beta_wb: the
// noise model times the white balance (alpha wb, beta wb^2) in the order R, G1, B, G2
void noise_lut(const double alpha_wb[4], const double beta_wb[4], float *lut /* 3 * 10 * 4 */);
void numpy_standard_normal(uint32_t seed, size_t n, double *out);

}  // namespace hh61
}  // namespace mfm61
