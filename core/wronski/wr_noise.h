// Noise LUT: port of Downloads/wronskietal handheld_super_resolution/monte_carlo.py
// generate_noise_lut (points 10, 4096 samples per point, seed 0). The Gaussian draws depend only on
// the seed, so they are shipped once (Resources/wronski/wr_noise_draws.bin, numpy MT19937(0)
// standard_normal, float64) and the table is computed per burst from its own DNG noise profile.
#pragma once

#include <string>
#include <vector>

namespace wr {

// alpha, beta in R, G1, B, G2 order (noise_profile.expand_noise_profile_to_rgbg).
// texture: (2, points, 4) float32, as monte_carlo.py saves it. False if the draws file is unreadable.
bool generate_noise_lut(const std::string& draws_path, const double alpha[4], const double beta[4],
                        std::vector<float>& texture, int points = 10);

// SABRE 6.3 noise-estimates LUT: 10 columns (sqrt-space signal s = i / 9, linear signal s^2) of the
// variance of sqrt(s^2 + noise) around s, by a deterministic Monte Carlo: per column a fresh
// std::mt19937(0), 4096 standard normals by Box-Muller -- u in (0, 1] as (draw + 1) / 2^32 from two
// consecutive draws, the pair's cosine value for even samples and its sine value for odd ones -- one
// normal per sample shared by all channels, in double precision. Noise per channel c (R, G1, G2, B) in
// white-balanced units: stddev_c = sqrt(beta_c wb_c^2 + s^2 alpha_c wb_c). Column i = (var_R,
// (var_G1 + var_G2) / 4, var_B, sqrt(var_G1 + var_G2)) as 4 floats. alpha / beta / wb in R, G1, B, G2.
std::vector<float> sabre_noise_lut(const double alpha[4], const double beta[4], const float wb[4]);

}  // namespace wr
