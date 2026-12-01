// Noise LUT parity: wr::generate_noise_lut vs monte_carlo.py's texture.
//   test_noise <draws.bin> <ref_texture.npy> <alpha> <beta>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "../../core/wronski/wr_noise.h"
#include "npy.h"
int main(int argc, char** argv) {
    const double a = std::atof(argv[3]), b = std::atof(argv[4]);
    const double al[4] = {a, a, a, a}, be[4] = {b, b, b, b};
    std::vector<float> t;
    if (!wr::generate_noise_lut(argv[1], al, be, t)) { std::printf("draws unreadable\n"); return 1; }
    npy::Array r = npy::load(argv[2]);
    size_t ex = 0; double mr = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        if (t[i] == r.data[i]) ++ex;
        if (r.data[i] != 0) mr = std::max(mr, std::fabs((double)t[i] - r.data[i]) / std::fabs((double)r.data[i]));
    }
    std::printf("noise LUT: exact %zu / %zu, max rel diff %.3g\n", ex, t.size(), mr);
    return 0;
}
