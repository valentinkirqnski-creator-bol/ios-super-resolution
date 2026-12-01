// Parity of wr::compute_unblocker (unblocker._compute_scores) against the upstream score grid.
//   test_unblocker <ref_dir> <alpha_g1> <alpha_g2> <beta_g1> <beta_g2>
// <ref_dir> from tools/wronski/ref_unblocker_run.py: input_ref.npy (normalized RGGB reference as main()
// receives it), unb_score.npy (the uploaded texture), unb_uv_scale.npy (2 floats).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../../core/wronski/wr_prep.h"
#include "npy.h"

int main(int argc, char** argv) {
    if (argc < 6) { std::printf("usage: test_unblocker <ref_dir> <alpha_g1> <alpha_g2> <beta_g1> <beta_g2>\n"); return 1; }
    const std::string d = argv[1];
    npy::Array in = npy::load(d + "/input_ref.npy");
    wr::Plane ref((int)in.shape[1], (int)in.shape[0]);
    ref.d = in.data;
    const double alpha[4] = {0, std::atof(argv[2]), 0, std::atof(argv[3])};
    const double beta[4] = {0, std::atof(argv[4]), 0, std::atof(argv[5])};
    wr::UnblockerGrid g = wr::compute_unblocker(ref, true, alpha, beta, 0.05f, 5.33f, 0.2f);
    npy::Array s = npy::load(d + "/unb_score.npy");
    npy::Array uv = npy::load(d + "/unb_uv_scale.npy");
    std::printf("grid %dx%d (ref %zux%zu), uv scale %.9g %.9g (ref %.9g %.9g)\n", g.score.w, g.score.h, s.shape[1],
                s.shape[0], g.uv_scale_u, g.uv_scale_v, uv.data[0], uv.data[1]);
    if (s.data.size() != g.score.d.size()) { std::printf("SIZE MISMATCH\n"); return 2; }
    size_t ex = 0, nz = 0, nan_r = 0, nan_p = 0;
    double md = 0;
    for (size_t i = 0; i < s.data.size(); ++i) {
        const float a = s.data[i], b = g.score.d[i];
        nan_r += std::isnan(a);
        nan_p += std::isnan(b);
        if (a == b || (std::isnan(a) && std::isnan(b))) ++ex;
        else md = std::max(md, std::fabs((double)a - b));
        nz += a != 0.f;
    }
    std::printf("score: exact %zu / %zu (%.4f%%), max |d| %.3g, nonzero %.2f%%, NaN ref %zu port %zu\n", ex, s.data.size(),
                100.0 * ex / s.data.size(), md, 100.0 * nz / s.data.size(), nan_r, nan_p);
    return 0;
}
