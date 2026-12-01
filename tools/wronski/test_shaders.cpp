// Parity of the shader twins (wr_shaders_cpu) against the reference's recorded GPU stages.
//   test_shaders <ref_out_dir> <lut_texture.npy (2, points, 4)>
#include <cmath>
#include <cstdio>
#include <string>

#include "../../core/wronski/wr_shaders_cpu.h"
#include "npy.h"

static wr::Plane plane(const npy::Array& a) {
    wr::Plane p((int)a.shape[1], (int)a.shape[0]);
    p.d = a.data;
    return p;
}

static void cmp(const char* name, const std::vector<float>& a, const std::vector<float>& b, int stride = 1, int nch = 1) {
    if (a.size() != b.size()) { std::printf("%-16s SIZE %zu vs %zu\n", name, a.size(), b.size()); return; }
    for (int c = 0; c < nch; ++c) {
        size_t ex = 0, n = 0;
        double md = 0, mr = 0, sa = 0;
        for (size_t i = c; i < a.size(); i += stride) {
            ++n;
            if (a[i] == b[i]) ++ex;
            const double d = std::fabs((double)a[i] - b[i]);
            md = std::max(md, d);
            sa += std::fabs((double)a[i]);
            mr = std::max(mr, d / std::max(1e-6, std::fabs((double)a[i])));
        }
        std::printf("%-12s ch%d exact %7.3f%%  max|d| %.3g  (mean |ref| %.3g)  max rel %.3g\n", name, c, 100.0 * ex / n, md,
                    sa / n, mr);
    }
}

int main(int argc, char** argv) {
    const std::string d = argv[1];
    npy::Array lutA = npy::load(argv[2]);
    wr::NoiseLut lut = wr::make_noise_lut(lutA.data.data(), (int)lutA.shape[1]);
    wr::Plane ref = plane(npy::load(d + "/input_ref.npy"));
    wr::Plane c1 = plane(npy::load(d + "/input_comp_1.npy"));

    wr::Tex4 sr = wr::compute_local_stats(ref, 2.0f);
    cmp("stats_ref_raw", npy::load(d + "/stats_ref_raw.npy").data, sr.d, 4, 4);
    wr::Tex4 sb = wr::blur_local_stats(sr, 2);
    cmp("stats_ref", npy::load(d + "/stats_ref.npy").data, sb.d, 4, 4);
    wr::Tex4 s1 = wr::compute_local_stats(c1, 2.0f);
    cmp("stats_1", npy::load(d + "/stats_1.npy").data, s1.d, 4, 4);

    // rejection from the reference's own inputs (its stats and flow texture) to isolate the shader
    npy::Array ftA = npy::load(d + "/flowtex_1.npy");
    npy::Array g0 = npy::load(d + "/grey_0.npy");
    wr::FlowTex ft = wr::zero_flow_tex((int)g0.shape[1], (int)g0.shape[0]);
    ft.rgba = ftA.data;
    wr::Tex4 rs, ms;
    {
        npy::Array a = npy::load(d + "/stats_ref.npy"), b = npy::load(d + "/stats_1.npy");
        rs = wr::Tex4((int)a.shape[1], (int)a.shape[0]); rs.d = a.data;
        ms = wr::Tex4((int)b.shape[1], (int)b.shape[0]); ms.d = b.data;
    }
    wr::UnblockerGrid unb;   // the old reference had no unblocker: a zero grid
    unb.score = wr::Plane(1, 1, 0.f);
    wr::Plane rej = wr::rejection_coeff(rs, ms, ft, lut, 2, true, 1.0f, 0.0f, 1e-4f, 5.0f, 6.0f, unb, 1e-4f);
    cmp("rej_1", npy::load(d + "/rej_1.npy").data, rej.d);
    npy::save(d + "/port_rej_1.npy", rej.d.data(), {(size_t)rej.h, (size_t)rej.w});
    wr::Plane rej_ref = plane(npy::load(d + "/rej_1.npy"));
    wr::Plane mn = wr::min5x5(rej_ref);
    cmp("rejmin_1", npy::load(d + "/rejmin_1.npy").data, mn.d);

    // precision: config for burst12 (sigma_detail 0.25, k_denoise 3, D_th 0.001, D_tr 0.006, k_stretch 4, k_shrink 2.2)
    const double sd = 0.25, kd = 3.0, dth = 0.001, dtr = 0.006, kst = 4.0, ksh = 2.2;
    WrPrecisionParams pp = {};
    pp.is_isotropic = 0; pp.enable_green_diff = 1; pp.noise_correction = 1;
    pp.p1x = (float)(ksh / sd); pp.p1y = (float)(1.0 / (kst * sd)); pp.p1z = (float)dth; pp.p1w = (float)(1.0 / sd);
    pp.p2x = (float)(1.0 / (sd * kd)); pp.p2y = (float)(1.0 / dtr);
    wr::Tex4 p0 = wr::precision_matrices(ref, lut, pp);
    cmp("prec_0", npy::load(d + "/prec_0.npy").data, p0.d, 4, 3);
    wr::Tex4 p1 = wr::precision_matrices(c1, lut, pp);
    cmp("prec_1", npy::load(d + "/prec_1.npy").data, p1.d, 4, 3);
    return 0;
}
