// Parity of wr_prep (grey, flow texture, SNR) against ref_run.py output.
//   test_prep <ref_out_dir>
#include <cmath>
#include <cstdio>
#include <string>

#include "../../core/wronski/wr_prep.h"
#include "npy.h"

static wr::Plane plane(const npy::Array& a) {
    wr::Plane p((int)a.shape[1], (int)a.shape[0]);
    p.d = a.data;
    return p;
}

static void cmp(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) { std::printf("%-14s SIZE %zu vs %zu\n", name, a.size(), b.size()); return; }
    size_t ex = 0;
    double md = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) ++ex;
        md = std::max(md, std::fabs((double)a[i] - b[i]));
    }
    std::printf("%-14s exact %7.3f%%  max|d| %.3g\n", name, 100.0 * ex / a.size(), md);
}

int main(int argc, char** argv) {
    const std::string d = argv[1];
    for (const char* f : {"input_ref", "input_comp_1"}) {
        wr::Plane in = plane(npy::load(d + "/" + f + ".npy"));
        wr::Plane g = wr::grey_decimating(in);
        cmp((std::string("grey ") + (f[6] == 'r' ? "0" : "1")).c_str(),
            npy::load(d + (f[6] == 'r' ? "/grey_0.npy" : "/grey_1.npy")).data, g.d);
        if (f[6] == 'r') {
            const float al[4] = {9.60179e-05f, 9.60179e-05f, 9.60179e-05f, 9.60179e-05f};
            const float be[4] = {3.40066e-07f, 3.40066e-07f, 3.40066e-07f, 3.40066e-07f};
            const double snr = wr::estimate_image_snr(in, al, be);
            wr::SnrParams p = wr::resolve_snr(snr, {1, 3, 3, 3, 3});
            std::printf("snr %.6f -> tile %d sizes", snr, p.tile_size);
            for (int t : p.tile_sizes) std::printf(" %d", t);
            std::printf(" | sigma_detail %.6g k_denoise %.6g D_th %.6g D_tr %.6g k_stretch %g k_shrink %g\n",
                        p.sigma_detail, p.k_denoise, p.D_th, p.D_tr, p.k_stretch, p.k_shrink);
        }
    }
    for (int fr : {1, 2}) {
        npy::Array fl = npy::load(d + "/flow_" + std::to_string(fr) + ".npy");
        const int ty = (int)fl.shape[0], tx = (int)fl.shape[1];
        wr::Flow f(tx, ty, 16, 8);
        for (int y = 0; y < ty; ++y)
            for (int x = 0; x < tx; ++x) {
                f.dx.at(x, y) = fl.data[((size_t)y * tx + x) * 2];
                f.dy.at(x, y) = fl.data[((size_t)y * tx + x) * 2 + 1];
            }
        npy::Array g0 = npy::load(d + "/grey_0.npy");
        wr::FlowTex t = wr::prepare_flow(f, (int)g0.shape[1], (int)g0.shape[0]);
        cmp(("flowtex " + std::to_string(fr)).c_str(), npy::load(d + "/flowtex_" + std::to_string(fr) + ".npy").data,
            t.rgba);
    }
    return 0;
}
