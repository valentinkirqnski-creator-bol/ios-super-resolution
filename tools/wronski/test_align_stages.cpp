// Stage-by-stage alignment parity against ref_align_stages.py output.
//   test_align_stages <ref_out_dir> <frame>
#include <cmath>
#include <cstdio>
#include <string>

#include "../../core/wronski/wr_align.h"
#include "npy.h"

static wr::Plane plane(const npy::Array& a) {
    wr::Plane p((int)a.shape[1], (int)a.shape[0]);
    p.d = a.data;
    return p;
}

static void cmp(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) { std::printf("%-22s SIZE %zu vs %zu\n", name, a.size(), b.size()); return; }
    size_t ex = 0;
    double md = 0, mr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) ++ex;
        const double d = std::fabs((double)a[i] - b[i]);
        md = std::max(md, d);
        mr = std::max(mr, d / std::max(1e-12, std::fabs((double)a[i])));
    }
    std::printf("%-22s exact %6.2f%%  max|d| %.3g  max rel %.3g\n", name, 100.0 * ex / a.size(), md, mr);
}

int main(int argc, char** argv) {
    const std::string d = argv[1], fr = argv[2], s = d + "/stages/";
    wr::Plane g0 = plane(npy::load(d + "/grey_0.npy")), g1 = plane(npy::load(d + "/grey_" + fr + ".npy"));
    wr::AlignOptions o;
    o.scale_factors = {2, 4, 4, 4};
    o.tile_sizes = {16, 16, 16, 8, 8};
    o.search_radii = {1, 3, 3, 3, 3};
    o.norm = {wr::Norm::L1, wr::Norm::L2, wr::Norm::L2, wr::Norm::L2, wr::Norm::L2};
    for (int it : {0, 3}) {
        o.ica_iterations = it;
        wr::Pyramid A = wr::build_reference_pyramid(g0, o), B = wr::build_moving_pyramid(g1, o);
        if (it == 3) {
            for (size_t i = 0; i < A.levels.size(); ++i) {
                const std::string L = "L" + std::to_string(i);
                cmp(("ref " + L).c_str(), npy::load(s + "ref_" + L + ".npy").data, A.levels[i].image.d);
                cmp(("mov " + L).c_str(), npy::load(s + "mov_" + L + ".npy").data, B.levels[i].image.d);
                cmp(("gx " + L).c_str(), npy::load(s + "ref_" + L + "_gx.npy").data, A.levels[i].gx.d);
                cmp(("gy " + L).c_str(), npy::load(s + "ref_" + L + "_gy.npy").data, A.levels[i].gy.d);
                cmp(("sum_gxx " + L).c_str(), npy::load(s + "ref_" + L + "_sum_gxx.npy").data, A.levels[i].sxx.d);
                cmp(("sum_gxy " + L).c_str(), npy::load(s + "ref_" + L + "_sum_gxy.npy").data, A.levels[i].sxy.d);
                cmp(("sum_gyy " + L).c_str(), npy::load(s + "ref_" + L + "_sum_gyy.npy").data, A.levels[i].syy.d);
            }
        }
        wr::Flow f = wr::align(A, B);
        std::vector<float> v((size_t)f.tiles_x() * f.tiles_y() * 2);
        for (int y = 0; y < f.tiles_y(); ++y)
            for (int x = 0; x < f.tiles_x(); ++x) {
                v[((size_t)y * f.tiles_x() + x) * 2] = f.dx.at(x, y);
                v[((size_t)y * f.tiles_x() + x) * 2 + 1] = f.dy.at(x, y);
            }
        cmp(("flow ica" + std::to_string(it)).c_str(), npy::load(s + "flow_ica" + std::to_string(it) + ".npy").data, v);
    }
    return 0;
}
