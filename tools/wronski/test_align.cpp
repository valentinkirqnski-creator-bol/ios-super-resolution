// Parity: core/wronski alignment vs the reference's recorded flow (ref_run.py output).
//   test_align <ref_out_dir> <frame> <tile_size> [out.npy]
// Uses grey_0.npy / grey_<frame>.npy, compares with flow_<frame>.npy (tiles_y, tiles_x, 2).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../../core/wronski/wr_align.h"
#include "npy.h"

static wr::Plane plane(const npy::Array& a) {
    wr::Plane p((int)a.shape[1], (int)a.shape[0]);
    p.d = a.data;
    return p;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: test_align <dir> <frame> <tile_size> [out.npy]\n"); return 1; }
    const std::string dir = argv[1];
    const int frame = std::atoi(argv[2]);
    const int ts = std::atoi(argv[3]);
    wr::Plane g0 = plane(npy::load(dir + "/grey_0.npy"));
    wr::Plane g1 = plane(npy::load(dir + "/grey_" + std::to_string(frame) + ".npy"));
    npy::Array ref = npy::load(dir + "/flow_" + std::to_string(frame) + ".npy");

    // Config defaults (config.py AlignmentConfig.derive_tile_sizes), base tile from argv
    wr::AlignOptions o;
    o.scale_factors = {2, 4, 4, 4};
    o.search_radii = {1, 3, 3, 3, 3};
    o.norm = {wr::Norm::L1, wr::Norm::L2, wr::Norm::L2, wr::Norm::L2, wr::Norm::L2};
    o.ica_iterations = 3;
    {
        std::vector<int> tiles{ts};
        double cap = 64;
        for (size_t l = 1; l < o.search_radii.size(); ++l) {
            const double t = std::max(8.0, std::min((double)tiles.back(), cap));
            tiles.push_back((int)t);
            cap /= o.search_radii[l] + 1;
        }
        o.tile_sizes = tiles;
    }
    std::printf("tile sizes:");
    for (int t : o.tile_sizes) std::printf(" %d", t);
    std::printf("\n");
    const auto t0 = std::chrono::steady_clock::now();
    wr::Pyramid A = wr::build_reference_pyramid(g0, o);
    const auto t1 = std::chrono::steady_clock::now();
    wr::Pyramid B = wr::build_moving_pyramid(g1, o);
    wr::Flow f = wr::align(A, B);
    const auto t2 = std::chrono::steady_clock::now();
    std::printf("ref pyramid %.0f ms, moving pyramid + align %.0f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
    const size_t ry = ref.shape[0], rx = ref.shape[1];
    if (ry != (size_t)f.tiles_y() || rx != (size_t)f.tiles_x()) {
        std::printf("SHAPE MISMATCH ref %zux%zu port %dx%d\n", ry, rx, f.tiles_y(), f.tiles_x());
        return 2;
    }
    size_t exact = 0, n = ry * rx;
    double maxd = 0;
    for (size_t y = 0; y < ry; ++y)
        for (size_t x = 0; x < rx; ++x) {
            const float a = ref.data[(y * rx + x) * 2], b = ref.data[(y * rx + x) * 2 + 1];
            const float c = f.dx.at((int)x, (int)y), d = f.dy.at((int)x, (int)y);
            if (a == c && b == d) ++exact;
            maxd = std::max(maxd, (double)std::max(std::fabs(a - c), std::fabs(b - d)));
        }
    std::printf("flow %zux%zu tiles: bit-exact %zu / %zu (%.4f%%), max |diff| %.3g px\n", ry, rx, exact, n,
                100.0 * exact / n, maxd);
    if (argc > 4) {
        std::vector<float> o2(n * 2);
        for (size_t y = 0; y < ry; ++y)
            for (size_t x = 0; x < rx; ++x) {
                o2[(y * rx + x) * 2] = f.dx.at((int)x, (int)y);
                o2[(y * rx + x) * 2 + 1] = f.dy.at((int)x, (int)y);
            }
        npy::save(argv[4], o2.data(), {ry, rx, 2});
    }
    return 0;
}
