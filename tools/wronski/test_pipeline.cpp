// End-to-end parity: wr::process_burst (CPU backend) vs the reference's main() output.
//   test_pipeline <ref_out_dir> <frames> <draws.bin> <alpha> <beta> [out.npy]
// Frames: <ref_out_dir>/frames/frame_XX.f32 (RGGB, as get_raw_arrays returns them).
// Compares with clip(nan_to_num(main_out.npy), 0, 1).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../../core/wronski/wr_pipeline.h"
#include "npy.h"

int main(int argc, char** argv) {
    const std::string d = argv[1];
    const int n = std::atoi(argv[2]);
    const double a = std::atof(argv[4]), b = std::atof(argv[5]);
    npy::Array ref = npy::load(d + "/main_out.npy");
    const int H = 3024, W = 4032;
    wr::BurstInput in;
    in.frame_count = n;
    in.width = W;
    in.height = H;
    for (int c = 0; c < 4; ++c) { in.alpha[c] = a; in.beta[c] = b; }
    in.noise_draws_path = argv[3];
    in.load = [&](int k, wr::Plane& p) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "/frames/frame_%02d.f32", k);
        FILE* f = std::fopen((d + nm).c_str(), "rb");
        if (!f) return false;
        p = wr::Plane(W, H);
        const bool ok = std::fread(p.d.data(), 4, p.d.size(), f) == p.d.size();
        std::fclose(f);
        return ok;
    };
    wr::Config cfg;
    const int ow = wr::output_size(W, cfg.scale), oh = wr::output_size(H, cfg.scale);
    std::vector<float> out((size_t)ow * oh * 3);
    wr::CpuBackend gpu;
    std::string err;
    wr::Progress pr{[](const std::string& s, float f) { std::printf("[%3.0f%%] %s\n", f * 100, s.c_str()); }};
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = wr::process_burst(
        in, cfg, gpu,
        [&](int y0, int h, const float* rgb) {
            std::copy(rgb, rgb + (size_t)h * ow * 3, out.begin() + (size_t)y0 * ow * 3);
            return true;
        },
        ow, oh, err, &pr);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) { std::printf("FAILED: %s\n", err.c_str()); return 1; }
    std::printf("processed %d frames -> %dx%d in %.1f s\n", n, ow, oh, secs);
    if (ref.data.size() != out.size()) { std::printf("size mismatch\n"); return 2; }
    size_t ex = 0, big = 0;
    double sad = 0, md = 0, ss = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        float r = ref.data[i];
        if (std::isnan(r)) r = 0.f;
        r = std::min(std::max(r, 0.f), 1.f);
        const double df = std::fabs((double)r - out[i]);
        if (r == out[i]) ++ex;
        if (df > 1e-3) ++big;
        sad += df;
        ss += r;
        md = std::max(md, df);
    }
    std::printf("output vs reference: exact %.2f%%, mean |d| %.3g (mean value %.3g, rel %.3g), max |d| %.3g, |d| > 1e-3: %.4f%%\n",
                100.0 * ex / out.size(), sad / out.size(), ss / out.size(), sad / ss, md, 100.0 * big / out.size());
    double se = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        float r = ref.data[i];
        if (std::isnan(r)) r = 0.f;
        r = std::min(std::max(r, 0.f), 1.f);
        se += ((double)r - out[i]) * ((double)r - out[i]);
    }
    std::printf("PSNR port vs reference (peak 1): %.2f dB\n", 10 * std::log10(1.0 / (se / out.size())));
    if (argc > 6) npy::save(argv[6], out.data(), {(size_t)oh, (size_t)ow, 3});
    return 0;
}
