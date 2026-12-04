// run88.cpp - PC harness of the 88759c3 pipeline (process_burst_paths_to_dng): DNG burst -> merged DNG.
//   run88 <burst_dir> <out.dng> [scale] [max_frames]
// env: GCAM=1  "GCam SABRE Robustness" toggle (robustness_gcam_enabled; in the ROB84 build = the GCam 8.4 replica,
//              which needs LIB=<libgcastartup.so> and ALU=<Resources/gcam84/sabre84_alu.bin>)
//      SAVEMASK=0/1 (default 1), NOEXPMATCH=1, APPK=0 (default 1: the app's kernel values k_detail 0.17, k_denoise 1.0,
//      k_stretch 3, k_shrink 1, snr_auto_tune off, kernel_tensor16 on, as CameraModel.swift passes them)
// Builds against both the pristine 88759c3 tree and the branch (ROB84 defined only for the branch).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "pipeline.h"
#include "types.h"
#ifdef ROB84
#include "gcam84/rob88/rob84_88.h"
#endif
using namespace hhsr;
namespace fs = std::filesystem;

static bool env_on(const char *n, bool def) {
    const char *v = std::getenv(n);
    if (!v || !*v) return def;
    return v[0] == '1' || v[0] == 'y' || v[0] == 't';
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: run88 <burst_dir> <out.dng> [scale] [max_frames]\n");
        return 1;
    }
    std::vector<std::string> paths;
    for (auto &e : fs::directory_iterator(argv[1]))
        if (e.path().extension() == ".dng" || e.path().extension() == ".DNG") paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
    if (argc > 4) paths.resize(std::min(paths.size(), (size_t)std::atoi(argv[4])));
    Config cfg;
    cfg.bayer_mode = true;
    cfg.scale = argc > 3 ? (float)std::atof(argv[3]) : 1.f;
    cfg.robustness_gcam_enabled = env_on("GCAM", false);
    cfg.robustness_save_mask = env_on("SAVEMASK", true);
    if (env_on("NOEXPMATCH", false)) cfg.exposure_match_enabled = false;
    if (env_on("APPK", true)) {
        cfg.k_detail = 0.17f;
        cfg.k_denoise = 1.0f;
        cfg.k_stretch = 3.0f;
        cfg.k_shrink = 1.0f;
        cfg.snr_auto_tune = false;
        cfg.kernel_tensor16 = true;
    }
#ifdef ROB84
    if (const char *l = std::getenv("LIB")) cfg.gcam84_lib_path = l;
    if (const char *a = std::getenv("ALU")) cfg.gcam84_alu_path = a;
#endif
    std::printf("frames %zu scale %.1f gcam %d\n", paths.size(), cfg.scale, (int)cfg.robustness_gcam_enabled);
    Image prev = process_burst_paths_to_dng(
        paths, cfg, argv[2],
        [](const std::string &s, float f) {
            std::printf("[%3.0f%%] %s\n", f * 100.f, s.c_str());
            std::fflush(stdout);
        },
        1024);
#ifdef ROB84
    if (!rob88::last_notice().empty()) std::printf("NOTICE: %s\n", rob88::last_notice().c_str());
    if (!rob88::last_diag().empty()) std::printf("DIAG: %s\n", rob88::last_diag().c_str());
#endif
    std::printf("preview %dx%d\n", prev.w, prev.h);
    return prev.h > 0 ? 0 : 2;
}
