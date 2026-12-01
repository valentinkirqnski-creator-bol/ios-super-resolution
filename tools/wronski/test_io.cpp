// Loader parity: wr::read_dng + normalize_raw + cfa_to_rggb vs the reference's normalized frames.
//   test_io <burst_dir> <frames_dir>
#include <cstdio>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include "../../core/wronski/wr_io.h"
#include "../../core/wronski/wr_prep.h"
int main(int argc, char** argv) {
    std::vector<std::string> paths;
    for (auto& e : std::filesystem::directory_iterator(argv[1]))
        if (e.path().extension() == ".dng") paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
    for (size_t k = 0; k < paths.size(); ++k) {
        std::vector<uint16_t> raw; wr::RawInfo info;
        if (!wr::read_dng(paths[k], raw, info)) { std::printf("read failed %s\n", paths[k].c_str()); return 1; }
        wr::Plane p; wr::normalize_raw(raw.data(), info.width, info.height, info.width, info, p);
        int cfa[2][2]; info.cfa(cfa); wr::cfa_to_rggb(p, cfa);
        char nm[64]; std::snprintf(nm, sizeof nm, "/frame_%02zu.f32", k);
        FILE* f = std::fopen((std::string(argv[2]) + nm).c_str(), "rb");
        std::vector<float> ref(p.d.size()); std::fread(ref.data(), 4, ref.size(), f); std::fclose(f);
        size_t ex = 0; for (size_t i = 0; i < ref.size(); ++i) ex += ref[i] == p.d[i];
        if (k == 0) std::printf("%dx%d pattern %d%d%d%d black %.0f %.0f %.0f %.0f white %.0f noise %d alpha %.6g beta %.6g\n",
            info.width, info.height, info.pattern[0][0], info.pattern[0][1], info.pattern[1][0], info.pattern[1][1],
            info.black[0], info.black[1], info.black[2], info.black[3], info.white, info.has_noise, info.alpha[0], info.beta[0]);
        std::printf("frame %zu: exact %zu / %zu\n", k, ex, ref.size());
    }
    return 0;
}
