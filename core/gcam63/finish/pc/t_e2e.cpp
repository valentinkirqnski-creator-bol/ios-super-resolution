// End-to-end PC mirror run of the finishing port (CPU device = gf63_kernels.metal run as C++, shared orchestration):
//   t_e2e <merged_rgb_u16.npy> <params_dir | -> <out.jpg> [--lib libgcam_jni.so] [--ref ref.jpg] [--final W H]
// params_dir '-' = the parameter generator (stub) instead of GCam's exported parameters, with metadata options
//   [--neutral r g b] [--noise S O] [--crop x0 y0 x1 y1] [--net-gain g] [--cm2 9 values (D65 ColorMatrix)]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "gf63_finish.h"
#include "npy_io.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: t_e2e <merged.npy> <params_dir|-> <out.jpg> [--lib L] [--ref R] [--final W H]\n");
        return 2;
    }
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so", ref;
    int fw = 0, fh = 0;
    Gcam63FinishMeta meta;
    for (int i = 4; i < argc; i++) {
        const std::string o = argv[i];
        if (o == "--lib" && i + 1 < argc) lib = argv[++i];
        else if (o == "--ref" && i + 1 < argc) ref = argv[++i];
        else if (o == "--final" && i + 2 < argc) { fw = std::atoi(argv[++i]); fh = std::atoi(argv[++i]); }
        else if (o == "--neutral" && i + 3 < argc) for (int c = 0; c < 3; c++) meta.as_shot_neutral[c] = (float)std::atof(argv[++i]);
        else if (o == "--noise" && i + 2 < argc) { meta.noise_profile[0] = std::atof(argv[++i]); meta.noise_profile[1] = std::atof(argv[++i]); meta.noise_profile_count = 2; }
        else if (o == "--crop" && i + 4 < argc) { meta.crop_x0 = std::atoi(argv[++i]); meta.crop_y0 = std::atoi(argv[++i]); meta.crop_x1 = std::atoi(argv[++i]); meta.crop_y1 = std::atoi(argv[++i]); }
        else if (o == "--net-gain" && i + 1 < argc) meta.net_gain = (float)std::atof(argv[++i]);
        else if (o == "--cm2" && i + 9 < argc) { for (int k = 0; k < 9; k++) meta.color_matrix2[k] = (float)std::atof(argv[++i]); meta.calibration_illuminant2 = 21; }
    }
    PcNpy m;
    if (!pc_read_npy(argv[1], m) || m.descr != "<u2" || m.shape.size() != 3 || m.shape[2] != 3) {
        std::fprintf(stderr, "cannot read merged npy (H, W, 3) <u2\n");
        return 1;
    }
    if (std::string(argv[2]) != "-") meta.params_dir = argv[2];
    std::vector<uint8_t> jpg;
    std::string err;
    Gcam63FinishStats st;
    const bool ok = gcam63_finish_to_jpeg_ex((const uint16_t*)m.data.data(), (int)m.shape[1], (int)m.shape[0], meta,
                                             lib.c_str(), fw, fh, 1, jpg, err, &st);
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", err.c_str()); return 1; }
    FILE* f = std::fopen(argv[3], "wb");
    if (f) { std::fwrite(jpg.data(), 1, jpg.size(), f); std::fclose(f); }
    std::printf("wrote %s: %zu bytes, %.0f ms, peak device buffers %.1f MB (%s)\n", argv[3], jpg.size(), st.ms_total,
                st.peak_bytes / 1048576.0, st.backend_note.c_str());
    if (!ref.empty()) {
        std::vector<uint8_t> r;
        if (!pc_read_file(ref, r)) { std::fprintf(stderr, "cannot read ref %s\n", ref.c_str()); return 1; }
        if (r == jpg) {
            std::printf("BYTE-IDENTICAL to %s\n", ref.c_str());
        } else {
            size_t i = 0;
            while (i < r.size() && i < jpg.size() && r[i] == jpg[i]) i++;
            std::printf("DIFFERENT from %s (ref %zu bytes, first difference at byte %zu)\n", ref.c_str(), r.size(), i);
            return 3;
        }
    }
    return 0;
}
