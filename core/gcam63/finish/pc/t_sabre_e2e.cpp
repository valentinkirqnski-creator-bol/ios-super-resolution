// t_sabre_e2e - the app's whole JPEG path on the PC, in the app's call order (sabre63_finish_glue.h):
// DNG burst -> prepare_finish_meta (DNG fields + GCam's AE on the base frame, BEFORE the engine frees the frames) ->
// SABRE 6.3 engine (Metal kernels through msl_shim) -> fill_finish_meta -> finishing port (CPU backend = its Metal
// kernels through its shim) -> JPEG, compared byte for byte with a reference JPEG.
// = tools/gcam63_sabre/sabre63_jpeg_pc.cpp + the prepare_finish_meta call. Build: pc/build_sabre_e2e.sh.
// usage: t_sabre_e2e --burst DIR --mode 1x|full2x --alu sabre63_alu.bin --jpg OUT.jpg [--ref REF.jpg] [--lib ...]
//                    [--npy MERGE.npy] [--no-prepare]  (the old call order: the finishing has no raw -> STUB FALLBACK AE)
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "../../sabre/sabre63_finish_glue.h"
#include "shim_device.h"

int main(int argc, char **argv) {
    std::string burst, mode = "1x", alu, jpg, ref, npy;
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    bool prepare = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--mode") mode = next();
        else if (a == "--alu") alu = next();
        else if (a == "--jpg") jpg = next();
        else if (a == "--ref") ref = next();
        else if (a == "--lib") lib = next();
        else if (a == "--no-prepare") prepare = false;
        else if (a == "--npy") npy = next();
    }
    if (burst.empty() || alu.empty() || jpg.empty()) { std::fprintf(stderr, "usage: see source\n"); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<sabre63::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre63::read_burst_dir(burst, 8, fr, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    sabre63::EngineOptions o;
    o.lib_path = lib;
    o.alu_path = alu;
    o.mode = mode == "full2x" ? sabre63::Mode::Full2x : sabre63::Mode::X1;
    o.dng_tags = sabre63::dng_tags_from_source(files[0]);
    o.keep_rgb = true;
    Gcam63FinishMeta meta;
    if (prepare) {
        const auto ta = std::chrono::steady_clock::now();
        const bool ok = sabre63::prepare_finish_meta(fr[0], o.dng_tags, lib, meta, &why);
        std::printf("prepare_finish_meta: AE %s (%s) net gain %.6g HDR ratio %.6g, %.0f ms\n", ok ? "ok" : "FAILED", why.c_str(),
                    meta.ae.net_gain, meta.ae.hdr_ratio,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count());
    }
    sabre63::ShimDevice dev;
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(fr, o, dev, r)) { std::fprintf(stderr, "SABRE failed: %s\n", r.why.c_str()); return 1; }
    const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SABRE: %dx%d, self-check %lld/%lld differing, %.1f s\n", r.OW, r.OH, r.verify_mismatch, r.verify_checked, t1);
    if (!npy.empty()) {   // the merged image the finishing receives, as (H, W, 3) <u2 .npy
        if (FILE *g = std::fopen(npy.c_str(), "wb")) {
            char h[128];
            int n = std::snprintf(h, sizeof h, "{'descr': '<u2', 'fortran_order': False, 'shape': (%d, %d, 3), }", r.OH, r.OW);
            std::string hd(h, (size_t)n);
            while ((10 + hd.size() + 1) % 64) hd += ' ';
            hd += '\n';
            const uint16_t hl = (uint16_t)hd.size();
            std::fwrite("\x93NUMPY\x01\x00", 1, 8, g);
            std::fwrite(&hl, 2, 1, g);
            std::fwrite(hd.data(), 1, hd.size(), g);
            std::fwrite(r.rgb.data(), 2, r.rgb.size(), g);
            std::fclose(g);
        }
    }
    sabre63::fill_finish_meta(fr[0], o.dng_tags, r, meta);
    std::vector<uint8_t> jpeg;
    Gcam63FinishStats st;
    if (!sabre63::finish_jpeg(r, o.mode, meta, lib, 1, jpeg, &why, &st)) { std::fprintf(stderr, "finishing failed: %s\n", why.c_str()); return 1; }
    FILE *f = std::fopen(jpg.c_str(), "wb");
    if (!f || std::fwrite(jpeg.data(), 1, jpeg.size(), f) != jpeg.size()) { std::fprintf(stderr, "cannot write %s\n", jpg.c_str()); return 1; }
    std::fclose(f);
    const double t2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("params: %s (%.0f ms)\n", st.params_note.c_str(), st.ms_params);
    std::printf("finishing: %zu-byte JPEG (%s), port peak %.1f MB, %.1f s total\n", jpeg.size(), st.backend_note.c_str(),
                st.peak_bytes / 1048576.0, t2);
    if (!ref.empty()) {
        std::vector<uint8_t> rb;
        if (FILE *g = std::fopen(ref.c_str(), "rb")) {
            std::fseek(g, 0, SEEK_END);
            rb.resize((size_t)std::ftell(g));
            std::fseek(g, 0, SEEK_SET);
            if (std::fread(rb.data(), 1, rb.size(), g) != rb.size()) rb.clear();
            std::fclose(g);
        }
        if (rb == jpeg) { std::printf("BYTE-IDENTICAL to %s\n", ref.c_str()); return 0; }
        size_t i = 0;
        while (i < rb.size() && i < jpeg.size() && rb[i] == jpeg[i]) ++i;
        std::printf("DIFFERENT from %s (ref %zu bytes, first difference at byte %zu)\n", ref.c_str(), rb.size(), i);
        return 3;
    }
    return 0;
}
