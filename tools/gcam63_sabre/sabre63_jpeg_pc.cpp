// sabre63_jpeg_pc - end-to-end PC mirror of the app's JPEG path: DNG burst -> SABRE 6.3 engine (Metal kernels through
// msl_shim) -> GCam 6.3 finishing port (core/gcam63/finish, CPU backend = its Metal kernels through its shim) -> JPEG.
// Also writes the engine's Adobe-layout DNG (--dng) like the app does.
// usage: sabre63_jpeg_pc --burst DIR --mode 1x|full2x --alu sabre63_alu.bin --jpg OUT.jpg [--dng OUT.dng] [--lib ...]
//                        [--rgb OUT.u16]   (the merged u16 RGB the finishing received)
#include <chrono>
#include <cstdio>
#include <string>

#include "../../core/gcam63/sabre/sabre63_finish_glue.h"
#include "shim_device.h"

int main(int argc, char **argv) {
    std::string burst, mode = "1x", alu, jpg, dng, rgbp;
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--mode") mode = next();
        else if (a == "--alu") alu = next();
        else if (a == "--jpg") jpg = next();
        else if (a == "--dng") dng = next();
        else if (a == "--lib") lib = next();
        else if (a == "--rgb") rgbp = next();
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
    o.dng_path = dng;
    o.dng_tags = sabre63::dng_tags_from_source(files[0]);
    o.keep_rgb = true;
    Gcam63FinishMeta meta;   // GCam's AE on frame 0's raw BEFORE the engine frees the frames
    sabre63::prepare_finish_meta(fr[0], o.dng_tags, lib, meta);
    sabre63::ShimDevice dev;
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(fr, o, dev, r)) { std::fprintf(stderr, "SABRE failed: %s\n", r.why.c_str()); return 1; }
    const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SABRE: %dx%d, self-check %lld/%lld differing, %.1f s\n", r.OW, r.OH, r.verify_mismatch, r.verify_checked, t1);
    if (!rgbp.empty())
        if (FILE *f = std::fopen(rgbp.c_str(), "wb")) { std::fwrite(r.rgb.data(), 2, r.rgb.size(), f); std::fclose(f); }
    sabre63::fill_finish_meta(fr[0], o.dng_tags, r, meta);
    std::vector<uint8_t> jpeg;
    Gcam63FinishStats st;
    bool fok;
    if (o.mode == sabre63::Mode::X1) {   // as the app (sabre63_app.cpp): GCam's rect-B merge buffer, crop = rect A
        std::vector<uint16_t> rb;
        int bw = 0, bh = 0, crop[4] = {0, 0, 0, 0};
        fok = sabre63::rect_b_merge(r, rb, bw, bh, crop);
        if (fok) {
            meta.crop_x0 = crop[0]; meta.crop_y0 = crop[1]; meta.crop_x1 = crop[2]; meta.crop_y1 = crop[3];
            fok = gcam63_finish_to_jpeg_ex(rb.data(), bw, bh, meta, lib.c_str(), 2 * r.OW, 2 * r.OH, 1, jpeg, why, &st);
        } else {
            why = "no rect-B merge";
        }
    } else {
        fok = sabre63::finish_jpeg(r, o.mode, meta, lib, 1, jpeg, &why, &st);
    }
    if (!fok) { std::fprintf(stderr, "finishing failed: %s\n", why.c_str()); return 1; }
    FILE *f = std::fopen(jpg.c_str(), "wb");
    if (!f || std::fwrite(jpeg.data(), 1, jpeg.size(), f) != jpeg.size()) { std::fprintf(stderr, "cannot write %s\n", jpg.c_str()); return 1; }
    std::fclose(f);
    const double t2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("finishing: %zu-byte JPEG (%s), port peak %.1f MB, %.1f s total\n", jpeg.size(), st.backend_note.c_str(),
                st.peak_bytes / 1048576.0, t2);
    return 0;
}
