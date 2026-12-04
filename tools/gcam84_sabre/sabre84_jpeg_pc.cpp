// sabre84_jpeg_pc - the app's exact JPEG path on the PC: DNG burst -> the SABRE 8.4 engine (Metal kernels through the
// msl_shim) -> sabre84_finish_glue (ShotMeta of the SELECTED base frame) -> the GCam 8.4 finishing port
// (core/gcam84/finish, f84::finish84_to_jpeg) -> JPEG (+ the SABRE DNG), like sabre84_app.cpp (without the JPEG
// provenance segments, which only add APP1 / COM metadata).
// usage: sabre84_jpeg_pc --burst DIR --mode 1x|2x|zoom2x|zoom2x_2xgrid --alu sabre84_alu.bin --jpeg OUT.jpg [--dng OUT.dng]
//                        [--lib F] [--rgb OUT.u16] [--no-select] [--diag] [--raisr] [--prealign] [--set k_detail=V ...]
//                        [--look SAT CONTRAST NR_LUMA NR_CHROMA] [--rgb8 OUT.u8]
//   Every mode is finished at its merge size (1x 4032 x 3024, 2x 8064 x 6048, zoom2x 2016 x 1512, zoom2x_2xgrid
//   4032 x 3024); --raisr (1x / zoom2x only, the app's 12MP RAISR toggle): + ResampleRAISR2020 x2.
//   --look: the app's JPEG look controls (1 1 1 1 = GCam). --rgb8: the final RGB before the JPEG encoder (measurements).
//   --wronski [KD,KN,KST,KSH]: merge = the Wronski kernel regression of 88759c3 (core/gcam84/wronski), shim kernels.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include "../../core/gcam84/sabre/sabre84_finish_glue.h"
#include "shim_device.h"
#include "../gcam84_wronski/wr84_shim_device.h"

int main(int argc, char **argv) {
    std::string burst, mode = "1x", alu, jpg, dng, rgb;
    std::string lib = "C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam84_sabre_run/apk/lib/libgcastartup.so";
    bool select = true, diag = false, raisr = false, prealign = false, night = false;
    float look[4] = {1, 1, 1, 1};
    std::string rgb8;
    sabre84::KernelTuning84 kern;
    bool wronski = false, alg6 = false;
    wr84::Params wprm;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--mode") mode = next();
        else if (a == "--alu") alu = next();
        else if (a == "--jpeg") jpg = next();
        else if (a == "--dng") dng = next();
        else if (a == "--rgb") rgb = next();
        else if (a == "--lib") lib = next();
        else if (a == "--no-select") select = false;
        else if (a == "--diag") diag = true;
        else if (a == "--no-upscale") raisr = false;   // (the default now)
        else if (a == "--night") night = true;          // GCam 8.4 Night Sight finishing (FFCC AWB, night AE)
        else if (a == "--raisr") raisr = true;
        else if (a == "--prealign") prealign = true;
        else if (a == "--wronski") {
            wronski = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                std::sscanf(next().c_str(), "%f,%f,%f,%f", &wprm.k_detail, &wprm.k_denoise, &wprm.k_stretch, &wprm.k_shrink);
        }
        else if (a == "--rgb8") rgb8 = next();
        else if (a == "--alg6") alg6 = true;   // Algorithm 6 robustness (NOT Google's)
        else if (a == "--look") { for (int q = 0; q < 4; ++q) look[q] = (float)std::atof(next().c_str()); }
        else if (a == "--set") {
            const std::string kv = next();
            const size_t e = kv.find('=');
            const std::string k = kv.substr(0, e);
            const float v = (float)std::atof(kv.c_str() + e + 1);
            if (k == "k_detail") kern.k_detail = v;
            else if (k == "k_denoise") kern.k_denoise = v;
            else if (k == "k_stretch") kern.k_stretch = v;
            else if (k == "k_shrink") kern.k_shrink = v;
            else { std::fprintf(stderr, "unknown --set %s\n", k.c_str()); return 2; }
        }
    }
    if (burst.empty() || alu.empty() || jpg.empty()) {
        std::fprintf(stderr, "usage: sabre84_jpeg_pc --burst DIR --mode 1x|2x --alu sabre84_alu.bin --jpeg OUT.jpg [--dng OUT.dng]\n");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<sabre84::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre84::read_burst_dir(burst, 8, fr, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    sabre84::EngineOptions o;
    o.lib_path = lib;
    o.alu_path = alu;
    o.mode = mode == "2x" || mode == "full2x" ? sabre84::Mode::Full2x : mode == "zoom2x" ? sabre84::Mode::Zoom2x
             : mode == "zoom2x_2xgrid" ? sabre84::Mode::Zoom2x2xGrid : sabre84::Mode::X1;
    o.prealign = prealign;
    o.wronski = wronski;
    o.alg6 = alg6;
    o.wronski_prm = wprm;
    o.wronski_device = [](std::string *) { return wr84::make_shim_device(); };
    o.kern = kern;
    o.frame_selection = select;
    o.dng_path = dng;
    o.keep_rgb = true;
    o.keep_base_raw = true;
    sabre84::ShimDevice84 dev;
    sabre84::EngineResult r;
    if (!sabre84::run_sabre84(fr, files, o, dev, r)) { std::fprintf(stderr, "SABRE FAILED: %s\n%s", r.why.c_str(), r.diag.c_str()); return 1; }
    std::vector<sabre84::RawFrame>().swap(fr);
    if (diag) std::printf("%s", r.diag.c_str());
    if (!rgb.empty())
        if (FILE *f = std::fopen(rgb.c_str(), "wb")) { std::fwrite(r.rgb.data(), 2, r.rgb.size(), f); std::fclose(f); }
    const std::vector<sabre84::DngTag> tags = sabre84::dng_tags_from_source(files[(size_t)r.base_index]);
    f84::ShotMeta meta;
    std::vector<uint8_t> jpeg;
    f84::FinishStats st;
    const bool meta_ok = sabre84::fill_finish_meta(r, o.mode, tags, meta, &why, raisr);
    meta.look_saturation = look[0]; meta.look_contrast = look[1]; meta.nr_luma = look[2]; meta.nr_chroma = look[3];
    std::vector<uint8_t> out8;
    bool fin_ok = meta_ok;
    if (fin_ok && !rgb8.empty()) {   // the same finishing, keeping the final RGB (identical JPEG bytes)
        std::string e2;
        f84::NightAwb awb;
        std::string aerr;
        if (night && f84::night84_awb(lib, meta, awb, aerr) && awb.ok)
            fin_ok = f84::night84_to_jpeg(lib, meta, r.rgb.data(), jpeg, e2, &st, nullptr, &awb, &out8);
        else
            fin_ok = f84::finish84_to_jpeg(lib, meta, r.rgb.data(), jpeg, e2, &st, &out8);
        if (!fin_ok) why = e2;
        if (FILE *g = std::fopen(rgb8.c_str(), "wb")) { std::fwrite(out8.data(), 1, out8.size(), g); std::fclose(g); }
    } else if (fin_ok) {
        fin_ok = sabre84::finish_jpeg(r, meta, lib, jpeg, &why, &st, night);
    }
    if (!fin_ok) {
        std::fprintf(stderr, "FINISHING FAILED: %s\n", why.c_str());
        return 1;
    }
    FILE *f = std::fopen(jpg.c_str(), "wb");
    if (!f || std::fwrite(jpeg.data(), 1, jpeg.size(), f) != jpeg.size()) { std::fprintf(stderr, "cannot write %s\n", jpg.c_str()); return 1; }
    std::fclose(f);
    PROCESS_MEMORY_COUNTERS pmc;
    std::memset(&pmc, 0, sizeof pmc);
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("ok: SABRE %dx%d -> %dx%d (base file %d), JPEG %dx%d %zu bytes -> %s; finishing %.0f ms (%s); process peak commit "
                "%.1f MB, device peak %.1f MB, %.1f s\n", r.W, r.H, r.OW, r.OH, r.base_index, st.out_w, st.out_h, jpeg.size(), jpg.c_str(),
                st.ms_total, st.note.c_str(), pmc.PeakPagefileUsage / 1048576.0, r.device_peak / 1048576.0, secs);
    return 0;
}
