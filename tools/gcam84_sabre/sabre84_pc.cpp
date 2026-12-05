// sabre84_pc - the app's SABRE 8.4 engine (core/gcam84/sabre) on the PC with the Metal kernels run through the msl_shim
// (ShimDevice84): the PC mirror that proves bit-identity with the reference program sabre84.exe
// (C:/Users/valen/gcam84_repro/sabre/build/sabre84.exe, frame selection ON, real MergeOptions).
// usage: sabre84_pc --burst DIR --mode 1x|2x|zoom2x|zoom2x_2xgrid --alu sabre84_alu.bin [--lib libgcastartup.so] [--ref REFDIR TAG]
//                   [--out DIR] [--masks] [--dng FILE] [--band ROWS] [--frames N] [--no-select] [--no-robustness]
//                   [--set name=value] [--broken-merge Y0] [--diag] [--verify N]
//   --ref REFDIR TAG  compare with sabre84.exe's outputs in REFDIR (sabre84.exe --burst DIR --mode 1x --out REFDIR, tag
//                     = <burst folder>_<mode>): the image while it streams (REFDIR/TAG_sabre84_merged_linear.dng pixel
//                     strips), our DNG's pixels (--dng) and our mask PNGs (--masks --out) file by file against
//                     REFDIR/TAG_sabre84_<mask>.png. Exit code 3 on any difference.
//   --ref-infix X     the reference files are REFDIR/TAG_X_... (default sabre84; gcam84emu = Google's run by gcam84_sabre.exe)
//   --masks           writes the full mask PNG set into --out (tag "app": app_gcam84emu_frame<k>_rejection_weight.png, ...)
//   --masks-app       only the mask the app writes (app_gcam84emu_fraction_of_frames_merged.png)
//   --align-tile T    force the alignment tile size 16 / 32 / 64 (default: GCam's SNR curve)
//   --prealign        global pre-alignment (NOT Google's; core/gcam84/sabre/sabre84_engine.h PrealignModel84)
//   --wronski [KD,KN,KST,KSH]  merge = the Wronski kernel regression of 88759c3 (core/gcam84/wronski; NOT Google's), its
//                     Metal kernels through msl_shim; k_detail, k_denoise, k_stretch, k_shrink (default 0.17,1,3,1)
//   --wronski-resolve with --wronski: GCam's resolve runs on the Wronski merge (Config::gcam84_wronski_resolve; default
//                     off = resolve84_rows_passthrough: output gain / levels / rounding only)
//   --self K          every frame = a copy of DNG file K (the reference-geometry self-merge for the shift metric)
//   --green-npy F     the output's green plane (u16, OH x OW) as .npy (shift metric without a DNG on disk)
//   --set k_detail=V  (also k_denoise, k_stretch, k_shrink) merge-kernel overrides
//   --set name=value  robustness tuning (sabre84_engine.h RobustnessTuning84 field names)
//   --broken-merge Y0 the shim drops the merge of the band starting at output row Y0 (the empty-output guard test)
//   --stress P SIGMA  GCam 8.4's own alignment-corruption debug hook (core/gcam84/sabre/cpu/stress84.h), wired through
//                     EngineOptions::flow_hook exactly as sabre84_app.cpp does (Config::gcam84_stress*); prints the
//                     hook's RNG state at the entry of every frame (= run84.py --stress "STRESS hook entry" lines)
//   --flow-dump DIR   flow_f<k>.npy: the uploaded flow textures (fp16 bits, n/4 x 4 u16)
//   --mask-dump DIR   rej_f<k>.npy, dil_f<k>.npy, accum_f<NF-1>.npy (final), merge_count_u16.npy
//                     (tools: C:/Users/valen/gcam84_repro/sabre/tools/cmp_stress84.py vs Google's hooked run)
#include <chrono>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <psapi.h>

#include "../../core/gcam84/sabre/cpu/stress84.h"
#include "../../core/gcam84/sabre/sabre84_engine.h"
#include "shim_device.h"
#include "../gcam84_wronski/wr84_shim_device.h"

namespace {
// minimal .npy (v1.0) writer
bool save_npy(const std::string &path, const char *descr, const std::vector<size_t> &shape, const void *data, size_t bytes) {
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) h += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    h += "), }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    const bool to_stdout = path == "-";   // "-": binary to stdout, after every text line (no file on disk)
    if (to_stdout) { std::fflush(stdout); _setmode(_fileno(stdout), _O_BINARY); }
    FILE *f = to_stdout ? stdout : std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const unsigned char pre[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hl = (uint16_t)h.size();
    bool ok = std::fwrite(pre, 1, 8, f) == 8 && std::fwrite(&hl, 2, 1, f) == 1 && std::fwrite(h.data(), 1, h.size(), f) == h.size() &&
              std::fwrite(data, 1, bytes, f) == bytes;
    if (to_stdout) return std::fflush(f) == 0 && ok;
    return std::fclose(f) == 0 && ok;
}
// the 3-sample LinearRaw SubIFD of an Adobe-layout DNG (ours or sabre84.exe's): row y at row_off(y)
struct DngPixels {
    FILE *f = nullptr;
    int W = 0, H = 0, strip_rows = 0;
    std::vector<uint32_t> offs;
    bool open(const std::string &p) {
        f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        auto u16 = [&](long o) { unsigned char b[2]; std::fseek(f, o, SEEK_SET); if (std::fread(b, 1, 2, f) != 2) return 0u; return (unsigned)(b[0] | b[1] << 8); };
        auto u32 = [&](long o) { unsigned char b[4]; std::fseek(f, o, SEEK_SET); if (std::fread(b, 1, 4, f) != 4) return 0u; return (unsigned)(b[0] | b[1] << 8 | b[2] << 16 | (unsigned)b[3] << 24); };
        auto find = [&](unsigned ifd, unsigned tag, unsigned &type, unsigned &cnt, unsigned &val_off) {
            const unsigned n = u16((long)ifd);
            for (unsigned i = 0; i < n; ++i) {
                const long e = (long)ifd + 2 + 12 * (long)i;
                if (u16(e) == tag) {
                    type = u16(e + 2); cnt = u32(e + 4);
                    const unsigned sz = (type == 3 ? 2u : 4u) * cnt;
                    val_off = sz <= 4 ? (unsigned)(e + 8) : u32(e + 8);
                    return true;
                }
            }
            return false;
        };
        unsigned t, c, vo;
        const unsigned ifd0 = u32(4);
        if (!find(ifd0, 330, t, c, vo)) return false;
        const unsigned sub = u32((long)vo);
        auto num = [&](unsigned tag, unsigned i) -> unsigned {
            unsigned tt, cc, v;
            if (!find(sub, tag, tt, cc, v) || i >= cc) return 0;
            return tt == 3 ? u16((long)(v + 2 * i)) : u32((long)(v + 4 * i));
        };
        W = (int)num(256, 0); H = (int)num(257, 0); strip_rows = (int)num(278, 0);
        if (!find(sub, 273, t, c, vo)) return false;
        for (unsigned i = 0; i < c; ++i) offs.push_back(t == 3 ? u16((long)(vo + 2 * i)) : u32((long)(vo + 4 * i)));
        return W > 0 && H > 0 && strip_rows > 0;
    }
    bool rows(int y0, int n, std::vector<uint16_t> &out) {
        out.resize((size_t)n * W * 3);
        for (int y = y0; y < y0 + n; ++y) {
            const size_t s = (size_t)(y / strip_rows);
            if (s >= offs.size()) return false;
            const long long off = (long long)offs[s] + (long long)(y % strip_rows) * W * 6;
            _fseeki64(f, off, SEEK_SET);
            if (std::fread(&out[(size_t)(y - y0) * W * 3], 2, (size_t)W * 3, f) != (size_t)W * 3) return false;
        }
        return true;
    }
    ~DngPixels() { if (f) std::fclose(f); }
};
bool read_file(const std::string &p, std::vector<uint8_t> &b) {
    FILE *f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    b.resize(n > 0 ? (size_t)n : 0);
    const bool ok = std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    return ok;
}
struct Stat {
    unsigned long long n = 0, diff = 0;
    int maxd = 0;
    void add(int a, int b) { ++n; if (a != b) { ++diff; maxd = std::max(maxd, std::abs(a - b)); } }
};
}  // namespace

int main(int argc, char **argv) {
    std::string burst, out, mode = "1x", dng, ref, ref_tag, ref_infix = "sabre84";
    std::string lib = "C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam84_sabre_run/apk/lib/libgcastartup.so";
    std::string alu;
    bool masks = false, masks_app = false, select = true, diag = false, prealign = false;
    bool align88 = false, align88_grid = false, unblocker_off = false, alg6 = false;
    bool wronski = false, wronski_resolve = false;
    wr84::Params wprm;
    int self_k = -1, align_tile = 0, hash_w = 0;
    bool pre_affine = true;
    double pre_cap = 2.0;
    bool pre_resid_prior = false;
    std::string green_npy;
    sabre84::KernelTuning84 kern;
    sabre84::RobustnessTuning84 rob;
    int band = 256, frames = 8, broken = -1, verify = 4099;
    bool stress = false;
    float stress_p = 0.2f, stress_s = 1.0f;
    std::string flow_dump, mask_dump;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--out") out = next();
        else if (a == "--mode") mode = next();
        else if (a == "--lib") lib = next();
        else if (a == "--alu") alu = next();
        else if (a == "--dng") dng = next();
        else if (a == "--ref") { ref = next(); ref_tag = next(); }
        else if (a == "--ref-infix") ref_infix = next();   // gcam84emu: Google's outputs (gcam84_sabre.exe), default sabre84
        else if (a == "--masks") masks = true;
        else if (a == "--masks-app") { masks = true; masks_app = true; }
        else if (a == "--prealign") prealign = true;
        else if (a == "--align88") align88 = true;
        else if (a == "--align88-grid") align88_grid = true;   // 88759c3's tile field 1:1 (rob84s geometry; NOT Google's)
        else if (a == "--no-unblocker") unblocker_off = true;
        else if (a == "--alg6") alg6 = true;   // Algorithm 6 robustness (NOT Google's)
        else if (a == "--wronski") {
            wronski = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                std::sscanf(next().c_str(), "%f,%f,%f,%f", &wprm.k_detail, &wprm.k_denoise, &wprm.k_stretch, &wprm.k_shrink);
        }
        else if (a == "--wronski-resolve") wronski_resolve = true;
        else if (a == "--prealign-affine") { prealign = true; pre_affine = true; }
        else if (a == "--prealign-sim") { prealign = true; pre_affine = false; }
        else if (a == "--prealign-cap") pre_cap = std::atof(next().c_str());
        else if (a == "--prealign-resid-prior") { prealign = true; pre_resid_prior = true; }
        else if (a == "--align-tile") align_tile = std::atoi(next().c_str());
        else if (a == "--self") self_k = std::atoi(next().c_str());
        else if (a == "--green-npy") green_npy = next();
        else if (a == "--no-select") select = false;
        else if (a == "--no-robustness") rob.enabled = false;
        else if (a == "--diag") diag = true;
        else if (a == "--band") band = std::atoi(next().c_str());
        else if (a == "--frames") frames = std::atoi(next().c_str());
        else if (a == "--broken-merge") broken = std::atoi(next().c_str());
        else if (a == "--verify") verify = std::atoi(next().c_str());
        else if (a == "--stress") { stress = true; stress_p = (float)std::atof(next().c_str()); stress_s = (float)std::atof(next().c_str()); }
        else if (a == "--flow-dump") flow_dump = next();
        else if (a == "--mask-dump") mask_dump = next();
        else if (a == "--set") {
            const std::string kv = next();
            const size_t e = kv.find('=');
            const std::string k = kv.substr(0, e);
            const float v = (float)std::atof(kv.c_str() + e + 1);
            std::map<std::string, float *> m = {{"mult_rgb", &rob.mult_rgb}, {"mult_green", &rob.mult_green}, {"boost", &rob.boost},
                {"boost_var", &rob.boost_var}, {"motion_factor", &rob.motion_factor}, {"unb_factor", &rob.unb_factor},
                {"unb_scale", &rob.unb_scale}, {"unb_offset", &rob.unb_offset}, {"fvs_green", &rob.fvs_green}, {"fvs_rgb", &rob.fvs_rgb},
                {"green_ratio", &rob.green_ratio}, {"dilate_bias", &rob.dilate_bias}, {"dilate_div", &rob.dilate_div},
                {"noise_mult", &rob.noise_mult}, {"wscale_mult", &rob.wscale_mult},
                {"k_detail", &kern.k_detail}, {"k_denoise", &kern.k_denoise}, {"k_stretch", &kern.k_stretch}, {"k_shrink", &kern.k_shrink}};
            if (!m.count(k)) { std::fprintf(stderr, "unknown --set %s\n", k.c_str()); return 2; }
            *m[k] = v;
        }
    }
    if (burst.empty() || alu.empty()) {
        std::fprintf(stderr, "usage: sabre84_pc --burst DIR --mode 1x|2x --alu sabre84_alu.bin [--ref DIR TAG] [...]\n");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<sabre84::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre84::read_burst_dir(burst, frames, fr, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    if (self_k >= 0 && self_k < (int)fr.size())   // self-merge: the base frame copied into every slot (same metadata)
        for (size_t k = 0; k < fr.size(); ++k) if ((int)k != self_k) fr[k] = fr[(size_t)self_k];
    sabre84::EngineOptions o;
    o.lib_path = lib;
    o.alu_path = alu;
    o.mode = mode == "2x" || mode == "full2x" ? sabre84::Mode::Full2x : mode == "zoom2x" ? sabre84::Mode::Zoom2x
             : mode == "zoom2x_2xgrid" ? sabre84::Mode::Zoom2x2xGrid : sabre84::Mode::X1;
    o.prealign = prealign;
    o.align88_grid = align88_grid;
    o.align88 = align88 || align88_grid;
    o.unblocker_off = unblocker_off;
    o.alg6 = alg6;
    o.wronski = wronski;
    o.wronski_resolve = wronski_resolve;
    o.wronski_prm = wprm;
    o.wronski_device = [](std::string *) { return wr84::make_shim_device(); };
    o.align_tile = align_tile;
    o.prealign_affine = pre_affine;
    o.prealign_thr_cap = pre_cap;
    o.prealign_keep_prior = !pre_resid_prior;
    o.kern = kern;
    o.masks_accum_only = masks_app;
    o.max_frames = frames;
    o.frame_selection = select;
    o.dng_path = dng;
    o.save_masks = masks && !out.empty();
    o.mask_dir = out;
    o.mask_tag = "app";
    o.band_rows = band;
    o.rob = rob;
    o.verify_stride = verify;
    o.progress = [](const std::string &s, float f) { std::printf("  [%3.0f%%] %s\n", f * 100.0f, s.c_str()); std::fflush(stdout); };
    // stress test: the app's wiring (sabre84_app.cpp: o.flow_hook = make_stress84_hook(p, sigma), fresh per run) with the
    // hook object kept here so its per-frame RNG entry states can be printed
    std::shared_ptr<gcam84::Stress84Hook> hook;
    if (stress && gcam84::stress84_enabled(stress_p, stress_s)) {
        hook = std::make_shared<gcam84::Stress84Hook>(stress_p, stress_s);
        o.flow_hook = [hook](int k, gcam84::Flow &f) { (*hook)(k, f); };
        std::printf("stress test: GCam's alignment-corruption hook, p %.9g sigma %.9g\n", stress_p, stress_s);
    }
    if (!flow_dump.empty())
        o.on_flow = [&](int k, const uint16_t *px, size_t n) {
            save_npy(flow_dump + "/flow_f" + std::to_string(k) + ".npy", "<u2", {n / 4, 4}, px, n * 2);
        };
    if (!mask_dump.empty())
        o.on_mask = [&](const char *kind, int k, const uint8_t *px, int w, int h) {
            const std::string kd = kind;
            if (kd == "count")
                save_npy(mask_dump + "/merge_count_u16.npy", "<u2", {(size_t)h, (size_t)w / 2}, px, (size_t)w * h);
            else
                save_npy(mask_dump + "/" + kd + "_f" + std::to_string(k) + ".npy", "|u1", {(size_t)h, (size_t)w}, px, (size_t)w * h);
        };
    std::map<std::string, Stat> st;
    DngPixels refdng;
    if (!ref.empty()) {
        const std::string p = ref + "/" + ref_tag + "_" + ref_infix + "_merged_linear.dng";
        if (!refdng.open(p)) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); return 1; }
        o.on_rgb = [&](int y0, int rows, const uint16_t *px) {
            std::vector<uint16_t> r;
            Stat &s = st["image (rect A u16)"];
            const int vw = sabre84::mode_is_zoom(o.mode) ? (int)std::nearbyint((double)fr[0].w / 2.0 / 4.0) * 4 : fr[0].w;
            if (refdng.W != sabre84::mode_out_scale(o.mode) * vw || !refdng.rows(y0, rows, r)) {
                s.diff += (unsigned long long)rows * refdng.W * 3;
                return;
            }
            for (size_t i = 0; i < r.size(); ++i) s.add(px[i], r[i]);
        };
    }
    std::vector<uint16_t> green;
    int green_w = 0;
    if (!green_npy.empty()) {
        auto prev = o.on_rgb;
        o.on_debug = [&](const sabre84::DebugView84 &v) { green_w = v.OW; };   // called before the merge
        o.on_rgb = [&, prev](int y0, int rows, const uint16_t *px) {
            if (prev) prev(y0, rows, px);
            (void)y0;
            for (size_t i = 0; i < (size_t)rows * (size_t)green_w; ++i) green.push_back(px[3 * i + 1]);
        };
    }
    // FNV-1a 64 of the image (output order) and of the masks (per frame rejection + dilated, accumulated, merge-count)
    // = sabre84.exe --hash-only (no outputs on disk needed for the bit-identity check)
    unsigned long long h_img = 1469598103934665603ULL, h_msk = 1469598103934665603ULL;
    auto fnv = [](unsigned long long h, const void *p, size_t n) {
        const unsigned char *b = (const unsigned char *)p;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        return h;
    };
    {
        auto prev_rgb = o.on_rgb;
        o.on_rgb = [&, prev_rgb](int y0, int rows, const uint16_t *px) {
            if (prev_rgb) prev_rgb(y0, rows, px);
            h_img = fnv(h_img, px, (size_t)rows * (size_t)(green_w > 0 ? green_w : hash_w) * 6);
        };
        auto prev_dbg = o.on_debug;
        o.on_debug = [&, prev_dbg](const sabre84::DebugView84 &v) { hash_w = v.OW; if (prev_dbg) prev_dbg(v); };
        auto prev_mask = o.on_mask;
        o.on_mask = [&, prev_mask](const char *kind, int k, const uint8_t *px, int w, int h) {
            if (prev_mask) prev_mask(kind, k, px, w, h);
            h_msk = fnv(h_msk, px, (size_t)w * (size_t)h);   // "count": w is in bytes already (2 x MCW)
        };
    }
    sabre84::ShimDevice84 dev;
    dev.broken_band_y0 = broken;
    sabre84::EngineResult r;
    const bool ok = sabre84::run_sabre84(fr, files, o, dev, r);
    PROCESS_MEMORY_COUNTERS pmc;
    std::memset(&pmc, 0, sizeof pmc);
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    if (diag || !ok) std::printf("---- diagnostics\n%s----\n", r.diag.c_str());
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", r.why.c_str()); return 1; }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("ok: %d frames %dx%d -> %dx%d, base file %d, msl %.9g snr %.9g align tile %d merge tile %d weight_scale %.9g "
                "levels %d/%d, %.1f s\n", r.frames, r.W, r.H, r.OW, r.OH, r.base_index, r.msl, r.snr, r.align_tile, r.merge_tile,
                r.weight_scale, r.black, r.white, secs);
    std::printf("  merge order:");
    for (int i : r.frame_order) std::printf(" %d", i);
    std::printf("\n  memory: device buffers peak %.1f MB (ALU blob %.1f MB inflated from a %.2f MB file); process peak commit %.1f MB, "
                "peak working set %.1f MB\n", r.device_peak / 1048576.0, r.alu_bytes / 1048576.0, r.alu_file_bytes / 1048576.0,
                pmc.PeakPagefileUsage / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0);
    std::printf("  GPU self-check (C++ build vs kernels): %lld texel values compared, %lld differing%s%s\n", r.verify_checked,
                r.verify_mismatch, r.verify_first.empty() ? "" : ", first: ", r.verify_first.c_str());
    if (r.wronski)
        std::printf("  merge: Wronski (88759c3) on %s, SNR %.4g D_th %.6g D_tr %.6g; self-check %lld of %lld differing; pixels with a "
                    "zero channel weight %lld\n", r.wronski_device.c_str(), (double)r.wronski_d.snr, (double)r.wronski_d.D_th,
                    (double)r.wronski_d.D_tr, r.wronski_mismatch, r.wronski_checked, r.wronski_den0);
    if (hook) {
        std::printf("  stress hook RNG state at frame entry:");
        for (int k = 1; k < r.frames; ++k) {
            gcam84::Stress84Rng s;
            if (hook->entry_state(k, s)) std::printf(" f%d %llu%s", k, (unsigned long long)s.x, s.hot ? "(cached)" : "");
        }
        std::printf("\n");
    }
    int rc = r.verify_mismatch ? 4 : 0;
    std::printf("HASH image %016llx masks %016llx (%dx%d, base file %d)\n", h_img, h_msk, r.OW, r.OH, r.base_index);
    std::printf("  mode %s; mean fraction of frames merged %.4f; merge kernel k_detail %.6g k_denoise %.6g k_stretch %.6g k_shrink %.6g "
                "(GCam %.6g %.6g %.6g %.6g)\n", sabre84::mode_name84(o.mode), r.accum_mean_fraction, r.k_used[0], r.k_used[1],
                r.k_used[2], r.k_used[3], r.k_gcam[0], r.k_gcam[1], r.k_gcam[2], r.k_gcam[3]);
    for (size_t k = 1; k < r.prealign.size(); ++k) {
        const sabre84::PrealignModel84 &m = r.prealign[k];
        std::printf("  prealign f%zu: %s rot %.4f deg scale %.6f t (%.3f, %.3f) inliers %d/%d rms %.3f px\n", k, m.on ? "on" : "OFF",
                    m.rot_deg, m.scale, m.tx, m.ty, m.inliers, m.tiles, m.rms);
    }
    if (!ref.empty() && !dng.empty()) {   // our DNG's pixels vs the reference DNG's
        DngPixels a, b;
        Stat &s = st["DNG pixels"];
        if (!a.open(dng) || !b.open(ref + "/" + ref_tag + "_" + ref_infix + "_merged_linear.dng") || a.W != b.W || a.H != b.H) s.diff = 1;
        else {
            std::vector<uint16_t> ra, rb;
            for (int y = 0; y < a.H; y += 64) {
                const int n = std::min(64, a.H - y);
                if (!a.rows(y, n, ra) || !b.rows(y, n, rb)) { s.diff += 1; break; }
                for (size_t i = 0; i < ra.size(); ++i) s.add(ra[i], rb[i]);
            }
        }
    }
    if (!ref.empty() && masks && !out.empty()) {   // mask PNG files, byte for byte
        int n = 0, same = 0;
        for (const std::string &f : r.mask_files) {
            const size_t p = f.find("_gcam84emu_");
            const std::string suffix = f.substr(p + 11);
            std::vector<uint8_t> a, b;
            const std::string rf = ref + "/" + ref_tag + "_" + ref_infix + "_" + suffix;
            ++n;
            if (read_file(f, a) && read_file(rf, b) && a == b) ++same;
            else std::printf("  mask PNG DIFFERENT: %s\n", suffix.c_str());
        }
        std::printf("  mask PNGs: %d/%d byte-identical to sabre84.exe's\n", same, n);
        if (same != n || n == 0) rc = 3;
    }
    for (auto &kv : st) {
        std::printf("  %-20s values %llu  differing %llu  max|d| %d  -> %s\n", kv.first.c_str(), kv.second.n, kv.second.diff,
                    kv.second.maxd, kv.second.diff == 0 && kv.second.n > 0 ? "BIT-IDENTICAL" : "DIFFERENT");
        if (kv.second.diff || !kv.second.n) rc = 3;
    }
    if (!green_npy.empty() && green_w > 0)   // last: "-" streams it to stdout after every text line
        save_npy(green_npy, "<u2", {green.size() / (size_t)green_w, (size_t)green_w}, green.data(), green.size() * 2);
    return rc;
}
