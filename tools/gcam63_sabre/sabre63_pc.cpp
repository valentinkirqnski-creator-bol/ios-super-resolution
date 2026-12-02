// sabre63_pc - the app's SABRE 6.3 engine (core/gcam63/sabre) on the PC with the Metal kernels run through the
// msl_shim (ShimDevice): the PC mirror used to prove bit-identity with the reference program sabre63.exe.
// usage: sabre63_pc --burst DIR --mode 1x|full2x --alu sabre63_alu.bin [--lib libgcam_jni.so] [--ref REFDIR]
//                   [--out DIR] [--dng FILE] [--masks] [--band ROWS] [--frames N]
//   --ref REFDIR  compare, while streaming, with the reference's outputs in REFDIR (KEEP_NORM=1 sabre63.exe ... --out
//                 REFDIR): ours_rgb_u16.raw, ours_norm_f16.raw (if present), ours_f<k>_rejection.npy,
//                 ours_f<k>_dilate.npy, ours_copy_mask.npy. Prints per-stage bit-identity; exit code 3 on any difference.
//   --masks       writes the post.py mask PNGs into --out (tag "app").
//   --stress P SIGMA  the app's "Robustness stress test" (GCam's own alignment-corruption hook, cpu/stress.h): SABRE
//                 runs twice with the same corrupted flow, robustness ON (compared with --ref, masks, --dng FILE ->
//                 <stem>_stress_robustON.dng) and OFF (--dng -> <stem>_stress_robustOFF.dng)
//   --flow-dump DIR   writes every alternate frame's flow texture (RGBA16F bits) as DIR/flow_f<k>.u16
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../../core/gcam63/sabre/sabre63_engine.h"
#include "shim_device.h"

namespace {
// payload of a little-endian .npy (header skipped)
bool npy_payload(const std::string &p, std::vector<uint8_t> &out) {
    FILE *f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    unsigned char h[10];
    if (std::fread(h, 1, 10, f) != 10) { std::fclose(f); return false; }
    size_t hl = h[6] == 1 ? (size_t)(h[8] | h[9] << 8) : 0;
    size_t start = 10 + hl;
    if (h[6] != 1) {
        unsigned char x[2];
        std::fread(x, 1, 2, f);
        hl = (size_t)(h[8] | h[9] << 8 | x[0] << 16 | x[1] << 24);
        start = 12 + hl;
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, (long)start, SEEK_SET);
    out.resize((size_t)n - start);
    const bool ok = std::fread(out.data(), 1, out.size(), f) == out.size();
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
    std::string burst, out, mode = "1x", dng, ref, fast;
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    std::string alu;
    bool masks = false;
    sabre63::RobustnessTuning rob;
    std::string dump, flow_dump;
    int band = 256, frames = 8;
    bool stress = false;
    float stress_p = 0.0f, stress_sigma = 0.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--out") out = next();
        else if (a == "--mode") mode = next();
        else if (a == "--lib") lib = next();
        else if (a == "--alu") alu = next();
        else if (a == "--dng") dng = next();
        else if (a == "--ref") ref = next();
        else if (a == "--fast") fast = next();
        else if (a == "--no-robustness") rob.enabled = false;
        else if (a == "--dump") dump = next();
        else if (a == "--set") {   // robustness tuning: name=value (sabre63_engine.h RobustnessTuning)
            const std::string kv = next();
            const size_t e = kv.find('=');
            const std::string k = kv.substr(0, e);
            const float v = (float)std::atof(kv.c_str() + e + 1);
            std::map<std::string, float *> m = {{"mult_rgb", &rob.mult_rgb}, {"mult_green", &rob.mult_green}, {"green_ratio", &rob.green_ratio},
                {"boost", &rob.boost}, {"boost_var", &rob.boost_var}, {"motion_factor", &rob.motion_factor}, {"unb_factor", &rob.unb_factor},
                {"unb_scale", &rob.unb_scale}, {"unb_offset", &rob.unb_offset}, {"dilate_div", &rob.dilate_div}, {"noise_mult", &rob.noise_mult},
                {"wscale_mult", &rob.wscale_mult}};
            if (!m.count(k)) { std::fprintf(stderr, "unknown --set %s\n", k.c_str()); return 2; }
            *m[k] = v;
        }
        else if (a == "--masks") masks = true;
        else if (a == "--stress") { stress_p = (float)std::atof(next().c_str()); stress_sigma = (float)std::atof(next().c_str()); stress = true; }
        else if (a == "--flow-dump") flow_dump = next();
        else if (a == "--band") band = std::atoi(next().c_str());
        else if (a == "--frames") frames = std::atoi(next().c_str());
    }
    if (burst.empty() || alu.empty()) {
        std::fprintf(stderr, "usage: sabre63_pc --burst DIR --mode 1x|full2x --alu sabre63_alu.bin [--ref DIR] [...]\n");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<sabre63::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre63::read_burst_dir(burst, frames, fr, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    sabre63::EngineOptions o;
    o.lib_path = lib;
    o.alu_path = alu;
    o.mode = mode == "full2x" ? sabre63::Mode::Full2x : sabre63::Mode::X1;
    o.max_frames = frames;
    o.dng_path = dng;
    auto stem_of = [](const std::string &f) { const size_t d = f.rfind('.'); return d == std::string::npos ? f : f.substr(0, d); };
    if (stress && !dng.empty()) o.dng_path = stem_of(dng) + "_stress_robustON.dng";
    if (stress) { o.stress_p = stress_p; o.stress_sigma = stress_sigma; o.keep_frames = true; }
    if (!flow_dump.empty())
        o.on_flow = [&](int k, const uint16_t *f, size_t n) {
            if (FILE *ff = std::fopen((flow_dump + "/flow_f" + std::to_string(k) + ".u16").c_str(), "wb")) { std::fwrite(f, 2, n, ff); std::fclose(ff); }
        };
    if (!dng.empty()) o.dng_tags = sabre63::dng_tags_from_source(files[0]);
    o.save_masks = masks && !out.empty();
    o.mask_dir = out;
    o.mask_tag = "app";
    o.band_rows = band;
    o.rob = rob;
    FILE *dump_rgb = dump.empty() ? nullptr : std::fopen((dump + "/ours_rgb_u16.raw").c_str(), "wb");
    std::map<std::string, std::vector<uint8_t>> dmask;
    o.progress = [](const std::string &s, float f) { std::printf("  [%3.0f%%] %s\n", f * 100.0f, s.c_str()); std::fflush(stdout); };
    std::map<std::string, Stat> st;
    FILE *ref_rgb = nullptr, *ref_norm = nullptr;
    int OWc = 0;
    if (!ref.empty()) {
        ref_rgb = std::fopen((ref + "/ours_rgb_u16.raw").c_str(), "rb");
        ref_norm = std::fopen((ref + "/ours_norm_f16.raw").c_str(), "rb");
        if (!ref_rgb) { std::fprintf(stderr, "no %s/ours_rgb_u16.raw\n", ref.c_str()); return 1; }
        o.on_mask = [&](const char *kind, int k, const uint8_t *px, size_t n) {
            const std::string name = std::string(kind) == "copy" ? "ours_copy_mask.npy"
                                   : "ours_f" + std::to_string(k) + (std::string(kind) == "rej" ? "_rejection.npy" : "_dilate.npy");
            std::vector<uint8_t> r;
            Stat &s = st[std::string("mask ") + kind];
            if (!npy_payload(ref + "/" + name, r) || r.size() != n) { std::printf("  missing / size mismatch: %s\n", name.c_str()); s.diff += n; return; }
            for (size_t i = 0; i < n; ++i) s.add(px[i], r[i]);
        };
        o.on_norm = [&](int y0, int rows, const uint16_t *p) {
            if (!ref_norm) return;
            const size_t n = (size_t)rows * (size_t)(OWc ? OWc : 1);
            (void)y0;
            std::vector<uint16_t> r(n * 4);
            if (std::fread(r.data(), 2, r.size(), ref_norm) != r.size()) { st["norm"].diff += r.size(); return; }
            Stat &s = st["norm"];
            for (size_t i = 0; i < r.size(); ++i) s.add(p[i], r[i]);
        };
        o.on_rgb = [&](int y0, int rows, const uint16_t *p) {
            const size_t n = (size_t)rows * (size_t)OWc * 3;
            (void)y0;
            std::vector<uint16_t> r(n);
            if (std::fread(r.data(), 2, n, ref_rgb) != n) { st["rgb"].diff += n; return; }
            Stat &s = st["rgb"];
            for (size_t i = 0; i < n; ++i) s.add(p[i], r[i]);
        };
        OWc = (mode == "full2x" ? 2 : 1) * fr[0].w;
    }
    // --fast DIR: sabre63_fast.exe's SABRE_GPU_DUMP (GCam-identical GPU run): per-frame covariance codes + accumulators
    std::vector<uint8_t> fast_acc;
    long long acc_first = -1;
    if (!fast.empty()) {
        o.on_cov = [&](int k, const uint32_t *c, size_t n) {
            std::vector<uint8_t> r;
            Stat &s2 = st["fast cov"];
            if (!npy_payload(fast + "/fast_cov_f" + std::to_string(k) + ".npy", r) || r.size() != n * 6) { s2.diff += n; return; }
            const uint16_t *q = (const uint16_t *)r.data();
            for (size_t i = 0; i < n; ++i)
                for (int ch = 0; ch < 3; ++ch) s2.add((int)((c[i] >> (10 * ch)) & 1023u), q[i * 3 + ch]);
        };
        o.on_acc = [&](int y0, int rows, const uint16_t *a) {
            if (fast_acc.empty() && !npy_payload(fast + "/fast_acc_f" + std::to_string((int)fr.size() - 1) + ".npy", fast_acc)) return;
            const uint16_t *q = (const uint16_t *)fast_acc.data() + (size_t)y0 * OWc * 6;
            Stat &s2 = st["fast acc"];
            for (size_t i = 0; i < (size_t)rows * OWc * 6; ++i) {
                if (a[i] != q[i] && acc_first < 0) acc_first = (long long)y0 * OWc * 6 + (long long)i;
                s2.add(a[i], q[i]);
            }
        };
        OWc = (mode == "full2x" ? 2 : 1) * fr[0].w;
    }
    if (!dump.empty()) {   // --dump DIR: output u16 + masks (raw bytes) for file-level comparisons
        auto prev_rgb = o.on_rgb;
        o.on_rgb = [&, prev_rgb](int y0, int rows, const uint16_t *p) {
            if (prev_rgb) prev_rgb(y0, rows, p);
            std::fwrite(p, 2, (size_t)rows * fr[0].w * (mode == "full2x" ? 2 : 1) * 3, dump_rgb);
        };
        auto prev_mask = o.on_mask;
        o.on_mask = [&, prev_mask](const char *kind, int k, const uint8_t *px, size_t n) {
            if (prev_mask) prev_mask(kind, k, px, n);
            FILE *f = std::fopen((dump + "/ours_" + kind + std::to_string(k) + ".u8").c_str(), "wb");
            if (f) { std::fwrite(px, 1, n, f); std::fclose(f); }
        };
    }
    sabre63::ShimDevice dev;
    sabre63::EngineResult r;
    const bool ok = sabre63::run_sabre63(fr, o, dev, r);
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", r.why.c_str()); return 1; }
    if (stress) {   // second run: the same corrupted flow (fresh RNG, same p / sigma), robustness OFF, no comparisons
        sabre63::EngineOptions o2;
        o2.lib_path = o.lib_path; o2.alu_path = o.alu_path; o2.mode = o.mode; o2.max_frames = o.max_frames;
        o2.dng_tags = o.dng_tags; o2.band_rows = o.band_rows; o2.rob = o.rob; o2.rob.enabled = false;
        o2.stress_p = stress_p; o2.stress_sigma = stress_sigma;
        if (!dng.empty()) o2.dng_path = stem_of(dng) + "_stress_robustOFF.dng";
        long long flow_mismatch = 0;
        if (!flow_dump.empty())   // the OFF run must see bit-identical flows
            o2.on_flow = [&](int k, const uint16_t *f, size_t n) {
                std::vector<uint16_t> a(n);
                FILE *ff = std::fopen((flow_dump + "/flow_f" + std::to_string(k) + ".u16").c_str(), "rb");
                if (!ff || std::fread(a.data(), 2, n, ff) != n) { flow_mismatch += (long long)n; if (ff) std::fclose(ff); return; }
                std::fclose(ff);
                for (size_t i = 0; i < n; ++i) flow_mismatch += a[i] != f[i];
            };
        sabre63::ShimDevice dev2;
        sabre63::EngineResult r2;
        if (!sabre63::run_sabre63(fr, o2, dev2, r2)) { std::fprintf(stderr, "FAILED (robustness OFF run): %s\n", r2.why.c_str()); return 1; }
        std::printf("stress test p %.9g sigma %.9g: robustness ON and OFF runs done", stress_p, stress_sigma);
        if (!flow_dump.empty()) std::printf("; OFF-run flow textures vs the ON run: %lld values differ", flow_mismatch);
        std::printf("\n");
    }
    const double s =std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("ok: %d frames %dx%d -> %dx%d msl %.7g snr %.7g force_rgb %d tile %d weight_scale %.9g, device peak %.1f MB, %.1f s\n",
                r.frames, r.W, r.H, r.OW, r.OH, r.msl, r.snr, (int)r.force_rgb, r.align_tile, r.weight_scale,
                dev.peak_bytes() / 1048576.0, s);
    std::printf("  GPU self-check (C++ build vs kernels): %lld texel values compared, %lld differing%s%s\n", r.verify_checked,
                r.verify_mismatch, r.verify_first.empty() ? "" : ", first: ", r.verify_first.c_str());
    int rc = r.verify_mismatch ? 4 : 0;
    if (!out.empty())
        if (FILE *m = std::fopen((out + "/ours_meta.txt").c_str(), "w")) {
            std::fprintf(m, "%d %d %d %d %d %.9g\n", r.OW, r.OH, r.W, r.H, r.frames, r.weight_scale);
            std::fclose(m);
        }
    if (acc_first >= 0) std::printf("  first accumulator difference: pixel (%lld, %lld) channel %lld\n", (acc_first / 6) % OWc, (acc_first / 6) / OWc, acc_first % 6);
    for (auto &kv : st) {
        std::printf("  %-10s values %llu  differing %llu  max|d| %d  -> %s\n", kv.first.c_str(), kv.second.n, kv.second.diff,
                    kv.second.maxd, kv.second.diff == 0 && kv.second.n > 0 ? "BIT-IDENTICAL" : "DIFFERENT");
        if (kv.second.diff || !kv.second.n) rc = 3;
    }
    if (dump_rgb) std::fclose(dump_rgb);
    if (ref_rgb) std::fclose(ref_rgb);
    if (ref_norm) std::fclose(ref_norm);
    return rc;
}
