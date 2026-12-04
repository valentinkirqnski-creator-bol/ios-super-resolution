// test_rob84_exact.cpp - proves the 88759c3 port of the GCam 8.4 robustness (core/gcam84/rob88) bit-exact: the SAME
// raw frames (read through the app's own loader, core/raw_io.cpp, with the 8.4 toggle on) and the SAME flow textures
// (8.4's own alignment, dumped by the reference sabre84.exe --dump) through rob88::Burst84, compared texel by texel
// with sabre84's rejection, dilated and accumulated masks of every comparison frame.
//
//   sabre84.exe --burst B --mode 1x --no-select --hash-only --lib LIB --dump D      (SABRE84_DUMP_LIGHT=1 is enough)
//   test_rob84_exact --burst B --dump D --lib LIB --alu Resources/gcam84/sabre84_alu.bin [--frames 8]
//
// --no-select: frame 0 = file 0 and the file order (88759c3's own reference / order on such a burst).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "gcam84/rob88/rob84_88.h"
#include "raw_io.h"
#include "types.h"

namespace fs = std::filesystem;

static bool load_npy(const std::string &path, std::vector<uint8_t> &data, std::vector<size_t> &shape) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> b;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    b.resize((size_t)n);
    const bool ok = std::fread(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!ok || n < 12 || std::memcmp(b.data(), "\x93NUMPY", 6) != 0) return false;
    size_t hl, off;
    if (b[6] == 1) { hl = b[8] | (b[9] << 8); off = 10; }
    else { hl = (size_t)b[8] | (size_t)b[9] << 8 | (size_t)b[10] << 16 | (size_t)b[11] << 24; off = 12; }
    const std::string hdr((const char *)b.data() + off, hl);
    shape.clear();
    const size_t p = hdr.find("'shape': (");
    if (p == std::string::npos) return false;
    for (size_t q = p + 10; q < hdr.size() && hdr[q] != ')';) {
        if (hdr[q] >= '0' && hdr[q] <= '9') {
            size_t v = 0;
            while (q < hdr.size() && hdr[q] >= '0' && hdr[q] <= '9') v = v * 10 + (size_t)(hdr[q++] - '0');
            shape.push_back(v);
        } else {
            ++q;
        }
    }
    data.assign(b.begin() + (long)(off + hl), b.end());
    return true;
}

int main(int argc, char **argv) {
    std::string burst, dump, lib, alu;
    int nframes = 8;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--burst") burst = next();
        else if (a == "--dump") dump = next();
        else if (a == "--lib") lib = next();
        else if (a == "--alu") alu = next();
        else if (a == "--frames") nframes = std::atoi(next().c_str());
    }
    if (burst.empty() || dump.empty() || lib.empty() || alu.empty()) {
        std::fprintf(stderr, "usage: test_rob84_exact --burst DIR --dump DIR --lib libgcastartup.so --alu sabre84_alu.bin [--frames N]\n");
        return 1;
    }
    std::vector<std::string> paths;
    for (auto &e : fs::directory_iterator(burst)) {
        const std::string x = e.path().extension().string();
        if (x == ".dng" || x == ".DNG") paths.push_back(e.path().string());
    }
    std::sort(paths.begin(), paths.end());
    if ((int)paths.size() > nframes) paths.resize((size_t)nframes);
    const int N = (int)paths.size();
    hhsr::Config cfg;
    cfg.robustness_gcam_enabled = true;
    cfg.gcam84_lib_path = lib;
    cfg.gcam84_alu_path = alu;
    std::vector<hhsr::Image> fr((size_t)N);
    for (int k = 0; k < N; ++k) {
        fr[(size_t)k] = hhsr::load_raw_frame(paths[(size_t)k], cfg, k == 0, 0, 0);
        if (!fr[(size_t)k].dn84) { std::fprintf(stderr, "no raw samples from %s\n", paths[(size_t)k].c_str()); return 2; }
        const hhsr::RawDN84 &d = *fr[(size_t)k].dn84;
        std::printf("frame %d: %dx%d black %.0f %.0f %.0f %.0f white %d exp %.6g s iso %d neutral %.6g %.6g %.6g noise %.6g %.6g\n", k,
                    d.w, d.h, d.black[0], d.black[1], d.black[2], d.black[3], d.white, d.exp_s, d.iso, d.neutral[0], d.neutral[1],
                    d.neutral[2], d.noise_s, d.noise_o);
    }
    std::string why;
    auto B = rob88::begin_burst(*fr[0].dn84, N, cfg, &why);
    if (!B) { std::fprintf(stderr, "begin_burst: %s\n", why.c_str()); return 3; }
    std::printf("view %dx%d guide %dx%d quarter %dx%d flow texture %dx%d on %s\n", B->W, B->H, B->GW, B->GH, B->QW, B->QH, B->tw,
                B->th, B->device_name.c_str());
    long long total = 0, bad = 0;
    for (int k = 1; k < N; ++k) {
        std::vector<uint8_t> fb;
        std::vector<size_t> sh;
        if (!load_npy(dump + "/flow_f" + std::to_string(k) + ".npy", fb, sh) || sh.size() != 3 || (int)sh[0] != B->th ||
            (int)sh[1] != B->tw || sh[2] != 4) {
            std::fprintf(stderr, "flow_f%d.npy missing or wrong size\n", k);
            return 4;
        }
        std::vector<uint16_t> tex(fb.size() / 2);
        std::memcpy(tex.data(), fb.data(), tex.size() * 2);
        int jx, jy;
        B->gcam_jitter(k, jx, jy);
        if (!B->frame(*fr[(size_t)k].dn84, tex, jx, jy, &why)) { std::fprintf(stderr, "frame %d: %s\n", k, why.c_str()); return 5; }
        struct T { const char *name; const uint8_t *ours; int w, h; } ts[3] = {
            {"rej", B->rej(), B->GW, B->GH}, {"dil", B->dil(), B->QW, B->QH}, {"accum", B->accum(), B->QW, B->QH}};
        std::printf("frame %d (jitter %d,%d):", k, jx, jy);
        for (const T &t : ts) {
            std::vector<uint8_t> ref;
            if (!load_npy(dump + "/" + t.name + "_f" + std::to_string(k) + ".npy", ref, sh) || sh.size() != 2 || (int)sh[0] != t.h ||
                (int)sh[1] != t.w) {
                std::fprintf(stderr, " %s_f%d.npy missing or wrong size\n", t.name, k);
                return 6;
            }
            long long diff = 0, first = -1;
            for (size_t i = 0; i < ref.size(); ++i)
                if (ref[i] != t.ours[i]) { if (first < 0) first = (long long)i; ++diff; }
            total += (long long)ref.size();
            bad += diff;
            std::printf("  %s %zu texels, %lld differ%s", t.name, ref.size(), diff, diff ? "" : " (identical)");
            if (first >= 0) std::printf(" first at %lld: ours %d ref %d", first, t.ours[first], ref[(size_t)first]);
        }
        std::printf("\n");
    }
    double mean = 0.0;
    (void)B->fraction_u8(&mean);
    std::printf("%s\n", B->diag().c_str());
    std::printf("RESULT: %lld of %lld mask texels differ -> %s\n", bad, total, bad ? "DIFFERENT" : "BIT-IDENTICAL");
    return bad ? 7 : 0;
}
