// probe_merge - diagnosis: the merge of one output pixel, frame by frame and tap by tap (C++ build of sb_passes.h),
// next to sabre63_fast.exe's per-frame accumulators (SABRE_GPU_DUMP=<dir>: fast_acc_f<k>.npy, GCam-identical GPU run).
// usage: probe_merge --burst DIR --alu BIN --fast DIR --px X Y [--mode 1x]
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../core/gcam63/sabre/sabre63_engine.h"
#include "shim_device.h"

static bool fast_px(const std::string &path, int OW, int x, int y, uint16_t out[6]) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    unsigned char h[10];
    std::fread(h, 1, 10, f);
    const long start = 10 + (h[8] | h[9] << 8);
    std::fseek(f, start + ((long)y * OW + x) * 12, SEEK_SET);
    const bool ok = std::fread(out, 2, 6, f) == 6;
    std::fclose(f);
    return ok;
}

int main(int argc, char **argv) {
    std::string burst, alu, fast, mode = "1x";
    int px = 0, py = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--burst") burst = argv[++i];
        else if (a == "--alu") alu = argv[++i];
        else if (a == "--fast") fast = argv[++i];
        else if (a == "--mode") mode = argv[++i];
        else if (a == "--px") { px = std::atoi(argv[++i]); py = std::atoi(argv[++i]); }
    }
    std::vector<sabre63::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre63::read_burst_dir(burst, 8, fr, files, &why)) return 1;
    sabre63::EngineOptions o;
    o.lib_path = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    o.alu_path = alu;
    o.mode = mode == "full2x" ? sabre63::Mode::Full2x : sabre63::Mode::X1;
    o.verify_stride = 0;
    o.band_rows = 16;
    o.on_debug = [&](const sabre63::DebugView &v) {
        sb_u32 a6[6] = {0, 0, 0, 0, 0, 0};
        for (int k = 0; k < v.NF; ++k) {
            SbMergeP P = v.mp[(size_t)k];
            P.y0 = py; P.rows = 1;
            const float tcx = v.tox[px], tcy = v.toy[py];
            // tap-level replay (sb_merge_pixel, with prints)
            float fw = 1.0f;
            if (P.frame_w != 0.0f) fw = sb_sample_u8(v.alu, v.dil[(size_t)k], P.GW, P.GH, tcx, tcy);
            float fl0 = 0.0f, fl1 = 0.0f;
            if (!P.is_base) {
                const int fxi = sb_nearest_index(sb_mad(tcx, P.fso[0], P.fso[2]), P.tw);
                const int fyi = sb_nearest_index(sb_mad(tcy, P.fso[1], P.fso[3]), P.th);
                const long long fo = ((long long)fyi * P.tw + fxi) * 4;
                fl0 = sb_h2f(v.flow[(size_t)k][fo]); fl1 = sb_h2f(v.flow[(size_t)k][fo + 1]);
            }
            float su = tcx + fl0, sv = tcy + fl1;
            sb_mirror(su, sv, P.border[0], P.border[1], P.border[2], P.border[3]);
            float cv[3];
            sb_sample_cov(v.alu, v.cov[(size_t)k], P.GW, P.GH, su, sv, cv);
            const float cx = sb_mad(cv[0], P.cov_rg[1], P.cov_rg[0]), cy = sb_mad(cv[1], P.cov_rg[3], P.cov_rg[2]);
            const float cz = sb_mad(cv[2], P.cov_b[1], P.cov_b[0]);
            std::printf("frame %d fw %.9g su %.9g sv %.9g cov %.9g %.9g %.9g\n", k, fw, su, sv, cx, cy, cz);
            const float csx = su * P.ts[0] - 0.5f, csy = sv * P.ts[1] - 0.5f;
            const float rx = sb_rint(csx), ry = sb_rint(csy), subx = rx - csx, suby = ry - csy;
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const float ox = subx + (float)x, oy = suby + (float)y;
                    const float t1 = (ox * ox) * cx, t2 = sb_mad(oy * oy, cy, t1), dist = sb_mad(y == -1 ? ox * (oy * cz) : (ox * oy) * cz, 2.0f, t2);
                    const float w = sb_g_exp2(v.alu, -0.5f * dist) + SB_K_5EM5;
                    const int ppx = (int)rx + x, ppy = (int)ry + y, ind = ((ppy & 1) << 1) + (ppx & 1);
                    std::printf("   tap %2d %2d site %d ox %.9g oy %.9g dist %.9g arg %a w %.9g (%08x)\n", x, y, ind, ox, oy, dist,
                                -0.5f * dist, w, sb_fbits(w));
                }
            sb_merge_pixel(v.alu, P, v.raw[(size_t)k], v.cov[(size_t)k], v.dil[(size_t)k], v.flow[(size_t)k] ? v.flow[(size_t)k] : (const uint16_t *)v.alu,
                           tcx, tcy, a6);
            uint16_t g[6] = {0, 0, 0, 0, 0, 0};
            const bool have = fast_px(fast + "/fast_acc_f" + std::to_string(k) + ".npy", v.OW, px, py, g);
            std::printf("  acc after frame %d: ours", k);
            for (int c = 0; c < 6; ++c) std::printf(" %04x", a6[c]);
            if (have) { std::printf("  GPU"); for (int c = 0; c < 6; ++c) std::printf(" %04x%s", g[c], g[c] != a6[c] ? "*" : ""); }
            std::printf("\n");
        }
        std::exit(0);
    };
    sabre63::ShimDevice dev;
    sabre63::EngineResult r;
    sabre63::run_sabre63(fr, o, dev, r);
    return 0;
}
