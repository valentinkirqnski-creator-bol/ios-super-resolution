// Per-stage bit-identity of the port (PC mirror: CPU device, shared orchestration) against the reference stage
// functions of gcam63_finish_repro/src (+ raisr, gjpeg), run in-process on the same input and parameters:
//   t_stages <merged.npy> <params_dir> [--final W H] [--up2] [--crop x0 y0 x1 y1] [--lib L]
// --up2: synthetic 48 MP input (the merge upsampled 2x in memory, crop / padding / gain-map rates scaled) for the
// app's 2x configuration; --final 2W 2H: RAISR 2x (the app's 1x configuration). Stage outputs are compared by
// 128-bit hashes (the port runs first, then the reference: peak RAM = the larger of the two), the JPEGs bytewise.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gf63_dev.h"
#include "gf63_lib.h"
#include "gf63_params.h"
#include "gf63_pipeline.h"
#include "npy_io.h"
// reference
#include "gf_common.h"
#include "gf_stages.h"
#include "gjpeg.h"
#include "raisr/raisr.h"

namespace gf { void global_curve(int16_t* img, size_t n, const uint16_t* lut); }

namespace {

struct H128 {
    uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
    size_t n = 0;
    void add(const void* p, size_t len) {
        const uint8_t* d = (const uint8_t*)p;
        for (size_t i = 0; i < len; i++) {
            a = (a ^ d[i]) * 0x100000001b3ull;
            b = (b ^ d[i]) * 0x00000100000001b3ull + (b >> 29);
        }
        n += len;
    }
    bool operator==(const H128& o) const { return a == o.a && b == o.b && n == o.n; }
};
H128 hash(const void* p, size_t len) { H128 h; h.add(p, len); return h; }

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: t_stages <merged.npy> <params_dir> [--final W H] [--up2] [--lib L]\n"); return 2; }
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    int fw = -1, fh = -1;
    bool up2 = false;
    int crop[4] = {-1, -1, -1, -1};
    for (int i = 3; i < argc; i++) {
        const std::string o = argv[i];
        if (o == "--lib" && i + 1 < argc) lib = argv[++i];
        else if (o == "--final" && i + 2 < argc) { fw = std::atoi(argv[++i]); fh = std::atoi(argv[++i]); }
        else if (o == "--up2") up2 = true;
        else if (o == "--crop" && i + 4 < argc) for (int k = 0; k < 4; k++) crop[k] = std::atoi(argv[++i]);
    }
    std::string err;
    const Gf63LibConsts* K = gf63_lib_consts(lib, err);
    if (!K) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    Gf63Params P;
    if (!gf63_params_load_dir(argv[2], *K, P, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<uint16_t> merged;
    int mw, mh;
    {
        PcNpy m;
        if (!pc_read_npy(argv[1], m) || m.descr != "<u2") { std::fprintf(stderr, "bad npy\n"); return 1; }
        mh = (int)m.shape[0]; mw = (int)m.shape[1];
        const uint16_t* s = (const uint16_t*)m.data.data();
        if (!up2) {
            merged.assign(s, s + (size_t)mw * mh * 3);
        } else {   // 2x: even pixels copy, odd ones average their neighbours (rounded)
            const int w2 = 2 * mw, h2 = 2 * mh;
            merged.resize((size_t)w2 * h2 * 3);
            auto S = [&](int x, int y, int c) -> int {
                x = std::min(x, mw - 1); y = std::min(y, mh - 1);
                return s[((size_t)y * mw + x) * 3 + c];
            };
            for (int y = 0; y < h2; y++)
                for (int x = 0; x < w2; x++)
                    for (int c = 0; c < 3; c++) {
                        const int x0 = x >> 1, y0 = y >> 1;
                        const int v = (S(x0, y0, c) + S(x0 + (x & 1), y0, c) + S(x0, y0 + (y & 1), c) +
                                       S(x0 + (x & 1), y0 + (y & 1), c) + 2) >> 2;
                        merged[((size_t)y * w2 + x) * 3 + c] = (uint16_t)v;
                    }
            mw = w2; mh = h2;
            P.crop_x0 *= 2; P.crop_y0 *= 2; P.crop_x1 *= 2; P.crop_y1 *= 2;
            const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
            P.yuv_ow = (W + 127) / 128 * 128;
            P.yuv_oh = (H + 15) / 16 * 16;
            P.gm_rate_x = (float)(P.gm_w - 1) / (float)((W >> P.box_log2) - 1);
            P.gm_rate_y = (float)(P.gm_h - 1) / (float)((H >> P.box_log2) - 1);
            P.final_w = P.final_h = 0;
        }
    }
    if (crop[0] >= 0) {   // another FinishRaw crop of the merge (other sizes: no partial GU tile, odd sizes, ...)
        P.crop_x0 = crop[0]; P.crop_y0 = crop[1]; P.crop_x1 = crop[2]; P.crop_y1 = crop[3];
        const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
        P.yuv_ow = (W + 127) / 128 * 128;
        P.yuv_oh = (H + 15) / 16 * 16;
        P.gm_rate_x = (float)(P.gm_w - 1) / (float)((W >> P.box_log2) - 1);
        P.gm_rate_y = (float)(P.gm_h - 1) / (float)((H >> P.box_log2) - 1);
        P.final_w = P.final_h = 0;
    }
    if (fw >= 0) { P.final_w = fw; P.final_h = fh; }
    const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0, PW = P.yuv_ow, PH = P.yuv_oh;
    std::printf("input %dx%d, crop %dx%d, padded %dx%d, final %dx%d\n", mw, mh, W, H, PW, PH, P.final_w, P.final_h);
    {   // the reference functions model GCam's harness input (the rect-A image, crop = whole): hand the port the same
        // (with the rect-B buffer the port's padding reads beyond the crop, as GCam's FinishShot input; README "Crop")
        std::vector<uint16_t> a((size_t)W * H * 3);
        for (int y = 0; y < H; y++)
            std::memcpy(&a[(size_t)y * W * 3], &merged[((size_t)(P.crop_y0 + y) * mw + P.crop_x0) * 3], (size_t)W * 6);
        merged.swap(a);
        mw = W; mh = H;
        P.crop_x0 = P.crop_y0 = 0; P.crop_x1 = W; P.crop_y1 = H;
    }

    // ---------------------------------------------------------------- the port (PC mirror)
    std::map<std::string, H128> mine;
    std::vector<std::string> order;
    std::vector<uint8_t> jpg_mine;
    size_t peak = 0;
    {
        std::unique_ptr<Gf63Dev> dev(gf63_cpu_dev_create());
        Gf63DumpFn dump = [&](const char* name, const void* d, size_t n) { mine[name] = hash(d, n); order.push_back(name); };
        int ow, oh;
        const auto t0 = std::chrono::steady_clock::now();
        if (!gf63_pipeline_run(*dev, merged.data(), mw, mh, P, *K, jpg_mine, &ow, &oh, err, &dump)) {
            std::fprintf(stderr, "port failed: %s\n", err.c_str());
            return 1;
        }
        peak = dev->peak_bytes;
        std::printf("port: %dx%d JPEG %zu bytes, %.0f ms (with stage dumps), peak device buffers %.1f MB\n", ow, oh,
                    jpg_mine.size(), ms_since(t0), peak / 1048576.0);
    }

    // ---------------------------------------------------------------- the reference (gfinish.exe's chain)
    std::map<std::string, H128> ref;
    std::vector<uint8_t> jpg_ref;
    {
        const auto t0 = std::chrono::steady_clock::now();
        gf::Lib L;
        L.load(lib.c_str());
        std::vector<uint16_t> raw((size_t)3 * W * H);
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    raw[((size_t)c * H + y) * W + x] = merged[((size_t)(P.crop_y0 + y) * mw + (P.crop_x0 + x)) * 3 + c];
        std::vector<uint16_t>().swap(merged);
        std::vector<int16_t> yuv((size_t)3 * PW * PH);
        gf::rgb_raw_to_yuv(raw.data(), W, H, P.yuv_black, P.yuv_gains, yuv.data(), PW, PH);
        std::vector<uint16_t>().swap(raw);
        ref["yuv_y"] = hash(yuv.data(), (size_t)PW * PH * 2);
        std::vector<int16_t> yd((size_t)PW * PH);
        gf::luma_denoise(yuv.data(), PW, PH, P.luma_shot, P.luma_read, P.luma_strength, P.luma_revert, yd.data());
        ref["luma_dn"] = hash(yd.data(), yd.size() * 2);
        const int k = P.box_log2, SW = W >> k, SH = H >> k;
        const size_t SN = (size_t)SW * SH;
        std::vector<int16_t> small(3 * SN);
        gf::box_downsample(yd.data(), yuv.data() + (size_t)PW * PH, PW, PH, k, small.data(), SW, SH);
        std::vector<int16_t>().swap(yuv);
        ref["box"] = hash(small.data(), small.size() * 2);
        std::vector<int16_t> cuv(2 * SN), ys(3 * SN);
        gf::chroma_denoise(small.data(), SW, SH, P.chroma_shot, P.chroma_read, P.chroma_strength, cuv.data());
        std::copy(small.begin(), small.begin() + SN, ys.begin());
        std::copy(cuv.begin(), cuv.end(), ys.begin() + SN);
        ref["chroma_dn"] = hash(ys.data(), ys.size() * 2);
        std::vector<int16_t> rgb(3 * SN), rgb2(3 * SN), tm(3 * SN);
        int16_t lo1[3], hi1[3], lo2[3], hi2[3];
        for (int c = 0; c < 3; c++) { lo1[c] = P.cm1_lo[c]; hi1[c] = P.cm1_hi[c]; lo2[c] = P.cm2_lo[c]; hi2[c] = P.cm2_hi[c]; }
        gf::apply_color_matrix(ys.data(), SW, SH, P.cm1, lo1, hi1, rgb.data());
        gf::apply_gain_map_ccm(rgb.data(), SW, SH, P.gainmap.data(), P.gm_w, P.gm_h, P.ccm, P.gm_white, P.gm_rate_x,
                               P.gm_rate_y, P.gm_pgain, rgb2.data());
        ref["ccm"] = hash(rgb2.data(), rgb2.size() * 2);
        gf::fusion_run(rgb2.data(), SW, SH, P.tc.data(), P.wc.data(), P.nexp, P.g2l.data(), P.lcf.data(), P.lcf_w,
                       P.lcf_h, K->fusion_thr, tm.data());
        ref["fusion"] = hash(tm.data(), tm.size() * 2);
        gf::dehaze(tm.data(), SW, SH, P.dehaze_strength, P.dehaze_haze, L);
        std::vector<uint16_t> gc = P.gcurve;
        {
            const size_t n = gc.size();
            gc.resize(65536);
            for (size_t i = n; i < 32768; i++) gc[i] = gc[n - 1];
            for (size_t i = 32768; i < 65536; i++) gc[i] = gc[0];
        }
        gf::global_curve(tm.data(), tm.size(), gc.data());
        std::vector<int16_t> lo(3 * SN), out2(3 * SN);
        gf::apply_lut3d(tm.data(), SW, SH, P.lut3d.data(), lo.data());
        gf::apply_color_matrix(lo.data(), SW, SH, P.cm2, lo2, hi2, out2.data());
        ref["post"] = hash(out2.data(), out2.size() * 2);
        std::vector<uint8_t> fin((size_t)W * H * 3);
        gf::guided_upsample(yd.data(), PW, PH, small.data(), out2.data(), SW, SH, P.gu_factor, P.gu_luma_sigma,
                            P.gu_bil_sigma, P.gu_curves, fin.data(), W, H, L);
        ref["guided"] = hash(fin.data(), fin.size());
        std::vector<int16_t>().swap(yd);
        int OW = W, OH = H;
        if (P.final_w > 0 && (P.final_w != W || P.final_h != H)) {
            if (raisr_init(lib.c_str()) != 0) { std::fprintf(stderr, "raisr_init\n"); return 1; }
            std::vector<uint8_t> up((size_t)P.final_w * P.final_h * 3);
            if (raisr_resample(fin.data(), W, H, up.data(), P.final_w, P.final_h) != 0) { std::fprintf(stderr, "raisr\n"); return 1; }
            fin.swap(up);
            OW = P.final_w; OH = P.final_h;
        }
        ref["final_rgb"] = hash(fin.data(), fin.size());
        g63::JpegTables jt;
        if (!g63::load_jpeg_tables(lib, jt, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        jpg_ref = g63::encode_jpeg(jt, fin.data(), OW, OH, P.jpeg_quality);
        std::printf("reference: %dx%d JPEG %zu bytes, %.0f ms\n", OW, OH, jpg_ref.size(), ms_since(t0));
    }
    int bad = 0;
    for (const std::string& s : order) {
        const bool same = ref.count(s) && ref[s] == mine[s];
        bad += !same;
        std::printf("  %-10s %s\n", s.c_str(), same ? "bit-identical" : "DIFFERENT");
    }
    const bool jsame = jpg_ref == jpg_mine;
    std::printf("  %-10s %s (%zu bytes)\n", "jpeg", jsame ? "BYTE-IDENTICAL" : "DIFFERENT", jpg_mine.size());
    return (bad || !jsame) ? 3 : 0;
}
