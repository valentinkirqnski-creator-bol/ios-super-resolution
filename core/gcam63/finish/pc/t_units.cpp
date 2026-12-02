// Unit checks of the port's helpers against the reference (gcam63_finish_repro) and IEEE:
//   1. gf_frecpe (32-bit integer port) == reference a_frecpe on ALL 2^32 inputs
//   2. gf_div / gf_sqrt fix-ups with +-2 ulp perturbed hardware results == IEEE correctly rounded
//   3. (float)log2(double) == std::log2(float) on min(W, H) / 2 for every low-res size <= 4096 (fusion level count)
//   4. halide_fast_log / gu_fast_exp / gu_range_coef ports == reference
//   5. streaming JPEG encoder == reference gjpeg (random images, odd sizes)
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "gf63_jpeg.h"
#include "gf63_lib.h"
#include "gf63_tables.h"
#include "gf_common.h"
#include "gf_stages.h"
#include "gjpeg.h"

float t_metal_div(float a, float b);
float t_metal_sqrt(float x);
float t_metal_frecpe(float x);

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float fl(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static bool same(float a, float b) { return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b)); }

int main(int argc, char** argv) {
    const std::string lib = argc > 1 ? argv[1] : "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    int fails = 0;
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    // 1
    {
        std::atomic<long long> bad{0};
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; t++)
            th.emplace_back([&, t]() {
                long long b = 0;
                const uint64_t n = 1ull << 32, lo = n * t / nt, hi = n * (t + 1) / nt;
                for (uint64_t u = lo; u < hi; u++) {
                    const float x = fl((uint32_t)u);
                    if (!same(t_metal_frecpe(x), gf::a_frecpe(x))) b++;
                }
                bad += b;
            });
        for (auto& x : th) x.join();
        std::printf("1 frecpe, all 2^32 inputs: %lld mismatches\n", (long long)bad);
        fails += bad != 0;
    }
    // 2
    {
        std::mt19937_64 rng(7);
        long long bd = 0, bs = 0, n = 0;
        std::uniform_real_distribution<double> ex(-60, 60);
        for (int i = 0; i < 20000000; i++) {
            float a, b;
            switch (i % 4) {
            case 0: a = (float)std::ldexp(1.0 + (rng() >> 11) * 0x1p-53, (int)ex(rng)); b = (float)std::ldexp(1.0 + (rng() >> 11) * 0x1p-53, (int)ex(rng)); break;
            case 1: a = (float)((int64_t)(rng() % 2000001) - 1000000); b = (float)((int64_t)(rng() % 2001) - 1000); break;
            case 2: a = fl((uint32_t)rng()); b = fl((uint32_t)rng()); break;
            default: a = (float)(rng() % 255) * 255.0f; b = (float)(rng() % 70000) + 1.0f; break;
            }
            if (rng() & 1) a = -a;
            if (!same(t_metal_div(a, b), a / b)) bd++;
            float x = i % 3 == 0 ? (float)(rng() % 70000) : (i % 3 == 1 ? std::fabs(fl((uint32_t)rng())) : (float)std::ldexp(1.0 + (rng() >> 11) * 0x1p-53, (int)ex(rng)));
            if (!same(t_metal_sqrt(x), std::sqrt(x))) bs++;
            n++;
        }
        for (int v = 0; v < 65536 * 2; v++) { const float x = (float)v; if (!same(t_metal_sqrt(x), std::sqrt(x))) bs++; }
        std::printf("2 div / sqrt fix-up under +-2 ulp perturbation, %lld random cases: %lld / %lld mismatches\n", n, bd, bs);
        fails += bd != 0 || bs != 0;
    }
    // 3
    {
        int bad = 0;
        // low-res min side up to 4096 (images up to 16384 px); s = 4165, 8330, 16660 are near-ties where MinGW's
        // log2f is 1 ulp off the correctly rounded value that (float)log2(double) gives
        for (int s = 1; s <= 4096; s++) {
            const float a = (float)s * 0.5f;
            if (!same((float)std::log2((double)a), std::log2(a))) bad++;
        }
        std::printf("3 log2 (fusion levels), low-res min side 1..4096: %d mismatches\n", bad);
        fails += bad != 0;
    }
    // 4
    {
        std::mt19937 rng(3);
        int bad = 0;
        for (int i = 0; i < 3000000; i++) {
            const float x = i < 1000000 ? fl(rng()) : (float)std::ldexp((rng() >> 8) * 0x1p-24 + 0.5, (int)(rng() % 40) - 20);
            if (!same(gf63_halide_fast_log(x), gf::halide_fast_log(x))) bad++;
            if (!same(gf63_gu_fast_exp(x), gf::gu_fast_exp(x))) bad++;
            if (std::isfinite(x) && x > 0 && x < 1e6f && !same(gf63_gu_range_coef(x), gf::gu_range_coef(x))) bad++;
        }
        std::printf("4 fast log / exp / range coef ports, 3M inputs: %d mismatches\n", bad);
        fails += bad != 0;
    }
    // 5
    {
        std::string err;
        const Gf63LibConsts* K = gf63_lib_consts(lib, err);
        g63::JpegTables jt;
        if (!K || !g63::load_jpeg_tables(lib, jt, err)) { std::printf("5 jpeg: cannot load tables: %s\n", err.c_str()); return 1; }
        std::mt19937 rng(11);
        const int sizes[][2] = {{1, 1}, {7, 5}, {16, 16}, {17, 33}, {37, 29}, {100, 17}, {333, 250}, {640, 480}, {1023, 769}};
        int bad = 0;
        for (auto& s : sizes)
            for (int q : {95, 50, 20}) {
                const int w = s[0], h = s[1];
                std::vector<uint8_t> img((size_t)w * h * 3);
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        for (int c = 0; c < 3; c++)
                            img[((size_t)y * w + x) * 3 + c] = (uint8_t)((x * (c + 1) + y * 3 + (rng() % 40)) & 255);
                std::vector<uint8_t> a;
                gf63_jpeg_encode(*K, img.data(), w, h, q, a);
                if (a != g63::encode_jpeg(jt, img.data(), w, h, q)) bad++;
            }
        std::printf("5 streaming JPEG vs reference gjpeg, 27 images: %d mismatches\n", bad);
        fails += bad != 0;
    }
    std::printf(fails ? "UNIT CHECKS FAILED\n" : "all unit checks passed\n");
    return fails ? 1 : 0;
}
