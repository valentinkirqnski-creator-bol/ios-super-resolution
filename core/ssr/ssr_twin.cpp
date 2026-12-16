// ssr_twin.cpp - the SSR merge's device kernels (ssr_kernels.inc) compiled as C++ and run on CPU threads: the PC
// check of the text the phone runs (ssr_metal.mm), and the device on non-Apple builds. Strict IEEE single precision:
// no contraction (pragmas below + -ffp-contract=off in the build), fma only where the kernel text calls ssr_fma.
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include "ssr_engine.h"
#include "../parallel.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hhsr {
namespace ssr {

namespace {

inline uint32_t ssr_fbits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
inline float ssr_bitsf(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

#define SSR_INLINE static inline
#define SSR_CDEV const
#define SSR_PARAM const
#define SSR_DEV
#define SSR_TP float*
#define SSR_U32 uint32_t
#define SSR_U16 uint16_t
#define ssr_floor(v) std::floor((float)(v))
#define ssr_fma(a, b, c) std::fma((float)(a), (float)(b), (float)(c))
#define ssr_sqrt_native(v) std::sqrt((float)(v))
#define SSR_EMIT(...) __VA_ARGS__
#include "ssr_kernels.inc"
#undef SSR_EMIT

class CpuDev : public Dev {
public:
    void* alloc(size_t bytes, std::string* why) override {
        void* p = std::calloc(1, bytes ? bytes : 1);
        if (!p && why) *why = "out of memory";
        return p;
    }
    void release(void* host) override { std::free(host); }
    bool sync(std::string*) override { return true; }
    const char* name() const override { return "CPU"; }
    bool dispatch(Kern k, int w, int h, const SsrP& P, void* const* b, int nb, std::string* why) override {
        static const int need[(int)Kern::Count] = {4, 2, 6, 3, 4, 8};
        if ((int)k < 0 || (int)k >= (int)Kern::Count || nb != need[(int)k]) {
            if (why) *why = "kernel dispatch: wrong buffer count";
            return false;
        }
        auto F = [&](int i) { return static_cast<float*>(b[i]); };
        auto U = [&](int i) { return static_cast<const uint16_t*>(b[i]); };
        const SsrP* p = &P;
        switch (k) {
        case Kern::Guide:
            parallel_rows(h, 0, [&](int y) { for (int x = 0; x < w; ++x) ssr_k_guide(x, y, U(0), F(1), F(2), p, F(3)); });
            break;
        case Kern::Blur:
            parallel_rows(h, 0, [&](int y) { for (int x = 0; x < w; ++x) ssr_k_blur_stats(x, y, F(0), p, F(1)); });
            break;
        case Kern::Reject:
            parallel_rows(h, 0, [&](int y) {
                for (int x = 0; x < w; ++x) ssr_k_reject(x, y, F(0), F(1), F(2), F(3), F(4), p, F(5));
            });
            break;
        case Kern::Dilate:
            parallel_rows(h, 0, [&](int y) { for (int x = 0; x < w; ++x) ssr_k_dilate(x, y, F(0), p, F(1), F(2)); });
            break;
        case Kern::Precision:
            parallel_rows(h, 0, [&](int y) { for (int x = 0; x < w; ++x) ssr_k_precision(x, y, U(0), F(1), F(2), p, F(3)); });
            break;
        case Kern::Fusion:
            parallel_rows(h, 0, [&](int y) {
                for (int x = 0; x < w; ++x) ssr_k_fusion(x, y, U(0), F(1), F(2), F(3), F(4), F(5), p, F(6), F(7));
            });
            break;
        default:
            break;
        }
        return true;
    }
};

}  // namespace

std::unique_ptr<Dev> make_cpu_dev() { return std::unique_ptr<Dev>(new CpuDev()); }

}  // namespace ssr
}  // namespace hhsr
