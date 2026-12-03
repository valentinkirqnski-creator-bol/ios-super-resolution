// CPU device of the finishing port: compiles gf63_kernels.metal as C++ (msl_shim/gf63_msl_shim.h) and runs its
// kernels on threads, in dispatch order. This is the PC mirror (core/gcam63/finish/pc) and the app's fallback when
// Metal is unavailable. Build with -ffp-contract=off (and a real fused fma: -mfma on x86, native on arm64).
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

#include "gf63_dev.h"

// the kernels: Metal source compiled as C++
#include "msl_shim/gf63_msl_shim.h"
#define __METAL_VERSION__ 230
#include "gf63_kernels.metal"
#undef __METAL_VERSION__
#undef kernel
#undef device
#undef constant
#undef thread

namespace {

template <class F>
void grid(int gw, int gh, const F& f) {
    if (gw <= 0 || gh <= 0) return;
    auto rows = [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < gw; ++x) {
                uint2 g;
                g.x = (uint)x;
                g.y = (uint)y;
                f(g);
            }
    };
#if defined(__APPLE__)
    const int chunks = std::min(gh, 64);
    dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const int y0 = (int)((int64_t)gh * (int64_t)c / chunks), y1 = (int)((int64_t)gh * (int64_t)(c + 1) / chunks);
      rows(y0, y1);
    });
#else
    unsigned nt = std::thread::hardware_concurrency();
    if (nt == 0) nt = 4;
    nt = std::min<unsigned>(nt, (unsigned)gh);
    if (nt <= 1 || (int64_t)gw * gh < 4096) { rows(0, gh); return; }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) {
        const int y0 = (int)((int64_t)gh * t / nt), y1 = (int)((int64_t)gh * (t + 1) / nt);
        pool.emplace_back([&rows, y0, y1]() { rows(y0, y1); });
    }
    for (auto& th : pool) th.join();
#endif
}

class Gf63CpuDev : public Gf63Dev {
public:
    explicit Gf63CpuDev(bool poison) : poison_(poison) {}
    int alloc(size_t bytes) override {
        Buf b;
        b.bytes = std::max<size_t>(bytes, 16);
        b.p = (uint8_t*)std::malloc(b.bytes);
        if (!b.p) return 0;
        if (poison_) std::memset(b.p, 0x5a, b.bytes);   // uninitialised device memory: catch reads before writes
        const int id = next_++;
        bufs_[id] = b;
        count_alloc(b.bytes);
        return id;
    }
    void release(int id) override { pending_.push_back(id); }   // freed at sync(), as the Metal device does
    void* ptr(int id) override {
        auto it = bufs_.find(id);
        return it == bufs_.end() ? nullptr : it->second.p;
    }
    bool sync(std::string&) override {
        for (int id : pending_) {
            auto it = bufs_.find(id);
            if (it == bufs_.end()) continue;
            count_free(it->second.bytes);
            std::free(it->second.p);
            bufs_.erase(it);
        }
        pending_.clear();
        return true;
    }
    ~Gf63CpuDev() override {
        for (auto& kv : bufs_) std::free(kv.second.p);
    }
    std::string info() override {
        return "CPU (the Metal kernels compiled as C++, " + std::to_string(std::thread::hardware_concurrency()) + " hardware threads)";
    }
    void dispatch(Gf63Kernel k, const void* params, size_t, int gw, int gh, const Gf63Bind* b, int nb) override {
        void* a[12] = {nullptr};
        for (int i = 0; i < nb && i < 12; i++) a[i] = (uint8_t*)ptr(b[i].buf) + b[i].offset;
#define PRM(T) const T& p = *(const T*)params
#define A(i, T) ((T*)a[i])
        switch (k) {
        case GF_K_YUV_Y: { PRM(GfYuvP); grid(gw, gh, [&](uint2 g) { gf_k_yuv_y(p, A(0, const ushort), A(1, short), g); }); break; }
        case GF_K_BOX_UV: { PRM(GfYuvP); grid(gw, gh, [&](uint2 g) { gf_k_box_uv(p, A(0, const ushort), A(1, short), g); }); break; }
        case GF_K_BOX_PLANE: { PRM(GfBoxP); grid(gw, gh, [&](uint2 g) { gf_k_box_plane(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_BLF: { PRM(GfBlfP); grid(gw, gh, [&](uint2 g) { gf_k_blf(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_DOWN2: { PRM(GfDownP); grid(gw, gh, [&](uint2 g) { gf_k_down2(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_ADDUP: { PRM(GfAddUpP); grid(gw, gh, [&](uint2 g) { gf_k_addup(p, A(0, const short), A(1, const short), A(2, const short), A(3, short), g); }); break; }
        case GF_K_CBLF: { PRM(GfCBlfP); grid(gw, gh, [&](uint2 g) { gf_k_cblf(p, A(0, const short), A(1, const short), A(2, const short), A(3, short), A(4, short), g); }); break; }
        case GF_K_CMGM: { PRM(GfCmGmP); grid(gw, gh, [&](uint2 g) { gf_k_cmgm(p, A(0, const short), A(1, const float), A(2, const int), A(3, const float), A(4, short), g); }); break; }
        case GF_K_FUS_G0: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_g0(p, A(0, const short), A(1, const short), A(2, const short), A(3, short), g); }); break; }
        case GF_K_PYR_DOWN: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_pyr_down(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_FUS_LAP: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_lap(p, A(0, const short), A(1, const short), A(2, const uchar), A(3, short), g); }); break; }
        case GF_K_FUS_PFUSE: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_pfuse(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_FUS_FUSE: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_fuse(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_FUS_COLLAPSE: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_collapse(p, A(0, const short), A(1, const short), A(2, short), g); }); break; }
        case GF_K_FUS_END: { PRM(GfFusP); grid(gw, gh, [&](uint2 g) { gf_k_fus_end(p, A(0, const short), A(1, const short), A(2, const short), A(3, const ushort), A(4, short), g); }); break; }
        case GF_K_POST: { PRM(GfPostP); grid(gw, gh, [&](uint2 g) { gf_k_post(p, A(0, const short), A(1, const float), A(2, const ushort), A(3, const short), A(4, short), g); }); break; }
        case GF_K_GU_LOWREG: { PRM(GfGuP); grid(gw, gh, [&](uint2 g) { gf_k_gu_lowreg(p, A(0, const short), A(1, const short), A(2, float), g); }); break; }
        case GF_K_GU_CHROMA: { PRM(GfGuP); grid(gw, gh, [&](uint2 g) { gf_k_gu_chroma(p, A(0, const short), A(1, const short), A(2, const short), A(3, short), A(4, short), g); }); break; }
        case GF_K_GU_L0: { PRM(GfGuP); grid(gw, gh, [&](uint2 g) { gf_k_gu_l0(p, A(0, const short), A(1, const float), A(2, short), g); }); break; }
        case GF_K_GU_BLUR: { PRM(GfBlurP); grid(gw, gh, [&](uint2 g) { gf_k_gu_blur(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_GU_OUT: { PRM(GfGuP); grid(gw, gh, [&](uint2 g) { gf_k_gu_out(p, A(0, const short), A(1, const short), A(2, const short), A(3, const short), A(4, const short), A(5, const uchar), A(6, uchar), g); }); break; }
        case GF_K_R_GRAY: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_gray(p, A(0, const uchar), A(1, uchar), g); }); break; }
        case GF_K_R_FEAT: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_feat(p, A(0, const uchar), A(1, uchar), A(2, uchar), g); }); break; }
        case GF_K_R_GRAIN_C: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_grain_c(p, A(0, short), g); }); break; }
        case GF_K_R_GRAIN_M: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_grain_m(p, A(0, const short), A(1, short), g); }); break; }
        case GF_K_R_LZ_V: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_lz_v(p, A(0, const uchar), A(1, const int), A(2, const int), A(3, uchar), g); }); break; }
        case GF_K_R_FINAL: { PRM(GfRaisrP); grid(gw, gh, [&](uint2 g) { gf_k_r_final(p, A(0, const uchar), A(1, const uchar), A(2, const uchar), A(3, const short), A(4, const short), A(5, const uchar), A(6, const int), A(7, const int), A(8, const int), A(9, const int), A(10, uchar), g); }); break; }
        default: break;
        }
#undef PRM
#undef A
    }

private:
    struct Buf {
        uint8_t* p = nullptr;
        size_t bytes = 0;
    };
    std::map<int, Buf> bufs_;
    std::vector<int> pending_;
    int next_ = 1;
    bool poison_;
};

}  // namespace

Gf63Dev* gf63_cpu_dev_create() {
    const char* e = std::getenv("GF63_POISON");
    return new Gf63CpuDev(e && e[0] == '1');
}
