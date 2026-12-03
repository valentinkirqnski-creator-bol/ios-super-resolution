// GCam 6.3.017 finishing port: the compute device behind the orchestration (gf63_pipeline.cpp).
// Two implementations run the same kernels of gf63_kernels.metal:
//   * Gf63MetalDev (gf63_metal.mm): Metal, run-time compiled library with fast math off; one serial compute
//     encoder per command buffer (tracked resources -> dispatches execute in order);
//   * Gf63CpuDev (gf63_cpu.cpp): the .metal source compiled as C++ (msl_shim), executed immediately on threads.
// Buffers are CPU-visible (Metal shared storage); the CPU reads / writes them only after sync().
#pragma once
#include <cstddef>
#include <string>

enum Gf63Kernel {
    GF_K_YUV_Y,
    GF_K_BOX_UV,
    GF_K_BOX_PLANE,
    GF_K_BLF,
    GF_K_DOWN2,
    GF_K_ADDUP,
    GF_K_CBLF,
    GF_K_CMGM,
    GF_K_FUS_G0,
    GF_K_PYR_DOWN,
    GF_K_FUS_LAP,
    GF_K_FUS_PFUSE,
    GF_K_FUS_FUSE,
    GF_K_FUS_COLLAPSE,
    GF_K_FUS_END,
    GF_K_POST,
    GF_K_GU_LOWREG,
    GF_K_GU_CHROMA,
    GF_K_GU_L0,
    GF_K_GU_BLUR,
    GF_K_GU_OUT,
    GF_K_R_GRAY,
    GF_K_R_FEAT,
    GF_K_R_GRAIN_C,
    GF_K_R_GRAIN_M,
    GF_K_R_LZ_V,
    GF_K_R_FINAL,
    GF_K_COUNT
};

// Metal function names, indexed by Gf63Kernel
static const char* const kGf63KernelNames[GF_K_COUNT] = {
    "gf_k_yuv_y",     "gf_k_box_uv",    "gf_k_box_plane", "gf_k_blf",          "gf_k_down2",    "gf_k_addup",
    "gf_k_cblf",      "gf_k_cmgm",      "gf_k_fus_g0",    "gf_k_pyr_down",     "gf_k_fus_lap",  "gf_k_fus_pfuse",
    "gf_k_fus_fuse",  "gf_k_fus_collapse", "gf_k_fus_end", "gf_k_post",        "gf_k_gu_lowreg", "gf_k_gu_chroma",
    "gf_k_gu_l0",     "gf_k_gu_blur",   "gf_k_gu_out",    "gf_k_r_gray",       "gf_k_r_feat",   "gf_k_r_grain_c",
    "gf_k_r_grain_m", "gf_k_r_lz_v",    "gf_k_r_final"};

struct Gf63Bind {
    int buf;          // buffer id
    size_t offset;    // byte offset
};

class Gf63Dev {
public:
    virtual ~Gf63Dev() {}
    // CPU-visible buffer of at least `bytes` bytes (contents undefined); 0 on failure
    virtual int alloc(size_t bytes) = 0;
    // drop the buffer (the device keeps it alive until queued work that uses it has finished)
    virtual void release(int id) = 0;
    virtual void* ptr(int id) = 0;
    // enqueue kernel k over a gw x gh grid; params at buffer(0), binds at buffer(1..)
    virtual void dispatch(Gf63Kernel k, const void* params, size_t psize, int gw, int gh, const Gf63Bind* binds,
                          int nbinds) = 0;
    // wait for everything enqueued; false on a device error
    virtual bool sync(std::string& err) = 0;
    // one-line description for the diagnostics (device name, limits, command-buffer timings); "" if nothing to say
    virtual std::string info() { return std::string(); }
    size_t live_bytes = 0, peak_bytes = 0, max_alloc = 0;   // max_alloc: the largest single buffer
protected:
    void count_alloc(size_t b) {
        live_bytes += b;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        if (b > max_alloc) max_alloc = b;
    }
    void count_free(size_t b) { live_bytes -= b; }
};

// the CPU device (gf63_cpu.cpp); Metal: gf63_metal_dev_create (gf63_metal.mm, Apple only), nullptr + why on failure
Gf63Dev* gf63_cpu_dev_create();
#if defined(__APPLE__)
Gf63Dev* gf63_metal_dev_create(std::string& why);
#endif
// TESTS ONLY (PC): when set, gcam63_finish_to_jpeg_ex (backend 0) uses this as its primary ("GPU") device instead of
// Metal, so the empty-output guard and its CPU re-run can be exercised without a GPU. nullptr in the app.
extern Gf63Dev* (*gf63_test_primary_dev)(std::string& why);
