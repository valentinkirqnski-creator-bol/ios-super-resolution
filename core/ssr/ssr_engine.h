#pragma once
// ssr_engine.h - the SSR merge (core/ssr, MIT: see LICENSE): handheld multi-frame super-resolution, the 2026
// revision of Lafenetre's implementation of Wronski et al. 2019, reproduced stage for stage.
//   CPU (ssr_cpu.cpp, ssr_align.cpp, ssr_rng.cpp): normalisation, SNR and parameters, grey images, pyramids, block
//     matching + ICA alignment, flow texture, unblocker scores, Monte-Carlo noise LUT - value for value the reference
//     program's results.
//   Device (ssr_kernels.inc; Metal on Apple: ssr_metal.mm, CPU threads elsewhere: ssr_twin.cpp - the same text):
//     guide images, local statistics, rejection, dilation, precision matrices, fusion. Deterministic float maths, so
//     the phone and the PC give identical results; vs the reference's own GPU runs they sit inside its GPU-to-GPU
//     spread (the reference on two D3D12 devices differs more from itself than this port differs from either).
// Memory: frames stay sensor values (u16); pass 1 (per frame) keeps only the flow texture and the dilated mask;
// pass 2 renders the output in bands of rows (precision matrices for the band's window, every frame fused), each band
// handed to the sink and dropped.
#include "ssr_internal.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hhsr {
namespace ssr {

enum class Kern { Guide = 0, Blur, Reject, Dilate, Precision, Fusion, Count };

// The device: host-visible buffers (unified memory) and in-order kernel dispatch.
// Buffers per kernel (ssr_kernels.inc order):
//   Guide      dn, dnl, lut, out          Blur    stats, out
//   Reject     ref_stats, stats, flow, lut, unb, out
//   Dilate     rej, out, acc              Precision dn, dnl, lut, out
//   Fusion     dn, dnl, flow, prec, rob, acc, num, den
class Dev {
public:
    virtual ~Dev() {}
    virtual void* alloc(size_t bytes, std::string* why) = 0;   // zero-filled; nullptr + why on failure
    virtual void release(void* host) = 0;
    // queue one kernel over a w x h grid (buffers = pointers returned by alloc)
    virtual bool dispatch(Kern k, int w, int h, const SsrP& P, void* const* bufs, int nb, std::string* why) = 0;
    virtual bool sync(std::string* why) = 0;   // wait for all queued work; host reads / writes are safe after
    virtual const char* name() const = 0;
};
std::unique_ptr<Dev> make_cpu_dev();   // ssr_twin.cpp
#if defined(__APPLE__)
std::unique_ptr<Dev> make_metal_dev(std::string* why);   // ssr_metal.mm
#endif

struct Input {
    Meta meta;   // sensor layout: size, CFA, levels, camera white balance, NoiseProfile
    int frames = 0;   // reference = frame 0
    // frame k's sensor values (meta.w x meta.h, sensor layout) into dst; false + why on failure
    std::function<bool(int k, uint16_t* dst, std::string* why)> load;
    int scale = 2;   // output scale (1 or 2)
    int band_rows = 0;   // output rows per band; 0 = automatic (~48 MB of accumulators). The result does not depend on it.
    // Per-frame grid offset (this app's option, not in the reference; off = the reference exactly): comparison frame k
    // is aligned on a tile grid shifted by the per-frame offset of core/grid_offset.h (whole guide px, up to half the
    // 8 px flow-grid step), and its rejection and fusion read that frame's flow through the same shift, so the steps a
    // tile's single motion vector leaves at tile borders fall in a different place in every frame.
    bool grid_offset = false;
    // Merge-kernel overrides (this app's option, not in the reference; <= 0 = the reference's own per-shot value from
    // the SNR and frame count): k_detail (= Resolved::sigma_detail, the kernel's base size) and k_denoise (its widening
    // in flat areas). They change only the fusion kernel (precision matrices), not alignment or rejection.
    double k_detail = -1.0, k_denoise = -1.0;
};

struct Output {
    int w = 0, h = 0;          // output size (meta.w * scale x meta.h * scale)
    int mw = 0, mh = 0;        // accumulated rejection size (guide / 2), sensor orientation
    std::vector<float> acc;    // sum of the comparison frames' dilated rejection masks (0 .. frames - 1)
    double snr = 0;
    Resolved params;           // the values used (overrides applied)
    double auto_k_detail = 0, auto_k_denoise = 0;   // the reference's own per-shot values (before the overrides)
    std::string log;           // timings, sizes, device
};

// rows = linear camera RGB, white-balanced, normalised (num / den: 1 = white level x wb), interleaved, `count` rows of
// out.w starting at row y0 in sensor orientation; called top to bottom.
using Sink = std::function<bool(const float* rgb, int y0, int count, std::string* why)>;
using Progress = std::function<void(const char* what, float frac)>;

bool run(const Input& in, Dev& dev, const Sink& sink, const Progress& progress, Output& out, std::string* why);

}  // namespace ssr
}  // namespace hhsr
