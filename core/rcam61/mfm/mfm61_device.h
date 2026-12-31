// mfm61_device.h - the device behind the RCam 6.1 MFM engine (mfm61_engine.cpp): host-visible buffers and the seven
// kernels of gpu/Mfm61Kernels.metal, plus the three of the Wronski merge option (gpu/mfm61_wronski.h). Implementations:
//   * CpuDevice61 (mfm61_cpu.h): the per-pixel functions of gpu/mfm61_passes.h as plain C++ over threads -- the EXACT
//     path (bit-identical to the reference; needs the ALU blob);
//   * MetalDevice61 (mfm61_metal.mm): the same kernel source compiled at run time with SB61_FAST (native math and
//     filtering) -- the FAST path of the phone;
//   * the PC mirror of the Metal path (scratchpad shim): the .metal source compiled as C++ with SB61_FAST.
// The engine's dispatch order is the reference's pass order; within a pass every output texel is independent, so the
// result does not depend on the device's thread scheduling.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu/mfm61_learned.h"
#include "gpu/mfm61_srmerge.h"
#include "gpu/mfm61_wronski.h"
#include "prof61.h"

namespace mfm61 {

struct SbBuf61 {
    void *handle = nullptr;   // device object (id<MTLBuffer> bridged, or the host allocation)
    void *cpu = nullptr;      // host-visible contents
    size_t bytes = 0;
    size_t offset = 0;        // view() of a larger buffer: where it starts in the device object
    explicit operator bool() const { return cpu != nullptr; }
    // a part of this buffer, for binding only (never released); at: a multiple of 256
    SbBuf61 view(size_t at, size_t n) const {
        SbBuf61 b = *this;
        b.cpu = (char *)cpu + at;
        b.offset = offset + at;
        b.bytes = n;
        return b;
    }
};

class MfmDevice61 {
public:
    virtual ~MfmDevice61() {}
    virtual const char *name() const = 0;
    // the fast device's mask passes (guide, reject, dilate, accum) follow the reference's exact rules: they read the ALU
    // tables, which the engine loads. drop_exact_masks(): no tables, use the fast kernels for them too
    virtual bool exact_masks() const { return false; }
    virtual void drop_exact_masks(const std::string & /*why*/) {}
    // host-visible buffer (zero-filled); an empty SbBuf61 when out of memory
    virtual SbBuf61 alloc(size_t bytes) = 0;             // zero-filled
    virtual SbBuf61 alloc_uncleared(size_t bytes) = 0;   // any contents: for buffers written completely before they are read
    virtual void release(SbBuf61 &b) = 0;
    // kernels, enqueued in order; buffers written by one kernel are visible to the kernels after it
    virtual void guide(const Sb61GuideP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 lut, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 guide,
                       SbBuf61 cov) = 0;
    virtual void reject(const Sb61RejectP &p, SbBuf61 alu, SbBuf61 bg, SbBuf61 ag, SbBuf61 flow, SbBuf61 unb, SbBuf61 lut,
                        SbBuf61 tcx, SbBuf61 tcy, SbBuf61 rej) = 0;
    virtual void dilate(const Sb61DilateP &p, SbBuf61 alu, SbBuf61 rej, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 dil) = 0;
    virtual void accum(const Sb61AccumP &p, SbBuf61 alu, SbBuf61 dil, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 accw) = 0;
    virtual void merge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov, SbBuf61 dil, SbBuf61 flow, SbBuf61 tox,
                       SbBuf61 toy, SbBuf61 acc) = 0;
    virtual void basemerge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov0, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy,
                           SbBuf61 acc, SbBuf61 pl) = 0;
    virtual void denoise(const Sb61DenoiseP &p, SbBuf61 alu, SbBuf61 in, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 out) = 0;
    // Wronski merge (EngineOptions::wronski_merge): kernel covariance of a quad-row window (gw x prows); then all frames of
    // a band -> merged u16 rows (ow x rows). f[0 .. n - 2]: the comparison frames in order, f[n - 1]: the base frame; dn,
    // dnl, flow, mask (the dilated weights) and cov hold all frames' arrays (Sb61WrF: where each starts)
    virtual void wr_cov(const Sb61WrP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 cov) = 0;
    virtual void wr_merge(const Sb61WrP &p, const Sb61WrF *f, int n, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow, SbBuf61 mask,
                          SbBuf61 cov, SbBuf61 tox, SbBuf61 toy, SbBuf61 out, SbBuf61 accw) = 0;
    // SR merge (EngineOptions::sr_merge, gpu/mfm61_srmerge.h), over the window p.w.y0 .. of output rows (float ow x rows x 3):
    // the starting picture (dn: the base frame; green, colour: work rows [ra, ra + nr)), the gradient of all frames (f, n,
    // dn .. toy as for wr_merge), the tent (in and out differ; tmp: the horizontal half), y -= a s, per row
    // out0 .. out0 + outn the sums <a, b> and <b, c>, and the encoding of these rows
    virtual void sr_start(const Sb61SrP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 green, SbBuf61 colour, SbBuf61 y) = 0;
    virtual void sr_gradient(const Sb61SrP &p, const Sb61WrF *f, int n, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow,
                             SbBuf61 mask, SbBuf61 tox, SbBuf61 toy, SbBuf61 y, SbBuf61 g) = 0;
    virtual void sr_tent(const Sb61SrP &p, SbBuf61 in, SbBuf61 tmp, SbBuf61 out) = 0;
    virtual void sr_step(const Sb61SrP &p, SbBuf61 s, SbBuf61 y) = 0;
    virtual void sr_sums(const Sb61SrP &p, SbBuf61 a, SbBuf61 b, SbBuf61 c, SbBuf61 out) = 0;
    virtual void sr_encode(const Sb61SrP &p, SbBuf61 y, SbBuf61 out) = 0;
    // Learned Robustness (gpu/mfm61_learned.h): the network's inputs of one window into `out` (planes of p.on x p.on half
    // floats). rc: p.w p.h 8 half floats, work: p.w p.h SB61_LR_WORK floats, both overwritten. false: not on this device
    virtual bool learned_inputs(const Sb61LrP &, SbBuf61 /*dn_ref*/, SbBuf61 /*dn*/, SbBuf61 /*flow*/, SbBuf61 /*tv*/, SbBuf61 /*tcx*/,
                                SbBuf61 /*tcy*/, SbBuf61 /*rc*/, SbBuf61 /*work*/, SbBuf61 /*out*/) {
        return false;
    }
    // submit the enqueued work (non-blocking) / wait for all submitted work; false if the GPU reported an error
    virtual void commit() = 0;
    virtual bool wait(std::string *why) = 0;
    // wait for the OLDEST submitted command buffer only (double-buffered bands); synchronous devices: wait()
    virtual bool wait_oldest(std::string *why) { return wait(why); }
    // one-line description for the diagnostics; "" = nothing
    virtual std::string info() { return std::string(); }
    virtual size_t allocated_bytes() const { return 0; }
    virtual size_t peak_bytes() const { return 0; }
    // debug log: time per kernel (CPU device: wall; Metal: GPU time, empty when the GPU cannot sample timestamps), the
    // total GPU time (< 0: not a GPU)
    Prof61 kernels;
    double gpu_seconds = -1.0;
};

}  // namespace mfm61
