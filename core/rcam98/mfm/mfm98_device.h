// mfm98_device.h - the GPU device behind the MFM 9.8 engine (mfm98_engine.cpp): host-visible buffers and the
// seven kernels of gpu/Mfm98Kernels.metal. Two implementations run the SAME kernel source:
//   * MetalDevice (mfm98_metal.mm): the .metal compiled at run time with fast math off, shared-storage buffers;
//   * ShimDevice (the PC mirror): the .metal compiled as C++ (msl_shim), the PC mirror.
// The engine's dispatch order is the reference's pass order; within a pass every output texel is independent, so the
// result does not depend on the device's thread scheduling.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu/sb98_passes.h"
#include "gpu/sb98_resolve.h"

namespace mfm98 {

struct SbBuf98 {
    void *handle = nullptr;   // device object (id<MTLBuffer> bridged, or the shim's allocation)
    void *cpu = nullptr;      // host-visible contents
    size_t bytes = 0;
    explicit operator bool() const { return cpu != nullptr; }
};

class MfmDevice98 {
public:
    virtual ~MfmDevice98() {}
    virtual const char *name() const = 0;
    // host-visible buffer (zero-filled); returns an empty SbBuf98 when out of memory
    virtual SbBuf98 alloc(size_t bytes) = 0;
    virtual void release(SbBuf98 &b) = 0;
    // kernels: enqueued in order; buffers written by one kernel are visible to the kernels after it
    virtual void guide(const Sb98GuideP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 lut, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 guide,
                       SbBuf98 cov) = 0;
    virtual void baseref(const Sb98BaseRefP &p, SbBuf98 alu, SbBuf98 guide0, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 out) = 0;
    virtual void reject(const Sb98RejectP &p, SbBuf98 alu, SbBuf98 baseref, SbBuf98 alt, SbBuf98 flow, SbBuf98 unb, SbBuf98 lut,
                        SbBuf98 tcx, SbBuf98 tcy, SbBuf98 rej) = 0;
    virtual void dilate(const Sb98DilateP &p, SbBuf98 alu, SbBuf98 rej, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 dil) = 0;
    virtual void accum(const Sb98AccumP &p, SbBuf98 alu, SbBuf98 dil, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 accum) = 0;
    virtual void merge(const Sb98MergeP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 cov, SbBuf98 dil, SbBuf98 flow, SbBuf98 tox,
                       SbBuf98 toy, SbBuf98 acc) = 0;
    virtual void norm(const Sb98NormP &p, SbBuf98 alu, SbBuf98 accum, SbBuf98 tox, SbBuf98 toy, SbBuf98 acc, SbBuf98 out) = 0;
    // the resolve of one band on the device (gpu/sb98_resolve.h; bit-identical to cpu/resolve98.cpp resolve98_rows):
    // green plane g (p.gw x p.gh shorts), then the band's RGB uint16 rows into out. Devices without it return false
    // from has_resolve() and the engine resolves on the CPU.
    virtual bool has_resolve() const { return false; }
    virtual void resolve(const Sb98ResolveP &p, SbBuf98 norm, SbBuf98 g, SbBuf98 out) { (void)p; (void)norm; (void)g; (void)out; }
    // submit the enqueued work (non-blocking) / wait for all submitted work; false if the GPU reported an error
    virtual void commit() = 0;
    virtual bool wait(std::string *why) = 0;
    // wait for the OLDEST submitted command buffer only (the merge's double-buffered bands); synchronous devices: wait()
    virtual bool wait_oldest(std::string *why) { return wait(why); }
    // one-line description for the diagnostics (device, limits, command-buffer timings, oddities); "" = nothing
    virtual std::string info() { return std::string(); }
    // bytes currently allocated / the peak (diagnostics and the PC memory measurement)
    virtual size_t allocated_bytes() const { return 0; }
    virtual size_t peak_bytes() const { return 0; }
};

}  // namespace mfm98
