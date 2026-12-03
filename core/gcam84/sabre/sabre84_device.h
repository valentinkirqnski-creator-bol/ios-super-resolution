// sabre84_device.h - the GPU device behind the SABRE 8.4 engine (sabre84_engine.cpp): host-visible buffers and the
// seven kernels of gpu/Sabre84Kernels.metal. Two implementations run the SAME kernel source:
//   * MetalDevice (sabre84_metal.mm): the .metal compiled at run time with fast math off, shared-storage buffers;
//   * ShimDevice (tools/gcam84_sabre/shim_device.cpp): the .metal compiled as C++ (msl_shim), the PC mirror.
// The engine's dispatch order is the reference's pass order; within a pass every output texel is independent, so the
// result does not depend on the device's thread scheduling.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu/sb84_passes.h"

namespace sabre84 {

struct SbBuf84 {
    void *handle = nullptr;   // device object (id<MTLBuffer> bridged, or the shim's allocation)
    void *cpu = nullptr;      // host-visible contents
    size_t bytes = 0;
    explicit operator bool() const { return cpu != nullptr; }
};

class SabreDevice84 {
public:
    virtual ~SabreDevice84() {}
    virtual const char *name() const = 0;
    // host-visible buffer (zero-filled); returns an empty SbBuf84 when out of memory
    virtual SbBuf84 alloc(size_t bytes) = 0;
    virtual void release(SbBuf84 &b) = 0;
    // kernels: enqueued in order; buffers written by one kernel are visible to the kernels after it
    virtual void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 guide,
                       SbBuf84 cov) = 0;
    virtual void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) = 0;
    virtual void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut,
                        SbBuf84 tcx, SbBuf84 tcy, SbBuf84 rej) = 0;
    virtual void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) = 0;
    virtual void accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 accum) = 0;
    virtual void merge(const Sb84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow, SbBuf84 tox,
                       SbBuf84 toy, SbBuf84 acc) = 0;
    virtual void norm(const Sb84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 acc, SbBuf84 out) = 0;
    // submit the enqueued work (non-blocking) / wait for all submitted work; false if the GPU reported an error
    virtual void commit() = 0;
    virtual bool wait(std::string *why) = 0;
    // one-line description for the diagnostics (device, limits, command-buffer timings, oddities); "" = nothing
    virtual std::string info() { return std::string(); }
    // bytes currently allocated / the peak (diagnostics and the PC memory measurement)
    virtual size_t allocated_bytes() const { return 0; }
    virtual size_t peak_bytes() const { return 0; }
};

}  // namespace sabre84
