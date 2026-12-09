// sabre63_device.h - the GPU device behind the SABRE 6.3 engine (sabre63_engine.cpp): host-visible buffers and the
// seven kernels of gpu/Sabre63Kernels.metal. Two implementations run the SAME kernel source:
//   * MetalDevice (sabre63_metal.mm): the .metal compiled at run time with fast math off, shared-storage buffers;
//   * ShimDevice (tools/gcam63_sabre/shim_device.cpp): the .metal compiled as C++ (msl_shim), the PC mirror.
// The engine's dispatch order is the reference's pass order; within a pass every output texel is independent, so
// the result does not depend on the device's thread scheduling.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu/sb_passes.h"

namespace sabre63 {

struct SbBuf {
    void *handle = nullptr;   // device object (id<MTLBuffer> bridged, or the shim's allocation)
    void *cpu = nullptr;      // host-visible contents
    size_t bytes = 0;
    explicit operator bool() const { return cpu != nullptr; }
};

class SabreDevice {
public:
    virtual ~SabreDevice() {}
    virtual const char *name() const = 0;
    // host-visible buffer (zero-filled); returns an empty SbBuf when out of memory
    virtual SbBuf alloc(size_t bytes) = 0;
    // a read-only buffer over existing host memory (the ALU blob mapping); may copy
    virtual SbBuf wrap(const void *data, size_t bytes) = 0;
    virtual void release(SbBuf &b) = 0;
    // kernels: enqueued in order; buffers written by one kernel are visible to the kernels after it
    virtual void guide(const SbGuideP &p, SbBuf alu, SbBuf raw, SbBuf lut, SbBuf tcx, SbBuf tcy, SbBuf guide, SbBuf cov) = 0;
    virtual void baseref(const SbBaseRefP &p, SbBuf alu, SbBuf guide0, SbBuf tcx, SbBuf tcy, SbBuf out) = 0;
    virtual void reject(const SbRejectP &p, SbBuf alu, SbBuf baseref, SbBuf alt, SbBuf flow, SbBuf unb, SbBuf lut, SbBuf tcx,
                        SbBuf tcy, SbBuf rej) = 0;
    virtual void dilate(const SbDilateP &p, SbBuf alu, SbBuf rej, SbBuf tcx, SbBuf tcy, SbBuf dil) = 0;
    virtual void accum(const SbAccumP &p, int gw, int gh, SbBuf alu, SbBuf dil, SbBuf accum) = 0;
    virtual void merge(const SbMergeP &p, SbBuf alu, SbBuf raw, SbBuf cov, SbBuf dil, SbBuf flow, SbBuf tcx, SbBuf tcy, SbBuf acc) = 0;
    virtual void norm(const SbNormP &p, SbBuf alu, SbBuf accum, SbBuf tcx, SbBuf tcy, SbBuf acc, SbBuf out) = 0;
    // submit the enqueued work (non-blocking) / wait for all submitted work; false if the GPU reported an error
    virtual void commit() = 0;
    virtual bool wait(std::string *why) = 0;
    // one-line description for the diagnostics (device, limits, command-buffer timings, oddities); "" = nothing
    virtual std::string info() { return std::string(); }
};

}  // namespace sabre63
