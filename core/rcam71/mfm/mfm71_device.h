// mfm71_device.h - the GPU device of the RCam 7.1 MFM merge (mfm71.cpp, Options::device): host-visible buffers and
// the seven kernels of gpu/Mfm71Kernels.metal. Two implementations run the SAME kernel source:
//   * Metal (mfm71_metal.mm): the .metal compiled at run time with fast math off, shared-storage buffers;
//   * the PC mirror (tools/rcam71_mfm/shim71_device.cpp): the .metal compiled as C++ through the 8.4 msl_shim.
// Without a device mfm71.cpp runs its CPU emulation (cpu/passes71.h); both give bit-identical results.
// Dispatches are enqueued in the reference's pass order; within a pass every output texel is independent.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "gpu/sb71_passes.h"

namespace mfm71 {

struct Buf71 {
    void *handle = nullptr;   // device object (id<MTLBuffer> bridged, or the shim's allocation)
    void *cpu = nullptr;      // host-visible contents
    size_t bytes = 0;
    explicit operator bool() const { return cpu != nullptr; }
};

class MfmDevice71 {
public:
    virtual ~MfmDevice71() {}
    virtual const char *name() const = 0;
    // host-visible buffer (zero-filled); an empty Buf71 when out of memory
    virtual Buf71 alloc(size_t bytes) = 0;
    virtual void release(Buf71 &b) = 0;
    virtual void guide(const Sb71GuideP &p, Buf71 alu, Buf71 raw, Buf71 lut, Buf71 tcx, Buf71 tcy, Buf71 guide, Buf71 cov) = 0;
    virtual void baseref(const Sb71BaseRefP &p, Buf71 alu, Buf71 guide0, Buf71 tcx, Buf71 tcy, Buf71 out) = 0;
    virtual void reject(const Sb71RejectP &p, Buf71 alu, Buf71 baseref, Buf71 alt, Buf71 flow, Buf71 unb, Buf71 lut, Buf71 tcx,
                        Buf71 tcy, Buf71 rej) = 0;
    virtual void dilate(const Sb71DilateP &p, Buf71 alu, Buf71 rej, Buf71 tcx, Buf71 tcy, Buf71 dil) = 0;
    virtual void accum(const Sb71AccumP &p, Buf71 alu, Buf71 dil, Buf71 tcx, Buf71 tcy, Buf71 accum) = 0;
    virtual void merge(const Sb71MergeP &p, Buf71 alu, Buf71 raw, Buf71 cov, Buf71 dil, Buf71 flow, Buf71 tcx, Buf71 tcy,
                       Buf71 acc) = 0;
    virtual void norm(const Sb71NormP &p, Buf71 alu, Buf71 accum, Buf71 tcx, Buf71 tcy, Buf71 acc, Buf71 out) = 0;
    // submit the enqueued work (non-blocking) / wait for all of it; false if the GPU reported an error
    virtual void commit() = 0;
    virtual bool wait(std::string *why) = 0;
    // one line for the log (device, command-buffer timings, oddities)
    virtual std::string info() { return std::string(); }
    virtual size_t peak_bytes() const { return 0; }
};

// Apple platforms (mfm71_metal.mm): nullptr + why when Metal is unavailable or the kernels do not compile
std::unique_ptr<MfmDevice71> make_metal_device71(std::string *why);

}  // namespace mfm71
