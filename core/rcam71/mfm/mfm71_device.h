// mfm71_device.h - the GPU of the RCam 7.1 merge: host-visible buffers and the kernels of gpu/Mfm71Kernels.metal, enqueued
// in order (each sees the writes of the ones before it). Metal: mfm71_metal.mm. PC tests run the same kernels as C++.
#pragma once
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>

namespace mfm71 {

struct Buf71 {
    void *handle = nullptr;
    void *cpu = nullptr;   // host-visible contents
    size_t bytes = 0;
    explicit operator bool() const { return cpu != nullptr; }
};

enum Kernel71 { kGuide71, kBaseRef71, kReject71, kDilate71, kAccum71, kBand71, kResMosaic71, kResGreen71, kResCross71, kResOut71, kKernels71 };

class MfmDevice71 {
public:
    virtual ~MfmDevice71() {}
    virtual Buf71 alloc(size_t bytes) = 0;   // any contents; an empty Buf71 when out of memory
    virtual void release(Buf71 &b) = 0;
    // params at index 0, the buffers from index 1 on; a grid of w x h
    virtual void run(Kernel71 k, const void *params, size_t bytes, std::initializer_list<Buf71> bufs, int w, int h) = 0;
    virtual void commit() = 0;                        // submit what is enqueued as one unit (non-blocking)
    virtual bool wait_oldest(std::string *why) = 0;   // the oldest submitted unit; false: the GPU reported an error
    virtual bool wait(std::string *why) = 0;          // all of them
    virtual std::string info() { return std::string(); }
    virtual size_t peak_bytes() const { return 0; }
};

// Apple platforms (mfm71_metal.mm): nullptr + why when Metal is unavailable or the kernels do not compile
std::unique_ptr<MfmDevice71> make_metal_device71(std::string *why);

}  // namespace mfm71
