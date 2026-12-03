// Metal device of the GCam 6.3.017 finishing port (see gf63_dev.h). NOT compile-verified (written on Windows).
//
// Library: compiled at run time from gf63_kernels_src.h (gf63_util.h + gf63_shared.h + gf63_kernels.metal, generated
// by pc/gen_src.py) with fast math disabled -- Xcode's default metallib uses fast math, which would break the
// bit-exactness (division / sqrt / fma contraction / NaN handling). iOS 18+: mathMode = safe and precise math
// functions; older: fastMathEnabled = NO. Compiled once per process.
// Buffers: shared storage (unified memory; the CPU fills uploads and reads results after sync()). Dispatches go to
// one serial compute encoder per command buffer: tracked resources, so each dispatch sees the previous ones'
// writes. release() defers the drop until sync() (the command buffer also retains what it uses).
// Grids: dispatchThreads with non-uniform threadgroups (Apple4+ GPUs), threadExecutionWidth x (max / width).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "gf63_dev.h"
#include "gf63_kernels_src.h"

namespace {

std::mutex g_lib_mu;
id<MTLLibrary> g_lib = nil;
id<MTLDevice> g_lib_dev = nil;

class Gf63MetalDev : public Gf63Dev {
public:
    bool init(std::string& why) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { why = "no Metal device"; return false; }
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { why = "GPU older than Apple4"; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { why = "no command queue"; return false; }
        id<MTLLibrary> lib = nil;
        {
            std::lock_guard<std::mutex> lk(g_lib_mu);
            if (g_lib && g_lib_dev == dev_) {
                lib = g_lib;
            } else {
                MTLCompileOptions* o = [[MTLCompileOptions alloc] init];
                bool math_set = false;
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) ||     (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
                if (@available(iOS 18.0, macOS 15.0, *)) {   // SDK 18+: the replacement of fastMathEnabled
                    o.mathMode = MTLMathModeSafe;
                    o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                    math_set = true;
                }
#endif
                if (!math_set) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
                }
                NSString* src = [NSString stringWithUTF8String:gf63_kernels_msl_source().c_str()];
                NSError* e = nil;
                lib = [dev_ newLibraryWithSource:src options:o error:&e];
                if (!lib) {
                    why = std::string("Metal compile failed: ") +
                          (e ? [[e localizedDescription] UTF8String] : "unknown error");
                    return false;
                }
                g_lib = lib;
                g_lib_dev = dev_;
            }
        }
        for (int k = 0; k < GF_K_COUNT; k++) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kGf63KernelNames[k]]];
            if (!f) { why = std::string("missing kernel ") + kGf63KernelNames[k]; return false; }
            NSError* e = nil;
            pso_[k] = [dev_ newComputePipelineStateWithFunction:f error:&e];
            if (!pso_[k]) { why = std::string("pipeline state ") + kGf63KernelNames[k]; return false; }
        }
        return true;
    }
    ~Gf63MetalDev() override {
        std::string e;
        sync(e);
        bufs_.clear();
    }
    int alloc(size_t bytes) override {
        const size_t n = bytes < 16 ? 16 : bytes;
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return 0;
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return 0;
        }
        const int id_ = next_++;
        bufs_[id_] = b;
        sizes_[id_] = n;
        count_alloc(n);
        return id_;
    }
    void release(int id_) override { pending_.push_back(id_); }
    void* ptr(int id_) override {
        auto it = bufs_.find(id_);
        return it == bufs_.end() ? nullptr : [it->second contents];
    }
    void dispatch(Gf63Kernel k, const void* params, size_t psize, int gw, int gh, const Gf63Bind* b, int nb) override {
        @autoreleasepool {
            if (!cb_) {
                cb_ = [queue_ commandBuffer];
                enc_ = [cb_ computeCommandEncoder];
            }
            id<MTLComputePipelineState> pso = pso_[k];
            [enc_ setComputePipelineState:pso];
            [enc_ setBytes:params length:(NSUInteger)psize atIndex:0];
            for (int i = 0; i < nb; i++) {
                auto it = bufs_.find(b[i].buf);
                if (it == bufs_.end()) note(std::string("unknown buffer bound to ") + kGf63KernelNames[k]);
                if (b[i].offset % 4 != 0) note(std::string("unaligned buffer offset for ") + kGf63KernelNames[k]);
                [enc_ setBuffer:(it == bufs_.end() ? nil : it->second) offset:(NSUInteger)b[i].offset
                        atIndex:(NSUInteger)(i + 1)];
            }
            if (psize > 4096) note(std::string("setBytes over 4 KB for ") + kGf63KernelNames[k]);
            const NSUInteger tw = pso.threadExecutionWidth;
            const NSUInteger th = std::max<NSUInteger>(1, pso.maxTotalThreadsPerThreadgroup / tw);
            ++dispatches_;
            [enc_ dispatchThreads:MTLSizeMake((NSUInteger)gw, (NSUInteger)gh, 1)
                threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
        }
    }
    bool sync(std::string& err) override {
        bool ok = true;
        if (cb_) {
            [enc_ endEncoding];
            [cb_ commit];
            [cb_ waitUntilCompleted];
            ++cbs_;
            const double gpu_ms = (cb_.GPUEndTime - cb_.GPUStartTime) * 1000.0;
            if (gpu_ms > max_cb_ms_) max_cb_ms_ = gpu_ms;
            gpu_ms_ += gpu_ms > 0.0 ? gpu_ms : 0.0;
            if (cb_.status != MTLCommandBufferStatusCompleted) {
                ok = false;
                NSError* e = cb_.error;
                const char* d = e ? [[e localizedDescription] UTF8String] : nullptr;
                err = std::string("Metal command buffer failed (status ") + std::to_string((long)cb_.status) +
                      "): " + (d ? d : "");
                note(err);
            }
            enc_ = nil;
            cb_ = nil;
        }
        for (int id_ : pending_) {
            auto it = bufs_.find(id_);
            if (it == bufs_.end()) continue;
            count_free(sizes_[id_]);
            sizes_.erase(id_);
            bufs_.erase(it);
        }
        pending_.clear();
        return ok;
    }

    // device + limits, the kernels' SIMD width / max threadgroup size (dispatch shape), command-buffer GPU times,
    // and anything odd seen (allocation failures, unaligned offsets, ...)
    std::string info() override {
        std::string s;
        @autoreleasepool {
            const char* nm = dev_.name ? dev_.name.UTF8String : nullptr;
            s = std::string("Metal ") + (nm ? nm : "?") + ", maxBufferLength " + std::to_string((unsigned long long)dev_.maxBufferLength) +
                " B, currentAllocatedSize " + std::to_string((unsigned long long)dev_.currentAllocatedSize) + " B";
            if (@available(iOS 16.0, macOS 10.12, *))
                s += ", recommendedMaxWorkingSetSize " + std::to_string((unsigned long long)dev_.recommendedMaxWorkingSetSize) + " B";
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "; %ld dispatches in %ld command buffers, GPU %.0f ms (longest buffer %.0f ms)",
                      dispatches_, cbs_, gpu_ms_, max_cb_ms_);
        s += buf;
        s += "; threadgroups";
        for (int k = 0; k < GF_K_COUNT; k++) {
            if (!pso_[k]) continue;
            s += std::string(" ") + (kGf63KernelNames[k] + 5) + " " + std::to_string((unsigned long)pso_[k].threadExecutionWidth) +
                 "/" + std::to_string((unsigned long)pso_[k].maxTotalThreadsPerThreadgroup);
        }
        if (!notes_.empty()) s += "; NOTES: " + notes_;
        return s;
    }

private:
    void note(const std::string& n) {
        if (notes_.size() < 2000 && notes_.find(n) == std::string::npos) notes_ += (notes_.empty() ? "" : " | ") + n;
    }
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_[GF_K_COUNT];
    std::string notes_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    std::map<int, id<MTLBuffer>> bufs_;
    std::map<int, size_t> sizes_;
    std::vector<int> pending_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
    int next_ = 1;
};

}  // namespace

Gf63Dev* gf63_metal_dev_create(std::string& why) {
    Gf63MetalDev* d = new Gf63MetalDev();
    if (!d->init(why)) {
        delete d;
        return nullptr;
    }
    return d;
}
