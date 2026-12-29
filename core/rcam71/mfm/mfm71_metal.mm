// mfm71_metal.mm - Metal device of the RCam 7.1 merge (mfm71_device.h).
//
// Kernels: gpu/Mfm71Kernels.metal + its headers, embedded as mfm71_metal_src.h and compiled HERE at run time with
// "#define SB84_FAST 1" prepended (native square root, exp2 and division) and fast math off: the sums are added and rounded
// in the order written, as the reference's shaders are.
// Buffers: shared storage (unified memory). Every command buffer has one serial compute encoder: each dispatch sees the
// previous one's writes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm71_device.h"

#include <algorithm>
#include <deque>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "mfm71_metal_src.h"

namespace mfm71 {

namespace {

std::string ns_error_text71(NSError *e) {
    if (!e) return std::string("(no NSError)");
    NSMutableString *s = [NSMutableString stringWithFormat:@"%@ code %ld: %@", e.domain, (long)e.code,
                                                           e.localizedDescription ? e.localizedDescription : @""];
    if (e.localizedFailureReason.length) [s appendFormat:@"\nreason: %@", e.localizedFailureReason];
    for (id key in e.userInfo) {
        if ([key isEqual:NSLocalizedDescriptionKey] || [key isEqual:NSLocalizedFailureReasonErrorKey]) continue;
        [s appendFormat:@"\n%@: %@", key, e.userInfo[key]];
    }
    const char *u = s.UTF8String;
    return u ? std::string(u) : std::string("(unprintable NSError)");
}

std::string ns_text71(NSString *s) {
    const char *u = s ? s.UTF8String : nullptr;
    return u ? std::string(u) : std::string();
}

class MetalDevice71 : public MfmDevice71 {
public:
    bool init(std::string *why) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
        const std::string gpu = ns_text71(dev_.name);
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { if (why) *why = "GPU older than Apple4: " + gpu; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue on " + gpu; return false; }
        NSMutableString *src = [NSMutableString stringWithString:@"#define SB84_FAST 1\n"];
        for (int i = 0; kMfm71MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm71MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            if (why) *why = "7.1 merge kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text71(err);
            return false;
        }
        std::string pso_err;
        auto pso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            if (!f) {
                if (pso_err.empty()) pso_err = "kernel function missing: " + ns_text71(name);
                return nil;
            }
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev_ newComputePipelineStateWithFunction:f error:&e];
            if (!p && pso_err.empty()) pso_err = "pipeline state " + ns_text71(name) + ":\n" + ns_error_text71(e);
            return p;
        };
        static NSString *const names[kKernels71] = {@"sb71_k_guide", @"sb71_k_baseref", @"sb71_k_reject", @"sb71_k_dilate",
                                                    @"sb71_k_accum", @"sb71_k_band", @"sb71_k_res_mosaic", @"sb71_k_res_green",
                                                    @"sb71_k_res_cross", @"sb71_k_res_out"};
        for (int i = 0; i < kKernels71; ++i) {
            k_[i] = pso(names[i]);
            if (!k_[i]) {
                if (why) *why = "7.1 merge pipeline creation failed on " + gpu + ": " + pso_err;
                return false;
            }
        }
        gpu_name_ = gpu;
        return true;
    }
    ~MetalDevice71() override {
        std::string w;
        wait(&w);
    }

    Buf71 alloc(size_t bytes) override {
        const size_t n = std::max<size_t>(bytes, 16);
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return Buf71();
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return Buf71();
        }
        Buf71 r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = b.contents;
        r.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return r;
    }
    void release(Buf71 &b) override {
        if (b.handle) {
            id<MTLBuffer> m = (__bridge_transfer id<MTLBuffer>)b.handle;
            m = nil;
            cur_ -= b.bytes;
        }
        b = Buf71();
    }
    size_t peak_bytes() const override { return peak_; }

    void run(Kernel71 k, const void *params, size_t n, std::initializer_list<Buf71> bufs, int w, int h) override {
        if (w <= 0 || h <= 0) return;
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial: each dispatch sees the previous ones
        [ce_ setComputePipelineState:k_[k]];
        [ce_ setBytes:params length:(NSUInteger)n atIndex:0];
        NSUInteger i = 1;
        for (const Buf71 &b : bufs) [ce_ setBuffer:(__bridge id<MTLBuffer>)b.handle offset:0 atIndex:i++];
        ++dispatches_;
        const NSUInteger tw = k_[k].threadExecutionWidth;
        const NSUInteger th = std::max<NSUInteger>(1, k_[k].maxTotalThreadsPerThreadgroup / tw);
        [ce_ dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }
    void commit() override {
        if (!cb_) return;
        if (ce_) [ce_ endEncoding];
        ce_ = nil;
        [cb_ commit];
        inflight_.push_back(cb_);
        cb_ = nil;
    }
    bool wait_oldest(std::string *why) override {
        commit();
        if (inflight_.empty()) return true;
        id<MTLCommandBuffer> c = inflight_.front();
        inflight_.pop_front();
        [c waitUntilCompleted];
        ++cbs_;
        const double ms = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
        if (ms > max_cb_ms_) max_cb_ms_ = ms;
        if (ms > 0.0) gpu_ms_ += ms;
        if (c.status == MTLCommandBufferStatusCompleted) return true;
        const std::string e = "Metal command buffer failed (status " + std::to_string((long)c.status) + "): " + ns_error_text71(c.error);
        if (why) *why = e;
        note(e.substr(0, 300));
        return false;
    }
    bool wait(std::string *why) override {
        commit();
        bool ok = true;
        while (!inflight_.empty()) ok = wait_oldest(why) && ok;
        return ok;
    }
    std::string info() override {
        char buf[200];
        std::snprintf(buf, sizeof buf, "Metal %s: %ld dispatches in %ld command buffers, GPU %.0f ms (longest buffer %.0f ms), peak %.0f MB",
                      gpu_name_.c_str(), dispatches_, cbs_, gpu_ms_, max_cb_ms_, (double)peak_ / 1048576.0);
        std::string s = buf;
        if (!notes_.empty()) s += "; NOTES: " + notes_;
        return s;
    }

private:
    void note(const std::string &n) {
        if (notes_.size() < 2000 && notes_.find(n) == std::string::npos) notes_ += (notes_.empty() ? "" : " | ") + n;
    }
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> ce_ = nil;
    std::deque<id<MTLCommandBuffer>> inflight_;
    std::string notes_, gpu_name_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    size_t cur_ = 0, peak_ = 0;
    id<MTLComputePipelineState> k_[kKernels71] = {};
};

}  // namespace

std::unique_ptr<MfmDevice71> make_metal_device71(std::string *why) {
    std::unique_ptr<MetalDevice71> d(new MetalDevice71());
    if (!d->init(why)) return nullptr;
    return std::unique_ptr<MfmDevice71>(d.release());
}

}  // namespace mfm71
