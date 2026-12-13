// mfm84_metal.mm - Metal device of the RCam 8.4 MFM engine (see mfm84_device.h / mfm84_metal.h).
//
// Kernels: gpu/Mfm84Kernels.metal + its headers, embedded as mfm84_metal_src.h (tools/rcam84_mfm/gen_metal_src.py)
// and compiled HERE at run time with fast math off (fastMathEnabled = NO; on iOS 18+ also mathMode = safe and precise
// math functions): the default library Xcode builds uses fast math, which may reassociate / contract and would break
// bit-identity with the reference. The source itself also sets `fp contract(off)`.
// Buffers: shared storage (unified memory: the CPU writes inputs and reads outputs in place), default hazard tracking.
// All dispatches go to one serial compute encoder per command buffer, so each dispatch sees the previous one's writes.
// commit() ends and commits the command buffer; wait() waits for every committed one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm84_metal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "mfm84_metal_src.h"

namespace mfm84 {

namespace {

// The full text of a Metal NSError for the app's failure report: domain and code, the description (for a compile
// failure: the complete compiler log), the failure reason and every other user-info entry.
std::string ns_error_text(NSError *e) {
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

std::string ns_text(NSString *s) {
    const char *u = s ? s.UTF8String : nullptr;
    return u ? std::string(u) : std::string();
}

class MetalDevice84 : public MfmDevice84 {
public:
    // fast: the SB84_FAST variant (native math, hardware-style float filtering, no ALU tables; sb84_gpu_model.h)
    // compiled with fast math; else the exact GPU model with fast math off
    bool init(std::string *why, bool fast) {
        fast_ = fast;
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
        const std::string gpu = ns_text(dev_.name);
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { if (why) *why = "GPU older than Apple4: " + gpu; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue on " + gpu; return false; }
        NSMutableString *src = [NSMutableString string];
        if (fast) [src appendString:@"#define SB84_FAST 1\n"];
        for (int i = 0; kMfm84MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm84MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = fast ? YES : NO;
#pragma clang diagnostic pop
        if (!fast) {
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
        if (@available(iOS 18.0, macOS 15.0, *)) {   // Xcode 16+ SDK
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
#endif
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            if (why) *why = "8.4 robustness kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(err);
            return false;
        }
        std::string pso_err;
        auto pso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            if (!f) {
                if (pso_err.empty()) pso_err = "kernel function missing: " + ns_text(name);
                return nil;
            }
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev_ newComputePipelineStateWithFunction:f error:&e];
            if (!p && pso_err.empty()) pso_err = "pipeline state " + ns_text(name) + ":\n" + ns_error_text(e);
            return p;
        };
        k_guide_ = pso(@"sb84_k_guide");
        k_baseref_ = pso(@"sb84_k_baseref");
        k_reject_ = pso(@"sb84_k_reject");
        k_dilate_ = pso(@"sb84_k_dilate");
        k_accum_ = pso(@"sb84_k_accum");
        k_merge_ = pso(@"sb84_k_merge");
        k_norm_ = pso(@"sb84_k_norm");
        if (!k_guide_ || !k_baseref_ || !k_reject_ || !k_dilate_ || !k_accum_ || !k_merge_ || !k_norm_) {
            if (why) *why = "8.4 robustness pipeline creation failed on " + gpu + ": " + pso_err;
            return false;
        }
        return true;
    }
    ~MetalDevice84() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return fast_ ? "Metal (fast)" : "Metal (exact)"; }

    SbBuf84 alloc(size_t bytes) override {
        const size_t n = std::max<size_t>(bytes, 16);
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return SbBuf84();
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return SbBuf84();
        }
        std::memset(b.contents, 0, b.length);   // the engine relies on zero-filled buffers (accumulated mask)
        SbBuf84 r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = b.contents;
        r.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return r;
    }
    void release(SbBuf84 &b) override {
        if (b.handle) {
            id<MTLBuffer> m = (__bridge_transfer id<MTLBuffer>)b.handle;
            m = nil;
            cur_ -= b.bytes;
        }
        b = SbBuf84();
    }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

    void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 g, SbBuf84 cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_guide_, &p, sizeof p);
        bind(e, {alu, raw, lut, tcx, tcy, g, cov});
        dispatch(e, k_guide_, p.GW, p.GH);
    }
    void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_baseref_, &p, sizeof p);
        bind(e, {alu, guide0, tcx, tcy, out});
        dispatch(e, k_baseref_, p.GW, p.GH);
    }
    void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut, SbBuf84 tcx,
                SbBuf84 tcy, SbBuf84 rej) override {
        id<MTLComputeCommandEncoder> e = enc(k_reject_, &p, sizeof p);
        bind(e, {alu, baseref, alt, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, k_reject_, p.GW, p.GH);
    }
    void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) override {
        id<MTLComputeCommandEncoder> e = enc(k_dilate_, &p, sizeof p);
        bind(e, {alu, rej, tqx, tqy, dil});
        dispatch(e, k_dilate_, p.QW, p.QH);
    }
    void accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_accum_, &p, sizeof p);
        bind(e, {alu, dil, tqx, tqy, acc});
        dispatch(e, k_accum_, p.QW, p.QH);
    }
    void merge(const Sb84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow, SbBuf84 tox, SbBuf84 toy,
               SbBuf84 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_merge_, &p, sizeof p);
        bind(e, {alu, raw, cov, dil, flow, tox, toy, acc});
        dispatch(e, k_merge_, p.OW, p.rows);
    }
    void norm(const Sb84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 acc, SbBuf84 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_norm_, &p, sizeof p);
        bind(e, {alu, accum, tox, toy, acc, out});
        dispatch(e, k_norm_, p.OW, p.rows);
    }
    void commit() override {
        if (!cb_) return;
        if (ce_) [ce_ endEncoding];
        ce_ = nil;
        [cb_ commit];
        inflight_.push_back(cb_);
        cb_ = nil;
    }
    bool wait(std::string *why) override {
        commit();
        bool ok = true;
        for (id<MTLCommandBuffer> c : inflight_) {
            [c waitUntilCompleted];
            ++cbs_;
            const double ms = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
            if (ms > max_cb_ms_) max_cb_ms_ = ms;
            if (ms > 0.0) gpu_ms_ += ms;
            if (c.status != MTLCommandBufferStatusCompleted) {
                ok = false;
                const std::string e = "Metal command buffer failed (status " + std::to_string((long)c.status) + "): " + ns_error_text(c.error);
                if (why) *why = e;
                note(e.substr(0, 300));
            }
        }
        inflight_.clear();
        return ok;
    }
    // device + limits, the kernels' SIMD width / max threadgroup size, command-buffer GPU times, oddities
    std::string info() override {
        std::string s;
        @autoreleasepool {
            s = "Metal " + ns_text(dev_.name) + ", maxBufferLength " + std::to_string((unsigned long long)dev_.maxBufferLength) +
                " B, currentAllocatedSize " + std::to_string((unsigned long long)dev_.currentAllocatedSize) + " B";
            if (@available(iOS 16.0, macOS 10.12, *))
                s += ", recommendedMaxWorkingSetSize " + std::to_string((unsigned long long)dev_.recommendedMaxWorkingSetSize) + " B";
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "; %ld dispatches in %ld command buffers, GPU %.0f ms (longest buffer %.0f ms)", dispatches_,
                      cbs_, gpu_ms_, max_cb_ms_);
        s += buf;
        s += "; threadgroups";
        id<MTLComputePipelineState> ks[7] = {k_guide_, k_baseref_, k_reject_, k_dilate_, k_accum_, k_merge_, k_norm_};
        const char *kn[7] = {"guide", "baseref", "reject", "dilate", "accum", "merge", "norm"};
        for (int i = 0; i < 7; ++i)
            if (ks[i])
                s += std::string(" ") + kn[i] + " " + std::to_string((unsigned long)ks[i].threadExecutionWidth) + "/" +
                     std::to_string((unsigned long)ks[i].maxTotalThreadsPerThreadgroup);
        if (!notes_.empty()) s += "; NOTES: " + notes_;
        return s;
    }

private:
    id<MTLComputeCommandEncoder> enc(id<MTLComputePipelineState> k, const void *params, size_t n) {
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial dispatch type: each dispatch sees the previous ones
        [ce_ setComputePipelineState:k];
        [ce_ setBytes:params length:(NSUInteger)n atIndex:0];
        return ce_;
    }
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<SbBuf84> bufs) {
        NSUInteger i = 1;
        for (const SbBuf84 &b : bufs) {
            [e setBuffer:(__bridge id<MTLBuffer>)b.handle offset:0 atIndex:i];
            ++i;
        }
    }
    void note(const std::string &n) {
        if (notes_.size() < 2000 && notes_.find(n) == std::string::npos) notes_ += (notes_.empty() ? "" : " | ") + n;
    }
    void dispatch(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> k, int w, int h) {
        if (w <= 0 || h <= 0) return;
        ++dispatches_;
        const NSUInteger tw = k.threadExecutionWidth;
        const NSUInteger th = std::max<NSUInteger>(1, k.maxTotalThreadsPerThreadgroup / tw);
        [e dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }

    id<MTLDevice> dev_ = nil;
    bool fast_ = false;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> ce_ = nil;
    std::vector<id<MTLCommandBuffer>> inflight_;
    std::string notes_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    size_t cur_ = 0, peak_ = 0;
    id<MTLComputePipelineState> k_guide_ = nil, k_baseref_ = nil, k_reject_ = nil, k_dilate_ = nil, k_accum_ = nil,
                                k_merge_ = nil, k_norm_ = nil;
};

}  // namespace

std::unique_ptr<MfmDevice84> make_metal_device(std::string *why, bool fast) {
    std::unique_ptr<MetalDevice84> d(new MetalDevice84());
    if (!d->init(why, fast)) return nullptr;
    return std::unique_ptr<MfmDevice84>(d.release());
}

}  // namespace mfm84
