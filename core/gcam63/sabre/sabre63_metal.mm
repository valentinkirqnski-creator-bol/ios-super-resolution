// sabre63_metal.mm - Metal device of the GCam 6.3 SABRE engine (see sabre63_device.h / sabre63_metal.h).
//
// Kernels: gpu/Sabre63Kernels.metal + its headers, embedded as sabre63_metal_src.h (tools/gcam63_sabre/gen_metal_src.py)
// and compiled HERE at run time with fast math off (fastMathEnabled = NO; on iOS 18+ also mathMode = safe and
// precise math functions): the default library Xcode builds uses fast math, which may reassociate / contract and
// would break bit-identity with the reference. The source itself also sets `fp contract(off)`.
// Buffers: shared storage (unified memory: the CPU writes inputs and reads outputs in place), default hazard
// tracking. All dispatches go to one serial compute encoder per command buffer, so each dispatch sees the previous
// one's writes. commit() ends and commits the command buffer; wait() waits for every committed one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sabre63_metal.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <cstring>
#include <vector>

#include "sabre63_metal_src.h"

namespace sabre63 {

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

class MetalDevice : public SabreDevice {
public:
    // fast: the SB_FAST variant (native math, hardware-style float filtering, no ALU tables; sb_gpu_model.h) compiled
    // with fast math; else the exact GPU model with fast math off
    bool init(std::string *why, bool fast) {
        fast_ = fast;
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
        const std::string gpu = ns_text(dev_.name);
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { if (why) *why = "GPU older than Apple4: " + gpu; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue on " + gpu; return false; }
        NSMutableString *src = [NSMutableString string];
        if (fast) [src appendString:@"#define SB_FAST 1\n"];
        for (int i = 0; kSabre63MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kSabre63MetalSrc[i]]];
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
            if (why) *why = "SABRE kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(err);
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
        k_guide_ = pso(@"sb_k_guide");
        k_baseref_ = pso(@"sb_k_baseref");
        k_reject_ = pso(@"sb_k_reject");
        k_dilate_ = pso(@"sb_k_dilate");
        k_accum_ = pso(@"sb_k_accum");
        k_merge_ = pso(@"sb_k_merge");
        k_norm_ = pso(@"sb_k_norm");
        if (!k_guide_ || !k_baseref_ || !k_reject_ || !k_dilate_ || !k_accum_ || !k_merge_ || !k_norm_) {
            if (why) *why = "SABRE pipeline creation failed on " + gpu + ": " + pso_err;
            return false;
        }
        return true;
    }
    ~MetalDevice() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return fast_ ? "Metal (fast)" : "Metal (exact)"; }

    SbBuf alloc(size_t bytes) override {
        const size_t n = std::max<size_t>(bytes, 16);
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return SbBuf();
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return SbBuf();
        }
        std::memset(b.contents, 0, b.length);   // the engine relies on zero-filled buffers (accumulated mask)
        SbBuf r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = b.contents;
        r.bytes = bytes;
        return r;
    }
    SbBuf wrap(const void *data, size_t bytes) override {
        // the ALU blob is a page-aligned read-only mapping of whole pages (sabre63_alu.h): no copy
        id<MTLBuffer> b = [dev_ newBufferWithBytesNoCopy:const_cast<void *>(data) length:(NSUInteger)bytes
                                                 options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) {
            note("ALU blob: no-copy buffer refused, copied");
            b = [dev_ newBufferWithBytes:data length:(NSUInteger)bytes options:MTLResourceStorageModeShared];
        }
        if (!b) {
            note("ALU blob: buffer of " + std::to_string(bytes) + " B could not be created");
            return SbBuf();
        }
        SbBuf r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = const_cast<void *>(data);
        r.bytes = bytes;
        return r;
    }
    void release(SbBuf &b) override {
        if (b.handle) {
            id<MTLBuffer> m = (__bridge_transfer id<MTLBuffer>)b.handle;
            m = nil;
        }
        b = SbBuf();
    }

    void guide(const SbGuideP &p, SbBuf alu, SbBuf raw, SbBuf lut, SbBuf tcx, SbBuf tcy, SbBuf g, SbBuf cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_guide_, &p, sizeof p);
        bind(e, {alu, raw, lut, tcx, tcy, g, cov});
        dispatch(e, k_guide_, p.GW, p.GH);
    }
    void baseref(const SbBaseRefP &p, SbBuf alu, SbBuf guide0, SbBuf tcx, SbBuf tcy, SbBuf out) override {
        id<MTLComputeCommandEncoder> e = enc(k_baseref_, &p, sizeof p);
        bind(e, {alu, guide0, tcx, tcy, out});
        dispatch(e, k_baseref_, p.GW, p.GH);
    }
    void reject(const SbRejectP &p, SbBuf alu, SbBuf baseref, SbBuf alt, SbBuf flow, SbBuf unb, SbBuf lut, SbBuf tcx, SbBuf tcy,
                SbBuf rej) override {
        id<MTLComputeCommandEncoder> e = enc(k_reject_, &p, sizeof p);
        bind(e, {alu, baseref, alt, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, k_reject_, p.GW, p.GH);
    }
    void dilate(const SbDilateP &p, SbBuf alu, SbBuf rej, SbBuf tcx, SbBuf tcy, SbBuf dil) override {
        id<MTLComputeCommandEncoder> e = enc(k_dilate_, &p, sizeof p);
        bind(e, {alu, rej, tcx, tcy, dil});
        dispatch(e, k_dilate_, p.GW, p.GH);
    }
    void accum(const SbAccumP &p, int gw, int gh, SbBuf alu, SbBuf dil, SbBuf acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_accum_, &p, sizeof p);
        bind(e, {alu, dil, acc});
        [e setBytes:&gw length:sizeof gw atIndex:4];
        dispatch(e, k_accum_, gw, gh);
    }
    void merge(const SbMergeP &p, SbBuf alu, SbBuf raw, SbBuf cov, SbBuf dil, SbBuf flow, SbBuf tcx, SbBuf tcy, SbBuf acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_merge_, &p, sizeof p);
        bind(e, {alu, raw, cov, dil, flow, tcx, tcy, acc});
        dispatch(e, k_merge_, p.OW, p.rows);
    }
    void norm(const SbNormP &p, SbBuf alu, SbBuf accum, SbBuf tcx, SbBuf tcy, SbBuf acc, SbBuf out) override {
        id<MTLComputeCommandEncoder> e = enc(k_norm_, &p, sizeof p);
        bind(e, {alu, accum, tcx, tcy, acc, out});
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
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<SbBuf> bufs) {
        NSUInteger i = 1;
        for (const SbBuf &b : bufs) {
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
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> ce_ = nil;
    std::vector<id<MTLCommandBuffer>> inflight_;
    std::string notes_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    bool fast_ = false;
    id<MTLComputePipelineState> k_guide_ = nil, k_baseref_ = nil, k_reject_ = nil, k_dilate_ = nil, k_accum_ = nil,
                                k_merge_ = nil, k_norm_ = nil;
};

}  // namespace

std::unique_ptr<SabreDevice> make_metal_device(std::string *why, bool fast) {
    std::unique_ptr<MetalDevice> d(new MetalDevice());
    if (!d->init(why, fast)) return nullptr;
    return std::unique_ptr<SabreDevice>(d.release());
}

}  // namespace sabre63
