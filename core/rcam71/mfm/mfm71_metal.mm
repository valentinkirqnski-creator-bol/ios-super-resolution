// mfm71_metal.mm - Metal device of the RCam 7.1 MFM merge (see mfm71_device.h), modelled on the 8.4 engine's
// mfm84_metal.mm.
//
// Kernels: gpu/Mfm71Kernels.metal + its headers, embedded as mfm71_metal_src.h (tools/rcam71_mfm/gen_metal_src71.py)
// and compiled HERE at run time with fast math off (fastMathEnabled = NO; on iOS 18+ SDKs also mathMode = safe and
// precise math functions): Xcode's default library uses fast math, which may reassociate / contract and would break
// bit-identity with the CPU emulation. The source itself also sets `fp contract(off)`.
// Buffers: shared storage (unified memory), default hazard tracking. All dispatches go to one serial compute encoder
// per command buffer, so each dispatch sees the previous one's writes. commit() ends and commits the command buffer;
// wait() waits for every committed one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm71_device.h"

#include <algorithm>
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
        NSMutableString *src = [NSMutableString string];
        for (int i = 0; kMfm71MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm71MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
        if (@available(iOS 18.0, macOS 15.0, *)) {   // Xcode 16+ SDK
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
#endif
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
        k_guide_ = pso(@"sb71_k_guide");
        k_baseref_ = pso(@"sb71_k_baseref");
        k_reject_ = pso(@"sb71_k_reject");
        k_dilate_ = pso(@"sb71_k_dilate");
        k_accum_ = pso(@"sb71_k_accum");
        k_merge_ = pso(@"sb71_k_merge");
        k_norm_ = pso(@"sb71_k_norm");
        if (!k_guide_ || !k_baseref_ || !k_reject_ || !k_dilate_ || !k_accum_ || !k_merge_ || !k_norm_) {
            if (why) *why = "7.1 merge pipeline creation failed on " + gpu + ": " + pso_err;
            return false;
        }
        gpu_name_ = gpu;
        return true;
    }
    ~MetalDevice71() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return "Metal"; }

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
        std::memset(b.contents, 0, b.length);   // the merge relies on zero-filled accumulators / masks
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

    void guide(const Sb71GuideP &p, Buf71 alu, Buf71 raw, Buf71 lut, Buf71 tcx, Buf71 tcy, Buf71 g, Buf71 cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_guide_, &p, sizeof p);
        bind(e, {alu, raw, lut, tcx, tcy, g, cov});
        dispatch(e, k_guide_, p.GW, p.GH);
    }
    void baseref(const Sb71BaseRefP &p, Buf71 alu, Buf71 guide0, Buf71 tcx, Buf71 tcy, Buf71 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_baseref_, &p, sizeof p);
        bind(e, {alu, guide0, tcx, tcy, out});
        dispatch(e, k_baseref_, p.GW, p.GH);
    }
    void reject(const Sb71RejectP &p, Buf71 alu, Buf71 baseref, Buf71 alt, Buf71 flow, Buf71 unb, Buf71 lut, Buf71 tcx, Buf71 tcy,
                Buf71 rej) override {
        id<MTLComputeCommandEncoder> e = enc(k_reject_, &p, sizeof p);
        bind(e, {alu, baseref, alt, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, k_reject_, p.GW, p.GH);
    }
    void dilate(const Sb71DilateP &p, Buf71 alu, Buf71 rej, Buf71 tcx, Buf71 tcy, Buf71 dil) override {
        id<MTLComputeCommandEncoder> e = enc(k_dilate_, &p, sizeof p);
        bind(e, {alu, rej, tcx, tcy, dil});
        dispatch(e, k_dilate_, p.GW, p.GH);
    }
    void accum(const Sb71AccumP &p, Buf71 alu, Buf71 dil, Buf71 tcx, Buf71 tcy, Buf71 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_accum_, &p, sizeof p);
        bind(e, {alu, dil, tcx, tcy, acc});
        dispatch(e, k_accum_, p.GW, p.GH);
    }
    void merge(const Sb71MergeP &p, Buf71 alu, Buf71 raw, Buf71 cov, Buf71 dil, Buf71 flow, Buf71 tcx, Buf71 tcy, Buf71 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_merge_, &p, sizeof p);
        bind(e, {alu, raw, cov, dil, flow, tcx, tcy, acc});
        dispatch(e, k_merge_, p.OW, p.rows);
    }
    void norm(const Sb71NormP &p, Buf71 alu, Buf71 accum, Buf71 tcx, Buf71 tcy, Buf71 acc, Buf71 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_norm_, &p, sizeof p);
        bind(e, {alu, accum, tcx, tcy, acc, out});
        dispatch(e, k_norm_, p.W, p.rows);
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
                const std::string e = "Metal command buffer failed (status " + std::to_string((long)c.status) + "): " + ns_error_text71(c.error);
                if (why) *why = e;
                note(e.substr(0, 300));
            }
        }
        inflight_.clear();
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
    id<MTLComputeCommandEncoder> enc(id<MTLComputePipelineState> k, const void *params, size_t n) {
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial dispatch type: each dispatch sees the previous ones
        [ce_ setComputePipelineState:k];
        [ce_ setBytes:params length:(NSUInteger)n atIndex:0];
        return ce_;
    }
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<Buf71> bufs) {
        NSUInteger i = 1;
        for (const Buf71 &b : bufs) {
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
    std::string notes_, gpu_name_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    size_t cur_ = 0, peak_ = 0;
    id<MTLComputePipelineState> k_guide_ = nil, k_baseref_ = nil, k_reject_ = nil, k_dilate_ = nil, k_accum_ = nil,
                                k_merge_ = nil, k_norm_ = nil;
};

}  // namespace

std::unique_ptr<MfmDevice71> make_metal_device71(std::string *why) {
    std::unique_ptr<MetalDevice71> d(new MetalDevice71());
    if (!d->init(why)) return nullptr;
    return std::unique_ptr<MfmDevice71>(d.release());
}

}  // namespace mfm71
