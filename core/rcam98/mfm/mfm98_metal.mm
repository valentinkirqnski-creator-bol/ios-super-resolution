// mfm98_metal.mm - Metal device of the RCam 9.8 MFM engine (see mfm98_device.h / mfm98_metal.h).
//
// Kernels: gpu/Mfm98Kernels.metal + its headers, embedded as mfm98_metal_src.h (tools/rcam98_mfm/gen_metal_src.py)
// and compiled HERE at run time with fast math off (fastMathEnabled = NO; on iOS 18+ also mathMode = safe and precise
// math functions): the default library Xcode builds uses fast math, which may reassociate / contract and would break
// bit-identity with the reference. The source itself also sets `fp contract(off)`.
// Buffers: shared storage (unified memory: the CPU writes inputs and reads outputs in place), default hazard tracking.
// All dispatches go to one serial compute encoder per command buffer, so each dispatch sees the previous one's writes.
// commit() ends and commits the command buffer; wait() waits for every committed one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm98_metal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "mfm98_metal_src.h"

namespace mfm98 {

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

class MetalDevice98 : public MfmDevice98 {
public:
    // fast: the SB98_FAST variant (native math, hardware-style float filtering, no ALU tables; sb98_gpu_model.h)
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
        if (fast) [src appendString:@"#define SB98_FAST 1\n"];
        for (int i = 0; kMfm98MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm98MetalSrc[i]]];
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
            if (why) *why = "9.8 MFSR kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(err);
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
        k_guide_ = pso(@"sb98_k_guide");
        k_baseref_ = pso(@"sb98_k_baseref");
        k_reject_ = pso(@"sb98_k_reject");
        k_dilate_ = pso(@"sb98_k_dilate");
        k_accum_ = pso(@"sb98_k_accum");
        k_merge_ = pso(@"sb98_k_merge");
        k_norm_ = pso(@"sb98_k_norm");
        if (!k_guide_ || !k_baseref_ || !k_reject_ || !k_dilate_ || !k_accum_ || !k_merge_ || !k_norm_) {
            if (why) *why = "9.8 MFSR pipeline creation failed on " + gpu + ": " + pso_err;
            return false;
        }
        // the resolve kernels (gpu/Mfm98Resolve.metal): their own library, ALWAYS fast math off (bit-identical to the
        // CPU resolve whichever merge variant runs)
        {
            NSMutableString *rsrc = [NSMutableString string];
            for (int i = 0; kMfm98ResolveSrc[i]; ++i) [rsrc appendString:[NSString stringWithUTF8String:kMfm98ResolveSrc[i]]];
            MTLCompileOptions *ro = [MTLCompileOptions new];
            ro.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            ro.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
            if (@available(iOS 18.0, macOS 15.0, *)) {
                ro.mathMode = MTLMathModeSafe;
                ro.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
#endif
            NSError *rerr = nil;
            id<MTLLibrary> rlib = [dev_ newLibraryWithSource:rsrc options:ro error:&rerr];
            if (!rlib) {
                if (why) *why = "9.8 MFSR resolve kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(rerr);
                return false;
            }
            lib = rlib;   // pso() looks the functions up in `lib`
            k_res_green_ = pso(@"sb98_k_res_green");
            k_res_output_ = pso(@"sb98_k_res_output");
            if (!k_res_green_ || !k_res_output_) {
                if (why) *why = "9.8 MFSR resolve pipeline creation failed on " + gpu + ": " + pso_err;
                return false;
            }
        }
        return true;
    }
    ~MetalDevice98() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return fast_ ? "Metal (fast)" : "Metal (exact)"; }

    SbBuf98 alloc(size_t bytes) override {
        const size_t n = std::max<size_t>(bytes, 16);
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return SbBuf98();
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return SbBuf98();
        }
        std::memset(b.contents, 0, b.length);   // the engine relies on zero-filled buffers (accumulated mask)
        SbBuf98 r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = b.contents;
        r.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return r;
    }
    void release(SbBuf98 &b) override {
        if (b.handle) {
            id<MTLBuffer> m = (__bridge_transfer id<MTLBuffer>)b.handle;
            m = nil;
            cur_ -= b.bytes;
        }
        b = SbBuf98();
    }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

    void guide(const Sb98GuideP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 lut, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 g, SbBuf98 cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_guide_, &p, sizeof p);
        bind(e, {alu, raw, lut, tcx, tcy, g, cov});
        dispatch(e, k_guide_, p.GW, p.GH);
    }
    void baseref(const Sb98BaseRefP &p, SbBuf98 alu, SbBuf98 guide0, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_baseref_, &p, sizeof p);
        bind(e, {alu, guide0, tcx, tcy, out});
        dispatch(e, k_baseref_, p.GW, p.GH);
    }
    void reject(const Sb98RejectP &p, SbBuf98 alu, SbBuf98 baseref, SbBuf98 alt, SbBuf98 flow, SbBuf98 unb, SbBuf98 lut, SbBuf98 tcx,
                SbBuf98 tcy, SbBuf98 rej) override {
        id<MTLComputeCommandEncoder> e = enc(k_reject_, &p, sizeof p);
        bind(e, {alu, baseref, alt, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, k_reject_, p.GW, p.GH);
    }
    void dilate(const Sb98DilateP &p, SbBuf98 alu, SbBuf98 rej, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 dil) override {
        id<MTLComputeCommandEncoder> e = enc(k_dilate_, &p, sizeof p);
        bind(e, {alu, rej, tqx, tqy, dil});
        dispatch(e, k_dilate_, p.QW, p.QH);
    }
    void accum(const Sb98AccumP &p, SbBuf98 alu, SbBuf98 dil, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_accum_, &p, sizeof p);
        bind(e, {alu, dil, tqx, tqy, acc});
        dispatch(e, k_accum_, p.QW, p.QH);
    }
    void merge(const Sb98MergeP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 cov, SbBuf98 dil, SbBuf98 flow, SbBuf98 tox, SbBuf98 toy,
               SbBuf98 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_merge_, &p, sizeof p);
        bind(e, {alu, raw, cov, dil, flow, tox, toy, acc});
        dispatch(e, k_merge_, p.OW, p.rows);
    }
    void norm(const Sb98NormP &p, SbBuf98 alu, SbBuf98 accum, SbBuf98 tox, SbBuf98 toy, SbBuf98 acc, SbBuf98 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_norm_, &p, sizeof p);
        bind(e, {alu, accum, tox, toy, acc, out});
        dispatch(e, k_norm_, p.OW, p.rows);
    }
    bool has_resolve() const override { return k_res_green_ != nil && k_res_output_ != nil; }
    void resolve(const Sb98ResolveP &p, SbBuf98 norm, SbBuf98 g, SbBuf98 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_res_green_, &p, sizeof p);
        bind(e, {norm, g});   // tex = buffer(1), g = buffer(2) (no ALU blob)
        dispatch(e, k_res_green_, p.gw, p.gh);
        e = enc(k_res_output_, &p, sizeof p);
        bind(e, {norm, g, out});
        dispatch(e, k_res_output_, p.W, p.rows);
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
        for (id<MTLCommandBuffer> c : inflight_) ok = finish(c, why) && ok;
        inflight_.clear();
        return ok;
    }
    bool wait_oldest(std::string *why) override {
        commit();
        if (inflight_.empty()) return true;
        id<MTLCommandBuffer> c = inflight_.front();
        inflight_.erase(inflight_.begin());
        return finish(c, why);
    }
    bool finish(id<MTLCommandBuffer> c, std::string *why) {
        bool ok = true;
        {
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
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<SbBuf98> bufs) {
        NSUInteger i = 1;
        for (const SbBuf98 &b : bufs) {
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
                                k_merge_ = nil, k_norm_ = nil, k_res_green_ = nil, k_res_output_ = nil;
};

}  // namespace

std::unique_ptr<MfmDevice98> make_metal_device(std::string *why, bool fast) {
    std::unique_ptr<MetalDevice98> d(new MetalDevice98());
    if (!d->init(why, fast)) return nullptr;
    return std::unique_ptr<MfmDevice98>(d.release());
}

}  // namespace mfm98
