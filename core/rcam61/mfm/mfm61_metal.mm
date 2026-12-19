// mfm61_metal.mm - Metal device of the RCam 6.1 MFM engine, the FAST path (see mfm61_device.h / mfm61_metal.h).
//
// Kernels: gpu/Mfm61Kernels.metal + its headers, embedded as mfm61_metal_src.h (generated from core/rcam61/mfm/gpu/)
// and compiled HERE at run time with "#define SB61_FAST 1" prepended (native sqrt / rsqrt / exp2 / division, hardware
// fp16 conversions, float texture filtering with the reference's 8-bit sub-texel weights) and fast math on. The Handheld
// MFSR merge kernels (gpu/mfm61_hhsr.h) are compiled only for a device made with them (hhsr); otherwise
// "#define SB61_NO_HHSR 1" leaves the source the 6.1 kernels alone.
// Buffers: shared storage (unified memory: the CPU writes inputs and reads outputs in place), default hazard tracking.
// All dispatches go to one serial compute encoder per command buffer, so each dispatch sees the previous one's writes;
// command buffers of the one queue run in commit order. commit() ends and commits the command buffer; wait() waits for
// every committed one, wait_oldest() for the oldest (double-buffered merge bands).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm61_metal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "mfm61_metal_src.h"

namespace mfm61 {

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

class MetalDevice61 : public MfmDevice61 {
public:
    bool init(std::string *why, bool hhsr) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
        const std::string gpu = ns_text(dev_.name);
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { if (why) *why = "GPU older than Apple4: " + gpu; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue on " + gpu; return false; }
        NSMutableString *src = [NSMutableString string];
        [src appendString:@"#define SB61_FAST 1\n"];
        if (!hhsr) [src appendString:@"#define SB61_NO_HHSR 1\n"];
        for (int i = 0; kMfm61MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm61MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = YES;
#pragma clang diagnostic pop
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            if (why) *why = "6.1 MFM kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(err);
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
        k_[0] = pso(@"sb61_k_guide");
        k_[1] = pso(@"sb61_k_reject");
        k_[2] = pso(@"sb61_k_dilate");
        k_[3] = pso(@"sb61_k_accum");
        k_[4] = pso(@"sb61_k_merge");
        k_[5] = pso(@"sb61_k_basemerge");
        k_[6] = pso(@"sb61_k_denoise");
        if (hhsr) {
            k_[7] = pso(@"sb61_k_hh_precision");
            k_[8] = pso(@"sb61_k_hh_fusion");
            k_[9] = pso(@"sb61_k_hh_resolve");
        }
        for (int i = 0; i < (hhsr ? 10 : 7); ++i)
            if (!k_[i]) {
                if (why) *why = "6.1 MFM pipeline creation failed on " + gpu + ": " + pso_err;
                return false;
            }
        return true;
    }
    ~MetalDevice61() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return "Metal (fast)"; }

    SbBuf61 alloc(size_t bytes) override {
        const size_t n = std::max<size_t>(bytes, 16);
        if (n > (size_t)dev_.maxBufferLength) {
            note("buffer of " + std::to_string(n) + " B exceeds maxBufferLength");
            return SbBuf61();
        }
        id<MTLBuffer> b = [dev_ newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
        if (!b) {
            note("newBufferWithLength(" + std::to_string(n) + ") returned nil");
            return SbBuf61();
        }
        std::memset(b.contents, 0, b.length);   // the engine relies on zero-filled buffers (accumulated weights)
        SbBuf61 r;
        r.handle = (__bridge_retained void *)b;
        r.cpu = b.contents;
        r.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return r;
    }
    void release(SbBuf61 &b) override {
        if (b.handle) {
            id<MTLBuffer> m = (__bridge_transfer id<MTLBuffer>)b.handle;
            m = nil;
            cur_ -= b.bytes;
        }
        b = SbBuf61();
    }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

    void guide(const Sb61GuideP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 lut, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 g, SbBuf61 cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_[0], &p, sizeof p);
        bind(e, {alu, pk, lut, tcx, tcy, g, cov});
        dispatch(e, k_[0], p.GW, p.GH);
    }
    void reject(const Sb61RejectP &p, SbBuf61 alu, SbBuf61 bg, SbBuf61 ag, SbBuf61 flow, SbBuf61 unb, SbBuf61 lut, SbBuf61 tcx,
                SbBuf61 tcy, SbBuf61 rej) override {
        id<MTLComputeCommandEncoder> e = enc(k_[1], &p, sizeof p);
        bind(e, {alu, bg, ag, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, k_[1], p.GW, p.GH);
    }
    void dilate(const Sb61DilateP &p, SbBuf61 alu, SbBuf61 rej, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 dil) override {
        id<MTLComputeCommandEncoder> e = enc(k_[2], &p, sizeof p);
        bind(e, {alu, rej, tcx, tcy, dil});
        dispatch(e, k_[2], p.GW, p.GH);
    }
    void accum(const Sb61AccumP &p, SbBuf61 alu, SbBuf61 dil, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 accw) override {
        id<MTLComputeCommandEncoder> e = enc(k_[3], &p, sizeof p);
        bind(e, {alu, dil, tcx, tcy, accw});
        dispatch(e, k_[3], p.GW, p.GH);
    }
    void merge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov, SbBuf61 dil, SbBuf61 flow, SbBuf61 tox, SbBuf61 toy,
               SbBuf61 acc) override {
        id<MTLComputeCommandEncoder> e = enc(k_[4], &p, sizeof p);
        bind(e, {alu, pk, cov, dil, flow, tox, toy, acc});
        dispatch(e, k_[4], p.VW, p.rows);
    }
    void basemerge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov0, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 acc,
                   SbBuf61 pl) override {
        id<MTLComputeCommandEncoder> e = enc(k_[5], &p, sizeof p);
        bind(e, {alu, pk, cov0, accw, tox, toy, acc, pl});
        dispatch(e, k_[5], p.VW, p.rows);
    }
    void denoise(const Sb61DenoiseP &p, SbBuf61 alu, SbBuf61 in, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_[6], &p, sizeof p);
        bind(e, {alu, in, accw, tox, toy, out});
        dispatch(e, k_[6], p.VW, p.rows);
    }
    void hh_precision(const Sb61HhP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 lut, SbBuf61 prec) override {
        if (!hh_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(k_[7], &p, sizeof p);
        bind(e, {dn, dn, dnl, lut, prec});   // buffer(1) = the ALU slot, unused by the fast kernels
        dispatch(e, k_[7], p.gw, p.prows);
    }
    void hh_fusion(const Sb61HhP &p, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow, SbBuf61 mask, SbBuf61 prec, SbBuf61 tox,
                   SbBuf61 toy, SbBuf61 num, SbBuf61 den) override {
        if (!hh_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(k_[8], &p, sizeof p);
        bind(e, {alu, dn, dnl, flow, mask, prec, tox, toy, num, den});
        dispatch(e, k_[8], p.ow, p.rows);
    }
    void hh_resolve(const Sb61HhP &p, SbBuf61 num, SbBuf61 den, SbBuf61 out) override {
        if (!hh_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(k_[9], &p, sizeof p);
        bind(e, {num, num, den, out});   // buffer(1) = the ALU slot, unused
        dispatch(e, k_[9], p.ow, p.rows);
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
        return hh_ok(why) && ok;
    }
    bool wait_oldest(std::string *why) override {
        commit();
        if (inflight_.empty()) return hh_ok(why);
        id<MTLCommandBuffer> c = inflight_.front();
        inflight_.erase(inflight_.begin());
        const bool ok = finish(c, why);
        return hh_ok(why) && ok;
    }
    bool hh_ok(std::string *why) {
        if (hh_err_.empty()) return true;
        if (why) *why = hh_err_;
        return false;
    }
    bool finish(id<MTLCommandBuffer> c, std::string *why) {
        [c waitUntilCompleted];
        ++cbs_;
        const double ms = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
        if (ms > max_cb_ms_) max_cb_ms_ = ms;
        if (ms > 0.0) gpu_ms_ += ms;
        if (c.status != MTLCommandBufferStatusCompleted) {
            const std::string e = "Metal command buffer failed (status " + std::to_string((long)c.status) + "): " + ns_error_text(c.error);
            if (why) *why = e;
            note(e.substr(0, 300));
            return false;
        }
        return true;
    }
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
        if (!notes_.empty()) s += "; NOTES: " + notes_;
        return s;
    }

private:
    // the Handheld MFSR merge kernels exist only on a device made with them: a dispatch without fails the run
    bool hh_ready() {
        if (k_[7] && k_[8] && k_[9]) return true;
        if (hh_err_.empty()) hh_err_ = "the Handheld MFSR merge kernels were not compiled for this Metal device";
        return false;
    }
    id<MTLComputeCommandEncoder> enc(id<MTLComputePipelineState> k, const void *params, size_t n) {
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial dispatch type: each dispatch sees the previous ones
        [ce_ setComputePipelineState:k];
        [ce_ setBytes:params length:(NSUInteger)n atIndex:0];
        return ce_;
    }
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<SbBuf61> bufs) {
        NSUInteger i = 1;
        for (const SbBuf61 &b : bufs) {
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
    size_t cur_ = 0, peak_ = 0;
    id<MTLComputePipelineState> k_[10] = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
    std::string hh_err_;
};

}  // namespace

std::unique_ptr<MfmDevice61> make_metal_device61(std::string *why, bool hhsr) {
    std::unique_ptr<MetalDevice61> d(new MetalDevice61());
    if (!d->init(why, hhsr)) return nullptr;
    return std::unique_ptr<MfmDevice61>(d.release());
}

}  // namespace mfm61
