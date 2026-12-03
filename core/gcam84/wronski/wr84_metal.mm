// wr84_metal.mm - Metal device of the Wronski merge on GCam 8.4 (see wr84_merge.h / wr84_metal.h).
//
// Kernels: Wronski84Kernels.metal + wr84_shared.h + the SABRE port's sb84_*.h, embedded as wr84_metal_src.h
// (tools/gcam84_wronski/gen_metal_src.py), compiled HERE at run time with fast math off (as sabre84_metal.mm).
// Buffers: the SABRE engine's shared-storage MTLBuffers (SbBuf84::handle), created on MTLCreateSystemDefaultDevice(),
// the device this file uses too. Own command queue: the engine calls this device only while the SABRE device is idle,
// and waits for it (merge_band commits + waits per band) before the CPU reads the results.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "wr84_metal.h"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <vector>

#include "wr84_metal_src.h"

namespace wr84 {

namespace {

std::string ns_text(NSString *s) {
    const char *u = s ? s.UTF8String : nullptr;
    return u ? std::string(u) : std::string();
}
std::string ns_error_text(NSError *e) {
    if (!e) return std::string("(no NSError)");
    NSMutableString *s = [NSMutableString stringWithFormat:@"%@ code %ld: %@", e.domain, (long)e.code,
                                                           e.localizedDescription ? e.localizedDescription : @""];
    if (e.localizedFailureReason.length) [s appendFormat:@"\nreason: %@", e.localizedFailureReason];
    return ns_text(s);
}

class MetalDevice84 : public Device84 {
public:
    bool init(std::string *why) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device"; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue"; return false; }
        NSMutableString *src = [NSMutableString string];
        for (int i = 0; kWronski84MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kWronski84MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
        if (@available(iOS 18.0, macOS 15.0, *)) {
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
#endif
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            if (why) *why = "Wronski merge kernels did not compile:\n" + ns_error_text(err);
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
        k_cov_ = pso(@"wr84_k_cov");
        k_comp_ = pso(@"wr84_k_comp");
        k_ref_ = pso(@"wr84_k_ref");
        k_norm_ = pso(@"wr84_k_norm");
        if (!k_cov_ || !k_comp_ || !k_ref_ || !k_norm_) {
            if (why) *why = "Wronski merge pipeline creation failed: " + pso_err;
            return false;
        }
        return true;
    }
    ~MetalDevice84() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return "Metal"; }
    void cov(const Wr84CovP &p, SbBuf84 raw, SbBuf84 cov) override {
        id<MTLComputeCommandEncoder> e = enc(k_cov_, &p, sizeof p);
        bind(e, {raw, cov});
        dispatch(e, k_cov_, p.GW, p.GH);
    }
    void comp(const Wr84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 flow, SbBuf84 dil, SbBuf84 tox, SbBuf84 toy,
              SbBuf84 nd) override {
        id<MTLComputeCommandEncoder> e = enc(k_comp_, &p, sizeof p);
        bind(e, {alu, raw, cov, flow, dil, tox, toy, nd});
        dispatch(e, k_comp_, p.OW, p.rows);
    }
    void ref(const Wr84MergeP &p, SbBuf84 raw, SbBuf84 cov, SbBuf84 nd) override {
        id<MTLComputeCommandEncoder> e = enc(k_ref_, &p, sizeof p);
        bind(e, {raw, cov, nd});
        dispatch(e, k_ref_, p.OW, p.rows);
    }
    void norm(const Wr84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 out) override {
        id<MTLComputeCommandEncoder> e = enc(k_norm_, &p, sizeof p);
        bind(e, {alu, accum, tox, toy, nd, out});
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
            if (c.status != MTLCommandBufferStatusCompleted) {
                ok = false;
                if (why) *why = "Metal command buffer failed (Wronski merge): " + ns_error_text(c.error);
            }
        }
        inflight_.clear();
        return ok;
    }

private:
    id<MTLComputeCommandEncoder> enc(id<MTLComputePipelineState> k, const void *params, size_t n) {
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial: each dispatch sees the previous ones (same nd buffer)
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
    static void dispatch(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> k, int w, int h) {
        if (w <= 0 || h <= 0) return;
        const NSUInteger tw = k.threadExecutionWidth;
        const NSUInteger th = std::max<NSUInteger>(1, k.maxTotalThreadsPerThreadgroup / tw);
        [e dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }

    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> ce_ = nil;
    std::vector<id<MTLCommandBuffer>> inflight_;
    id<MTLComputePipelineState> k_cov_ = nil, k_comp_ = nil, k_ref_ = nil, k_norm_ = nil;
};

}  // namespace

std::unique_ptr<Device84> make_metal_device(std::string *why) {
    std::unique_ptr<MetalDevice84> d(new MetalDevice84());
    if (!d->init(why)) return nullptr;
    return std::unique_ptr<Device84>(d.release());
}

}  // namespace wr84
