// ssr_metal.mm - the SSR merge's device on Metal (ssr_engine.h Dev). The kernels are ssr_kernels.inc, the SAME text
// the PC runs as C++ (ssr_twin.cpp), stringized here and compiled at run time with fast math off, the safe math mode
// (iOS 18+) and fp contract off, so the phone's results are the PC's bit for bit. Buffers are shared storage (unified
// memory): the engine reads / writes them in place between syncs. Dispatches queue on one serial compute encoder (each
// sees the previous one's writes); sync commits and waits.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ssr_engine.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace hhsr {
namespace ssr {

namespace {

#define SSR_EMIT(...) static const char *kParamsSrc = #__VA_ARGS__;
#include "ssr_params.inc"
#undef SSR_EMIT
#define SSR_EMIT(...) static const char *kKernelsSrc = #__VA_ARGS__;
#include "ssr_kernels.inc"
#undef SSR_EMIT

const char *kPrelude =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma METAL fp math_mode(safe)\n"
    "#pragma METAL fp contract(off)\n"
    "#define SSR_INLINE inline\n"
    "#define SSR_CDEV device const\n"
    "#define SSR_PARAM constant\n"
    "#define SSR_DEV device\n"
    "#define SSR_TP thread float *\n"
    "#define SSR_U32 uint\n"
    "#define SSR_U16 ushort\n"
    "#define ssr_fbits(v) as_type<uint>((float)(v))\n"
    "#define ssr_bitsf(v) as_type<float>((uint)(v))\n"
    "#define ssr_floor(v) metal::floor((float)(v))\n"
    "#define ssr_fma(a, b, c) metal::fma((float)(a), (float)(b), (float)(c))\n"
    "#define ssr_sqrt_native(v) metal::precise::sqrt((float)(v))\n";

// one entry point per kernel; buffer(0) = the uniforms, then the buffers in ssr_engine.h order
const char *kEntries =
    "\n#define SSR_GUARD if (g.x >= n.x || g.y >= n.y) return;\n"
    "kernel void ssr_guide(constant SsrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],\n"
    "    device const float *dnl [[buffer(2)]], device const float *lut [[buffer(3)]], device float *out [[buffer(4)]],\n"
    "    uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_guide((int)g.x, (int)g.y, dn, dnl, lut, &p, out); }\n"
    "kernel void ssr_blur(constant SsrP &p [[buffer(0)]], device const float *st [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]], uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_blur_stats((int)g.x, (int)g.y, st, &p, out); }\n"
    "kernel void ssr_reject(constant SsrP &p [[buffer(0)]], device const float *rs [[buffer(1)]],\n"
    "    device const float *st [[buffer(2)]], device const float *fl [[buffer(3)]], device const float *lut [[buffer(4)]],\n"
    "    device const float *unb [[buffer(5)]], device float *out [[buffer(6)]],\n"
    "    uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_reject((int)g.x, (int)g.y, rs, st, fl, lut, unb, &p, out); }\n"
    "kernel void ssr_dilate(constant SsrP &p [[buffer(0)]], device const float *rej [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]], device float *acc [[buffer(3)]],\n"
    "    uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_dilate((int)g.x, (int)g.y, rej, &p, out, acc); }\n"
    "kernel void ssr_precision(constant SsrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],\n"
    "    device const float *dnl [[buffer(2)]], device const float *lut [[buffer(3)]], device float *out [[buffer(4)]],\n"
    "    uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_precision((int)g.x, (int)g.y, dn, dnl, lut, &p, out); }\n"
    "kernel void ssr_fusion(constant SsrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],\n"
    "    device const float *dnl [[buffer(2)]], device const float *fl [[buffer(3)]], device const float *pr [[buffer(4)]],\n"
    "    device const float *rob [[buffer(5)]], device const float *acc [[buffer(6)]], device float *num [[buffer(7)]],\n"
    "    device float *den [[buffer(8)]], uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
    "    SSR_GUARD ssr_k_fusion((int)g.x, (int)g.y, dn, dnl, fl, pr, rob, acc, &p, num, den); }\n";

const char *kEntryNames[(int)Kern::Count] = {"ssr_guide", "ssr_blur", "ssr_reject", "ssr_dilate", "ssr_precision",
                                             "ssr_fusion"};
const int kBufCount[(int)Kern::Count] = {4, 2, 6, 3, 4, 8};

std::string ns_error_text(NSError *e) {
    if (!e) return std::string("(no NSError)");
    NSString *s = [NSString stringWithFormat:@"%@ code %ld: %@", e.domain, (long)e.code,
                                             e.localizedDescription ? e.localizedDescription : @""];
    const char *u = s.UTF8String;
    return u ? std::string(u) : std::string("(unprintable NSError)");
}

// process-wide: device, queue, pipelines (compiled once)
struct Shared {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso[(int)Kern::Count] = {};
    std::string error;
};

Shared &shared() {
    static Shared s;
    static std::once_flag once;
    std::call_once(once, [] {
        @autoreleasepool {
            s.dev = MTLCreateSystemDefaultDevice();
            if (!s.dev) { s.error = "no Metal device"; return; }
            s.queue = [s.dev newCommandQueue];
            if (!s.queue) { s.error = "no Metal command queue"; return; }
            NSMutableString *src = [NSMutableString string];
            [src appendString:[NSString stringWithUTF8String:kPrelude]];
            [src appendString:[NSString stringWithUTF8String:kParamsSrc]];
            [src appendString:@"\n"];
            [src appendString:[NSString stringWithUTF8String:kKernelsSrc]];
            [src appendString:[NSString stringWithUTF8String:kEntries]];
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
            id<MTLLibrary> lib = [s.dev newLibraryWithSource:src options:opt error:&err];
            if (!lib) { s.error = "SSR kernels did not compile: " + ns_error_text(err); return; }
            for (int i = 0; i < (int)Kern::Count; ++i) {
                id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kEntryNames[i]]];
                if (!f) { s.error = std::string("kernel function missing: ") + kEntryNames[i]; return; }
                s.pso[i] = [s.dev newComputePipelineStateWithFunction:f error:&err];
                if (!s.pso[i]) { s.error = std::string("pipeline state ") + kEntryNames[i] + ": " + ns_error_text(err); return; }
            }
        }
    });
    return s;
}

class MetalDev : public Dev {
public:
    ~MetalDev() override {
        std::string ignore;
        sync(&ignore);
        bufs_.clear();
    }
    bool init(std::string *why) {
        Shared &s = shared();
        if (!s.pso[(int)Kern::Count - 1]) { if (why) *why = s.error; return false; }
        return true;
    }
    void *alloc(size_t bytes, std::string *why) override {
        Shared &s = shared();
        if (bytes > s.dev.maxBufferLength) {
            if (why) *why = "larger than the GPU's maxBufferLength (" + std::to_string((unsigned long long)s.dev.maxBufferLength) + " B)";
            return nullptr;
        }
        id<MTLBuffer> b = [s.dev newBufferWithLength:(bytes ? bytes : 4) options:MTLResourceStorageModeShared];
        if (!b) { if (why) *why = "out of GPU memory"; return nullptr; }
        void *p = b.contents;
        std::memset(p, 0, bytes);
        bufs_[p] = b;
        return p;
    }
    void release(void *host) override {
        // a buffer still referenced by queued work stays alive (the command buffer retains it)
        bufs_.erase(host);
    }
    const char *name() const override { return "Metal"; }
    bool dispatch(Kern k, int w, int h, const SsrP &P, void *const *b, int nb, std::string *why) override {
        Shared &s = shared();
        const int ki = (int)k;
        if (ki < 0 || ki >= (int)Kern::Count || nb != kBufCount[ki]) { if (why) *why = "kernel dispatch: wrong buffer count"; return false; }
        if (w <= 0 || h <= 0) return true;
        @autoreleasepool {
            if (!cb_) {
                cb_ = [s.queue commandBuffer];
                enc_ = [cb_ computeCommandEncoder];   // serial: each dispatch sees the previous one's writes
                if (!cb_ || !enc_) { if (why) *why = "no Metal command buffer"; cb_ = nil; enc_ = nil; return false; }
            }
            id<MTLComputePipelineState> pso = s.pso[ki];
            [enc_ setComputePipelineState:pso];
            [enc_ setBytes:&P length:sizeof P atIndex:0];
            for (int i = 0; i < nb; ++i) {
                auto it = bufs_.find(b[i]);
                if (it == bufs_.end()) {
                    if (why) *why = "kernel dispatch: buffer not from this device";
                    return false;
                }
                [enc_ setBuffer:it->second offset:0 atIndex:(NSUInteger)(i + 1)];
            }
            const NSUInteger tw = pso.threadExecutionWidth;
            const NSUInteger th = std::max<NSUInteger>(1, std::min<NSUInteger>(8, pso.maxTotalThreadsPerThreadgroup / tw));
            [enc_ dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
        }
        return true;
    }
    bool sync(std::string *why) override {
        if (!cb_) return true;
        bool ok = true;
        @autoreleasepool {
            [enc_ endEncoding];
            [cb_ commit];
            [cb_ waitUntilCompleted];
            if (cb_.status != MTLCommandBufferStatusCompleted) {
                ok = false;
                if (why) *why = "GPU command buffer failed (status " + std::to_string((long)cb_.status) + "): " + ns_error_text(cb_.error);
            }
            enc_ = nil;
            cb_ = nil;
        }
        return ok;
    }

private:
    std::unordered_map<void *, id<MTLBuffer>> bufs_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
};

}  // namespace

std::unique_ptr<Dev> make_metal_dev(std::string *why) {
    std::unique_ptr<MetalDev> d(new MetalDev());
    if (!d->init(why)) return nullptr;
    return std::unique_ptr<Dev>(d.release());
}

}  // namespace ssr
}  // namespace hhsr
