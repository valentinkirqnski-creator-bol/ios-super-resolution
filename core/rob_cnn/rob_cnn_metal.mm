// rob_cnn_metal.mm - the CNN Robustness network on Metal (rob_cnn.h Gpu). The kernel body is rob_cnn_net.inc, the
// SAME text the PC compiles as C++ (rob_cnn.cpp), here stringized and compiled at run time with fast math off.
// Buffers: shared storage (unified memory: the CPU writes the guides in place and reads the weights back). The
// library and pipeline compile once per process; each burst gets its own buffers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "rob_cnn.h"
#include "rob_cnn_weights.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

namespace robcnn {

namespace {

#define ROBCNN_EMIT(...) static const char *kNetSrc = #__VA_ARGS__;
#include "rob_cnn_net.inc"
#undef ROBCNN_EMIT

const char *kPrelude =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define RC_INLINE inline\n"
    "#define RC_IN device const float *\n"
    "#define RC_WP constant float *\n"
    "#define rc_exp(v) exp(v)\n"
    "#define rc_log(v) log(v)\n"
    "#define rc_log2(v) log2(v)\n"
    "#define rc_sqrt(v) sqrt(v)\n"
    "#define rc_maxf(a, b) max((float)(a), (float)(b))\n"
    "#define rc_minf(a, b) min((float)(a), (float)(b))\n"
    "#define rc_clampi(v, lo, hi) min(max((int)(v), (int)(lo)), (int)(hi))\n";

const char *kKernel =
    "\nstruct RcP { int GW; int GH; float g0; float g1; float g2; float S; float O; };\n"
    "kernel void robcnn_k(constant RcP &p [[buffer(0)]], device const float *R [[buffer(1)]],\n"
    "                     device const float *C [[buffer(2)]], device const float *Z [[buffer(3)]],\n"
    "                     constant float *W [[buffer(4)]], device float *out [[buffer(5)]],\n"
    "                     uint2 gid [[thread_position_in_grid]]) {\n"
    "    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;\n"
    "    out[(int)gid.y * p.GW + (int)gid.x] = rc_pixel((int)gid.x, (int)gid.y, p.GW, p.GH, p.g0, p.g1, p.g2, p.S, p.O,\n"
    "                                                   R, C, Z, W);\n"
    "}\n";

struct RcP {
    int GW, GH;
    float g0, g1, g2, S, O;
};

std::string ns_error_text(NSError *e) {
    if (!e) return std::string("(no NSError)");
    NSString *s = [NSString stringWithFormat:@"%@ code %ld: %@", e.domain, (long)e.code,
                                             e.localizedDescription ? e.localizedDescription : @""];
    const char *u = s.UTF8String;
    return u ? std::string(u) : std::string("(unprintable NSError)");
}

// process-wide: device, queue, pipeline, the weights buffer
struct Shared {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> weights = nil;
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
            [src appendString:[NSString stringWithUTF8String:kNetSrc]];
            [src appendString:[NSString stringWithUTF8String:kKernel]];
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
            NSError *err = nil;
            id<MTLLibrary> lib = [s.dev newLibraryWithSource:src options:opt error:&err];
            if (!lib) { s.error = "kernel did not compile: " + ns_error_text(err); return; }
            id<MTLFunction> f = [lib newFunctionWithName:@"robcnn_k"];
            if (!f) { s.error = "kernel function missing"; return; }
            s.pso = [s.dev newComputePipelineStateWithFunction:f error:&err];
            if (!s.pso) { s.error = "pipeline state: " + ns_error_text(err); return; }
            s.weights = [s.dev newBufferWithBytes:kWeights length:sizeof kWeights options:MTLResourceStorageModeShared];
            if (!s.weights) { s.error = "weights buffer"; return; }
        }
    });
    return s;
}

class MetalGpu : public Gpu {
public:
    bool init(int GW, int GH, std::string *why) {
        Shared &s = shared();
        if (!s.pso) { if (why) *why = s.error; return false; }
        GW_ = GW; GH_ = GH;
        const NSUInteger n = (NSUInteger)GW * (NSUInteger)GH * sizeof(float);
        r_ = [s.dev newBufferWithLength:3 * n options:MTLResourceStorageModeShared];
        c_ = [s.dev newBufferWithLength:3 * n options:MTLResourceStorageModeShared];
        z_ = [s.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        o_ = [s.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!r_ || !c_ || !z_ || !o_) { if (why) *why = "out of GPU memory (" + std::to_string((unsigned long long)(8 * n)) + " B)"; return false; }
        return true;
    }
    float *R() override { return (float *)r_.contents; }
    float *C() override { return (float *)c_.contents; }
    float *Z() override { return (float *)z_.contents; }
    float *out() override { return (float *)o_.contents; }
    const char *name() const override { return "Metal"; }
    bool run(const float g[3], float S, float O, std::string *why) override {
        Shared &s = shared();
        bool ok = true;
        @autoreleasepool {
            RcP p{GW_, GH_, g[0], g[1], g[2], S, O};
            id<MTLCommandBuffer> cb = [s.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:s.pso];
            [e setBytes:&p length:sizeof p atIndex:0];
            [e setBuffer:r_ offset:0 atIndex:1];
            [e setBuffer:c_ offset:0 atIndex:2];
            [e setBuffer:z_ offset:0 atIndex:3];
            [e setBuffer:s.weights offset:0 atIndex:4];
            [e setBuffer:o_ offset:0 atIndex:5];
            const NSUInteger tw = s.pso.threadExecutionWidth;
            const NSUInteger th = std::max<NSUInteger>(1, s.pso.maxTotalThreadsPerThreadgroup / tw);
            [e dispatchThreads:MTLSizeMake((NSUInteger)GW_, (NSUInteger)GH_, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                ok = false;
                if (why) *why = "command buffer failed (status " + std::to_string((long)cb.status) + "): " + ns_error_text(cb.error);
            }
        }
        return ok;
    }

private:
    int GW_ = 0, GH_ = 0;
    id<MTLBuffer> r_ = nil, c_ = nil, z_ = nil, o_ = nil;
};

}  // namespace

std::unique_ptr<Gpu> make_metal(int GW, int GH, std::string *why) {
    std::unique_ptr<MetalGpu> g(new MetalGpu());
    if (!g->init(GW, GH, why)) return nullptr;
    return std::unique_ptr<Gpu>(g.release());
}

}  // namespace robcnn
