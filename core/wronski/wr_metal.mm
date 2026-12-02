// Metal path of the Wronski et al. port -- see wr_metal.h. The orchestration (what is dispatched, in
// which order, which buffers are reused) is wr_gpu_burst.h, shared with the PC mirror in tools/wronski;
// this file is the Metal device behind it: resources, command buffers, encoders and kernel bindings.
//
// Resources: GPU-only buffers / textures use private storage; the upload buffers, the output chunk
// buffers and the accumulated-map read-back are shared; the noise LUT and the unblocker grid are small
// shared textures filled once with replaceRegion. Every resource uses the default (tracked) hazard mode,
// so Metal orders the dispatches of the serial compute encoders and the command buffers of the one queue;
// the CPU writes a shared buffer only after waiting for the command buffer that last used it.
// Kernels: parameters at buffer(0) (setBytes, < 100 bytes), data buffers at buffer(1..), textures at
// texture(0..), in the order of the kernel's arguments (WronskiKernels.metal). Grids use non-uniform
// threadgroups (dispatchThreads, Apple4+ GPUs): threadExecutionWidth x (maxTotalThreads / width) for
// per-pixel kernels, threadExecutionWidth x 2 for the per-tile alignment kernels (long loops, few threads).
#import <Metal/Metal.h>

#include "wr_metal.h"

#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <memory>

#include "wr_gpu_burst.h"

namespace wr {

namespace {

class MetalGpu {
public:
    using Buf = id<MTLBuffer>;
    using Tex = id<MTLTexture>;
    using Cmd = id<MTLCommandBuffer>;

    bool init(std::string& why) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { why = "no Metal device"; return false; }
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { why = "GPU older than Apple4 (no non-uniform threadgroups)"; return false; }
        if (![dev_ supports32BitFloatFiltering]) { why = "no 32-bit float texture filtering"; return false; }
        if (dev_.readWriteTextureSupport == MTLReadWriteTextureTierNone) { why = "no read-write textures"; return false; }
        queue_ = [dev_ newCommandQueue];
        id<MTLLibrary> lib = [dev_ newDefaultLibrary];
        if (!queue_ || !lib) { why = "no Metal library"; return false; }
        auto pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            if (!f) return nil;
            NSError* e = nil;
            return [dev_ newComputePipelineStateWithFunction:f error:&e];
        };
        k_guide_ = pso(@"wr_k_guide");
        k_blur_ = pso(@"wr_k_blur");
        k_reject_ = pso(@"wr_k_reject");
        k_min5_ = pso(@"wr_k_min5_acc");
        k_prec_ = pso(@"wr_k_prec");
        k_fusion_ = pso(@"wr_k_fusion");
        k_unpack_ = pso(@"wr_k_unpack");
        k_fill_ = pso(@"wr_k_fill");
        k_resolve_ = pso(@"wr_k_resolve");
        k_acc_out_ = pso(@"wr_k_acc_out");
        k_quad_ = pso(@"wr_k_quad");
        k_conv_v_ = pso(@"wr_k_conv_v");
        k_conv_h_ = pso(@"wr_k_conv_h");
        k_halve_ = pso(@"wr_k_halve");
        k_grad_ = pso(@"wr_k_grad");
        k_tensor_ = pso(@"wr_k_tensor");
        k_bm_ = pso(@"wr_k_bm");
        k_ica_ = pso(@"wr_k_ica");
        k_transfer_ = pso(@"wr_k_transfer");
        k_median_ = pso(@"wr_k_median");
        k_flowtex_ = pso(@"wr_k_flowtex");
        k_sguide_ = pso(@"wr_k_sabre_guide");
        k_sbase_ = pso(@"wr_k_sabre_base");
        k_sreject_ = pso(@"wr_k_sabre_reject");
        k_sdilate_ = pso(@"wr_k_sabre_dilate");
        k_esref_ = pso(@"wr_k_es_ref");
        k_eswarp_ = pso(@"wr_k_es_warp");
        if (!k_guide_ || !k_blur_ || !k_reject_ || !k_min5_ || !k_prec_ || !k_fusion_ || !k_unpack_ || !k_fill_ ||
            !k_resolve_ || !k_acc_out_ || !k_quad_ || !k_conv_v_ || !k_conv_h_ || !k_halve_ || !k_grad_ || !k_tensor_ ||
            !k_bm_ || !k_ica_ || !k_transfer_ || !k_median_ || !k_flowtex_ || !k_sguide_ || !k_sbase_ || !k_sreject_ ||
            !k_sdilate_ || !k_esref_ || !k_eswarp_) {
            why = "Wronski kernels missing from the default library";
            return false;
        }
        failed_ = std::make_shared<std::atomic<bool>>(false);
        return true;
    }

    size_t max_buffer_bytes() const { return (size_t)dev_.maxBufferLength; }
    // double-buffered uploads up to 16 MP (64 MB per frame), one buffer above (48 MP: 195 MB each)
    int upload_slots(size_t raw_bytes) const { return raw_bytes <= ((size_t)64 << 20) ? 2 : 1; }

    Buf buffer(size_t bytes, bool shared) {
        return [dev_ newBufferWithLength:(NSUInteger)std::max<size_t>(bytes, 16)
                                 options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    }
    float* map(Buf b) { return (float*)b.contents; }

    Tex texture(int w, int h, int nc, const float* init) {
        const MTLPixelFormat fmt = nc == 4 ? MTLPixelFormatRGBA32Float : MTLPixelFormatR32Float;
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:(NSUInteger)w
                                                                                    height:(NSUInteger)h mipmapped:NO];
        if (init) {
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
        } else {
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModePrivate;
        }
        id<MTLTexture> t = [dev_ newTextureWithDescriptor:d];
        if (t && init)
            [t replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0 withBytes:init
                 bytesPerRow:(NSUInteger)w * (NSUInteger)nc * sizeof(float)];
        return t;
    }

    void begin() {
        cb_ = [queue_ commandBuffer];
        ce_ = nil;
        be_ = nil;
    }
    Cmd commit() {
        end_encoders();
        std::shared_ptr<std::atomic<bool>> f = failed_;
        [cb_ addCompletedHandler:^(id<MTLCommandBuffer> c) {
          if (c.status == MTLCommandBufferStatusError) f->store(true);
        }];
        [cb_ commit];
        Cmd c = cb_;
        cb_ = nil;
        return c;
    }
    bool wait(Cmd c) {
        if (!c) return true;
        [c waitUntilCompleted];
        return c.status == MTLCommandBufferStatusCompleted;
    }
    bool failed() const { return failed_ && failed_->load(); }
    template <class F>
    bool call(F f) {
        @autoreleasepool {
            return f();
        }
    }
    void zero(Buf b) {
        if (ce_) {
            [ce_ endEncoding];
            ce_ = nil;
        }
        if (!be_) be_ = [cb_ blitCommandEncoder];
        [be_ fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    }

    // ---------------------------------------------------------------- kernels (WronskiKernels.metal)
    void unpack(Buf src, Tex raw, const WrUnpackParams& p) { run(k_unpack_, &p, sizeof p, {src}, {raw}, p.w, p.h); }
    void quad(Tex raw, Buf out, const WrPlaneParams& p) { run(k_quad_, &p, sizeof p, {out}, {raw}, p.w, p.h); }
    void conv_v(Buf in, Buf out, const WrPlaneParams& p) { run(k_conv_v_, &p, sizeof p, {in, out}, {}, p.w, p.h); }
    void conv_h(Buf in, Buf out, const WrPlaneParams& p) { run(k_conv_h_, &p, sizeof p, {in, out}, {}, p.w, p.h); }
    void halve(Buf src, Buf dst, const WrPlaneParams& p) { run(k_halve_, &p, sizeof p, {src, dst}, {}, p.ow, p.oh); }
    void grad(Buf im, Buf gx, Buf gy, const WrPlaneParams& p) { run(k_grad_, &p, sizeof p, {im, gx, gy}, {}, p.w, p.h); }
    void tensor(Buf gx, Buf gy, Buf sxx, Buf sxy, Buf syy, const WrTileParams& p) {
        run(k_tensor_, &p, sizeof p, {gx, gy, sxx, sxy, syy}, {}, p.cols, p.rows, true);
    }
    void bm(Buf ref, Buf mov, Buf idx, Buf idy, Buf odx, Buf ody, const WrTileParams& p) {
        run(k_bm_, &p, sizeof p, {ref, mov, idx, idy, odx, ody}, {}, p.cols, p.rows, true);
    }
    void ica(Buf ref, Buf gx, Buf gy, Buf sxx, Buf sxy, Buf syy, Buf mov, Buf idx, Buf idy, Buf odx, Buf ody,
             const WrTileParams& p) {
        run(k_ica_, &p, sizeof p, {ref, gx, gy, sxx, sxy, syy, mov, idx, idy, odx, ody}, {}, p.cols, p.rows, true);
    }
    void transfer(Buf sdx, Buf sdy, Buf ref, Buf mov, Buf odx, Buf ody, const WrTransferParams& p) {
        run(k_transfer_, &p, sizeof p, {sdx, sdy, ref, mov, odx, ody}, {}, p.cols, p.rows, true);
    }
    void median(Buf idx, Buf idy, Buf odx, Buf ody, const WrMedianParams& p) {
        run(k_median_, &p, sizeof p, {idx, idy, odx, ody}, {}, p.w, p.h);
    }
    void flowtex(Buf mu, Buf mv, Tex out, const WrPlaneParams& p) { run(k_flowtex_, &p, sizeof p, {mu, mv}, {out}, p.w, p.h); }
    void fill(Tex t, const WrFillParams& p) { run(k_fill_, &p, sizeof p, {}, {t}, p.w, p.h); }
    void guide(Tex raw, Tex out, const WrGuideParams& p) { run(k_guide_, &p, sizeof p, {}, {raw, out}, p.out_w, p.out_h); }
    void blur(Tex in, Tex out, const WrGuideParams& p) { run(k_blur_, &p, sizeof p, {}, {in, out}, p.out_w, p.out_h); }
    void reject(Tex ref_stats, Tex mov_stats, Tex flow, Tex lut, Tex out, Tex unb, const WrRejectParams& p) {
        run(k_reject_, &p, sizeof p, {}, {ref_stats, mov_stats, flow, lut, out, unb}, p.w, p.h);
    }
    void min5acc(Tex src, Tex out, Tex acc, const WrPlaneParams& p) {
        run(k_min5_, &p, sizeof p, {}, {src, out, acc}, p.w, p.h);
    }
    void prec(Tex raw, Tex lut, Tex out, const WrPrecisionParams& p) { run(k_prec_, &p, sizeof p, {}, {raw, lut, out}, p.w, p.h); }
    void fusion(Tex raw, Tex flow, Tex precision, Tex rob, Tex acc, Buf num, Buf den, const WrFusionParams& p) {
        run(k_fusion_, &p, sizeof p, {num, den}, {raw, flow, precision, rob, acc}, p.out_w, p.band_h);
    }
    void resolve(Buf num, Buf den, Buf out, const WrResolveParams& p) {
        run(k_resolve_, &p, sizeof p, {num, den, out}, {}, p.ow, p.h);
    }
    void acc_out(Tex acc, Buf out, const WrFlipParams& p) { run(k_acc_out_, &p, sizeof p, {out}, {acc}, p.w, p.h); }
    void sabre_guide(Tex raw, Tex lut, Tex out, const WrSabreParams& p) {
        run(k_sguide_, &p, sizeof p, {}, {raw, lut, out}, p.gw, p.gh);
    }
    void sabre_base(Tex guide, Tex out, const WrSabreParams& p) { run(k_sbase_, &p, sizeof p, {}, {guide, out}, p.gw, p.gh); }
    void sabre_reject(Tex base, Tex alt, Tex flow, Tex unb, Tex lut, Tex out, Buf grey_ref, Buf gn, Buf warped,
                      const WrSabreParams& p) {
        run(k_sreject_, &p, sizeof p, {grey_ref, gn, warped}, {base, alt, flow, unb, lut, out}, p.gw, p.gh);
    }
    void es_ref(Buf grey, Buf gn, const WrSabreParams& p) { run(k_esref_, &p, sizeof p, {grey, gn}, {}, p.gw, p.gh); }
    void es_warp(Buf mov, Buf fdx, Buf fdy, Tex flow, Buf warped, const WrSabreParams& p) {
        run(k_eswarp_, &p, sizeof p, {mov, fdx, fdy, warped}, {flow}, p.gw, p.gh);
    }
    void sabre_dilate(Tex rej, Tex out, Tex acc, const WrSabreParams& p) {
        run(k_sdilate_, &p, sizeof p, {}, {rej, out, acc}, p.gw, p.gh);
    }

private:
    id<MTLComputeCommandEncoder> compute() {
        if (be_) {
            [be_ endEncoding];
            be_ = nil;
        }
        if (!ce_) ce_ = [cb_ computeCommandEncoder];   // serial dispatch: each dispatch sees the previous ones
        return ce_;
    }
    void end_encoders() {
        if (ce_) [ce_ endEncoding];
        if (be_) [be_ endEncoding];
        ce_ = nil;
        be_ = nil;
    }
    void run(id<MTLComputePipelineState> k, const void* params, size_t bytes, std::initializer_list<Buf> bufs,
             std::initializer_list<Tex> texs, int w, int h, bool per_tile = false) {
        if (w <= 0 || h <= 0) return;
        id<MTLComputeCommandEncoder> e = compute();
        [e setComputePipelineState:k];
        [e setBytes:params length:bytes atIndex:0];
        NSUInteger i = 1;
        for (Buf b : bufs) [e setBuffer:b offset:0 atIndex:i++];
        NSUInteger t = 0;
        for (Tex x : texs) [e setTexture:x atIndex:t++];
        const NSUInteger tw = k.threadExecutionWidth;
        const NSUInteger th = per_tile ? std::min<NSUInteger>(2, std::max<NSUInteger>(1, k.maxTotalThreadsPerThreadgroup / tw))
                                       : std::max<NSUInteger>(1, k.maxTotalThreadsPerThreadgroup / tw);
        [e dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }

    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> ce_ = nil;
    id<MTLBlitCommandEncoder> be_ = nil;
    std::shared_ptr<std::atomic<bool>> failed_;
    id<MTLComputePipelineState> k_guide_ = nil, k_blur_ = nil, k_reject_ = nil, k_min5_ = nil, k_prec_ = nil,
                                k_fusion_ = nil, k_unpack_ = nil, k_fill_ = nil, k_resolve_ = nil, k_acc_out_ = nil,
                                k_quad_ = nil, k_conv_v_ = nil, k_conv_h_ = nil, k_halve_ = nil, k_grad_ = nil,
                                k_tensor_ = nil, k_bm_ = nil, k_ica_ = nil, k_transfer_ = nil, k_median_ = nil,
                                k_flowtex_ = nil, k_sguide_ = nil, k_sbase_ = nil, k_sreject_ = nil, k_sdilate_ = nil,
                                k_esref_ = nil, k_eswarp_ = nil;
};

}  // namespace

bool process_burst_metal(const BurstInput& in, const Config& cfg,
                         const std::function<bool(int y0, int h, const float* rgb)>& write_rows, int out_w, int out_h,
                         std::string& err, const Progress* progress, std::vector<float>* accumulated_out,
                         bool* setup_failed) {
    @autoreleasepool {
        MetalGpu g;
        return run_burst_gpu(g, in, cfg, write_rows, out_w, out_h, err, progress, accumulated_out, setup_failed);
    }
}

}  // namespace wr
