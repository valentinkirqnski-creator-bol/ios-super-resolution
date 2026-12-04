// l88_metal_gpu.mm - the GPU half of commit 88759c3's burst alignment, for the GCam 8.4 app's "Alignment from 88759c3"
// option (Config::gcam84_align88 / EngineOptions::align88, NOT Google's). On iOS 88759c3 aligned on the GPU: the FFT
// grey through MPSGraph (mps_fft.mm, vendored as l88_mps_fft.mm) and align_metal (block matching, flow upsampling, ICA
// on Metal), with the per-level Metal entry points as its fallback. This file is that code.
//
// Vendored from 88759c3 core/metal_gpu.mm, VERBATIM apart from:
//   - namespace hhsr -> hhsr88, includes -> l88_*;
//   - only the alignment subset is here: MetalCtx / ctx() / buf / ref_level_buffer / dispatch / profiling helpers
//     (lines 54-353), the on-device raw decode metal_decode_raw16_to_float (1263-1358, non-resident only: see 'l88:'),
//     compute_grey_fft_metal_impl (1360-1526, changed: see 'l88:' notes inside), the align section
//     (3736-4855 without the dead l2_bufs / l1_bufs), metal_invalidate_sticky_grey (6041-6046) and the
//     autorelease-pool wrappers (6375-6404);
//   - ctx()'s required-kernel list holds only the alignment kernels, and every kernel name carries the l88_ prefix
//     (l88_kernels.metal; default.metallib, loaded exactly as 88759c3 loaded its library);
//   - the public per-level entry points (block_match_level_L1/L2_metal, ica_refine_level_metal, downsample_by_metal)
//     and metal_decode_raw16_to_float run inside an @autoreleasepool like align_metal (88759c3 called them on a
//     thread with its own pool; the 8.4 engine's alignment workers are plain std::threads);
//   - l88_metal_release_burst() (new): frees every buffer this file and l88_mps_fft.mm keep after a burst.
// Threading: same MTLDevice as the 8.4 engine (MTLCreateSystemDefaultDevice), its own command queue. Callers must
// serialise (the 8.4 engine runs the old aligner under a mutex, one frame at a time, as 88759c3's pipeline thread did).
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "l88_metal_gpu.h"
#include "l88_debug_utils.h"
#include "l88_prof.h"
#include "l88_mps_fft.h"
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace hhsr88 {
namespace {

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;
    // Dual Bluestein A: ping-pong across soft commits without waitUntilCompleted.
    id<MTLBuffer> scratch_A0 = nil;
    id<MTLBuffer> scratch_A1 = nil;
    id<MTLBuffer> scratch_B = nil;
    id<MTLBuffer> scratch_chirp = nil;
    id<MTLBuffer> scratch_cols = nil;
    size_t scratch_A0_bytes = 0;
    size_t scratch_A1_bytes = 0;
    size_t scratch_B_bytes = 0;
    size_t scratch_chirp_bytes = 0;
    size_t scratch_cols_bytes = 0;
    // Cached Bluestein chirp + FFT(B) for (n, inverse).
    uint32_t cache_n = 0;
    int cache_inv = -1;
    id<MTLBuffer> cache_chirp = nil;
    id<MTLBuffer> cache_B = nil;
    // Dual L2 working sets (grow-only) so chunk N+1 can encode while N runs.
    struct L2Scratch {
        id<MTLBuffer> ref_pad = nil, mov_patch = nil, rows = nil;
        id<MTLBuffer> F_ref = nil, F_mov = nil, cols = nil, full = nil;
        id<MTLBuffer> corr = nil, corr_shift = nil;
        size_t ref_pad_b = 0, mov_patch_b = 0, rows_b = 0;
        size_t F_ref_b = 0, F_mov_b = 0, cols_b = 0, full_b = 0;
        size_t corr_b = 0, corr_shift_b = 0;
    };
    L2Scratch l2[2];
    // Grow-only Alg. 5 temps — avoid alloc/free per frame (memory pressure slows merge).
    id<MTLBuffer> kern_raw = nil, kern_vst = nil, kern_grey = nil;
    id<MTLBuffer> kern_grad = nil, kern_cov = nil;
    size_t kern_raw_b = 0, kern_vst_b = 0, kern_grey_b = 0;
    size_t kern_grad_b = 0, kern_cov_b = 0;
    // Grow-only grey-FFT temps. Each call otherwise allocated the input, the
    // complex working set and the output fresh — ~190MB at 12MP — and the kernel
    // has to zero those pages before handing them over, which is CPU time
    // charged to compute_grey rather than to the GPU.
    id<MTLBuffer> fft_in = nil, fft_c0 = nil, fft_out = nil;
    size_t fft_in_b = 0, fft_c0_b = 0, fft_out_b = 0;
    // Stockham is autosort but out-of-place, so it needs a ping-pong buffer the
    // size of the largest batch it transforms (the row pass: h*w complex).
    id<MTLBuffer> fft_pp = nil;
    size_t fft_pp_b = 0;
    // Pooled preview samples for the fused merge (normalized camera RGB at the
    // thumbnail's sampled pixels).
    id<MTLBuffer> merge_prev = nil;
    size_t merge_prev_b = 0;
    // Pooled robustness temps for COMPARISON frames: the guide plane and its
    // local mean/variance, 36.6MB each at 12MP, plus the mask before and after
    // the 5x5 minimum. All four were freshly allocated per frame -- 183MB of
    // allocate-and-touch on the same ~1.24 GB/s path as everything else.
    //
    // Deliberately not used for the reference: init_robustness PINS its means and
    // variances for the whole burst (g_rob_ref_m / g_rob_ref_v), so those must not
    // come from a pool the comparison frames then reuse.
    id<MTLBuffer> rob_guide = nil, rob_means = nil, rob_vars = nil;
    size_t rob_guide_b = 0, rob_means_b = 0, rob_vars_b = 0;
    id<MTLBuffer> rob_mask = nil, rob_mask_min = nil;
    size_t rob_mask_b = 0, rob_mask_min_b = 0;
    // Pooled decode staging: the uint16 source (24.4MB at 12MP) and, when the
    // frame is not resident, the float output. Both were freshly allocated per
    // frame.
    id<MTLBuffer> decode_raw16 = nil;
    size_t decode_raw16_b = 0;
    id<MTLBuffer> decode_out = nil;
    size_t decode_out_b = 0;
    // Pooled 16-bit output rows for the band normalise. Sized once to a band
    // and reused, so the DNG writer reads the kernel's output in place instead
    // of the accumulator being copied into fresh buffers every band.
    // Two of them: the DNG writer reads one band in place while the GPU produces
    // the next into the other.
    id<MTLBuffer> norm_out[2] = {nil, nil};
    size_t norm_out_b[2] = {0, 0};
    // Last grey-FFT output (Shared) — align_metal can reuse without re-upload.
    id<MTLBuffer> sticky_grey = nil;
    int sticky_grey_h = 0, sticky_grey_w = 0;
    // Reference Sobel gradients and ICA Hessian, cached per pyramid level.
    // One slot was enough while ICA ran only on the finest level; per-level ICA
    // asks for a different level on every call, so a single slot would miss
    // every time and recompute the gradients once per comparison frame instead
    // of once per burst. The reference does not change within a burst, so all
    // levels stay valid together.
    struct IcaRefSlot {
        const void* key = nullptr;
        id<MTLBuffer> ref = nil;
        id<MTLBuffer> gx = nil;
        id<MTLBuffer> gy = nil;
        id<MTLBuffer> hess = nil;
        int h = 0, w = 0, ts = 0, ny = 0, nx = 0;
    };
    static constexpr int kIcaSlots = 8;   // pyramids here are 4 levels
    IcaRefSlot ica[kIcaSlots];
    int ica_next = 0;
    // Block-matching uploads of the reference pyramid levels.
    //
    // The reference does not change inside a burst, but b_ref was re-uploaded
    // for every level of every comparison frame: 48.8 + 12.2 + 0.76 + 0.05 MB
    // per frame, 433MB across an 8-frame burst, of bytes already sitting in GPU
    // memory. The ICA slots above hold the same pixels but are keyed on levels
    // ICA actually refines, and with per-level ICA coarse-only the finest level
    // is not among them -- hence a cache of its own.
    struct RefLevelSlot {
        const void* key = nullptr;
        id<MTLBuffer> buf = nil;
        size_t bytes = 0;
    };
    static constexpr int kRefLevelSlots = 8;
    RefLevelSlot ref_level[kRefLevelSlots];
    int ref_level_next = 0;
    bool ok = false;

    id<MTLComputePipelineState> pipe(const char* name) {
        auto it = pipes.find(name);
        if (it != pipes.end()) return it->second;
        if (!library) return nil;
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:@(name)];
        if (!fn) return nil;
        id<MTLComputePipelineState> p =
            [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) return nil;
        pipes[name] = p;
        return p;
    }

    id<MTLBuffer> scratch(__strong id<MTLBuffer>& slot, size_t& slot_bytes, size_t need) {
        if (need == 0) return nil;
        if (slot && slot_bytes >= need) return slot;
        slot = [device newBufferWithLength:need options:MTLResourceStorageModeShared];
        slot_bytes = slot ? need : 0;
        return slot;
    }
};

static MetalCtx& ctx() {
    static MetalCtx c;
    static std::once_flag once;
    std::call_once(once, [] {
        c.device = MTLCreateSystemDefaultDevice();
        if (!c.device) return;
        c.queue = [c.device newCommandQueue];
        if (!c.queue) return;
        NSError* err = nil;
        NSString* path = [[NSBundle mainBundle] pathForResource:@"default" ofType:@"metallib"];
        if (path) {
            c.library = [c.device newLibraryWithFile:path error:&err];
        }
        if (!c.library) {
            c.library = [c.device newDefaultLibrary];
        }
        if (!c.library) return;
        // l88: only the alignment kernels (l88_kernels.metal), with the l88_ prefix.
        const char* need[] = {
            "l88_raw16_to_float_bayer",
            "l88_align_local_search_460",
            "l88_ica_refine_tile",
            "l88_pyr_conv_y",
            "l88_pyr_conv_x",
            "l88_pyr_subsample",
            "l88_align_sobel_x",
            "l88_align_sobel_y",
            "l88_align_hessian",
            "l88_lk_refine_fresh",
            "l88_bm_subpixel_refine",
            "l88_align_upscale_flow_bilinear",
            "l88_align_upscale_flow_460",
            nullptr};
        // Compile the required pipelines IN PARALLEL. They used to be built one after
        // another here, synchronously, on the first GPU use of the app session (it
        // lands in ref:grey) -- ~60 independent pipeline compiles in series. MTLDevice
        // and MTLLibrary are thread-safe for these calls; each worker writes only its
        // own slot, and the map is filled serially afterwards. Same pipelines.
        size_t n_need = 0;
        while (need[n_need]) ++n_need;
        std::vector<id<MTLComputePipelineState>> made(n_need);
        __strong id<MTLComputePipelineState>* made_p = made.data();
        const char* const* names = need;
        id<MTLDevice> dev = c.device;
        id<MTLLibrary> lib = c.library;
        dispatch_apply(n_need, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(names[i])];
            if (!fn) return;
            NSError* perr = nil;
            made_p[i] = [dev newComputePipelineStateWithFunction:fn error:&perr];
        });
        for (size_t i = 0; i < n_need; ++i) {
            if (!made[i]) return;   // a required kernel is missing: GPU path off (as before)
            c.pipes[need[i]] = made[i];
        }
        c.ok = true;
    });
    return c;
}

static id<MTLBuffer> buf(const void* data, size_t bytes) {
    auto& c = ctx();
    if (bytes == 0) return nil;
    id<MTLBuffer> b = nil;
    if (!data)
        b = [c.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    else
        b = [c.device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
    return b;
}

// Upload one reference pyramid level once per burst. Keyed on the host pointer
// and byte count, the same identity prep_level_ica_gpu uses; both caches are
// dropped together by metal_clear_ref_ica_cache / metal_trim_analyze_scratch.
static id<MTLBuffer> ref_level_buffer(const Image& r) {
    auto& c = ctx();
    if (r.data.empty()) return nil;
    const void* key = (const void*)r.data.data();
    const size_t bytes = r.data.size() * sizeof(float);
    for (int i = 0; i < MetalCtx::kRefLevelSlots; ++i) {
        const auto& sl = c.ref_level[i];
        if (sl.key == key && sl.buf && sl.bytes == bytes) return sl.buf;
    }
    id<MTLBuffer> b = buf(r.data.data(), bytes);
    if (!b) return nil;
    int slot = -1;
    for (int i = 0; i < MetalCtx::kRefLevelSlots && slot < 0; ++i)
        if (c.ref_level[i].key == key) slot = i;
    if (slot < 0) {
        slot = c.ref_level_next;
        c.ref_level_next = (c.ref_level_next + 1) % MetalCtx::kRefLevelSlots;
    }
    c.ref_level[slot].key = key;
    c.ref_level[slot].buf = b;
    c.ref_level[slot].bytes = bytes;
    return b;
}

static void dispatch2(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                      NSUInteger w, NSUInteger h) {
    if (w == 0 || h == 0 || !p) return;
    [enc setComputePipelineState:p];
    NSUInteger tw = p.threadExecutionWidth;
    NSUInteger th = std::max<NSUInteger>(1, p.maxTotalThreadsPerThreadgroup / tw);
    MTLSize tg = MTLSizeMake(tw, th, 1);
    if (@available(iOS 11.0, *)) {
        [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:tg];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((w + tw - 1) / tw, (h + th - 1) / th, 1)
            threadsPerThreadgroup:tg];
    }
}

static void dispatch1(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                      NSUInteger n) {
    if (n == 0 || !p) return;
    [enc setComputePipelineState:p];
    NSUInteger tw = p.threadExecutionWidth;
    MTLSize tg = MTLSizeMake(tw, 1, 1);
    if (@available(iOS 11.0, *)) {
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:tg];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((n + tw - 1) / tw, 1, 1)
            threadsPerThreadgroup:tg];
    }
}

// Attach a GPU-time probe. Uses the completion handler on work the pipeline
// already waits for, so it adds no synchronization of its own — measuring must
// not create the stalls we are trying to measure.
static void prof_tag_gpu(id<MTLCommandBuffer> cmd, const char* name) {
    if (!prof_enabled() || !cmd) return;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
        prof_add_gpu(name, (done.GPUEndTime - done.GPUStartTime) * 1000.0);
    }];
}

// Label for command buffers that are soft-committed part-way through a stage.
// prof_tag_gpu is otherwise only attached to the last buffer of a multi-commit
// sequence, so every earlier segment's GPU time went unrecorded — the grey FFT
// commits several times per call and was reported as just its tail.
// thread_local: the 2x path runs estimate_kernels on a std::async thread, so a
// shared global would race with the stage set on the pipeline thread.
static thread_local const char* g_prof_stage = nullptr;

struct ProfStageScope {
    const char* prev;
    explicit ProfStageScope(const char* s) : prev(g_prof_stage) { g_prof_stage = s; }
    ~ProfStageScope() { g_prof_stage = prev; }
    ProfStageScope(const ProfStageScope&) = delete;
    ProfStageScope& operator=(const ProfStageScope&) = delete;
};

} // namespace

bool metal_gpu_init() { return ctx().ok; }

static Image compute_grey_fft_metal_impl(const Image& raw) {
    if (!metal_gpu_init() || raw.h <= 0 || raw.w <= 0) return Image();
    // Attributes the soft-committed FFT segments, which previously vanished
    // from the profile: comp:grey measured ~750ms/frame against only ~204ms of
    // tagged GPU, and the gap was never CPU work.
    ProfStageScope prof_stage("grey:fft-segments");
    auto& c = ctx();
    const uint32_t h = (uint32_t)raw.h, w = (uint32_t)raw.w;
    // In-place fftshift requires even dims (Bayer RAW is even).
    if ((h & 1u) || (w & 1u)) return Image();
    const size_t n = (size_t)h * w;

    // MPSGraph does the same low-pass with real-to-Hermitean and
    // Hermitean-to-real transforms, so it never spends a pass transforming the
    // zero imaginary half, and it stores h x (w/2+1) instead of h x w. Falls
    // through to the Stockham path below on any failure or when unavailable
    // (the ops are iOS 16+, this project deploys to 15).
    // l88: the 8.4 app hands host frames only (88759c3's resident burst-frame table, bf_active / bf_raw_buffer, is not
    // vendored), so this is 88759c3's non-resident path: resident_raw = nil, in_buf = nil, want_host = true.
    const float* raw_host = nullptr;
    if (!raw.data.empty()) {
        raw_host = raw.data.data();
    }
    if (!raw_host) return Image();

    if (mps_fft_enabled()) {
        ProfStageScope prof_mps("grey:fft-mpsgraph");
        id<MTLBuffer> in_buf = nil;

        // The host copy of the grey is only wanted when something on the CPU will
        // read it: the debug dumps, or a non-resident frame whose alignment has to
        // upload it. align_metal otherwise reads the pinned buffer below.
        const bool want_host = true;   // l88: !resident_raw
        Image grey;
        grey.h = (int)h;
        grey.w = (int)w;
        grey.c = 1;
        if (want_host) grey.data.resize(n);

        // Hand the graph the buffer align_metal will pin, so the result lands
        // there directly. Saves a second full-frame staging buffer inside
        // mps_fft (~47MB held across the whole analysis) and one memcpy per
        // frame. align_metal reuses sticky_grey when the dimensions match, so
        // it has to be refreshed here either way -- leaving the previous
        // frame's buffer pinned would align against a stale grey.
        id<MTLBuffer> pinned = c.scratch(c.fft_out, c.fft_out_b, n * sizeof(float));
        if (mps_grey_lowpass(in_buf ? nullptr : raw_host,
                             want_host ? grey.data.data() : nullptr,
                             (int)h, (int)w,
                             (__bridge void*)pinned, (__bridge void*)in_buf)) {
            if (pinned) {
                c.sticky_grey = pinned;
                c.sticky_grey_h = (int)h;
                c.sticky_grey_w = (int)w;
            } else {
                c.sticky_grey = nil;
                c.sticky_grey_h = 0;
                c.sticky_grey_w = 0;
            }
            return grey;
        }
        c.sticky_grey = nil;
        c.sticky_grey_h = 0;
        c.sticky_grey_w = 0;
    }

    // l88: 88759c3 continues here with its hand-written Stockham / Bluestein FFT on Metal, reached only when MPSGraph
    // is unavailable (iOS < 16) or failed. That fallback is not vendored: an empty result makes the caller
    // (compute_grey_fft, l88_grey_pyramid.cpp) run the CPU FFT instead.
    c.sticky_grey = nil;
    c.sticky_grey_h = 0;
    c.sticky_grey_w = 0;
    return Image();
}

static bool metal_decode_raw16_to_float_impl(const void* raw_data, size_t raw_bytes,
                                             int h, int w, int bytes_per_row,
                                             const float site_black[4],
                                             const float site_denom[4],
                                             const float site_wb[4],
                                             int src_y0, int src_x0, int out_h, int out_w,
                                             int gpu_slot, bool keep_host,
                                             Image& out) {
    if (!metal_gpu_init() || !raw_data || h <= 0 || w <= 0 ||
        bytes_per_row < w * (int)sizeof(uint16_t) || (bytes_per_row & 1))
        return false;
    const size_t need_raw = (size_t)bytes_per_row * (size_t)h;
    if (raw_bytes < need_raw) return false;
    for (int i = 0; i < 4; ++i) {
        if (!(site_denom[i] > 0.f) || !std::isfinite(site_denom[i]) ||
            !std::isfinite(site_black[i]) || !std::isfinite(site_wb[i]))
            return false;
    }
    // Crop origins must be even or the CFA phase of the output would not match
    // the pattern the pipeline is told it has.
    if (src_y0 < 0 || src_x0 < 0 || (src_y0 & 1) || (src_x0 & 1)) return false;
    if (out_h <= 0 || out_w <= 0) return false;
    if (src_y0 + out_h > h || src_x0 + out_w > w) return false;

    auto& c = ctx();
    struct RawDecodeParamsCPU {
        uint32_t h, w, stride_shorts, pad0;
        float black[4];
        float denom[4];
        float wb[4];
        uint32_t src_y0, src_x0, pad1, pad2;
    };
    static_assert(sizeof(RawDecodeParamsCPU) == 80, "RawDecodeParamsCPU");

    RawDecodeParamsCPU p{};
    p.h = (uint32_t)out_h;
    p.w = (uint32_t)out_w;
    p.stride_shorts = (uint32_t)(bytes_per_row / (int)sizeof(uint16_t));
    p.src_y0 = (uint32_t)src_y0;
    p.src_x0 = (uint32_t)src_x0;
    for (int i = 0; i < 4; ++i) {
        p.black[i] = site_black[i];
        p.denom[i] = site_denom[i];
        p.wb[i] = site_wb[i];
    }

    const size_t out_b = (size_t)out_h * (size_t)out_w * sizeof(float);

    // Resident destination when the caller gave a slot whose geometry matches.
    // l88: the 8.4 app has no resident burst-frame table: always the pooled, non-resident destination.
    const bool resident = false;
    (void)gpu_slot;
    id<MTLBuffer> b_out = nil;
    size_t out_off_bytes = 0;
    b_out = c.scratch(c.decode_out, c.decode_out_b, out_b);
    // The uint16 source is pooled rather than allocated per frame: it is 24.4MB
    // at 12MP and was a fresh newBufferWithBytes every time.
    id<MTLBuffer> b_raw = c.scratch(c.decode_raw16, c.decode_raw16_b, need_raw);
    if (!b_raw || !b_out) return false;
    memcpy([b_raw contents], raw_data, need_raw);

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_raw offset:0 atIndex:0];
    [enc setBuffer:b_out offset:out_off_bytes atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, c.pipe("l88_raw16_to_float_bayer"), (NSUInteger)out_w, (NSUInteger)out_h);
    [enc endEncoding];
    prof_tag_gpu(cmd, "decode:raw16");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    if (!keep_host && resident) {
        // Dimensions only: the plane stays in its slice and every consumer is a
        // kernel. Same convention as metal_release_host_ref_stats.
        out = Image();
        out.h = out_h;
        out.w = out_w;
        out.c = 1;
        return true;
    }

    Image decoded(out_h, out_w, 1);
    memcpy(decoded.data.data(), (const uint8_t*)[b_out contents] + out_off_bytes, out_b);
    out = std::move(decoded);
    return true;
}

namespace {

struct PyrDownParamsCPU {
    uint32_t in_h, in_w, out_h, out_w, klen, factor;
    uint32_t _pad0 = 0, _pad1 = 0;
};
static_assert(sizeof(PyrDownParamsCPU) == 32, "PyrDownParamsCPU");

static std::vector<float> scipy_gaussian_kernel1d_metal(float sigma, int radius) {
    std::vector<float> k(2 * radius + 1);
    float sigma2 = sigma * sigma;
    float sum = 0.f;
    for (int i = -radius; i <= radius; ++i) {
        float v = std::exp(-0.5f / sigma2 * (float)(i * i));
        k[(size_t)(i + radius)] = v;
        sum += v;
    }
    for (float& v : k) v /= sum;
    return k;
}

// GPU valid-gauss + stride. Same math as grey_pyramid.cpp downsample_by.
// __strong out-param: ARC requires it for id& (same as merge robustness helpers).
// Align stages commit without stalling the CPU. Command buffers on one queue
// execute in commit order, so waiting on the most recently committed one implies
// every earlier stage finished. Each stage previously did commit +
// waitUntilCompleted: about 14 blocking round trips per comparison frame.
//
// Safe only because nothing in the align path shares a buffer across stages any
// more. Metal tracks hazards within a command buffer but not across them, and an
// earlier attempt at this raced against pooled downsample scratch.
static __strong id<MTLCommandBuffer> g_align_last_cmd = nil;

static void align_commit(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    g_align_last_cmd = cmd;
}

// Wait for all committed align work. Required before any CPU read of a buffer
// the align stages wrote.
static bool align_drain() {
    if (!g_align_last_cmd) return true;
    [g_align_last_cmd waitUntilCompleted];
    const bool ok = (g_align_last_cmd.status == MTLCommandBufferStatusCompleted);
    g_align_last_cmd = nil;
    return ok;
}

static bool gpu_downsample_buf(id<MTLBuffer> src, int sh, int sw, int factor,
                               __strong id<MTLBuffer>& dst, int& dh, int& dw) {
    if (factor <= 1) {
        dst = src;
        dh = sh;
        dw = sw;
        return src != nil;
    }
    auto& c = ctx();
    float sigma = 0.5f * (float)factor;
    int radius = (int)(4.f * sigma + 0.5f);
    std::vector<float> ker = scipy_gaussian_kernel1d_metal(sigma, radius);
    const int klen = (int)ker.size();
    int tmp_h = sh - klen + 1;
    int tmp_w = sw;
    if (tmp_h < 1 || tmp_w < 1) return false;
    int filt_h = tmp_h;
    int filt_w = tmp_w - klen + 1;
    if (filt_w < 1) return false;
    dh = filt_h / factor;
    dw = filt_w / factor;
    if (dh < 1 || dw < 1) return false;

    id<MTLBuffer> b_ker = buf(ker.data(), ker.size() * sizeof(float));
    id<MTLBuffer> b_tmp = buf(nullptr, (size_t)tmp_h * tmp_w * sizeof(float));
    id<MTLBuffer> b_filt = buf(nullptr, (size_t)filt_h * filt_w * sizeof(float));
    id<MTLBuffer> b_out = buf(nullptr, (size_t)dh * dw * sizeof(float));
    if (!b_ker || !b_tmp || !b_filt || !b_out) return false;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;

    PyrDownParamsCPU py{};
    py.in_h = (uint32_t)sh;
    py.in_w = (uint32_t)sw;
    py.out_h = (uint32_t)tmp_h;
    py.out_w = (uint32_t)tmp_w;
    py.klen = (uint32_t)klen;
    py.factor = (uint32_t)factor;
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:b_tmp offset:0 atIndex:1];
    [enc setBuffer:b_ker offset:0 atIndex:2];
    [enc setBytes:&py length:sizeof(py) atIndex:3];
    dispatch2(enc, c.pipe("l88_pyr_conv_y"), (NSUInteger)tmp_w, (NSUInteger)tmp_h);

    PyrDownParamsCPU px = py;
    px.in_h = (uint32_t)tmp_h;
    px.in_w = (uint32_t)tmp_w;
    px.out_h = (uint32_t)filt_h;
    px.out_w = (uint32_t)filt_w;
    [enc setBuffer:b_tmp offset:0 atIndex:0];
    [enc setBuffer:b_filt offset:0 atIndex:1];
    [enc setBuffer:b_ker offset:0 atIndex:2];
    [enc setBytes:&px length:sizeof(px) atIndex:3];
    dispatch2(enc, c.pipe("l88_pyr_conv_x"), (NSUInteger)filt_w, (NSUInteger)filt_h);

    PyrDownParamsCPU ps{};
    ps.in_h = (uint32_t)filt_h;
    ps.in_w = (uint32_t)filt_w;
    ps.out_h = (uint32_t)dh;
    ps.out_w = (uint32_t)dw;
    ps.klen = (uint32_t)klen;
    ps.factor = (uint32_t)factor;
    [enc setBuffer:b_filt offset:0 atIndex:0];
    [enc setBuffer:b_out offset:0 atIndex:1];
    [enc setBytes:&ps length:sizeof(ps) atIndex:3];
    dispatch2(enc, c.pipe("l88_pyr_subsample"), (NSUInteger)dw, (NSUInteger)dh);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:downsample");
    align_commit(cmd);
    dst = b_out;
    return true;
}

// Fresh per-level LK refinement (Config::lk_every_level_enabled): one thread
// per tile, twin of lk_refine_level_fresh in align.cpp. Non-fatal at the call
// site -- a failed refine costs precision, not the frame.
static bool lk_fresh_bufs(id<MTLBuffer> b_ref, id<MTLBuffer> b_mov,
                          id<MTLBuffer> b_flow, int ref_h, int ref_w,
                          int mov_h, int mov_w, int ny, int nx, int ts,
                          int n_iter) {
    if (ny <= 0 || nx <= 0 || ts <= 0) return true;
    auto& c = ctx();
    struct LkFreshParamsCPU {
        uint32_t ref_h, ref_w, mov_h, mov_w;
        uint32_t flow_ny, flow_nx, tile_size, n_iter;
    };
    static_assert(sizeof(LkFreshParamsCPU) == 32, "LkFreshParamsCPU");
    LkFreshParamsCPU p{};
    p.ref_h = (uint32_t)ref_h;
    p.ref_w = (uint32_t)ref_w;
    p.mov_h = (uint32_t)mov_h;
    p.mov_w = (uint32_t)mov_w;
    p.flow_ny = (uint32_t)ny;
    p.flow_nx = (uint32_t)nx;
    p.tile_size = (uint32_t)ts;
    p.n_iter = (uint32_t)std::max(1, n_iter);
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_flow offset:0 atIndex:0];
    [enc setBuffer:b_ref offset:0 atIndex:1];
    [enc setBuffer:b_mov offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    dispatch2(enc, c.pipe("l88_lk_refine_fresh"), (uint32_t)nx, (uint32_t)ny);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:lk-fresh");
    align_commit(cmd);
    return true;
}

// HDR+ sub-pixel block-match refinement (Config::bm_subpixel_enabled): one
// thread per tile, twin of bm_subpixel_refine_level in align.cpp. Non-fatal by
// design at the call site -- a failed refine costs precision, not the frame.
static bool bm_subpixel_bufs(id<MTLBuffer> b_ref, id<MTLBuffer> b_mov,
                             id<MTLBuffer> b_flow, int ref_h, int ref_w,
                             int mov_h, int mov_w, int ny, int nx, int ts) {
    if (ny <= 0 || nx <= 0 || ts <= 0) return true;
    auto& c = ctx();
    struct BmSubpixelParamsCPU {
        uint32_t ref_h, ref_w, mov_h, mov_w;
        uint32_t flow_ny, flow_nx, tile_size, _pad0;
    };
    static_assert(sizeof(BmSubpixelParamsCPU) == 32, "BmSubpixelParamsCPU");
    BmSubpixelParamsCPU p{};
    p.ref_h = (uint32_t)ref_h;
    p.ref_w = (uint32_t)ref_w;
    p.mov_h = (uint32_t)mov_h;
    p.mov_w = (uint32_t)mov_w;
    p.flow_ny = (uint32_t)ny;
    p.flow_nx = (uint32_t)nx;
    p.tile_size = (uint32_t)ts;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_flow offset:0 atIndex:0];
    [enc setBuffer:b_ref offset:0 atIndex:1];
    [enc setBuffer:b_mov offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    dispatch2(enc, c.pipe("l88_bm_subpixel_refine"), (uint32_t)nx, (uint32_t)ny);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:bm-subpixel");
    align_commit(cmd);
    return true;
}

static bool local_search_460_bufs(id<MTLBuffer> b_ref, id<MTLBuffer> b_mov,
                                  id<MTLBuffer> b_flow,
                                  int ref_h, int ref_w, int mov_h, int mov_w,
                                  int tile_size, int search_radius,
                                  int ny, int nx, bool l1,
                                  id<MTLBuffer> b_ambiguity = nil,
                                  float ambiguity_ratio = 1.10f,
                                  bool write_ambiguity = false,
                                  bool fallback_on_ambiguous = false) {
    if (search_radius < 0 || tile_size <= 0) return false;
    if (ny <= 0 || nx <= 0) return true;
    auto& c = ctx();
    struct AlignLocalSearch460ParamsCPU {
        uint32_t ny, nx;
        int32_t ts, R;
        int32_t ref_h, ref_w, mov_h, mov_w;
        uint32_t l1;
        float ambiguity_ratio;
        uint32_t write_ambiguity;
        uint32_t fallback_on_ambiguous = 0;  // kunzmi: ambiguous -> keep seed
    };
    static_assert(sizeof(AlignLocalSearch460ParamsCPU) == 48,
                  "AlignLocalSearch460ParamsCPU layout");
    AlignLocalSearch460ParamsCPU p{};
    p.ny = (uint32_t)ny;
    p.nx = (uint32_t)nx;
    p.ts = (int32_t)tile_size;
    p.R = (int32_t)search_radius;
    p.ref_h = (int32_t)ref_h;
    p.ref_w = (int32_t)ref_w;
    p.mov_h = (int32_t)mov_h;
    p.mov_w = (int32_t)mov_w;
    p.l1 = l1 ? 1u : 0u;
    if (!std::isfinite(ambiguity_ratio)) ambiguity_ratio = 1.10f;
    p.ambiguity_ratio = std::max(ambiguity_ratio, 1.0f);
    p.write_ambiguity = (write_ambiguity && b_ambiguity) ? 1u : 0u;
    p.fallback_on_ambiguous = fallback_on_ambiguous ? 1u : 0u;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    id<MTLComputePipelineState> pipe = c.pipe("l88_align_local_search_460");
    if (!pipe) return false;
    [enc setBuffer:b_ref offset:0 atIndex:0];
    [enc setBuffer:b_mov offset:0 atIndex:1];
    [enc setBuffer:b_flow offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc setBuffer:(b_ambiguity ? b_ambiguity : b_flow) offset:0 atIndex:4];

    // One threadgroup per tile: lanes split the candidate shifts and the kernel
    // stages the reference tile on-chip. `lanes` must be a power of two for the
    // tree reduction, and is capped so the tile plus the two reduction arrays
    // fit the device's threadgroup memory budget.
    // Threadgroup allocations must be 16-byte aligned.
    auto align16 = [](NSUInteger n) -> NSUInteger { return (n + 15u) & ~(NSUInteger)15u; };
    const NSUInteger tile_bytes =
        align16((NSUInteger)tile_size * (NSUInteger)tile_size * sizeof(float));
    const NSUInteger tg_limit = c.device.maxThreadgroupMemoryLength;
    NSUInteger lanes = 64;
    while (lanes > 1 && lanes > pipe.maxTotalThreadsPerThreadgroup) lanes >>= 1;
    auto red_bytes = [&](NSUInteger n) -> NSUInteger {
        return align16(n * sizeof(float)) + align16(n * sizeof(int)) +
               align16(n * sizeof(float)) + align16(n * sizeof(int));
    };
    while (lanes > 1 && tile_bytes + red_bytes(lanes) > tg_limit) lanes >>= 1;
    if (tile_bytes + red_bytes(lanes) > tg_limit) return false;

    [enc setComputePipelineState:pipe];
    [enc setThreadgroupMemoryLength:tile_bytes atIndex:0];
    [enc setThreadgroupMemoryLength:align16(lanes * sizeof(float)) atIndex:1];
    [enc setThreadgroupMemoryLength:align16(lanes * sizeof(int)) atIndex:2];
    [enc setThreadgroupMemoryLength:align16(lanes * sizeof(float)) atIndex:3];
    [enc setThreadgroupMemoryLength:align16(lanes * sizeof(int)) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ny * (NSUInteger)nx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    [enc endEncoding];
    prof_tag_gpu(cmd, l1 ? "align:local-search-L1" : "align:local-search-L2");
    align_commit(cmd);
    return true;
}

// Mirrors ica_damp_ratio / ica_max_step in align.cpp; duplicated because those
// are file-local there and this translation unit cannot see them.
static float ica_damp_ratio_metal(const Config& cfg) {
    if (!cfg.ica_regularize_enabled) return 0.f;
    const float r = cfg.flow_regularize_aperture_ratio;
    if (!std::isfinite(r) || r <= 0.f) return 0.f;
    return std::min(r, 1.f);
}
static float ica_max_step_metal(const Config& cfg, int search_radius) {
    if (!cfg.ica_regularize_enabled) return 0.f;
    return (float)std::max(1, search_radius);
}

static bool ica_bufs(id<MTLBuffer> b_ref, id<MTLBuffer> b_gx, id<MTLBuffer> b_gy,
                     id<MTLBuffer> b_hess, id<MTLBuffer> b_mov, id<MTLBuffer> b_flow,
                     int ref_h, int ref_w, int mov_h, int mov_w,
                     int ny, int nx, int tile_size, int n_iter,
                     float damp_ratio, float max_step) {
    if (tile_size != 8 && tile_size != 16 && tile_size != 32 && tile_size != 64)
        return false;
    if (n_iter < 0) return false;
    if (ny <= 0 || nx <= 0) return true;
    auto& c = ctx();
    struct IcaParamsCPU {
        uint32_t ref_h, ref_w, mov_h, mov_w;
        uint32_t ny, nx, ts, n_iter;
        uint32_t clamp_edge;
        float damp_ratio = 0.f;   // LM damping toward this eigenvalue ratio
        float max_step = 0.f;     // per-iteration displacement bound, px
        uint32_t _pad0 = 0;
    };
    static_assert(sizeof(IcaParamsCPU) == 48, "IcaParamsCPU layout");
    IcaParamsCPU p{};
    p.ref_h = (uint32_t)ref_h;
    p.ref_w = (uint32_t)ref_w;
    p.mov_h = (uint32_t)mov_h;
    p.mov_w = (uint32_t)mov_w;
    p.ny = (uint32_t)ny;
    p.nx = (uint32_t)nx;
    p.ts = (uint32_t)tile_size;
    p.n_iter = (uint32_t)n_iter;
    p.clamp_edge = (tile_size == 8) ? 1u : 0u;
    p.damp_ratio = damp_ratio;
    p.max_step = max_step;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_ref offset:0 atIndex:0];
    [enc setBuffer:b_gx offset:0 atIndex:1];
    [enc setBuffer:b_gy offset:0 atIndex:2];
    [enc setBuffer:b_hess offset:0 atIndex:3];
    [enc setBuffer:b_mov offset:0 atIndex:4];
    [enc setBuffer:b_flow offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    id<MTLComputePipelineState> pipe = c.pipe("l88_ica_refine_tile");
    if (!pipe) return false;
    [enc setComputePipelineState:pipe];
    // One threadgroup per tile; lanes cover the tile's pixels and drive the
    // butterfly reduction. n_pix (64 or 256 for the ts<=16 path) is a power of
    // two, which the reduction pairing requires.
    const NSUInteger n = (NSUInteger)ny * (NSUInteger)nx;
    const NSUInteger n_pix = (NSUInteger)tile_size * (NSUInteger)tile_size;
    auto align16 = [](NSUInteger v) -> NSUInteger { return (v + 15u) & ~(NSUInteger)15u; };
    const NSUInteger stage_bytes = align16(n_pix * sizeof(float));
    NSUInteger lanes = n_pix;
    while (lanes > 1 && lanes > pipe.maxTotalThreadsPerThreadgroup) lanes >>= 1;
    if (2 * stage_bytes > c.device.maxThreadgroupMemoryLength) return false;

    [enc setThreadgroupMemoryLength:stage_bytes atIndex:0];
    [enc setThreadgroupMemoryLength:stage_bytes atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:ica-refine");
    align_commit(cmd);
    return true;
}

} // namespace

static bool block_match_level_L2_metal_impl(const Image& ref, const Image& moving,
                                            int tile_size, int search_radius,
                                            FlowField& flow,
                                            float ambiguity_ratio,
                                            bool write_ambiguity,
                                            bool fallback_on_ambiguous) {
    if (!metal_gpu_init()) return false;
    const int ny = flow.ny, nx = flow.nx;
    if (ny <= 0 || nx <= 0) return true;
    id<MTLBuffer> ref_img = buf(ref.data.data(), ref.data.size() * sizeof(float));
    id<MTLBuffer> mov_img = buf(moving.data.data(), moving.data.size() * sizeof(float));
    id<MTLBuffer> flow_b = buf(flow.flow.data(), flow.flow.size() * sizeof(float));
    if (write_ambiguity)
        flow.match_ambiguous.assign((size_t)ny * (size_t)nx, 0u);
    id<MTLBuffer> b_ambiguity = write_ambiguity
        ? buf(nullptr, flow.match_ambiguous.size() * sizeof(uint32_t))
        : nil;
    if (!ref_img || !mov_img || !flow_b || (write_ambiguity && !b_ambiguity)) return false;
    if (!local_search_460_bufs(ref_img, mov_img, flow_b, ref.h, ref.w,
                               moving.h, moving.w, tile_size, search_radius,
                               ny, nx, false, b_ambiguity,
                               ambiguity_ratio, write_ambiguity,
                               fallback_on_ambiguous))
        return false;
    // Single-stage entry point: the helper above now commits without waiting,
    // so drain before reading the result back to the host.
    if (!align_drain()) return false;
    memcpy(flow.flow.data(), [flow_b contents], flow.flow.size() * sizeof(float));
    if (write_ambiguity)
        memcpy(flow.match_ambiguous.data(), [b_ambiguity contents],
               flow.match_ambiguous.size() * sizeof(uint32_t));
    return true;
}

static bool block_match_level_L1_metal_impl(const Image& ref, const Image& moving,
                                            int tile_size, int search_radius,
                                            FlowField& flow,
                                            float ambiguity_ratio,
                                            bool write_ambiguity,
                                            bool fallback_on_ambiguous) {
    if (!metal_gpu_init()) return false;
    const int ny = flow.ny, nx = flow.nx;
    if (ny <= 0 || nx <= 0) return true;
    id<MTLBuffer> b_ref = buf(ref.data.data(), ref.data.size() * sizeof(float));
    id<MTLBuffer> b_mov = buf(moving.data.data(), moving.data.size() * sizeof(float));
    id<MTLBuffer> b_flow = buf(flow.flow.data(), flow.flow.size() * sizeof(float));
    if (write_ambiguity)
        flow.match_ambiguous.assign((size_t)ny * (size_t)nx, 0u);
    id<MTLBuffer> b_ambiguity = write_ambiguity
        ? buf(nullptr, flow.match_ambiguous.size() * sizeof(uint32_t))
        : nil;
    if (!b_ref || !b_mov || !b_flow || (write_ambiguity && !b_ambiguity)) return false;
    if (!local_search_460_bufs(b_ref, b_mov, b_flow, ref.h, ref.w,
                               moving.h, moving.w, tile_size, search_radius,
                               ny, nx, true, b_ambiguity,
                               ambiguity_ratio, write_ambiguity,
                               fallback_on_ambiguous))
        return false;
    // Single-stage entry point: the helper above now commits without waiting,
    // so drain before reading the result back to the host.
    if (!align_drain()) return false;
    memcpy(flow.flow.data(), [b_flow contents], flow.flow.size() * sizeof(float));
    if (write_ambiguity)
        memcpy(flow.match_ambiguous.data(), [b_ambiguity contents],
               flow.match_ambiguous.size() * sizeof(uint32_t));
    return true;
}

static bool ica_refine_level_metal_impl(const Image& ref, const Image& gradx, const Image& grady,
                                        const std::vector<float>& hess_packed,
                                        const Image& moving, FlowField& flow,
                                        int tile_size, int n_iter,
                                        float damp_ratio, float max_step) {
    if (!metal_gpu_init()) return false;
    if (tile_size != 8 && tile_size != 16 && tile_size != 32 && tile_size != 64)
        return false;
    if (n_iter < 0) return false;
    const int ny = flow.ny, nx = flow.nx;
    if (ny <= 0 || nx <= 0) return true;
    const size_t ntiles = (size_t)ny * (size_t)nx;
    if (hess_packed.size() < ntiles * 4) return false;
    if (gradx.h != ref.h || gradx.w != ref.w || grady.h != ref.h || grady.w != ref.w)
        return false;
    id<MTLBuffer> b_ref = buf(ref.data.data(), ref.data.size() * sizeof(float));
    id<MTLBuffer> b_gx = buf(gradx.data.data(), gradx.data.size() * sizeof(float));
    id<MTLBuffer> b_gy = buf(grady.data.data(), grady.data.size() * sizeof(float));
    id<MTLBuffer> b_hess = buf(hess_packed.data(), hess_packed.size() * sizeof(float));
    id<MTLBuffer> b_mov = buf(moving.data.data(), moving.data.size() * sizeof(float));
    id<MTLBuffer> b_flow = buf(flow.flow.data(), flow.flow.size() * sizeof(float));
    if (!b_ref || !b_gx || !b_gy || !b_hess || !b_mov || !b_flow) return false;
    if (!ica_bufs(b_ref, b_gx, b_gy, b_hess, b_mov, b_flow,
                  ref.h, ref.w, moving.h, moving.w, ny, nx, tile_size, n_iter,
                  damp_ratio, max_step))
        return false;
    // Single-stage entry point: the helper above now commits without waiting,
    // so drain before reading the result back to the host.
    if (!align_drain()) return false;
    memcpy(flow.flow.data(), [b_flow contents], flow.flow.size() * sizeof(float));
    return true;
}

static bool downsample_by_metal_impl(const Image& src, int factor, Image& out) {
    if (!metal_gpu_init() || src.h <= 0 || src.w <= 0) return false;
    if (factor <= 1) {
        out = src;
        return true;
    }
    id<MTLBuffer> b_src = buf(src.data.data(), src.data.size() * sizeof(float));
    if (!b_src) return false;
    id<MTLBuffer> b_dst = nil;
    int dh = 0, dw = 0;
    if (!gpu_downsample_buf(b_src, src.h, src.w, factor, b_dst, dh, dw) || !b_dst)
        return false;
    out = Image(dh, dw, 1);
    // Single-stage entry point: the helper above now commits without waiting,
    // so drain before reading the result back to the host.
    if (!align_drain()) return false;
    memcpy(out.data.data(), [b_dst contents], (size_t)dh * dw * sizeof(float));
    return true;
}

namespace {

struct AlignImgParamsCPU {
    uint32_t h, w, _pad0 = 0, _pad1 = 0;
};
static_assert(sizeof(AlignImgParamsCPU) == 16, "AlignImgParamsCPU");

struct AlignHessParamsCPU {
    uint32_t h, w, ny, nx, ts;
    uint32_t _pad0 = 0, _pad1 = 0, _pad2 = 0;
};
static_assert(sizeof(AlignHessParamsCPU) == 32, "AlignHessParamsCPU");

struct AlignUpscaleParamsCPU {
    uint32_t in_ny, in_nx, target_ny, target_nx;
    uint32_t upsample_factor, repeat_factor, up_ny, up_nx;
    int32_t ts;
    int32_t ref_h, ref_w, mov_h, mov_w;
    uint32_t carry_ambiguity = 0;   // 1 = propagate the block-matching ambiguity flag
    uint32_t fallback_on_ambiguous = 0; // 1 = keep parent candidate on a near-tie
    float ambiguity_ratio = 1.10f;
    uint32_t _pad0 = 0;
};
static_assert(sizeof(AlignUpscaleParamsCPU) == 68, "AlignUpscaleParamsCPU");

// One pyramid level: upload ref, Sobel gx/gy, Hessian. Temps only — do not
// retain all levels at once (full-res sticky cache jetsams on 1×).
static bool prep_level_ica_gpu(const Image& r, int ts,
                               __strong id<MTLBuffer>& b_ref,
                               __strong id<MTLBuffer>& b_gx,
                               __strong id<MTLBuffer>& b_gy,
                               __strong id<MTLBuffer>& b_hess,
                               int& ny, int& nx) {
    auto& c = ctx();
    ny = (r.h + ts - 1) / ts;
    nx = (r.w + ts - 1) / ts;
    if (ny <= 0 || nx <= 0 || r.h <= 0 || r.w <= 0) return false;
    const void* key = r.data.empty() ? nullptr : (const void*)r.data.data();
    // Slots are few, so a linear scan is cheaper than any indexing scheme, and
    // it keeps this function's signature free of a level number it would
    // otherwise only use as a cache key.
    if (key) {
        for (int i = 0; i < MetalCtx::kIcaSlots; ++i) {
            const auto& sl = c.ica[i];
            if (sl.key == key && sl.ref && sl.gx && sl.gy && sl.hess &&
                sl.h == r.h && sl.w == r.w && sl.ts == ts &&
                sl.ny == ny && sl.nx == nx) {
                b_ref = sl.ref;
                b_gx = sl.gx;
                b_gy = sl.gy;
                b_hess = sl.hess;
                return true;
            }
        }
    }
    b_ref = buf(r.data.data(), r.data.size() * sizeof(float));
    const size_t pix_b = (size_t)r.h * (size_t)r.w * sizeof(float);
    const size_t hess_b = (size_t)ny * (size_t)nx * 4u * sizeof(float);
    b_gx = buf(nullptr, pix_b);
    b_gy = buf(nullptr, pix_b);
    b_hess = buf(nullptr, hess_b);
    if (!b_ref || !b_gx || !b_gy || !b_hess) return false;

    id<MTLComputePipelineState> px = c.pipe("l88_align_sobel_x");
    id<MTLComputePipelineState> py = c.pipe("l88_align_sobel_y");
    id<MTLComputePipelineState> ph = c.pipe("l88_align_hessian");
    if (!px || !py || !ph) return false;

    AlignImgParamsCPU ip{};
    ip.h = (uint32_t)r.h;
    ip.w = (uint32_t)r.w;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_ref offset:0 atIndex:0];
    [enc setBuffer:b_gx offset:0 atIndex:1];
    [enc setBytes:&ip length:sizeof(ip) atIndex:2];
    dispatch2(enc, px, (NSUInteger)r.w, (NSUInteger)r.h);
    [enc setBuffer:b_ref offset:0 atIndex:0];
    [enc setBuffer:b_gy offset:0 atIndex:1];
    [enc setBytes:&ip length:sizeof(ip) atIndex:2];
    dispatch2(enc, py, (NSUInteger)r.w, (NSUInteger)r.h);

    AlignHessParamsCPU hp{};
    hp.h = (uint32_t)r.h;
    hp.w = (uint32_t)r.w;
    hp.ny = (uint32_t)ny;
    hp.nx = (uint32_t)nx;
    hp.ts = (uint32_t)ts;
    [enc setBuffer:b_gx offset:0 atIndex:0];
    [enc setBuffer:b_gy offset:0 atIndex:1];
    [enc setBuffer:b_hess offset:0 atIndex:2];
    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    [enc setComputePipelineState:ph];
    const NSUInteger ntiles = (NSUInteger)ny * (NSUInteger)nx;
    NSUInteger tg = std::min(ntiles, (NSUInteger)ph.maxTotalThreadsPerThreadgroup);
    if (tg == 0) tg = 1;
    [enc dispatchThreads:MTLSizeMake(ntiles, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:prep-sobel-hessian");
    align_commit(cmd);
    const bool ok = true;
    if (ok && key) {
        // Reuse the slot already holding this level, else take the next one.
        int slot = -1;
        for (int i = 0; i < MetalCtx::kIcaSlots && slot < 0; ++i)
            if (c.ica[i].key == key && c.ica[i].h == r.h &&
                c.ica[i].w == r.w && c.ica[i].ts == ts)
                slot = i;
        if (slot < 0) {
            slot = c.ica_next;
            c.ica_next = (c.ica_next + 1) % MetalCtx::kIcaSlots;
        }
        auto& sl = c.ica[slot];
        sl.key = key;
        sl.ref = b_ref;
        sl.gx = b_gx;
        sl.gy = b_gy;
        sl.hess = b_hess;
        sl.h = r.h;
        sl.w = r.w;
        sl.ts = ts;
        sl.ny = ny;
        sl.nx = nx;
    }
    return ok;
}

// __strong out-param: ARC requires it for id& (same as gpu_downsample_buf).
static bool upscale_flow_460_bufs(id<MTLBuffer> b_in, int in_ny, int in_nx,
                                  id<MTLBuffer> b_ref, id<MTLBuffer> b_mov,
                                  __strong id<MTLBuffer>& b_out,
                                  int target_ny, int target_nx,
                                  int upsample_factor, int new_tile_size,
                                  int prev_tile_size,
                                  int ref_h, int ref_w, int mov_h, int mov_w,
                                  id<MTLBuffer> b_amb_in = nil,
                                  __strong id<MTLBuffer>* b_amb_out = nullptr,
                                  bool fallback_on_ambiguous = false,
                                  float ambiguity_ratio = 1.10f) {
    auto& c = ctx();
    int tile_ratio = new_tile_size / std::max(1, prev_tile_size);
    int repeat_factor = upsample_factor / std::max(1, tile_ratio);
    if (repeat_factor < 1) repeat_factor = 1;
    int up_ny = in_ny * repeat_factor;
    int up_nx = in_nx * repeat_factor;
    const size_t out_b = (size_t)target_ny * (size_t)target_nx * 2u * sizeof(float);
    b_out = buf(nullptr, out_b);
    if (!b_out) return false;
    // The grid changes size between levels, so the ambiguity flag needs its own
    // resized buffer here, filled by the kernel from whichever coarse tile
    // supplied the winning candidate.
    const bool carry_amb = (b_amb_in != nil && b_amb_out != nullptr);
    if (carry_amb) {
        *b_amb_out = buf(nullptr, (size_t)target_ny * (size_t)target_nx * sizeof(uint32_t));
        if (!*b_amb_out) return false;
    }

    AlignUpscaleParamsCPU p{};
    p.in_ny = (uint32_t)in_ny;
    p.in_nx = (uint32_t)in_nx;
    p.target_ny = (uint32_t)target_ny;
    p.target_nx = (uint32_t)target_nx;
    p.upsample_factor = (uint32_t)upsample_factor;
    p.repeat_factor = (uint32_t)repeat_factor;
    p.up_ny = (uint32_t)up_ny;
    p.up_nx = (uint32_t)up_nx;
    p.ts = (int32_t)new_tile_size;
    p.ref_h = (int32_t)ref_h;
    p.ref_w = (int32_t)ref_w;
    p.mov_h = (int32_t)mov_h;
    p.mov_w = (int32_t)mov_w;
    p.carry_ambiguity = carry_amb ? 1u : 0u;
    p.fallback_on_ambiguous = fallback_on_ambiguous ? 1u : 0u;
    if (!std::isfinite(ambiguity_ratio)) ambiguity_ratio = 1.10f;
    p.ambiguity_ratio = std::max(ambiguity_ratio, 1.0f);

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    id<MTLComputePipelineState> pipe = c.pipe("l88_align_upscale_flow_460");
    if (!pipe) return false;
    [enc setBuffer:b_in offset:0 atIndex:0];
    [enc setBuffer:b_ref offset:0 atIndex:1];
    [enc setBuffer:b_mov offset:0 atIndex:2];
    [enc setBuffer:b_out offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    // Bound unconditionally because the kernel declares them; harmless aliases
    // when carry_amb is false, since the kernel guards on p.carry_ambiguity.
    [enc setBuffer:(carry_amb ? b_amb_in : b_in) offset:0 atIndex:5];
    [enc setBuffer:(carry_amb ? *b_amb_out : b_out) offset:0 atIndex:6];
    dispatch2(enc, pipe, (NSUInteger)target_nx, (NSUInteger)target_ny);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:upscale-flow");
    align_commit(cmd);
    return true;
}

// upscale_lvl bilinear — 1.4 (Config::align_match_14). Twin of
// upscale_flow_bilinear_14() in align.cpp: a pure bilinear resize of the flow
// field, no ref/moving, no ambiguity carry (the caller reallocates a fresh
// zero ambiguity buffer for the resized grid, matching 1.4's flow-only path).
static bool upscale_flow_bilinear_bufs(id<MTLBuffer> b_in, int in_ny, int in_nx,
                                       __strong id<MTLBuffer>& b_out,
                                       int target_ny, int target_nx,
                                       int upsample_factor, int new_tile_size,
                                       int prev_tile_size) {
    auto& c = ctx();
    int tile_ratio = new_tile_size / std::max(1, prev_tile_size);
    int repeat_factor = upsample_factor / std::max(1, tile_ratio);
    if (repeat_factor < 1) repeat_factor = 1;
    int up_ny = in_ny * repeat_factor;
    int up_nx = in_nx * repeat_factor;
    const size_t out_b = (size_t)target_ny * (size_t)target_nx * 2u * sizeof(float);
    b_out = buf(nullptr, out_b);
    if (!b_out) return false;

    AlignUpscaleParamsCPU p{};
    p.in_ny = (uint32_t)in_ny;
    p.in_nx = (uint32_t)in_nx;
    p.target_ny = (uint32_t)target_ny;
    p.target_nx = (uint32_t)target_nx;
    p.upsample_factor = (uint32_t)upsample_factor;
    p.repeat_factor = (uint32_t)repeat_factor;
    p.up_ny = (uint32_t)up_ny;
    p.up_nx = (uint32_t)up_nx;
    p.ts = (int32_t)new_tile_size;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    id<MTLComputePipelineState> pipe = c.pipe("l88_align_upscale_flow_bilinear");
    if (!pipe) return false;
    [enc setBuffer:b_in offset:0 atIndex:0];
    [enc setBuffer:b_out offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, pipe, (NSUInteger)target_nx, (NSUInteger)target_ny);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:upscale-flow");
    align_commit(cmd);
    return true;
}

} // namespace

static bool g_dumped_ref_grads = false;

static bool align_metal_impl(const Pyramid& ref_pyr, const Image& ref_grey,
                 const Image& moving_grey,
                 const Config& cfg, int tile_size, FlowField& flow_out,
                 f32 initial_dx, f32 initial_dy, f32 initial_rotation_rad) {
    if (!metal_gpu_init()) return false;
    // Same reason as the grey FFT: the L2 path soft-commits mid-stage.
    ProfStageScope prof_stage("align:soft-segments");
    const int nlev = (int)ref_pyr.levels.size();
    if (nlev <= 0) return false;
    if (ref_grey.h <= 0 || ref_grey.w <= 0 ||
        moving_grey.h <= 0 || moving_grey.w <= 0) return false;
    // Fine-first levels[]: params arrays are fine→coarse, so index with lvl.
    for (int lvl = 0; lvl < nlev; ++lvl) {
        // Grey-domain tile size -- bm_tile_sizes is in RAW pixels. Mirrors
        // align() in align.cpp; see Config::grey_tile_size.
        int ts = cfg.grey_tile_size((lvl < (int)cfg.bm_tile_sizes.size())
                     ? cfg.bm_tile_sizes[lvl] : tile_size);
        if (ts != 8 && ts != 16 && ts != 32 && ts != 64) return false;
        std::string metric = "L2";
        if (lvl < (int)cfg.bm_metrics.size()) metric = cfg.bm_metrics[lvl];
        int radius = (lvl < (int)cfg.bm_search_radii.size()) ? cfg.bm_search_radii[lvl] : 2;
        if (metric != "L1" && metric != "L2") return false;
        if (radius < 0) return false;
    }

    // Drain any work left in flight by an early return from a previous call.
    (void)align_drain();
    auto& c = ctx();
    // The moving grey is already in GPU memory -- compute_grey_fft_metal_impl
    // pinned it as sticky_grey, and this is the only consumer. At 4032x3024 with
    // a 16px tile there is no padding to add either, so the previous form cost a
    // 48.8MB host copy (pad_image_circular returns a by-reference parameter by
    // value) plus a 48.8MB newBufferWithBytes, per comparison frame, to
    // reproduce bytes that had not moved.
    //
    // Safe to hand the pooled FFT output to the pyramid here: nothing writes it
    // again until the next frame's grey, and align_drain() below completes all
    // of this call's work before returning.
    const int grey_ts = cfg.grey_tile_size(tile_size);
    Image moving_padded_grey;   // stays empty on the resident path
    int mov0_h = moving_grey.h, mov0_w = moving_grey.w;
    id<MTLBuffer> mov0 = nil;
    if (pad_image_circular_amount(moving_grey, grey_ts) == 0 &&
        c.sticky_grey && c.sticky_grey_h == moving_grey.h &&
        c.sticky_grey_w == moving_grey.w) {
        mov0 = c.sticky_grey;
    } else {
        // Padding is needed (the grey does not tile evenly at this tile size --
        // e.g. 32/64 px tiles). pad_image_circular reads CPU pixels, but on the
        // resident path moving_grey is header-only: its pixels live in
        // sticky_grey on the GPU and moving_grey.data is empty, so padding it
        // directly dereferenced a null buffer and crashed (SIGSEGV in
        // pad_image_circular). Materialise the grey from the shared GPU buffer
        // first. This readback only happens when padding is actually required
        // (non-16 tiles), so the fast no-copy path for 16px tiles is unchanged.
        Image src = moving_grey;
        if (src.data.empty()) {
            if (c.sticky_grey && c.sticky_grey_h == moving_grey.h &&
                c.sticky_grey_w == moving_grey.w) {
                src = Image(moving_grey.h, moving_grey.w, 1);
                memcpy(src.data.data(), [c.sticky_grey contents],
                       (size_t)moving_grey.h * (size_t)moving_grey.w * sizeof(float));
            } else {
                // No CPU pixels and no matching resident buffer to read back.
                return false;
            }
        }
        moving_padded_grey = pad_image_circular(src, grey_ts);
        mov0_h = moving_padded_grey.h;
        mov0_w = moving_padded_grey.w;
        mov0 = buf(moving_padded_grey.data.data(),
                   moving_padded_grey.data.size() * sizeof(float));
    }
    if (!mov0) return false;

    struct Lev {
        id<MTLBuffer> img = nil;
        int h = 0, w = 0;
    };
    std::vector<Lev> mov_pyr((size_t)nlev);
    mov_pyr[0] = {mov0, mov0_h, mov0_w};
    for (int i = 0; i < nlev; ++i) {
        int f = (i < (int)cfg.bm_factors.size()) ? cfg.bm_factors[i] : 1;
        if (i == 0 && f == 1) continue;
        if (i == 0) {
            id<MTLBuffer> dst = nil;
            int dh = 0, dw = 0;
            if (!gpu_downsample_buf(mov0, mov0_h, mov0_w, f, dst, dh, dw))
                return false;
            mov_pyr[0] = {dst, dh, dw};
        } else {
            id<MTLBuffer> dst = nil;
            int dh = 0, dw = 0;
            const Lev& prev = mov_pyr[(size_t)i - 1];
            if (!gpu_downsample_buf(prev.img, prev.h, prev.w, f, dst, dh, dw))
                return false;
            mov_pyr[(size_t)i] = {dst, dh, dw};
        }
    }
    for (int i = 1; i < nlev; ++i) {
        if (!mov_pyr[(size_t)i].img) return false;
    }

    id<MTLBuffer> b_flow = nil;
    id<MTLBuffer> b_ambiguity = nil;
    int flow_ny = 0, flow_nx = 0;
    int ambiguity_ny = 0, ambiguity_nx = 0;
    const bool want_amb = cfg.flow_reject_ambiguous_enabled;
    const bool ica_all = cfg.ica_every_level();

    for (int lvl = nlev - 1; lvl >= 0; --lvl) {
        const Image& r = ref_pyr.levels[(size_t)lvl];
        const Lev& m = mov_pyr[(size_t)lvl];
        // Grey-domain tile size -- bm_tile_sizes is in RAW pixels. Mirrors
        // align() in align.cpp; see Config::grey_tile_size.
        int ts = cfg.grey_tile_size((lvl < (int)cfg.bm_tile_sizes.size())
                     ? cfg.bm_tile_sizes[lvl] : tile_size);
        int radius = cfg.search_radius_for_level(lvl);

        id<MTLBuffer> b_ref = ref_level_buffer(r);
        if (!b_ref) return false;
        int ny = r.h / ts;
        int nx = r.w / ts;
        if (ny <= 0 || nx <= 0) return false;

        if (!b_flow) {
            flow_ny = ny;
            flow_nx = nx;
            const int abs_factor = (lvl < (int)ref_pyr.abs_factors.size())
                                   ? ref_pyr.abs_factors[(size_t)lvl] : 1;
            FlowField initial = make_global_initial_flow(ny, nx, ts, abs_factor,
                                                         ref_grey.h, ref_grey.w,
                                                         initial_dx, initial_dy,
                                                         initial_rotation_rad);
            b_flow = buf(initial.flow.data(),
                         (size_t)ny * (size_t)nx * 2u * sizeof(float));
            if (!b_flow) return false;
        } else {
            int upsample_factor = ((lvl + 1) < (int)cfg.bm_factors.size())
                                  ? cfg.bm_factors[lvl + 1] : 1;
            int prev_ts = ((lvl + 1) < (int)cfg.bm_tile_sizes.size())
                          ? cfg.grey_tile_size(cfg.bm_tile_sizes[lvl + 1]) : ts;
            id<MTLBuffer> b_up = nil;
            id<MTLBuffer> b_amb_up = nil;
            if (!cfg.use_candidate_flow_upsample()) {
                // Bilinear flow resize, no ambiguity carry -- 1.4's form, and
                // what flow_upsample_candidates = false selects. The stale
                // b_ambiguity (coarse-grid sized) is left to the realloc-on-
                // mismatch guard just below, which hands the next level fresh
                // zeros -- matching 1.4's flow-only upscale.
                if (!upscale_flow_bilinear_bufs(b_flow, flow_ny, flow_nx, b_up,
                                                ny, nx, upsample_factor, ts,
                                                prev_ts) || !b_up)
                    return false;
            } else {
                if (!upscale_flow_460_bufs(b_flow, flow_ny, flow_nx, b_ref, m.img,
                                           b_up, ny, nx, upsample_factor, ts, prev_ts,
                                           r.h, r.w, m.h, m.w,
                                           want_amb ? b_ambiguity : nil,
                                           want_amb ? &b_amb_up : nullptr,
                                           cfg.align_ambiguous_fallback_enabled,
                                           cfg.flow_reject_1d_ambiguity_ratio) || !b_up)
                    return false;
            }
            b_flow = b_up;
            if (want_amb && b_amb_up) {
                b_ambiguity = b_amb_up;
                ambiguity_ny = ny;
                ambiguity_nx = nx;
            }
            flow_ny = ny;
            flow_nx = nx;
        }

        // Not reset per level: the flag accumulates from the coarsest level,
        // where a wrong match is 8px x 32 abs factor = 256 raw px of error, down
        // to the finest. The upscale above resized and propagated it, and
        // local_search ORs its own finding into it.
        if (want_amb && (!b_ambiguity || ambiguity_ny != ny || ambiguity_nx != nx)) {
            b_ambiguity = buf(nullptr, (size_t)ny * (size_t)nx * sizeof(uint32_t));
            if (!b_ambiguity) return false;
            ambiguity_ny = ny;
            ambiguity_nx = nx;
        }

        std::string metric = "L2";
        if (lvl < (int)cfg.bm_metrics.size()) metric = cfg.bm_metrics[lvl];
        bool bm_ok = false;
        if (metric == "L1")
            bm_ok = local_search_460_bufs(b_ref, m.img, b_flow, r.h, r.w,
                                          m.h, m.w, ts, radius, ny, nx, true,
                                          b_ambiguity,
                                          cfg.flow_reject_1d_ambiguity_ratio,
                                          want_amb,
                                          cfg.align_ambiguous_fallback_enabled);
        else
            bm_ok = local_search_460_bufs(b_ref, m.img, b_flow, r.h, r.w,
                                          m.h, m.w, ts, radius, ny, nx, false,
                                          b_ambiguity,
                                          cfg.flow_reject_1d_ambiguity_ratio,
                                          want_amb,
                                          cfg.align_ambiguous_fallback_enabled);
        if (!bm_ok) return false;
        // HDR+ sub-pixel refinement of this level's integer shifts (L2 levels
        // only). Non-fatal: a failed refine costs sub-pixel precision, not the
        // frame. Runs BEFORE the upscale multiplies the quantisation error.
        if (cfg.bm_subpixel_enabled && metric != "L1")
            (void)bm_subpixel_bufs(b_ref, m.img, b_flow, r.h, r.w,
                                   m.h, m.w, ny, nx, ts);
        // Fresh per-level LK (Config::lk_every_level_enabled); non-fatal.
        if (cfg.lk_every_level_enabled)
            (void)lk_fresh_bufs(b_ref, m.img, b_flow, r.h, r.w,
                                m.h, m.w, ny, nx, ts, cfg.ica_n_iter);

        // alignment.py align_lvl: block matching, then ICA, on this level --
        // before upscale_flow multiplies whatever error is left by the
        // upsampling factor on the way to the next one.
        if (ica_all && !(lvl == 0 && cfg.ica_per_level_coarse_only())) {
            id<MTLBuffer> l_ref = nil, l_gx = nil, l_gy = nil, l_hess = nil;
            int l_ny = 0, l_nx = 0;
            // Not fatal. A refinement that cannot be prepared costs this level
            // its sub-pixel correction; failing the whole call loses the frame,
            // because pipeline_paths treats a false return as "Metal alignment
            // failed" and skips it. Losing precision beats losing the frame.
            if (!prep_level_ica_gpu(r, ts, l_ref, l_gx, l_gy, l_hess, l_ny, l_nx))
                continue;
            // prep tiles with ceil, block matching with floor; they agree for
            // every shipped pyramid, but skip rather than dispatch a mismatched
            // grid if a future tile size makes them differ.
            if (l_ny == ny && l_nx == nx &&
                !ica_bufs(l_ref, l_gx, l_gy, l_hess, m.img, b_flow,
                          r.h, r.w, m.h, m.w, ny, nx, ts, cfg.ica_n_iter,
                          ica_damp_ratio_metal(cfg), ica_max_step_metal(cfg, radius)))
                return false;
        }
    }

    // No drain here: nothing below reads GPU memory on the CPU until the flow
    // readback, and the ICA stages are ordered behind the pyramid work by the
    // queue. Draining here would stall out most of the async benefit.
    // Full-res FFT grey keeps the single finest-level refinement, unchanged.
    // With per-level ICA the loop already refined level 0 and repeating it here
    // would run ICA twice on the finest scale.
    if (!b_flow || flow_ny <= 0 || flow_nx <= 0) return false;
    // Coarse-only leaves the finest level to this pass, so it must still run.
    if (!ica_all || cfg.ica_per_level_coarse_only()) {
    id<MTLBuffer> b_ref_native = nil, b_gx = nil, b_gy = nil, b_hess = nil;
    int ica_ny = 0, ica_nx = 0;
    if (!prep_level_ica_gpu(ref_grey, tile_size, b_ref_native, b_gx, b_gy, b_hess,
                            ica_ny, ica_nx))
        return false;
    if (ica_ny != flow_ny || ica_nx != flow_nx) return false;
    if (!g_dumped_ref_grads && b_gx && b_gy) {
        debug_dump_bin("cpp_gradx_ica", (const float*)[b_gx contents],
                       (size_t)ref_grey.h * (size_t)ref_grey.w);
        debug_dump_bin("cpp_grady_ica", (const float*)[b_gy contents],
                       (size_t)ref_grey.h * (size_t)ref_grey.w);
        g_dumped_ref_grads = true;
    }
    // The pooled grey-FFT output is exactly these pixels and nothing rewrites it
    // before align_drain() below, so this reuses it rather than uploading the
    // plane a third time. Falls back to an upload when the pin is stale (the
    // Decimate grey path never sets one).
    id<MTLBuffer> b_mov_native = nil;
    if (c.sticky_grey && c.sticky_grey_h == moving_grey.h &&
        c.sticky_grey_w == moving_grey.w) {
        b_mov_native = c.sticky_grey;
    } else {
        b_mov_native = buf(moving_grey.data.data(),
                           moving_grey.data.size() * sizeof(float));
    }
    if (!b_mov_native) return false;
    if (!ica_bufs(b_ref_native, b_gx, b_gy, b_hess, b_mov_native, b_flow,
                  ref_grey.h, ref_grey.w, moving_grey.h, moving_grey.w,
                  flow_ny, flow_nx, tile_size, cfg.ica_n_iter,
                  ica_damp_ratio_metal(cfg),
                  ica_max_step_metal(cfg, cfg.search_radius_for_level(0))))
        return false;
    }

    // Single sync point for the whole align before the CPU reads the flow.
    if (!align_drain()) return false;
    flow_out = FlowField(flow_ny, flow_nx);
    memcpy(flow_out.flow.data(), [b_flow contents],
           flow_out.flow.size() * sizeof(float));
    if (want_amb && b_ambiguity &&
        ambiguity_ny == flow_ny && ambiguity_nx == flow_nx) {
        flow_out.match_ambiguous.assign((size_t)flow_ny * (size_t)flow_nx, 0u);
        memcpy(flow_out.match_ambiguous.data(), [b_ambiguity contents],
               flow_out.match_ambiguous.size() * sizeof(uint32_t));
    }
    return true;
}

void metal_clear_ref_ica_cache() {
    auto& c = ctx();
    for (int i = 0; i < MetalCtx::kIcaSlots; ++i) c.ica[i] = {};
    c.ica_next = 0;
    for (int i = 0; i < MetalCtx::kRefLevelSlots; ++i) c.ref_level[i] = {};
    c.ref_level_next = 0;
    g_dumped_ref_grads = false;
}

void metal_invalidate_sticky_grey() {
    if (!metal_gpu_init()) return;
    auto& c = ctx();
    c.sticky_grey = nil;
    c.sticky_grey_h = c.sticky_grey_w = 0;
}

// --- Autorelease boundaries -------------------------------------------------
//
// MTLCommandBuffer and MTLComputeCommandEncoder come back autoreleased, and a
// command buffer retains every resource it references until it is deallocated.
// align_metal alone opens ~14 command buffers per comparison frame, each holding
// multi-megabyte grey/flow/gradient buffers, so with no pool on the calling
// thread a burst accumulated every frame's Metal temporaries before anything was
// released. Measured peak footprint reached 2784MB with only 287MB of jetsam
// headroom left, with the peak landing in the analyze loop.
//
// These wrappers bound that to one call's worth. The bodies are unchanged; the
// C++ return values are not autoreleased objects, so constructing them inside
// the pool and returning after it drains is safe.
Image compute_grey_fft_metal(const Image& raw) {
    @autoreleasepool { return compute_grey_fft_metal_impl(raw); }
}

bool align_metal(const Pyramid& ref_pyr, const Image& ref_grey,
                 const Image& moving_grey,
                 const Config& cfg, int tile_size, FlowField& flow_out,
                 f32 initial_dx, f32 initial_dy, f32 initial_rotation_rad) {
    @autoreleasepool {
        return align_metal_impl(ref_pyr, ref_grey, moving_grey, cfg, tile_size,
                                flow_out, initial_dx, initial_dy, initial_rotation_rad);
    }
}

// l88: @autoreleasepool wrappers for the per-level entry points (see the header of this file).
bool block_match_level_L2_metal(const Image& ref, const Image& moving,
                                int tile_size, int search_radius,
                                FlowField& flow,
                                float ambiguity_ratio,
                                bool write_ambiguity,
                                bool fallback_on_ambiguous) {
    @autoreleasepool {
        return block_match_level_L2_metal_impl(ref, moving, tile_size, search_radius, flow, ambiguity_ratio,
                                               write_ambiguity, fallback_on_ambiguous);
    }
}

bool block_match_level_L1_metal(const Image& ref, const Image& moving,
                                int tile_size, int search_radius,
                                FlowField& flow,
                                float ambiguity_ratio,
                                bool write_ambiguity,
                                bool fallback_on_ambiguous) {
    @autoreleasepool {
        return block_match_level_L1_metal_impl(ref, moving, tile_size, search_radius, flow, ambiguity_ratio,
                                               write_ambiguity, fallback_on_ambiguous);
    }
}

bool ica_refine_level_metal(const Image& ref, const Image& gradx, const Image& grady,
                            const std::vector<float>& hess_packed,
                            const Image& moving, FlowField& flow,
                            int tile_size, int n_iter,
                            float damp_ratio, float max_step) {
    @autoreleasepool {
        return ica_refine_level_metal_impl(ref, gradx, grady, hess_packed, moving, flow, tile_size, n_iter, damp_ratio,
                                           max_step);
    }
}

bool downsample_by_metal(const Image& src, int factor, Image& out) {
    @autoreleasepool { return downsample_by_metal_impl(src, factor, out); }
}

bool metal_decode_raw16_to_float(const void* raw_data, size_t raw_bytes,
                                 int h, int w, int bytes_per_row,
                                 const float site_black[4],
                                 const float site_denom[4],
                                 const float site_wb[4],
                                 int src_y0, int src_x0, int out_h, int out_w,
                                 int gpu_slot, bool keep_host,
                                 Image& out) {
    @autoreleasepool {
        return metal_decode_raw16_to_float_impl(raw_data, raw_bytes, h, w, bytes_per_row, site_black, site_denom, site_wb,
                                                src_y0, src_x0, out_h, out_w, gpu_slot, keep_host, out);
    }
}

// l88 (new, not in 88759c3): drop everything the GPU alignment keeps between frames once the burst is aligned --
// the raw-decode pools, the pinned grey and its pool, the reference level uploads and the reference ICA gradients / Hessians (the same
// fields 88759c3's metal_trim_analyze_scratch and metal_clear_ref_ica_cache drop), the in-flight command buffer, and
// l88_mps_fft's staging buffers. The compiled pipelines and, for frames up to 16 MP, the compiled MPSGraph plan
// (rebuilding it costs ~1 s at 12 MP) stay for the next shot, as in 88759c3 (mps_fft_release_buffers). A larger plan
// (48 MP frames: its spectrum mask constant alone is ~195 MB) is released too, so it never sits through the merge.
void l88_metal_release_burst() {
    @autoreleasepool {
        (void)align_drain();
        auto& c = ctx();
        const bool big_plan = c.fft_out_b > (size_t)16 * 1024 * 1024 * sizeof(float);
        c.fft_out = nil;
        c.fft_out_b = 0;
        c.decode_raw16 = nil;
        c.decode_raw16_b = 0;
        c.decode_out = nil;
        c.decode_out_b = 0;
        c.sticky_grey = nil;
        c.sticky_grey_h = c.sticky_grey_w = 0;
        for (int i = 0; i < MetalCtx::kIcaSlots; ++i) c.ica[i] = {};
        c.ica_next = 0;
        for (int i = 0; i < MetalCtx::kRefLevelSlots; ++i) c.ref_level[i] = {};
        c.ref_level_next = 0;
        g_dumped_ref_grads = false;
        if (big_plan)
            mps_fft_release_all();
        else
            mps_fft_release_buffers();
    }
}

} // namespace hhsr88
