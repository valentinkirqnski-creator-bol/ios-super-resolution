// Metal runtime for grey-FFT + L2 BM + merge accumulate (Apple / iOS only).
// Chunks large batches so full-res (1×) fits in memory / GPU time; 2× crop is smaller.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "metal_gpu.h"
#include "ga84_align.h"
#include "ga84_metal_src.h"
#include "rob84s/rob84s.h"
#include "cref.h"
#include "cref_weights.h"
#include "hfnn.h"
#include "hfnn_weights.h"
#include "mann.h"
#include "mann_weights.h"
#include "dng_writer.h"
#include "debug_utils.h"
#include "prof.h"
#include "mps_fft.h"
// RR_WEIGHTS_N, for the static_assert that the generated table below matches
// the layout the kernel reads, and the compiled-in weights themselves.
#include "robustness_refine_shared.h"
#include "robustness_refine_weights.h"
#include "robust_nn_shared.h"   // RNN_NF / RNN15_* sizes for the v15 band buffers
#include <algorithm>
#include <map>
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

namespace hhsr {
namespace {

// Bluestein A scratch rows per dispatch (~16MB at m=8192 with 128).
static constexpr uint32_t kFftBatchChunk = 320;
// Soft commit (no wait) every N Bluestein groups to bound CB size; dual-A covers hazards.
static constexpr uint32_t kCommitEveryChunks = 24;
// Soft commit every N column strips in 2D FFT (no wait).
static constexpr uint32_t kColCommitEvery = 48;
// Max L2 tiles processed together (buffers scale with ntiles * N²).
// Larger chunks + dual-slot async (below) cut full-res 1× sync thrash.
static constexpr uint32_t kL2TileChunk = 2048;

static int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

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
        const char* need[] = {
            "raw16_to_float_bayer",
            "fft1d_pow2_cpp", "fft1d_bitrev", "fft1d_butterfly", "fft_scale_inv", "make_chirp",
            "fft_stockham_stage", "fft_copy_batch",
            "bluestein_pack_A", "bluestein_clear_B", "bluestein_fill_B", "bluestein_extract",
            "cbuf_mul_broadcast_B", "pack_rows_real", "transpose_c",
            "gather_cols", "scatter_cols", "fftshift_swap_x", "fftshift_swap_y",
            "fftshift2d_c", "zero_fft_borders", "zero_fft_borders_natural", "extract_real",
            "merge_accumulate_comp_x4",
            "align_local_search_460",
            "l2_pack_tiles", "l2_conj_mul", "l2_argmin", "fftshift2d_real",
            "pack_tile_rows", "take_rfft_half", "write_rfft_cols_from_half",
            "write_half_from_cols", "expand_half_to_full_rows", "extract_real_tiles",
            "merge_accumulate_comp", "merge_accumulate_ref", "merge_band_fused",
            "kernel_gat", "kernel_decimate_grey", "kernel_gradients", "kernel_estimate_cov",
            "rob_guide_bayer", "rob_local_stats_3x3", "rob_upscale_dogson",
            "rob_lowpass_gaussian5x5", "rob_hf_loss_adaptive",
            "rob_tile_residual_high", "rob_make_mask", "rob_make_mask_raw", "rob_local_min_5x5",
            "rob_row_activity",
            "l1_bm_ts16", "l1_bm_ts32", "l1_bm_ts64", "ica_refine_tile",
            "pyr_conv_y", "pyr_conv_x", "pyr_subsample",
            "align_sobel_x", "align_sobel_y", "align_hessian",
            "align_upscale_flow", "align_upscale_flow_460", "bm_subpixel_refine",
            "lk_refine_fresh",
            "align_upscale_flow_bilinear",
            "merge_normalize_rgb16",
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

// Commit and wait — only for final readback / error boundaries.
static bool flush_cmd(__strong id<MTLCommandBuffer>& cmd) {
    auto& c = ctx();
    if (!cmd) return false;
    if (g_prof_stage) prof_tag_gpu(cmd, g_prof_stage);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    cmd = [c.queue commandBuffer];
    return cmd != nil;
}

// Commit without waiting so the GPU can stay busy; caller must not reuse
// resources still owned by the previous CB (use dual scratch).
static bool commit_cmd(__strong id<MTLCommandBuffer>& cmd) {
    auto& c = ctx();
    if (!cmd) return false;
    if (g_prof_stage) prof_tag_gpu(cmd, g_prof_stage);
    [cmd commit];
    cmd = [c.queue commandBuffer];
    return cmd != nil;
}

// Parallel staged pow2 FFT — no CPU sync (encode only).
static bool fft1d_pow2_encode(id<MTLBuffer> data, uint32_t n, uint32_t stride,
                              uint32_t batch_offset, uint32_t batch,
                              bool inverse, bool apply_inv_scale,
                              __strong id<MTLCommandBuffer>& cmd) {
    if (n <= 1 || batch == 0) return true;
    if ((n & (n - 1)) != 0) return false;
    auto& c = ctx();
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;

    uint32_t n_u = n, str = stride, bat = batch;
    int inv = inverse ? 1 : 0;
    NSUInteger byte_off = (NSUInteger)batch_offset * stride * sizeof(float) * 2;

    [enc setBuffer:data offset:byte_off atIndex:0];
    [enc setBytes:&n_u length:sizeof(n_u) atIndex:1];
    [enc setBytes:&str length:sizeof(str) atIndex:2];
    [enc setBytes:&bat length:sizeof(bat) atIndex:3];
    dispatch2(enc, c.pipe("fft1d_bitrev"), n, batch);

    for (uint32_t len = 2; len <= n; len <<= 1) {
        [enc setBuffer:data offset:byte_off atIndex:0];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:1];
        [enc setBytes:&str length:sizeof(str) atIndex:2];
        [enc setBytes:&bat length:sizeof(bat) atIndex:3];
        [enc setBytes:&len length:sizeof(len) atIndex:4];
        [enc setBytes:&inv length:sizeof(inv) atIndex:5];
        dispatch2(enc, c.pipe("fft1d_butterfly"), n / 2, batch);
    }

    if (inverse && apply_inv_scale) {
        [enc setBuffer:data offset:byte_off atIndex:0];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:1];
        [enc setBytes:&str length:sizeof(str) atIndex:2];
        [enc setBytes:&bat length:sizeof(bat) atIndex:3];
        dispatch2(enc, c.pipe("fft_scale_inv"), n, batch);
    }
    [enc endEncoding];
    return true;
}

static bool fft1d_pow2_gpu(id<MTLBuffer> data, uint32_t n, uint32_t stride,
                           uint32_t batch, bool inverse, bool apply_inv_scale,
                           __strong id<MTLCommandBuffer>& cmd) {
    // Encode all batches without mid-flush; caller flushes at phase boundaries.
    for (uint32_t b0 = 0; b0 < batch; b0 += kFftBatchChunk) {
        uint32_t bc = std::min(kFftBatchChunk, batch - b0);
        if (!fft1d_pow2_encode(data, n, stride, b0, bc, inverse, apply_inv_scale, cmd))
            return false;
    }
    return true;
}

static bool fft1d_bluestein_gpu(id<MTLBuffer> data, uint32_t n, uint32_t stride,
                                uint32_t batch, bool inverse,
                                __strong id<MTLCommandBuffer>& cmd) {
    if (n <= 1 || batch == 0) return true;
    if ((n & (n - 1)) == 0)
        return fft1d_pow2_gpu(data, n, stride, batch, inverse, /*scale*/true, cmd);

    auto& c = ctx();
    const uint32_t m = (uint32_t)next_pow2(2 * (int)n - 1);
    const size_t chirp_bytes = sizeof(float) * 2 * n;
    const size_t B_bytes = sizeof(float) * 2 * m;
    const size_t A_bytes = sizeof(float) * 2 * m * kFftBatchChunk;
    id<MTLBuffer> A0 = c.scratch(c.scratch_A0, c.scratch_A0_bytes, A_bytes);
    id<MTLBuffer> A1 = c.scratch(c.scratch_A1, c.scratch_A1_bytes, A_bytes);
    if (!A0 || !A1) return false;

    uint32_t n_u = n, m_u = m;
    int inv = inverse ? 1 : 0;
    id<MTLBuffer> chirp = nil;
    id<MTLBuffer> B = nil;

    if (c.cache_n == n && c.cache_inv == inv && c.cache_chirp && c.cache_B) {
        chirp = c.cache_chirp;
        B = c.cache_B;
    } else {
        chirp = c.scratch(c.scratch_chirp, c.scratch_chirp_bytes, chirp_bytes);
        B = c.scratch(c.scratch_B, c.scratch_B_bytes, B_bytes);
        if (!chirp || !B) return false;

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:chirp offset:0 atIndex:0];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:1];
        [enc setBytes:&inv length:sizeof(inv) atIndex:2];
        dispatch1(enc, c.pipe("make_chirp"), n);

        [enc setBuffer:B offset:0 atIndex:0];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:1];
        dispatch1(enc, c.pipe("bluestein_clear_B"), m);

        [enc setBuffer:B offset:0 atIndex:0];
        [enc setBuffer:chirp offset:0 atIndex:1];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:2];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:3];
        dispatch1(enc, c.pipe("bluestein_fill_B"), n);
        [enc endEncoding];

        if (!fft1d_pow2_encode(B, m, m, 0, 1, false, false, cmd)) return false;
        // Hold B/chirp for reuse across column strips / L2 calls with same n.
        c.cache_chirp = chirp;
        c.cache_B = B;
        c.cache_n = n;
        c.cache_inv = inv;
    }

    uint32_t chunks_since_commit = 0;
    int a_sel = 0;
    for (uint32_t b0 = 0; b0 < batch; b0 += kFftBatchChunk) {
        uint32_t bc = std::min(kFftBatchChunk, batch - b0);
        uint32_t str = stride;
        uint32_t bat = bc;
        NSUInteger in_off = (NSUInteger)b0 * stride * sizeof(float) * 2;
        id<MTLBuffer> A = (a_sel == 0) ? A0 : A1;

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:data offset:in_off atIndex:1];
        [enc setBuffer:chirp offset:0 atIndex:2];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:4];
        [enc setBytes:&str length:sizeof(str) atIndex:5];
        [enc setBytes:&bat length:sizeof(bat) atIndex:6];
        dispatch2(enc, c.pipe("bluestein_pack_A"), m, bc);
        [enc endEncoding];

        if (!fft1d_pow2_encode(A, m, m, 0, bc, false, false, cmd)) return false;

        enc = [cmd computeCommandEncoder];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:2];
        [enc setBytes:&bat length:sizeof(bat) atIndex:3];
        dispatch2(enc, c.pipe("cbuf_mul_broadcast_B"), m, bc);
        [enc endEncoding];

        if (!fft1d_pow2_encode(A, m, m, 0, bc, true, false, cmd)) return false;

        enc = [cmd computeCommandEncoder];
        uint32_t a_stride = m_u;
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:1];
        [enc setBytes:&a_stride length:sizeof(a_stride) atIndex:2];
        [enc setBytes:&bat length:sizeof(bat) atIndex:3];
        dispatch2(enc, c.pipe("fft_scale_inv"), m, bc);

        [enc setBuffer:data offset:in_off atIndex:0];
        [enc setBuffer:A offset:0 atIndex:1];
        [enc setBuffer:chirp offset:0 atIndex:2];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
        [enc setBytes:&m_u length:sizeof(m_u) atIndex:4];
        [enc setBytes:&str length:sizeof(str) atIndex:5];
        [enc setBytes:&bat length:sizeof(bat) atIndex:6];
        dispatch2(enc, c.pipe("bluestein_extract"), n, bc);
        [enc endEncoding];

        a_sel ^= 1;
        if (++chunks_since_commit >= kCommitEveryChunks) {
            chunks_since_commit = 0;
            // Soft commit — dual A means the next chunk uses the other buffer.
            if (!commit_cmd(cmd)) return false;
        }
    }

    if (inverse) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (uint32_t b0 = 0; b0 < batch; b0 += kFftBatchChunk) {
            uint32_t bc = std::min(kFftBatchChunk, batch - b0);
            uint32_t str = stride;
            NSUInteger off = (NSUInteger)b0 * stride * sizeof(float) * 2;
            [enc setBuffer:data offset:off atIndex:0];
            [enc setBytes:&n_u length:sizeof(n_u) atIndex:1];
            [enc setBytes:&str length:sizeof(str) atIndex:2];
            [enc setBytes:&bc length:sizeof(bc) atIndex:3];
            dispatch2(enc, c.pipe("fft_scale_inv"), n, bc);
        }
        [enc endEncoding];
    }
    return true;
}

// Set false to fall back to Bluestein for non-power-of-two lengths.
static constexpr bool kUseStockham = true;

// Radices largest-first, matching the verified host prototype. Returns false if
// anything other than 2/3/5/7 remains, in which case Bluestein still handles it.
static bool fft_factorize(uint32_t n, uint32_t* out, int cap, int& count) {
    count = 0;
    uint32_t m = n;
    const uint32_t radices[] = {7u, 5u, 4u, 3u, 2u};
    for (uint32_t r : radices) {
        while (m % r == 0u) {
            if (count >= cap) return false;
            out[count++] = r;
            m /= r;
        }
    }
    return m == 1u && count > 0;
}

// Mixed-radix Stockham. Autosort, so no digit-reversal pass; ping-pongs between
// `data` and `pp`, which must be at least batch*stride complex elements.
static bool fft1d_stockham_gpu(id<MTLBuffer> data, id<MTLBuffer> pp,
                               uint32_t n, uint32_t stride, uint32_t batch,
                               bool inverse, __strong id<MTLCommandBuffer>& cmd) {
    auto& c = ctx();
    if (!data || !pp || n < 2u || batch == 0u || !cmd) return false;

    uint32_t rad[24];
    int nrad = 0;
    if (!fft_factorize(n, rad, 24, nrad)) return false;

    struct StockhamParamsCPU {
        uint32_t N, R, Ns, NR, stride, batch_count, inverse, _pad0;
    };
    static_assert(sizeof(StockhamParamsCPU) == 32, "StockhamParamsCPU layout");

    id<MTLComputePipelineState> pipe = c.pipe("fft_stockham_stage");
    if (!pipe) return false;

    id<MTLBuffer> src = data;
    id<MTLBuffer> dst = pp;
    uint32_t Ns = 1u;
    for (int s = 0; s < nrad; ++s) {
        const uint32_t R = rad[s];
        StockhamParamsCPU p{};
        p.N = n;
        p.R = R;
        p.Ns = Ns;
        p.NR = n / R;
        p.stride = stride;
        p.batch_count = batch;
        p.inverse = inverse ? 1u : 0u;
        p._pad0 = 0u;

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch2(enc, pipe, p.NR, batch);
        [enc endEncoding];

        // Result of this stage is in dst; it becomes the next stage's source.
        std::swap(src, dst);
        Ns *= R;
    }

    // An odd number of stages leaves the result in the ping-pong buffer.
    if (src != data) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc setBytes:&stride length:sizeof(stride) atIndex:3];
        [enc setBytes:&batch length:sizeof(batch) atIndex:4];
        dispatch2(enc, c.pipe("fft_copy_batch"), n, batch);
        [enc endEncoding];
    }

    // Same convention as the pow2 and Bluestein paths: the inverse divides by n.
    if (inverse) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBytes:&n length:sizeof(n) atIndex:1];
        [enc setBytes:&stride length:sizeof(stride) atIndex:2];
        [enc setBytes:&batch length:sizeof(batch) atIndex:3];
        dispatch2(enc, c.pipe("fft_scale_inv"), n, batch);
        [enc endEncoding];
    }
    return true;
}

static bool fft1d_gpu(id<MTLBuffer> data, id<MTLBuffer> pp, uint32_t n, uint32_t stride,
                      uint32_t batch, bool inverse, __strong id<MTLCommandBuffer>& cmd) {
    if ((n & (n - 1)) == 0)
        return fft1d_pow2_gpu(data, n, stride, batch, inverse, /*scale*/true, cmd);
    if (kUseStockham && pp) {
        int nrad = 0;
        uint32_t rad[24];
        if (fft_factorize(n, rad, 24, nrad))
            return fft1d_stockham_gpu(data, pp, n, stride, batch, inverse, cmd);
    }
    return fft1d_bluestein_gpu(data, n, stride, batch, inverse, cmd);
}

// 2D FFT with one full-frame complex buffer: row FFTs in place, column FFTs via strips.
//
// prune_lowpass is for the grey-FFT caller, whose forward transform is followed
// by fftshift -> zero_fft_borders -> fftshift. That zeroing keeps only the
// central half of the shifted spectrum. Shifted position xs holds natural column
// x = (xs + w/2) mod w, and xs is zeroed when xs < w/4 or xs >= 3w/4, so natural
// columns [w/4, 3w/4) are zeroed for every row without exception. The shift is a
// pure permutation, so each untransformed column lands in exactly one position
// that is then overwritten with zero — skipping their column transform is
// equivalent, not an approximation.
//
// Only the forward direction can prune: by the inverse pass the row transform
// has already spread the surviving coefficients across every column.
static bool fft2d_gpu(id<MTLBuffer> cbuf, id<MTLBuffer> col_scratch, id<MTLBuffer> pp,
                      uint32_t h, uint32_t w,
                      bool inverse, __strong id<MTLCommandBuffer>& cmd,
                      bool prune_lowpass = false) {
    auto& c = ctx();
    // Rows then columns stay on the GPU; Metal tracks buffer hazards in-CB.
    // Soft-commit only to bound encoder size — no waitUntilCompleted mid-FFT.
    if (!fft1d_gpu(cbuf, pp, w, w, h, inverse, cmd)) return false;
    if (!commit_cmd(cmd)) return false;

    const bool prune = prune_lowpass && !inverse && w >= 8u;
    const uint32_t keep_lo = w / 4u;        // first discarded column
    const uint32_t keep_hi = w - w / 4u;    // first kept column again

    uint32_t strips = 0;
    for (uint32_t col0 = 0; col0 < w; col0 += kFftBatchChunk) {
        uint32_t ncol = std::min(kFftBatchChunk, w - col0);
        // Skip only strips lying wholly inside the discarded band; partially
        // overlapping strips are transformed in full so the kept columns in
        // them stay exact.
        if (prune && col0 >= keep_lo && col0 + ncol <= keep_hi) continue;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:col_scratch offset:0 atIndex:0];
        [enc setBuffer:cbuf offset:0 atIndex:1];
        [enc setBytes:&h length:sizeof(h) atIndex:2];
        [enc setBytes:&w length:sizeof(w) atIndex:3];
        [enc setBytes:&col0 length:sizeof(col0) atIndex:4];
        [enc setBytes:&ncol length:sizeof(ncol) atIndex:5];
        dispatch2(enc, c.pipe("gather_cols"), h, ncol);
        [enc endEncoding];

        if (!fft1d_gpu(col_scratch, pp, h, h, ncol, inverse, cmd)) return false;

        enc = [cmd computeCommandEncoder];
        [enc setBuffer:cbuf offset:0 atIndex:0];
        [enc setBuffer:col_scratch offset:0 atIndex:1];
        [enc setBytes:&h length:sizeof(h) atIndex:2];
        [enc setBytes:&w length:sizeof(w) atIndex:3];
        [enc setBytes:&col0 length:sizeof(col0) atIndex:4];
        [enc setBytes:&ncol length:sizeof(ncol) atIndex:5];
        dispatch2(enc, c.pipe("scatter_cols"), h, ncol);
        [enc endEncoding];

        if (++strips >= kColCommitEvery) {
            strips = 0;
            if (!commit_cmd(cmd)) return false;
        }
    }
    return true;
}

// Run one L2 chunk: tile_base .. tile_base+tile_count-1 (buffers from scratch slot).
// Commits asynchronously; caller waits before reusing the same slot.
static bool l2_chunk(id<MTLBuffer> ref_img, id<MTLBuffer> mov_img, id<MTLBuffer> flow_b,
                     int ref_h, int ref_w, int mov_h, int mov_w,
                     int ts, int R, int N, int wh,
                     uint32_t ny, uint32_t nx, uint32_t tile_base, uint32_t tile_count,
                     int slot, __strong id<MTLCommandBuffer>& out_cmd) {
    auto& c = ctx();
    if (slot < 0 || slot > 1) return false;
    MetalCtx::L2Scratch& s = c.l2[slot];
    const size_t tile_elems = (size_t)N * N;
    const size_t tile_bytes = tile_elems * sizeof(float);
    const size_t all_tiles = tile_bytes * tile_count;
    const size_t half_c = (size_t)tile_count * N * wh * sizeof(float) * 2;
    const size_t full_c = (size_t)tile_count * tile_elems * sizeof(float) * 2;
    const uint32_t row_batch = tile_count * (uint32_t)N;

    struct L2Params {
        uint32_t ny, nx;
        int ts, R, N;
        int ref_h, ref_w, mov_h, mov_w;
        uint32_t tile_base, tile_count;
    } P{ny, nx, ts, R, N, ref_h, ref_w, mov_h, mov_w, tile_base, tile_count};

    id<MTLBuffer> ref_pad = c.scratch(s.ref_pad, s.ref_pad_b, all_tiles);
    id<MTLBuffer> mov_patch = c.scratch(s.mov_patch, s.mov_patch_b, all_tiles);
    id<MTLBuffer> rows = c.scratch(s.rows, s.rows_b, (size_t)row_batch * N * sizeof(float) * 2);
    id<MTLBuffer> F_ref = c.scratch(s.F_ref, s.F_ref_b, half_c);
    id<MTLBuffer> F_mov = c.scratch(s.F_mov, s.F_mov_b, half_c);
    id<MTLBuffer> cols = c.scratch(s.cols, s.cols_b, (size_t)tile_count * wh * N * sizeof(float) * 2);
    id<MTLBuffer> full = c.scratch(s.full, s.full_b, full_c);
    id<MTLBuffer> corr = c.scratch(s.corr, s.corr_b, all_tiles);
    id<MTLBuffer> corr_shift = c.scratch(s.corr_shift, s.corr_shift_b, all_tiles);
    if (!ref_pad || !mov_patch || !rows || !F_ref || !F_mov || !cols || !full ||
        !corr || !corr_shift)
        return false;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setBuffer:ref_pad offset:0 atIndex:0];
    [enc setBuffer:mov_patch offset:0 atIndex:1];
    [enc setBuffer:ref_img offset:0 atIndex:2];
    [enc setBuffer:mov_img offset:0 atIndex:3];
    [enc setBuffer:flow_b offset:0 atIndex:4];
    [enc setBytes:&P length:sizeof(P) atIndex:5];
    dispatch1(enc, c.pipe("l2_pack_tiles"), tile_count);
    [enc endEncoding];

    uint32_t Nu = (uint32_t)N, nt = tile_count, wh_u = (uint32_t)wh, nrows = row_batch;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:rows offset:0 atIndex:0];
    [enc setBuffer:ref_pad offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&nt length:sizeof(nt) atIndex:3];
    dispatch2(enc, c.pipe("pack_tile_rows"), N, row_batch);
    [enc endEncoding];
    if (!fft1d_gpu(rows, nil, Nu, Nu, row_batch, false, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:F_ref offset:0 atIndex:0];
    [enc setBuffer:rows offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nrows length:sizeof(nrows) atIndex:4];
    dispatch2(enc, c.pipe("take_rfft_half"), wh, row_batch);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:cols offset:0 atIndex:0];
    [enc setBuffer:F_ref offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_rfft_cols_from_half"), N * wh, tile_count);
    [enc endEncoding];
    if (!fft1d_gpu(cols, nil, Nu, Nu, tile_count * wh_u, false, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:F_ref offset:0 atIndex:0];
    [enc setBuffer:cols offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_half_from_cols"), N * wh, tile_count);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:rows offset:0 atIndex:0];
    [enc setBuffer:mov_patch offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&nt length:sizeof(nt) atIndex:3];
    dispatch2(enc, c.pipe("pack_tile_rows"), N, row_batch);
    [enc endEncoding];
    if (!fft1d_gpu(rows, nil, Nu, Nu, row_batch, false, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:F_mov offset:0 atIndex:0];
    [enc setBuffer:rows offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nrows length:sizeof(nrows) atIndex:4];
    dispatch2(enc, c.pipe("take_rfft_half"), wh, row_batch);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:cols offset:0 atIndex:0];
    [enc setBuffer:F_mov offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_rfft_cols_from_half"), N * wh, tile_count);
    [enc endEncoding];
    if (!fft1d_gpu(cols, nil, Nu, Nu, tile_count * wh_u, false, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:F_mov offset:0 atIndex:0];
    [enc setBuffer:cols offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_half_from_cols"), N * wh, tile_count);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    uint32_t half_count = tile_count * (uint32_t)N * wh_u;
    [enc setBuffer:F_ref offset:0 atIndex:0];
    [enc setBuffer:F_mov offset:0 atIndex:1];
    [enc setBytes:&half_count length:sizeof(half_count) atIndex:2];
    dispatch1(enc, c.pipe("l2_conj_mul"), half_count);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:cols offset:0 atIndex:0];
    [enc setBuffer:F_ref offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_rfft_cols_from_half"), N * wh, tile_count);
    [enc endEncoding];
    if (!fft1d_gpu(cols, nil, Nu, Nu, tile_count * wh_u, true, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:F_ref offset:0 atIndex:0];
    [enc setBuffer:cols offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("write_half_from_cols"), N * wh, tile_count);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:full offset:0 atIndex:0];
    [enc setBuffer:F_ref offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&wh_u length:sizeof(wh_u) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("expand_half_to_full_rows"), N * N, tile_count);
    [enc endEncoding];
    if (!fft1d_gpu(full, nil, Nu, Nu, row_batch, true, cmd)) return false;

    enc = [cmd computeCommandEncoder];
    [enc setBuffer:corr offset:0 atIndex:0];
    [enc setBuffer:full offset:0 atIndex:1];
    [enc setBytes:&Nu length:sizeof(Nu) atIndex:2];
    [enc setBytes:&nt length:sizeof(nt) atIndex:3];
    dispatch2(enc, c.pipe("extract_real_tiles"), N * N, tile_count);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    uint32_t Nh = (uint32_t)N, Nw = (uint32_t)N;
    [enc setBuffer:corr_shift offset:0 atIndex:0];
    [enc setBuffer:corr offset:0 atIndex:1];
    [enc setBytes:&Nh length:sizeof(Nh) atIndex:2];
    [enc setBytes:&Nw length:sizeof(Nw) atIndex:3];
    [enc setBytes:&nt length:sizeof(nt) atIndex:4];
    dispatch2(enc, c.pipe("fftshift2d_real"), N * N, tile_count);

    [enc setBuffer:flow_b offset:0 atIndex:0];
    [enc setBuffer:corr_shift offset:0 atIndex:1];
    [enc setBuffer:mov_patch offset:0 atIndex:2];
    [enc setBytes:&P length:sizeof(P) atIndex:3];
    dispatch1(enc, c.pipe("l2_argmin"), tile_count);
    [enc endEncoding];

    [cmd commit];
    out_cmd = cmd;
    return true;
}

} // namespace


// ---------------------------------------------------------------------------
// GPU-resident comparison frames. See metal_gpu.h for why this exists.
//
// One allocation per resource, divided into per-frame slices. Producing kernels
// are bound at slice_offset_bytes(), so none of them changed: a kernel that
// writes out[y*w + x] writes into its own slice. The merge binds the whole
// buffer and indexes with the element offset carried in MergeCompParams.
//
// Slice strides are rounded up to 256 bytes. setBuffer:offset: only needs 4-byte
// alignment on Apple silicon, but 256 keeps every slice on a cache-line and
// page-friendly boundary, and the rounding is invisible to the kernels because
// the offset shifts their base pointer.
// ---------------------------------------------------------------------------
static constexpr size_t kSliceAlign = 256;

static inline size_t align_slice(size_t bytes) {
    return (bytes + kSliceAlign - 1u) & ~(kSliceAlign - 1u);
}

struct BurstFrames {
    bool open = false;
    int n = 0;
    int raw_h = 0, raw_w = 0;
    int cov_h = 0, cov_w = 0;
    int rob_h = 0, rob_w = 0;
    // Guide channels stored per robustness pixel. 1 normally; 3 when ISA
    // per-channel R is on with a Bayer (RGB) guide (Config::robustness_per_channel).
    // rob_elems already folds this factor in, so bf_rob_off stays correct.
    int rob_nch = 1;
    int flow_ny = 0, flow_nx = 0;
    int tile_size = 0;
    // Floats per covariance entry. 3 = xx,xy,yy; the fourth element of the old
    // layout was yx, written as a duplicate of xy and never read.
    uint32_t cov_stride = 3;

    // Per-slot stride in ELEMENTS (already rounded), and in bytes.
    size_t raw_elems = 0, cov_elems = 0, rob_elems = 0, flow_elems = 0;
    // Affine Jacobian slice: 4 floats/tile vs flow's 2, so twice the flow stride
    // (Config::affine_flow_enabled). Allocated with the burst; left zero when the
    // feature is off (the kernels never read it then).
    size_t affine_elems = 0;

    id<MTLBuffer> raws = nil;
    id<MTLBuffer> covs = nil;
    id<MTLBuffer> robs = nil;
    id<MTLBuffer> flows = nil;
    id<MTLBuffer> affines = nil;
    // Pooled, single-frame: the FFT input MPSGraph must own outright (its
    // MPSGraphTensorData cannot take a buffer offset, so the frame's slice is
    // blitted in), and the per-row mask activity readback.
    id<MTLBuffer> fft_in = nil;
    size_t fft_in_b = 0;
    id<MTLBuffer> rob_rows = nil;
    size_t rob_rows_b = 0;

    std::vector<uint8_t> have_raw, have_cov, have_rob, have_flow;
    // Per-slot global homography (Config::global_homography_enabled): 9 floats
    // (row-major 3x3, lr coords) carried into the fused merge's MergeCompParams.
    std::vector<f32> homography;         // n*9
    std::vector<uint8_t> have_homography; // n
    std::vector<int32_t> tile_off;        // n*2: FlowField::tile_off_x / y per slot

    bool valid_slot(int slot) const { return open && slot >= 0 && slot < n; }
};

static BurstFrames g_bf;
static int g_active_slot = -1;
static bool g_resident_out = false;
// When set, compute_grey_fft_metal materializes the grey host-side even on the
// resident path, so the CPU global-homography estimator can read its pixels
// (Config::global_homography_enabled). Off = resident greys stay GPU-only.
static bool g_grey_force_host = false;
void metal_set_grey_force_host(bool v) { g_grey_force_host = v; }

static inline size_t bf_raw_off(int slot)  { return (size_t)slot * g_bf.raw_elems; }
static inline size_t bf_cov_off(int slot)  { return (size_t)slot * g_bf.cov_elems; }
static inline size_t bf_rob_off(int slot)  { return (size_t)slot * g_bf.rob_elems; }
static inline size_t bf_flow_off(int slot) { return (size_t)slot * g_bf.flow_elems; }
static inline size_t bf_affine_off(int slot) { return (size_t)slot * g_bf.affine_elems; }

// The slot the next stage call should act on, or -1 when residency is off or the
// burst buffers are not open.
static int bf_active() {
    return g_bf.valid_slot(g_active_slot) ? g_active_slot : -1;
}

// Resident float image for `slot`, or nil.
static id<MTLBuffer> bf_raw_buffer(int slot) {
    if (!g_bf.valid_slot(slot) || !g_bf.raws) return nil;
    if (!g_bf.have_raw[(size_t)slot]) return nil;
    return g_bf.raws;
}

static void bf_release() {
    g_bf.raws = nil;
    g_bf.covs = nil;
    g_bf.robs = nil;
    g_bf.flows = nil;
    g_bf.affines = nil;
    g_bf.fft_in = nil;
    g_bf.rob_rows = nil;
    g_bf.fft_in_b = 0;
    g_bf.rob_rows_b = 0;
    g_bf.have_raw.clear();
    g_bf.have_cov.clear();
    g_bf.have_rob.clear();
    g_bf.have_flow.clear();
    g_bf.open = false;
    g_bf.n = 0;
    g_active_slot = -1;
    g_resident_out = false;
}

bool metal_gpu_init() { return ctx().ok; }


// Set only by the allocation check in metal_frames_begin, cleared on entry, so
// it answers "did the last attempt run out of room" and not "did it decline".
static bool g_bf_alloc_refused = false;

bool metal_frames_alloc_refused() { return g_bf_alloc_refused; }

bool metal_frames_begin(int n_frames, int raw_h, int raw_w, int tile_size,
                        const Config& cfg) {
    g_bf_alloc_refused = false;
    bf_release();
    if (!metal_gpu_init()) return false;
    if (n_frames <= 0 || raw_h <= 0 || raw_w <= 0 || tile_size <= 0) return false;

    // The robustness slice has to be sized before any mask is produced, and the
    // raw-resolution path decides its own resolution at run time: it falls back to
    // guide resolution whenever the reference's Dodgson-upscaled statistics were
    // not ready. A slice sized for one and filled with the other would fail the
    // merge outright, so that path keeps the pre-residency behaviour -- slower,
    // but it is not the shipped configuration (it requires the Decimate grey).
    if (cfg.robustness_raw_resolution_active()) return false;
    // gcam_sabre_raw_res produces a RAW-resolution gcam mask (one row per raw pixel),
    // which will not fit the guide-sized (raw/2) resident rob slice below. Keep the
    // pre-residency (banded/online) merge for it -- that path sizes the mask buffer
    // from the mask's own dims and the fetch auto-detects raw vs guide resolution.
    // gcam_sabre_merge_res makes the mask even larger (one row per OUTPUT pixel).
    if (cfg.robustness_gcam_enabled && (cfg.gcam_sabre_raw_res || cfg.gcam_sabre_merge_res))
        return false;

    auto& c = ctx();
    g_bf.n = n_frames;
    g_bf.raw_h = raw_h;
    g_bf.raw_w = raw_w;
    g_bf.tile_size = tile_size;
    g_bf.cov_h = cfg.bayer_mode ? raw_h / 2 : raw_h;
    g_bf.cov_w = cfg.bayer_mode ? raw_w / 2 : raw_w;
    g_bf.rob_h = cfg.bayer_mode ? raw_h / 2 : raw_h;
    g_bf.rob_w = cfg.bayer_mode ? raw_w / 2 : raw_w;
    // Per-channel R (ISA) only has meaning with the 3-channel Bayer guide; the
    // grey guide (nch==1) leaves this at 1. Sizing the resident slice here keeps
    // it in lockstep with the rob_nch the mask dispatch and merge compute below.
    g_bf.rob_nch = (cfg.robustness_per_channel && cfg.bayer_mode) ? 3 : 1;
    // Round UP, not down: the aligner circular-pads the grey up to a multiple
    // of the tile before building the flow grid, so its flow is ceil(dim/tile)
    // tiles per axis. With floor, any tile size that doesn't divide the image
    // evenly (e.g. 32/64) made this buffer one tile too small per padded axis,
    // and metal_frame_set_flow's exact-size check rejected the flow with
    // "GPU frame state unavailable". At 16 (divides evenly) ceil == floor.
    g_bf.flow_ny = (raw_h + tile_size - 1) / tile_size;
    g_bf.flow_nx = (raw_w + tile_size - 1) / tile_size;
    g_bf.cov_stride = 3u;
    if (g_bf.cov_h <= 0 || g_bf.cov_w <= 0 || g_bf.rob_h <= 0 || g_bf.rob_w <= 0 ||
        g_bf.flow_ny <= 0 || g_bf.flow_nx <= 0)
        return false;

    const size_t f = sizeof(float);
    g_bf.raw_elems  = align_slice((size_t)raw_h * (size_t)raw_w * f) / f;
    g_bf.cov_elems  = align_slice((size_t)g_bf.cov_h * (size_t)g_bf.cov_w *
                                  (size_t)g_bf.cov_stride * f) / f;
    g_bf.rob_elems  = align_slice((size_t)g_bf.rob_h * (size_t)g_bf.rob_w *
                                  (size_t)g_bf.rob_nch * f) / f;
    g_bf.flow_elems = align_slice((size_t)g_bf.flow_ny * (size_t)g_bf.flow_nx * 2u * f) / f;
    // 4 floats/tile; 2x the flow stride guarantees the affine data fits and makes
    // bf_affine_off(slot) == 2 * bf_flow_off(slot).
    g_bf.affine_elems = g_bf.flow_elems * 2u;

    const size_t nn = (size_t)n_frames;
    // What residency is about to ask for, reported so a refusal below can be read
    // against merge#avail-mb instead of guessed at. The raws slice alone is one
    // buffer of n_frames x raw: 390MB for 8 frames at 12MP, 488MB for 10, and it
    // is the one most likely to be refused under fragmentation.
    prof_add_cpu("frames#slices-mb",
                 (double)(nn * (g_bf.raw_elems + g_bf.cov_elems + g_bf.rob_elems +
                                g_bf.flow_elems) * f) / (1024.0 * 1024.0));
    prof_add_cpu("frames#raws-mb",
                 (double)(nn * g_bf.raw_elems * f) / (1024.0 * 1024.0));
    g_bf.raws  = buf(nullptr, nn * g_bf.raw_elems  * f);
    g_bf.covs  = buf(nullptr, nn * g_bf.cov_elems  * f);
    g_bf.robs  = buf(nullptr, nn * g_bf.rob_elems  * f);
    g_bf.flows = buf(nullptr, nn * g_bf.flow_elems * f);
    g_bf.affines = buf(nullptr, nn * g_bf.affine_elems * f);
    g_bf.fft_in = c.scratch(g_bf.fft_in, g_bf.fft_in_b, (size_t)raw_h * (size_t)raw_w * f);
    g_bf.rob_rows = c.scratch(g_bf.rob_rows, g_bf.rob_rows_b,
                              (size_t)g_bf.rob_h * sizeof(uint32_t));
    if (!g_bf.raws || !g_bf.covs || !g_bf.robs || !g_bf.flows || !g_bf.affines ||
        !g_bf.fft_in || !g_bf.rob_rows) {
        // Residency refused. The caller treats this as "fall back", but the
        // fallback is the online accumulator, which is far LARGER than what was
        // just refused -- so this line is where a burst that later dies in the
        // merge actually went wrong.
        prof_add_cpu("frames#alloc-refused", 1.0);
        g_bf_alloc_refused = true;
        bf_release();
        return false;
    }

    g_bf.have_raw.assign(nn, 0u);
    g_bf.have_cov.assign(nn, 0u);
    g_bf.have_rob.assign(nn, 0u);
    g_bf.have_flow.assign(nn, 0u);
    g_bf.homography.assign(nn * 9u, 0.f);
    g_bf.have_homography.assign(nn, 0u);
    g_bf.tile_off.assign(nn * 2u, 0);
    g_bf.open = true;
    return true;
}

void metal_frames_end() { bf_release(); }

void metal_set_active_frame(int slot) { g_active_slot = slot; }
void metal_set_gpu_resident(bool on) { g_resident_out = on; }
bool metal_frames_active() { return g_bf.open; }

bool metal_frame_set_flow(int slot, const FlowField& flow) {
    if (!g_bf.valid_slot(slot) || !g_bf.flows) return false;
    if (flow.ny != g_bf.flow_ny || flow.nx != g_bf.flow_nx) return false;
    const size_t bytes = flow.flow.size() * sizeof(float);
    if (bytes == 0 || bytes > g_bf.flow_elems * sizeof(float)) return false;
    memcpy((uint8_t*)[g_bf.flows contents] + bf_flow_off(slot) * sizeof(float),
           flow.flow.data(), bytes);
    // Affine Jacobian slice (4 floats/tile). Only uploaded when the model was
    // fitted (Config::affine_flow_enabled); otherwise the merge binds this slot
    // but the kernel never reads it (MergeCompParams::affine_flow == 0).
    if (g_bf.affines && flow.has_affine()) {
        const size_t abytes = flow.affine_jac.size() * sizeof(float);
        if (abytes <= g_bf.affine_elems * sizeof(float)) {
            memcpy((uint8_t*)[g_bf.affines contents] + bf_affine_off(slot) * sizeof(float),
                   flow.affine_jac.data(), abytes);
        }
    }
    if (g_bf.homography.size() >= (size_t)(slot + 1) * 9u) {
        for (int i = 0; i < 9; ++i) g_bf.homography[(size_t)slot * 9u + i] = flow.global_h[i];
        g_bf.have_homography[(size_t)slot] = flow.has_global_h ? 1u : 0u;
    }
    if (g_bf.tile_off.size() >= (size_t)(slot + 1) * 2u) {
        g_bf.tile_off[(size_t)slot * 2u] = flow.tile_off_x;
        g_bf.tile_off[(size_t)slot * 2u + 1u] = flow.tile_off_y;
    }
    g_bf.have_flow[(size_t)slot] = 1u;
    return true;
}

bool metal_frame_rob_rows(int slot, std::vector<uint8_t>& rows, bool& any) {
    rows.clear();
    any = false;
    if (!g_bf.valid_slot(slot) || !g_bf.robs || !g_bf.rob_rows) return false;
    if (!g_bf.have_rob[(size_t)slot]) return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pipe = c.pipe("rob_row_activity");
    if (!pipe) return false;

    struct RobStatsParamsLocal { uint32_t h, w, nch, pad; };
    RobStatsParamsLocal sp{};
    sp.h = (uint32_t)g_bf.rob_h;
    sp.w = (uint32_t)g_bf.rob_w;
    sp.nch = (uint32_t)g_bf.rob_nch;  // row is active if any channel is non-zero
    sp.pad = 0u;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:g_bf.rob_rows offset:0 atIndex:0];
    [enc setBuffer:g_bf.robs offset:bf_rob_off(slot) * sizeof(float) atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    dispatch1(enc, pipe, (NSUInteger)g_bf.rob_h);
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:row-activity");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    const uint32_t* flags = (const uint32_t*)[g_bf.rob_rows contents];
    if (!flags) return false;
    rows.assign((size_t)g_bf.rob_h, 0u);
    for (int y = 0; y < g_bf.rob_h; ++y) {
        const uint8_t v = flags[y] ? 1u : 0u;
        rows[(size_t)y] = v;
        any = any || (v != 0u);
    }
    return true;
}

bool metal_frame_put_raw(int slot, const Image& img) {
    if (!g_bf.valid_slot(slot) || !g_bf.raws) return false;
    if (img.h != g_bf.raw_h || img.w != g_bf.raw_w || img.c != 1) return false;
    const size_t bytes = (size_t)img.h * (size_t)img.w * sizeof(float);
    if (img.data.size() * sizeof(float) < bytes) return false;
    memcpy((uint8_t*)[g_bf.raws contents] + bf_raw_off(slot) * sizeof(float),
           img.data.data(), bytes);
    g_bf.have_raw[(size_t)slot] = 1u;
    return true;
}

bool metal_frame_has_raw(int slot) {
    return g_bf.valid_slot(slot) && g_bf.have_raw[(size_t)slot] != 0u;
}

// Upload a host robustness mask into the resident rob slot and mark it ready, so
// the fused merge (which reads g_bf.robs, not a host stash) accepts the frame. The
// GCam SABRE path returns a HOST guide-resolution keep mask; the standard resident
// robustness writes this slot in-kernel, gcam doesn't. The resident slot is guide
// resolution / rob_nch channels -- exactly the gcam mask's shape. False (no flag
// set) on a shape mismatch, so the frame stays "not ready" rather than merging
// garbage.
bool metal_frame_put_rob(int slot, const Image& mask) {
    if (!g_bf.valid_slot(slot) || !g_bf.robs) return false;
    if (mask.h != g_bf.rob_h || mask.w != g_bf.rob_w || mask.c != g_bf.rob_nch) return false;
    const size_t need = (size_t)g_bf.rob_h * (size_t)g_bf.rob_w * (size_t)g_bf.rob_nch;
    if (mask.data.size() < need) return false;
    memcpy((uint8_t*)[g_bf.robs contents] + bf_rob_off(slot) * sizeof(float),
           mask.data.data(), need * sizeof(float));
    g_bf.have_rob[(size_t)slot] = 1u;
    return true;
}

bool metal_frame_merge_ready(int slot) {
    if (!g_bf.valid_slot(slot)) return false;
    return g_bf.have_raw[(size_t)slot] && g_bf.have_cov[(size_t)slot] &&
           g_bf.have_rob[(size_t)slot] && g_bf.have_flow[(size_t)slot];
}

// One decode may be in flight at a time, but it is not always on the pipeline
// thread: the comparison prefetch decodes frame N+1 while frame N is still being
// analysed. That is why the destination slot is a parameter rather than the
// active-frame global -- the prefetch is decoding a different frame than the one
// the stage globals point at.
bool metal_decode_raw16_to_float(const void* raw_data, size_t raw_bytes,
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
    const bool resident = g_bf.valid_slot(gpu_slot) && g_bf.raws &&
                          g_bf.raw_h == out_h && g_bf.raw_w == out_w;
    id<MTLBuffer> b_out = nil;
    size_t out_off_bytes = 0;
    if (resident) {
        b_out = g_bf.raws;
        out_off_bytes = bf_raw_off(gpu_slot) * sizeof(float);
    } else {
        b_out = c.scratch(c.decode_out, c.decode_out_b, out_b);
    }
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
    dispatch2(enc, c.pipe("raw16_to_float_bayer"), (NSUInteger)out_w, (NSUInteger)out_h);
    [enc endEncoding];
    prof_tag_gpu(cmd, "decode:raw16");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    if (resident) g_bf.have_raw[(size_t)gpu_slot] = 1u;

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
    const size_t cbytes = n * sizeof(float) * 2;
    const size_t col_bytes = (size_t)kFftBatchChunk * h * sizeof(float) * 2;

    // MPSGraph does the same low-pass with real-to-Hermitean and
    // Hermitean-to-real transforms, so it never spends a pass transforming the
    // zero imaginary half, and it stores h x (w/2+1) instead of h x w. Falls
    // through to the Stockham path below on any failure or when unavailable
    // (the ops are iOS 16+, this project deploys to 15).
    // A resident frame's plane is already in GPU memory; only the reference and
    // the desktop/import paths arrive with host pixels.
    const int bf_slot = bf_active();
    id<MTLBuffer> resident_raw = (bf_slot >= 0) ? bf_raw_buffer(bf_slot) : nil;
    const float* raw_host = nullptr;
    if (!raw.data.empty()) {
        raw_host = raw.data.data();
    } else if (resident_raw) {
        // Shared storage, so the slice is CPU addressable. Only a fallback: the
        // blit below keeps the copy on the GPU.
        raw_host = (const float*)[resident_raw contents] + bf_raw_off(bf_slot);
    }
    if (!raw_host) return Image();

    if (mps_fft_enabled()) {
        ProfStageScope prof_mps("grey:fft-mpsgraph");
        // MPSGraphTensorData cannot carry a buffer offset, so a resident frame's
        // slice is blitted into the pooled FFT input rather than bound in place.
        // 48.8MB at GPU bandwidth, against the 48.8MB host memcpy it replaces.
        id<MTLBuffer> in_buf = nil;
        if (resident_raw && g_bf.fft_in) {
            id<MTLCommandBuffer> bcmd = [c.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = bcmd ? [bcmd blitCommandEncoder] : nil;
            if (blit) {
                [blit copyFromBuffer:resident_raw
                        sourceOffset:bf_raw_off(bf_slot) * sizeof(float)
                            toBuffer:g_bf.fft_in
                   destinationOffset:0
                                size:n * sizeof(float)];
                [blit endEncoding];
                prof_tag_gpu(bcmd, "grey:slice-blit");
                [bcmd commit];
                [bcmd waitUntilCompleted];
                if (bcmd.status == MTLCommandBufferStatusCompleted) in_buf = g_bf.fft_in;
            }
        }

        // The host copy of the grey is only wanted when something on the CPU will
        // read it: the debug dumps, or a non-resident frame whose alignment has to
        // upload it. align_metal otherwise reads the pinned buffer below.
        const bool want_host = !resident_raw || debug_dumps_enabled() || g_grey_force_host;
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

    // Pooled rather than freshly allocated: pack_rows_real writes every element
    // of c0 and extract_real writes every element of the output, so neither
    // depends on the buffer arriving zeroed.
    id<MTLBuffer> real_in = c.scratch(c.fft_in, c.fft_in_b, n * sizeof(float));
    id<MTLBuffer> c0 = c.scratch(c.fft_c0, c.fft_c0_b, cbytes);
    id<MTLBuffer> col_scratch = c.scratch(c.scratch_cols, c.scratch_cols_bytes, col_bytes);
    // Ping-pong for Stockham. The row pass is the larger of the two batches
    // (h*w complex vs kFftBatchChunk*h), so sizing to cbytes covers both.
    // nil is tolerated: fft1d_gpu falls back to Bluestein without it.
    id<MTLBuffer> fft_pp = c.scratch(c.fft_pp, c.fft_pp_b, cbytes);
    if (!real_in || !c0 || !col_scratch) return Image();
    memcpy([real_in contents], raw_host, n * sizeof(float));

    // Forward FFT (one full complex + column strip scratch)
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return Image();
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setBuffer:c0 offset:0 atIndex:0];
    [enc setBuffer:real_in offset:0 atIndex:1];
    [enc setBytes:&h length:sizeof(h) atIndex:2];
    [enc setBytes:&w length:sizeof(w) atIndex:3];
    dispatch2(enc, c.pipe("pack_rows_real"), w, h);
    [enc endEncoding];
    real_in = nil; // release the local ref; the pool and the CB keep it alive
    // Prune: the border zeroing below discards these columns unconditionally.
    if (!fft2d_gpu(c0, col_scratch, fft_pp, h, w, false, cmd, /*prune_lowpass*/true))
        return Image();
    // fft2d flushes internally; cmd is a fresh empty buffer — start shift pass on it.

    // Was fftshift -> zero borders -> fftshift, five full-buffer passes. The two
    // shifts are permutations that cancel, so the whole sequence collapses to
    // zeroing the preimages of the border in natural order -- one pass, same
    // bytes out. At this size the buffer does not fit in cache, so the four
    // removed passes were four round trips to DRAM.
    enc = [cmd computeCommandEncoder];
    [enc setBuffer:c0 offset:0 atIndex:0];
    [enc setBytes:&h length:sizeof(h) atIndex:1];
    [enc setBytes:&w length:sizeof(w) atIndex:2];
    dispatch2(enc, c.pipe("zero_fft_borders_natural"), w, h);
    [enc endEncoding];

    if (!fft2d_gpu(c0, col_scratch, fft_pp, h, w, true, cmd)) return Image();

    id<MTLBuffer> real_out = c.scratch(c.fft_out, c.fft_out_b, n * sizeof(float));
    if (!real_out) return Image();
    enc = [cmd computeCommandEncoder];
    uint32_t count = (uint32_t)n;
    [enc setBuffer:real_out offset:0 atIndex:0];
    [enc setBuffer:c0 offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    dispatch1(enc, c.pipe("extract_real"), n);
    [enc endEncoding];

    prof_tag_gpu(cmd, "grey:fft");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return Image();

    // Pin for align_metal (moving grey) — same pixels as the host Image.
    c.sticky_grey = real_out;
    c.sticky_grey_h = (int)h;
    c.sticky_grey_w = (int)w;

    // assign() allocates and fills in one pass. Image(h,w,c) would value-init
    // the whole vector first, so a 12MP grey wrote ~48MB of zeros that the
    // following copy immediately overwrote.
    Image grey;
    grey.h = (int)h;
    grey.w = (int)w;
    grey.c = 1;
    const float* out_src = (const float*)[real_out contents];
    grey.data.assign(out_src, out_src + n);
    return grey;
}

static CovField estimate_kernels_metal_impl(const Image& raw, const Config& cfg) {
    if (!metal_gpu_init() || raw.h <= 0 || raw.w <= 0) return CovField();
    auto& c = ctx();

    struct KernelEstParamsCPU {
        uint32_t raw_h, raw_w, grey_h, grey_w;
        uint32_t bayer, selection;
        float alpha, beta;
        float k_detail, k_denoise, D_th, D_tr, k_stretch, k_shrink;
        // Floats per covariance entry. 4 keeps the legacy xx,xy,yx,yy layout the
        // host CovField expects; the resident path asks for 3 (yx was a
        // duplicate of xy that nothing read).
        uint32_t cov_stride = 4;
        uint32_t _pad1 = 0;
    };
    static_assert(sizeof(KernelEstParamsCPU) == 64, "KernelEstParamsCPU layout");

    const bool bayer = cfg.bayer_mode;
    const int grey_h = bayer ? raw.h / 2 : raw.h;
    const int grey_w = bayer ? raw.w / 2 : raw.w;
    if (grey_h < 2 || grey_w < 2) return CovField();

    KernelEstParamsCPU p{};
    p.raw_h = (uint32_t)raw.h;
    p.raw_w = (uint32_t)raw.w;
    p.grey_h = (uint32_t)grey_h;
    p.grey_w = (uint32_t)grey_w;
    p.bayer = bayer ? 1u : 0u;
    // 0 = hard_threshold (460-main), 1 = linear (1.4 default). See compute_k_cpu.
    p.selection = (cfg.selection == SelectionLaw::HardThreshold) ? 0u : 1u;
    p.alpha = cfg.noise_alpha();
    p.beta = cfg.noise_beta();
    p.k_detail = cfg.k_detail;
    p.k_denoise = cfg.k_denoise;
    p.D_th = cfg.D_th;
    p.D_tr = cfg.D_tr;
    p.k_stretch = cfg.k_stretch;
    p.k_shrink = cfg.k_shrink;

    const size_t raw_b = raw.data.size() * sizeof(float);
    const size_t grey_b = (size_t)grey_h * (size_t)grey_w * sizeof(float);
    const size_t grad_b = (size_t)(grey_h - 1) * (size_t)(grey_w - 1) * 2u * sizeof(float);
    const size_t cov_b = (size_t)grey_h * (size_t)grey_w * 4u * sizeof(float);

    // Resident frame: bind the slice. This was the fourth upload of the same
    // 48.8MB plane in one frame, and the covariances were then copied back out
    // and straight into the merge again.
    const int bf_slot = bf_active();
    id<MTLBuffer> resident_raw = (bf_slot >= 0) ? bf_raw_buffer(bf_slot) : nil;
    const size_t raw_off_bytes = resident_raw ? bf_raw_off(bf_slot) * sizeof(float) : 0;

    const bool cov_resident = resident_raw && g_bf.covs &&
                              g_bf.cov_h == grey_h && g_bf.cov_w == grey_w;
    // 3 floats per entry in the resident layout (xx, xy, yy). The host CovField
    // the non-resident path returns keeps the legacy 4-float layout, because
    // merge.cpp's CPU accumulate indexes it with a stride of 4.
    p.cov_stride = cov_resident ? 3u : 4u;
    const size_t cov_b_resident =
        (size_t)grey_h * (size_t)grey_w * (size_t)p.cov_stride * sizeof(float);

    id<MTLBuffer> b_raw = resident_raw ? resident_raw
                                       : c.scratch(c.kern_raw, c.kern_raw_b, raw_b);
    id<MTLBuffer> b_vst = c.scratch(c.kern_vst, c.kern_vst_b, grey_b);
    id<MTLBuffer> b_grey = c.scratch(c.kern_grey, c.kern_grey_b, grey_b);
    id<MTLBuffer> b_grad = c.scratch(c.kern_grad, c.kern_grad_b, grad_b);
    id<MTLBuffer> b_cov = cov_resident
        ? g_bf.covs
        : c.scratch(c.kern_cov, c.kern_cov_b, cov_b);
    const size_t cov_off_bytes = cov_resident ? bf_cov_off(bf_slot) * sizeof(float) : 0;
    (void)cov_b_resident;
    if (!b_raw || !b_vst || !b_grey || !b_grad || !b_cov) return CovField();
    if (!resident_raw) {
        if (raw.data.empty()) return CovField();
        memcpy([b_raw contents], raw.data.data(), raw_b);
    }

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return CovField();

    // One encoder: Metal tracks hazards between dispatches (same math, less overhead).
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return CovField();

    // Config::kernel_tensor16: one pass straight from the raw (16-gradient Bayer tensor,
    // core/tensor16_shared.h). Looked up lazily; absent -> the 4-gradient passes below.
    id<MTLComputePipelineState> t16pipe =
        (cfg.kernel_tensor16 && bayer) ? c.pipe("kernel_estimate_cov16") : nil;
    if (t16pipe) {
        int ry = 0, rx = 0, by = 0, bx = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const uint8_t cc = cfg.cfa.p[i][j];
                if (cc == 0) { ry = i; rx = j; } else if (cc == 2) { by = i; bx = j; }
            }
        const int t16[8] = {ry, rx, by, bx, by == 0 ? 1 : 0, cfg.cfa.p[0][0] == 1 ? 1 : 0, 0, 0};
        [enc setBuffer:b_cov offset:cov_off_bytes atIndex:0];
        [enc setBuffer:b_raw offset:raw_off_bytes atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc setBytes:t16 length:sizeof(t16) atIndex:3];
        dispatch2(enc, t16pipe, p.grey_w, p.grey_h);
    } else {
    [enc setBuffer:b_grey offset:0 atIndex:0];
    [enc setBuffer:b_raw offset:raw_off_bytes atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, c.pipe("kernel_decimate_grey"), p.grey_w, p.grey_h);

    [enc setBuffer:b_vst offset:0 atIndex:0];
    [enc setBuffer:b_grey offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, c.pipe("kernel_gat"), p.grey_w, p.grey_h);

    [enc setBuffer:b_grad offset:0 atIndex:0];
    [enc setBuffer:b_vst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, c.pipe("kernel_gradients"), p.grey_w - 1u, p.grey_h - 1u);

    [enc setBuffer:b_cov offset:cov_off_bytes atIndex:0];
    [enc setBuffer:b_grad offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, c.pipe("kernel_estimate_cov"), p.grey_w, p.grey_h);
    }
    [enc endEncoding];

    prof_tag_gpu(cmd, "kernels:estimate-cov");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return CovField();

    if (cov_resident) {
        g_bf.have_cov[(size_t)bf_slot] = 1u;
        // Dimensions only: the field is 3-float packed in its slice and the merge
        // reads it there. A host CovField would be the legacy 4-float layout and
        // nothing on this path wants it.
        CovField dims;
        dims.h = grey_h;
        dims.w = grey_w;
        return dims;
    }

    CovField covs(grey_h, grey_w);
    memcpy(covs.cov.data(), [b_cov contents], cov_b);
    return covs;
}

namespace {

struct RobGuideParamsCPU {
    uint32_t raw_h, raw_w, guide_h, guide_w;
    uint32_t bayer;
    uint32_t cfa00, cfa01, cfa10, cfa11;
    float wb0, wb1, wb2;   // WB-undo factors (Algorithm 7 camera-native recovery)
    uint32_t perceptual_sqrt;  // 1 = sqrt(max(x,0)) guide (perceptual/VST)
};
static_assert(sizeof(RobGuideParamsCPU) == 52, "RobGuideParamsCPU");

struct RobStatsParamsCPU {
    uint32_t h, w, nch;
    // 1 = GCam dilate: grow rejection by a weighted 5x5 sum of (1-R)/3 and
    // re-invert, instead of the Eq.9 5x5 min (was _pad0). Keep in lockstep with
    // RobStatsParams.
    uint32_t gcam_dilate = 0;
    // Soft 5x5 dilation strength for the GCam path (Config::gcam_dilate_soft).
    // 1 = full dilation (hard min, or the GCam grow when gcam_dilate), the
    // default for every non-GCam dispatch. Only rob_local_min_5x5 reads it.
    float dilate_soft = 1.0f;
};
static_assert(sizeof(RobStatsParamsCPU) == 20, "RobStatsParamsCPU");


struct RobDogsonParamsCPU {
    uint32_t in_h, in_w, out_h, out_w, nch;
    uint32_t is_ref, tile_size, flow_ny, flow_nx;
    float s;
    // 1 = interpolate the tile flow between tile centres (was _pad0). This is
    // the GPU twin of upscale_warp_stats, so it must match the CPU setting or
    // the two paths warp the comparison statistics differently.
    uint32_t flow_bilinear = 0;
    // Global pre-align homography, composed into the comp-stats warp so the
    // Dodgson-upscaled statistics line up with the comp pixels the merge fetches
    // (comp_pos = H*(raw+flow)). Without it a warped comp is scored at the wrong
    // place and R goes dark. Mirrors upscale_warp_stats / RobDogsonParams.
    float    hmat[9] = {1,0,0, 0,1,0, 0,0,1};
    uint32_t use_homography = 0;   // was _pad1
    // 1 = per-tile affine flow sampling for the comp-stats warp (mask/merge
    // correspondence parity under Config::affine_flow_enabled).
    uint32_t affine_flow = 0;
    // Dense per-pixel flow (Config::dense_flow_enabled): warp the comp stats by
    // the dense field so the mask grades the per-pixel correspondence the merge
    // fetches. dense_w/h grey-pixel dims, dense_sx/sy raw/grey scale.
    uint32_t dense_flow = 0;
    uint32_t dense_w = 0;
    uint32_t dense_h = 0;
    float    dense_sx = 1.f;
    float    dense_sy = 1.f;
    // 1 = cubic B-spline guide sampling (Config::robustness_bicubic_guide).
    uint32_t bicubic = 0;
    // 1 = bicubic Catmull-Rom guide sampling (GCam SampleBicubic). Takes
    // precedence over `bicubic`; set for the GCam path. Keep in lockstep with
    // RobDogsonParams.
    uint32_t catmull = 0;
    // the frame's flow-grid offset (FlowField::tile_off_x / y, raw px). Keep in lockstep with the Metal struct.
    int32_t tile_off_x = 0, tile_off_y = 0;
};
static_assert(sizeof(RobDogsonParamsCPU) == 124, "RobDogsonParamsCPU");

struct RobMaskParamsCPU {
    uint32_t h, w, nch, tile_size, flow_ny, flow_nx, curve_n, bayer;
    float r_t;
    uint32_t hf_enabled = 0;
    float hf_variance_loss_threshold = 0.f;
    float alpha = 0.f;
    float beta = 0.f;
    // Keep in lockstep with RobMaskParams in HHSRKernels.metal: same fields,
    // same order. A mismatch here is silent on the shader side.
    float flow_reject_1d_residual_threshold = 0.f;
    uint32_t aperture_reject_enabled = 0;
    float r_s1 = 0.f;   // motion prior for aperture-limited tiles (was _pad0)
    uint32_t save_s_select = 0;  // 1 = also emit the per-pixel s1/s2 selector
    uint32_t ambiguous_enabled = 0;  // 1 = demote tiles with an ambiguous match
    // 1 = sample the per-tile flow bilinearly between tile centres (was
    // _pad1). Must match the merge's setting: the mask has to score the
    // correspondence the merge actually fetches.
    uint32_t flow_bilinear = 0;
    uint32_t sqrt_index = 0;  // 1 = index noise curve by mean^2 (sqrt guide, 1.4)
    uint32_t per_pixel_s = 0; // 1 = bilinear per-pixel s (Wronski per-pixel M)
    uint32_t geom_reject_enabled = 0; // 1 = geometry-aware rejection
    float    geom_reject_threshold = 0.02f;
    // Exposure-invariant geom rejection (Config::motion_geom_relative).
    uint32_t geom_relative = 1;
    float    geom_noise_floor_mult = 1.5f;
    float    geom_reject_threshold_relative = 0.04f;
    uint32_t edge_misalign_enabled = 0;
    uint32_t edge_misalign_radius = 3;
    float    edge_misalign_edge_snr = 4.0f;
    float    edge_misalign_shift_z = 2.0f;
    float    edge_misalign_ghost_z = 3.0f;
    float    edge_misalign_min_conf = 0.0f;
    uint32_t affine_flow = 0;  // 1 = per-tile affine flow (Config::affine_flow_enabled)
    float    hmat[9] = {1,0,0, 0,1,0, 0,0,1};  // global homography (lr coords)
    uint32_t use_homography = 0;
    uint32_t per_channel = 0;  // 1 = write a separate R per guide channel (ISA)
    // GCam-form robustness (Config::robustness_gcam_enabled). Same order as
    // RobMaskParams in HHSRKernels.metal.
    uint32_t gcam_enabled = 0;
    float    gcam_boost = 1.0f;
    float    gcam_tex_gate = 1.5f;
    float    gcam_irr_gate = 0.5f;
    float    gcam_mult = 1.0f;
    float    gcam_thresh = 0.5f;
    float    gcam_green_k = 0.0f;  // green-diff aliasing tolerance (0 = off)
    // 1 = smooth (Dodgson) comp sampling at the exact flow position
    // (Config::robustness_guide_res_bilinear), matching the merge's correspondence.
    uint32_t guide_res_bilinear = 0;
    // GCam per-channel noise variance (noise_var_rgb): robustness-scaled
    // Var = gcam_na*clamp(luma)+gcam_nb, green channel halved in the gcam branch.
    float    gcam_na = 0.0f;
    float    gcam_nb = 0.0f;
    float    gcam_fvs = 1.0f;  // kFilterVarianceScale (Config::gcam_filter_var_scale)
    // the frame's flow-grid offset (FlowField::tile_off_x / y, raw px). Keep in lockstep with the Metal struct.
    int32_t tile_off_x = 0, tile_off_y = 0;
};
static_assert(sizeof(RobMaskParamsCPU) == 228, "RobMaskParamsCPU");

// Keep in lockstep with RobMaskRawParams in HHSRKernels.metal.
struct RobMaskRawParamsCPU {
    uint32_t h, w, nch, tile_size, flow_ny, flow_nx, curve_n;
    float r_t;
    float r_s1;
    uint32_t save_s_select = 0;
    uint32_t ambiguous_enabled = 0;
    uint32_t chain_reject_enabled = 0;
    float r_s_chain = 0.f;
    uint32_t motion_magnitude_veto_enabled = 0;
    uint32_t hf_enabled = 0;
    float hf_variance_loss_threshold = 0.f;
    uint32_t hf_h = 0, hf_w = 0;    // guide-resolution dims of ref_hf_loss
    float alpha = 0.f;
    float beta = 0.f;
    uint32_t sqrt_index = 0;  // 1 = index noise curve by mean^2 (sqrt guide; was _pad0)
    uint32_t per_pixel_s = 0; // 1 = bilinear per-pixel s (Wronski per-pixel M)
    uint32_t edge_misalign_enabled = 0;
    uint32_t edge_misalign_radius = 3;
    float    edge_misalign_edge_snr = 4.0f;
    float    edge_misalign_shift_z = 2.0f;
    float    edge_misalign_ghost_z = 3.0f;
    float    edge_misalign_min_conf = 0.0f;
    uint32_t per_channel = 0;  // 1 = write a separate R per guide channel (ISA)
    // Geometry-aware rejection on the raw-res path (twin of RobMaskParamsCPU's
    // geom_* block); affine_flow = score only the residual beyond the measured
    // per-tile Jacobian. Keep in lockstep with RobMaskRawParams in the .metal.
    uint32_t geom_reject_enabled = 0;
    float    geom_reject_threshold = 0.0045f;
    uint32_t geom_relative = 0;
    float    geom_noise_floor_mult = 1.5f;
    float    geom_reject_threshold_relative = 0.04f;
    uint32_t affine_flow = 0;
    // GCam-form robustness on the raw-res path (Config::robustness_gcam_enabled).
    // Added so the GCam mask is live on device (every Bayer burst takes this
    // path). Keep in lockstep with RobMaskRawParams in the .metal.
    uint32_t gcam_enabled = 0;
    float    gcam_boost = 1.0f;
    float    gcam_tex_gate = 1.5f;
    float    gcam_irr_gate = 0.5f;
    float    gcam_mult = 1.0f;
    float    gcam_thresh = 0.5f;
    float    gcam_green_k = 0.0f;
    // GCam per-channel noise variance (noise_var_rgb): robustness-scaled
    // Var = gcam_na*clamp(luma)+gcam_nb, green channel halved in the gcam branch.
    float    gcam_na = 0.0f;
    float    gcam_nb = 0.0f;
    float    gcam_fvs = 1.0f;  // kFilterVarianceScale (Config::gcam_filter_var_scale)
    // the frame's flow-grid offset (FlowField::tile_off_x / y, raw px). Keep in lockstep with the Metal struct.
    int32_t tile_off_x = 0, tile_off_y = 0;
};
static_assert(sizeof(RobMaskRawParamsCPU) == 188, "RobMaskRawParamsCPU");

// Twin of GcamSabreParams in HHSRKernels.metal (same order, all 4-byte scalars).
struct GcamSabreParamsCPU {
    uint32_t h = 0, w = 0;
    uint32_t tile_size = 0;
    uint32_t flow_ny = 0, flow_nx = 0;
    uint32_t use_homography = 0;
    float    hmat[9] = {1,0,0, 0,1,0, 0,0,1};
    float    k_rgb = 0.0898866f;
    float    k_green = 0.211665f;
    float    rob_noise = 0.f;
    float    mult_rgb = 0.07f;
    float    mult_green = 0.35f;
    float    boost = 6.f;
    float    boost_var_mult = 25.f;
    float    motion_thresh = 0.f;
    float    na = 0.f;
    float    nb = 0.f;
    uint32_t noise_model = 0;   // §3: 1 = subtract the Monte-Carlo LUT noise
    // gcam_sabre_raw_res: evaluate the operator on the INPUT-FRAME (raw) grid
    // (out_h x out_w) instead of the guide grid (h x w), Dodgson-upsampling the stats.
    // raw_res==0 => out_h/out_w == h/w and the guide-res path runs (bit-exact).
    uint32_t out_h = 0, out_w = 0;
    uint32_t raw_res = 0;
    // GCam REJECTION_ONLY (guide-res only): 1 = sample ref+comp with the biquadratic
    // instead of the B-spline. k_rgb/k_green already carry the biquadratic pair.
    uint32_t rejection_only = 0;
    // gcam_sabre_flow_bilinear: 1 = bilinear tile flow (the merge reads the same field).
    uint32_t flow_bilinear = 0;
    // SABRE Unblocker: 1 = buffer 7 holds the per-tile map (gcam_unblocker_map).
    uint32_t unblocker = 0;
    // the frame's flow-grid offset (FlowField::tile_off_x / y, raw px). Keep in lockstep with the Metal struct.
    int32_t tile_off_x = 0, tile_off_y = 0;
};
static_assert(sizeof(GcamSabreParamsCPU) == 136, "GcamSabreParamsCPU");

struct RobHfLossParamsCPU {
    uint32_t h, w, nch;
    uint32_t _pad0 = 0;
    float alpha = 0.f, beta = 0.f;
    float min_texture_snr = 0.f;
    float _pad1 = 0.f;
};
static_assert(sizeof(RobHfLossParamsCPU) == 32, "RobHfLossParamsCPU");

// Learned refinement of the analytic mask (Config::robustness_refine_nn_enabled).
//
// No host mirror of the parameter block: RefineParams comes out of
// robustness_refine_shared.h, which the kernel includes too, so the usual
// failure mode for a Metal argument struct -- the two copies drifting a field
// apart and every value after it being garbage -- cannot happen here. The size
// is asserted anyway, because setBytes takes a length.
static_assert(sizeof(RefineParams) == 80, "RefineParams");

// The 761 compiled-in floats, uploaded once and kept. Tiny, but re-uploading
// per comparison frame would be a pointless copy on the very path this stage
// exists to keep cheap.
static id<MTLBuffer> g_rob_refine_w = nil;

static id<MTLBuffer> rob_refine_weights() {
    if (g_rob_refine_w) return g_rob_refine_w;
    static_assert(kRobustnessRefineWeightCount == RR_WEIGHTS_N,
                  "generated weight table does not match the layout in "
                  "robustness_refine_shared.h -- re-run "
                  "tools/rob_refine/export_metal_weights.py");
    g_rob_refine_w = buf(kRobustnessRefineWeights,
                         sizeof(float) * (size_t)kRobustnessRefineWeightCount);
    return g_rob_refine_w;
}

static bool rob_run_hf_loss(id<MTLBuffer> b_guide, id<MTLBuffer> b_means,
                            id<MTLBuffer> b_vars, __strong id<MTLBuffer>& b_loss,
                            int guide_h, int guide_w, int nch,
                            const Config& cfg, id<MTLCommandBuffer> cmd) {
    auto& c = ctx();
    const size_t guide_b = (size_t)guide_h * (size_t)guide_w * (size_t)nch * sizeof(float);
    const size_t loss_b = (size_t)guide_h * (size_t)guide_w * sizeof(float);
    id<MTLBuffer> b_lp_guide = buf(nullptr, guide_b);
    id<MTLBuffer> b_lp_means = buf(nullptr, guide_b);
    id<MTLBuffer> b_lp_vars = buf(nullptr, guide_b);
    b_loss = buf(nullptr, loss_b);
    if (!b_guide || !b_means || !b_vars || !b_lp_guide ||
        !b_lp_means || !b_lp_vars || !b_loss)
        return false;

    RobStatsParamsCPU sp{};
    sp.h = (uint32_t)guide_h;
    sp.w = (uint32_t)guide_w;
    sp.nch = (uint32_t)nch;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_lp_guide offset:0 atIndex:0];
    [enc setBuffer:b_guide offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    dispatch2(enc, c.pipe("rob_lowpass_gaussian5x5"), sp.w, sp.h);
    [enc endEncoding];

    enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_lp_means offset:0 atIndex:0];
    [enc setBuffer:b_lp_vars offset:0 atIndex:1];
    [enc setBuffer:b_lp_guide offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    dispatch2(enc, c.pipe("rob_local_stats_3x3"), sp.w, sp.h);
    [enc endEncoding];

    RobHfLossParamsCPU hp{};
    hp.h = (uint32_t)guide_h;
    hp.w = (uint32_t)guide_w;
    hp.nch = (uint32_t)nch;
    hp.alpha = cfg.noise_alpha_robustness();
    hp.min_texture_snr = cfg.hf_min_texture_snr;
    hp.beta = cfg.noise_beta_robustness();
    enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_loss offset:0 atIndex:0];
    [enc setBuffer:b_means offset:0 atIndex:1];
    [enc setBuffer:b_vars offset:0 atIndex:2];
    [enc setBuffer:b_lp_vars offset:0 atIndex:3];
    [enc setBytes:&hp length:sizeof(hp) atIndex:4];
    dispatch2(enc, c.pipe("rob_hf_loss_adaptive"), hp.w, hp.h);
    [enc endEncoding];
    return true;
}

static std::vector<f32> rob_compute_s(const FlowField& flow, f32 Mt, f32 s1, f32 s2,
                                      std::vector<uint32_t>* irregular_out = nullptr) {
    const f32 inf = std::numeric_limits<f32>::infinity();
    std::vector<f32> S((size_t)flow.ny * (size_t)flow.nx, s2);
    if (irregular_out) irregular_out->assign((size_t)flow.ny * (size_t)flow.nx, 0u);
    // Prefer the measurement taken on the alignment grid -- see compute_s in
    // robustness.cpp, which this mirrors.
    if (flow.has_motion_prior()) {
        for (size_t i = 0; i < S.size(); ++i) {
            const bool irregular = flow.motion_irregular[i] != 0u;
            S[i] = irregular ? s1 : s2;
            if (irregular_out) (*irregular_out)[i] = irregular ? 1u : 0u;
        }
        return S;
    }
    for (int ty = 0; ty < flow.ny; ++ty) {
        for (int tx = 0; tx < flow.nx; ++tx) {
            f32 mnx = inf, mny = inf, mxx = -inf, mxy = -inf;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int yy = ty + i, xx = tx + j;
                    if (yy < 0 || yy >= flow.ny || xx < 0 || xx >= flow.nx) continue;
                    f32 fx = flow.dx(yy, xx), fy = flow.dy(yy, xx);
                    mnx = std::min(mnx, fx);
                    mxx = std::max(mxx, fx);
                    mny = std::min(mny, fy);
                    mxy = std::max(mxy, fy);
                }
            }
            f32 d0 = mxx - mnx, d1 = mxy - mny;
            const bool irregular = d0 * d0 + d1 * d1 > Mt * Mt;
            const size_t idx = (size_t)ty * (size_t)flow.nx + (size_t)tx;
            S[idx] = irregular ? s1 : s2;
            if (irregular_out) (*irregular_out)[idx] = irregular ? 1u : 0u;
        }
    }
    return S;
}

// b_raw_in / raw_off_elems: when non-nil, the frame's plane is already resident
// and is bound at that element offset instead of being uploaded from `raw`.
// pooled: reuse the context's per-frame temps (comparison frames). The reference
// must pass false -- init_robustness pins its means and variances for the burst.
static bool rob_run_guide_stats(const Image& raw, const Config& cfg,
                                __strong id<MTLBuffer>& b_guide,
                                __strong id<MTLBuffer>& b_means,
                                __strong id<MTLBuffer>& b_vars,
                                int& guide_h, int& guide_w, int& nch,
                                id<MTLCommandBuffer> cmd,
                                id<MTLBuffer> b_raw_in = nil,
                                size_t raw_off_elems = 0,
                                bool pooled = false) {
    auto& c = ctx();
    const bool bayer = cfg.bayer_mode;
    const int raw_h = (raw.h > 0) ? raw.h : 0;
    const int raw_w = (raw.w > 0) ? raw.w : 0;
    guide_h = bayer ? raw_h / 2 : raw_h;
    guide_w = bayer ? raw_w / 2 : raw_w;
    nch = bayer ? 3 : 1;
    if (guide_h < 1 || guide_w < 1) return false;

    const size_t guide_b = (size_t)guide_h * (size_t)guide_w * (size_t)nch * sizeof(float);
    const size_t raw_off_bytes = raw_off_elems * sizeof(float);
    id<MTLBuffer> b_raw = b_raw_in;
    if (!b_raw) {
        if (raw.data.empty()) return false;
        b_raw = buf(raw.data.data(), raw.data.size() * sizeof(float));
    }
    if (pooled) {
        b_guide = c.scratch(c.rob_guide, c.rob_guide_b, guide_b);
        b_means = c.scratch(c.rob_means, c.rob_means_b, guide_b);
        b_vars  = c.scratch(c.rob_vars,  c.rob_vars_b,  guide_b);
    } else {
        b_guide = buf(nullptr, guide_b);
        b_means = buf(nullptr, guide_b);
        b_vars = buf(nullptr, guide_b);
    }
    if (!b_raw || !b_guide || !b_means || !b_vars) return false;

    if (bayer) {
        RobGuideParamsCPU gp{};
        gp.raw_h = (uint32_t)raw_h;
        gp.raw_w = (uint32_t)raw_w;
        gp.guide_h = (uint32_t)guide_h;
        gp.guide_w = (uint32_t)guide_w;
        gp.bayer = 1u;
        gp.cfa00 = cfg.cfa.p[0][0];
        gp.cfa01 = cfg.cfa.p[0][1];
        gp.cfa10 = cfg.cfa.p[1][0];
        gp.cfa11 = cfg.cfa.p[1][1];
        // Algorithm 7 only: un-prewhiten the guide (undo = wb[1]/wb[c], green = 1)
        // to recover the camera-native samples the guide is built from. Applied
        // whenever the loader prewhitened the raw; identity otherwise. There is no
        // sqrt/curve/colour-matrix/real-RGB processing any more -- the guide is the
        // plain linear 460/Algorithm-7 RGB guide, same as the CPU compute_guide.
        if (cfg.raw_prewhitened) {
            const float g = cfg.white_balance[1];
            auto undo = [&](int c) {
                const float wc = cfg.white_balance[c];
                return (std::isfinite(g) && std::isfinite(wc) && wc > 0.f) ? (g / wc) : 1.f;
            };
            gp.wb0 = undo(0);
            gp.wb1 = undo(1);
            gp.wb2 = undo(2);
        } else {
            gp.wb0 = 1.f;
            gp.wb1 = 1.f;
            gp.wb2 = 1.f;
        }
        gp.perceptual_sqrt = cfg.robustness_perceptual_sqrt ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setBuffer:b_guide offset:0 atIndex:0];
        [enc setBuffer:b_raw offset:raw_off_bytes atIndex:1];
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        dispatch2(enc, c.pipe("rob_guide_bayer"), gp.guide_w, gp.guide_h);
        [enc endEncoding];
    } else {
        // Grey mode: the guide IS the plane. A blit keeps a resident frame on the
        // GPU; the host copy is only for the non-resident path.
        if (b_raw_in) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            if (!blit) return false;
            [blit copyFromBuffer:b_raw sourceOffset:raw_off_bytes
                        toBuffer:b_guide destinationOffset:0 size:guide_b];
            [blit endEncoding];
        } else {
            memcpy([b_guide contents], raw.data.data(), guide_b);
        }
    }

    RobStatsParamsCPU sp{};
    sp.h = (uint32_t)guide_h;
    sp.w = (uint32_t)guide_w;
    sp.nch = (uint32_t)nch;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_means offset:0 atIndex:0];
    [enc setBuffer:b_vars offset:0 atIndex:1];
    [enc setBuffer:b_guide offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    dispatch2(enc, c.pipe("rob_local_stats_3x3"), sp.w, sp.h);
    [enc endEncoding];
    return true;
}

static bool rob_dogson(id<MTLBuffer> b_in, __strong id<MTLBuffer>& b_out,
                       int in_h, int in_w, int nch, bool is_ref,
                       const FlowField* flow, int tile_size,
                       int& out_h, int& out_w, id<MTLCommandBuffer> cmd,
                       bool flow_bilinear, bool use_affine = false,
                       bool use_dense = false, bool bicubic = false,
                       bool catmull = false) {
    auto& c = ctx();
    out_h = (nch == 3) ? in_h * 2 : in_h;
    out_w = (nch == 3) ? in_w * 2 : in_w;
    const size_t out_b = (size_t)out_h * (size_t)out_w * (size_t)nch * sizeof(float);
    b_out = buf(nullptr, out_b);
    if (!b_out) return false;

    RobDogsonParamsCPU dp{};
    dp.in_h = (uint32_t)in_h;
    dp.in_w = (uint32_t)in_w;
    dp.out_h = (uint32_t)out_h;
    dp.out_w = (uint32_t)out_w;
    dp.nch = (uint32_t)nch;
    dp.is_ref = is_ref ? 1u : 0u;
    dp.tile_size = (uint32_t)std::max(0, tile_size);
    dp.flow_ny = (!is_ref && flow) ? (uint32_t)flow->ny : 0u;
    dp.flow_nx = (!is_ref && flow) ? (uint32_t)flow->nx : 0u;
    dp.tile_off_x = (!is_ref && flow) ? flow->tile_off_x : 0;
    dp.tile_off_y = (!is_ref && flow) ? flow->tile_off_y : 0;
    dp.s = 2.f;
    dp.flow_bilinear = flow_bilinear ? 1u : 0u;
    dp.bicubic = bicubic ? 1u : 0u;  // cubic B-spline guide sampling (SABRE SampleBicubic)
    dp.catmull = catmull ? 1u : 0u;  // bicubic Catmull-Rom (GCam SampleBicubic; beats bicubic)
    // Compose the global pre-align homography for the comparison stats only, the
    // same transform the merge applies (comp_pos = H*(lr+flow)). Identity/off for
    // the reference stats and when no global transform was estimated.
    dp.use_homography = (!is_ref && flow && flow->has_global_h) ? 1u : 0u;
    if (dp.use_homography)
        for (int i = 0; i < 9; ++i) dp.hmat[i] = flow->global_h[i];
    // Per-tile affine sampling (Config::affine_flow_enabled): only for the
    // comparison stats, and only when the Jacobian was actually fitted/measured.
    dp.affine_flow = (!is_ref && use_affine && flow && flow->has_affine()) ? 1u : 0u;
    // Dense per-pixel flow for the comp-stats warp (mask/merge parity under
    // Config::dense_flow_enabled). Takes precedence over tile/affine in the
    // kernel; dims/scale from the flow.
    const bool dense_on = (!is_ref && use_dense && flow && flow->has_dense());
    dp.dense_flow = dense_on ? 1u : 0u;
    if (dense_on) {
        dp.dense_w = (uint32_t)flow->dense_w;
        dp.dense_h = (uint32_t)flow->dense_h;
        dp.dense_sx = flow->dense_sx;
        dp.dense_sy = flow->dense_sy;
    }

    id<MTLBuffer> b_flow = nil;
    if (!is_ref && flow && !flow->flow.empty()) {
        b_flow = buf(flow->flow.data(), flow->flow.size() * sizeof(float));
        if (!b_flow) return false;
    } else {
        static float kDummyFlow[2] = {0.f, 0.f};
        b_flow = buf(kDummyFlow, sizeof(kDummyFlow));
        if (!b_flow) return false;
    }
    id<MTLBuffer> b_affine = nil;
    if (dp.affine_flow) {
        b_affine = buf(flow->affine_jac.data(),
                       flow->affine_jac.size() * sizeof(float));
        if (!b_affine) return false;
    } else {
        b_affine = b_flow;  // inert placeholder; the kernel never reads it
    }
    // fp16 dense buffer (inline conversion; build_dense_fp16 is defined later in
    // the merge section). Placeholder = b_flow when off (never read as half).
    id<MTLBuffer> b_dense = b_flow;
    if (dense_on) {
        const size_t n = flow->dense.size();
        std::vector<__fp16> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = (__fp16)flow->dense[i];
        id<MTLBuffer> bd = buf(tmp.data(), n * sizeof(__fp16));
        if (!bd) { dp.dense_flow = 0u; } else { b_dense = bd; }
    }

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_out offset:0 atIndex:0];
    [enc setBuffer:b_in offset:0 atIndex:1];
    [enc setBuffer:b_flow offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:b_affine offset:0 atIndex:4];
    [enc setBuffer:b_dense offset:0 atIndex:5];
    dispatch2(enc, c.pipe("rob_upscale_dogson"), dp.out_w, dp.out_h);
    [enc endEncoding];
    return true;
}

} // namespace

// Sticky ref means/vars for compute_robustness_metal (avoid re-upload + free host).
static id<MTLBuffer> g_rob_ref_hf = nil;
// The command buffer that produced the pinned reference statistics / HF-loss map. It is
// committed without a wait; host readers (metal_fetch_ref_hf_loss, the GCam path's HF
// rule) must wait for it -- metal_merge_wait_inflight only covers merge work.
static id<MTLCommandBuffer> g_rob_ref_cmd = nil;
static size_t g_rob_ref_hf_bytes = 0;
static id<MTLBuffer> g_rob_ref_m = nil;
static id<MTLBuffer> g_rob_ref_v = nil;
static int g_rob_ref_h = 0, g_rob_ref_w = 0, g_rob_ref_c = 0;
static size_t g_rob_ref_bytes = 0;
// Dodgson-upscaled (raw-resolution) counterparts, only populated when
// Config::robustness_raw_resolution_active -- see rob_make_mask_raw /
// compute_robustness_metal_raw_res.
static id<MTLBuffer> g_rob_ref_m_hires = nil;
static id<MTLBuffer> g_rob_ref_v_hires = nil;
static int g_rob_ref_hires_h = 0, g_rob_ref_hires_w = 0;
// robust_nn (Config::robust_nn_enabled): the reference grey at guide
// resolution, pinned once per burst (the net reads raw pixels, not the 3x3
// means the analytic mask keeps), plus the per-frame R0-in / R-out planes,
// reused across the burst's frames. ~3 x 12 MB on a 12 MP burst; nothing is
// allocated while the toggle is off.
static id<MTLBuffer> g_rnn_ref_grey = nil;
static int g_rnn_h = 0, g_rnn_w = 0;
static id<MTLBuffer> g_rnn_r0 = nil;
static id<MTLBuffer> g_rnn_out = nil;
static id<MTLBuffer> g_rnn_tileA = nil;   // v31 tile branch: K1 per flow tile, K2 per flow tile
static id<MTLBuffer> g_rnn_tileB = nil;
static const int kRnnTileMax = 32;         // == RNN_TMAX in HHSRKernels.metal (largest flow tile, guide px)
static const int kRnnTilePoolThreads = 64; // == RNN_TPT (rnn_tile_pool threads per group, at most)
// robust_nn v15 band buffers (Config::robust_nn_v15_enabled): reused across bands
// and frames, ~25 MB on a 12 MP burst, released with the burst's reference.
static id<MTLBuffer> g_r15_j = nil, g_r15_f = nil, g_r15_x = nil, g_r15_a = nil, g_r15_b = nil;
// std/diff curve buffers hold up to 3 CONCATENATED per-channel curves
// (each g_rob_curve_n entries; channel ch's curve starts at ch*g_rob_curve_n)
// rather than one curve shared by every guide channel -- see
// Config::noise_alpha_ch/noise_beta_ch and CPU's make_noise_curves_channel,
// which this mirrors. rob_make_mask indexes std_curve[ch*p.curve_n + id].
static id<MTLBuffer> g_rob_std_curve = nil;
static id<MTLBuffer> g_rob_diff_curve = nil;
static size_t g_rob_curve_n = 0;
static float g_rob_curve_alpha[3] = {std::numeric_limits<float>::quiet_NaN(),
                                     std::numeric_limits<float>::quiet_NaN(),
                                     std::numeric_limits<float>::quiet_NaN()};
static float g_rob_curve_beta[3]  = {std::numeric_limits<float>::quiet_NaN(),
                                     std::numeric_limits<float>::quiet_NaN(),
                                     std::numeric_limits<float>::quiet_NaN()};
static bool g_rob_curve_pixel4a = false;
static int g_rob_curve_pixel4a_iso = 0;
static bool g_rob_curve_perceptual = false;  // curves currently hold the VST shape

// VST sqrt-space noise curve for Config::robustness_perceptual_sqrt. With
// sqrt_index on, the mask kernel indexes by id = round(1000*mean^2) =
// round(1000*x_linear), so entry id corresponds to linear mean x = id/1000.
// Storing sqrt of the delta-method noise variance (a*x+b)/(4x) makes the kernel's
// sigma_t^2 and d_t^2 equal that variance -- identical to
// apply_noise_model_fused_perceptual on the CPU (the per-tile 1/1000 quantisation
// of x aside). One curve serves both the sigma floor and the d-shrink.
static void rob_build_vst_curve(f32 a, f32 b, size_t n, std::vector<f32>& out) {
    out.resize(n);
    for (size_t id = 0; id < n; ++id) {
        const f32 x = std::max((f32)id / 1000.f, 1.0e-6f);
        f32 nv = (std::max(a, 0.f) * x + std::max(b, 0.f)) / (4.f * x);
        if (!std::isfinite(nv) || nv < 0.f) nv = 0.f;
        out[id] = std::sqrt(nv);
    }
}

static void clear_rob_ref_gpu() {
    g_rob_ref_cmd = nil;
    g_rob_ref_hf = nil;
    g_rob_ref_hf_bytes = 0;
    g_rob_ref_m = nil;
    g_rob_ref_v = nil;
    g_rob_ref_h = g_rob_ref_w = g_rob_ref_c = 0;
    g_rob_ref_bytes = 0;
    g_rob_ref_m_hires = nil;
    g_rob_ref_v_hires = nil;
    g_rob_ref_hires_h = g_rob_ref_hires_w = 0;
    g_rob_std_curve = nil;
    g_rob_diff_curve = nil;
    g_rob_curve_n = 0;
    for (int i = 0; i < 3; ++i) {
        g_rob_curve_alpha[i] = std::numeric_limits<float>::quiet_NaN();
        g_rob_curve_beta[i]  = std::numeric_limits<float>::quiet_NaN();
    }
    g_rob_curve_pixel4a = false;
    g_rob_curve_pixel4a_iso = 0;
    g_rob_curve_perceptual = false;
    g_rnn_ref_grey = nil;
    g_rnn_h = g_rnn_w = 0;
    g_rnn_r0 = nil;
    g_rnn_out = nil;
    g_rnn_tileA = nil;
    g_rnn_tileB = nil;
    g_r15_j = g_r15_f = g_r15_x = g_r15_a = g_r15_b = nil;
}

// ---- robust_nn: learned refinement of the robustness mask ------------------
// (Config::robust_nn_enabled, tools/robust_nn, kernel rnn_refine_mask).

// Mirrors RnnAppParams in HHSRKernels.metal.
struct RnnAppParamsCPU {
    int32_t width, height, flow_step;
    float noise_a, noise_b, clip_level;
    uint32_t flow_ny, flow_nx;
    float tile_size;
    uint32_t affine, homog, _pad0;
    float hmat[9];
    float sharp_lo, sharp_hi;
    float _pad3;
};
static_assert(sizeof(RnnAppParamsCPU) == 96, "RnnAppParamsCPU must mirror RnnAppParams");

// The net's input domain: the plain linear Bayer guide (3 channels, camera-
// native, white = 1). Anything else (grey bursts, the sqrt guide) is outside it.
static bool rnn_domain_ok(const Config& cfg, int nch) {
    return cfg.robust_nn_enabled && nch == 3 && !cfg.robustness_perceptual_sqrt;
}

// Encodes rnn_grey_from_guide for the reference into cmd. Called from
// init_robustness_metal_impl while the reference guide is still alive.
static void rnn_pin_ref_grey(id<MTLBuffer> b_guide, int gh, int gw, int nch, const Config& cfg,
                             id<MTLCommandBuffer> cmd) {
    if (!rnn_domain_ok(cfg, nch)) return;
    auto& c = ctx();
    id<MTLComputePipelineState> pso = c.pipe("rnn_grey_from_guide");
    if (!pso || !b_guide) return;
    id<MTLBuffer> grey = buf(nullptr, (size_t)gh * (size_t)gw * sizeof(float));
    id<MTLComputeCommandEncoder> enc = grey ? [cmd computeCommandEncoder] : nil;
    if (!enc) return;
    uint32_t dims[2] = {(uint32_t)gw, (uint32_t)gh};
    [enc setBuffer:grey offset:0 atIndex:0];
    [enc setBuffer:b_guide offset:0 atIndex:1];
    [enc setBytes:dims length:sizeof(dims) atIndex:2];
    dispatch2(enc, pso, (NSUInteger)gw, (NSUInteger)gh);
    [enc endEncoding];
    g_rnn_ref_grey = grey;
    g_rnn_h = gh;
    g_rnn_w = gw;
}

// Refines the final raw-resolution analytic mask R in place. That mask is
// constant on each RGGB quad (Eq. 9 runs on the guide lattice and is nearest-
// upsampled), so it IS a guide-resolution mask: the net runs on the guide grid
// it was trained on and its output is written back quad by quad. Returns false
// (R untouched) whenever any precondition fails.
static bool rnn_refine_raw_res(Image& R, id<MTLBuffer> b_comp_guide, int gh, int gw, int nch,
                               const FlowField& flow, int tile_size, const Config& cfg,
                               id<MTLBuffer> b_flow, id<MTLBuffer> b_jac, bool use_affine) {
    if (!rnn_domain_ok(cfg, nch) || cfg.dense_flow_enabled) return false;
    if (!g_rnn_ref_grey || g_rnn_h != gh || g_rnn_w != gw || !b_comp_guide) return false;
    if (R.c != 1 || R.h < 1 || R.w < 1 || R.data.empty()) return false;
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0 || !b_flow || !b_jac)
        return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pso = c.pipe("rnn_refine_mask");
    if (!pso) return false;
    const size_t n = (size_t)gh * (size_t)gw, bytes = n * sizeof(float);
    if (!g_rnn_r0 || [g_rnn_r0 length] < bytes) g_rnn_r0 = buf(nullptr, bytes);
    if (!g_rnn_out || [g_rnn_out length] < bytes) g_rnn_out = buf(nullptr, bytes);
    if (!g_rnn_r0 || !g_rnn_out) return false;

    float* r0 = (float*)[g_rnn_r0 contents];
    for (int y = 0; y < gh; ++y) {
        const int ry = std::min(2 * y, R.h - 1);
        for (int x = 0; x < gw; ++x)
            r0[(size_t)y * gw + x] = R.data[(size_t)ry * R.w + std::min(2 * x, R.w - 1)];
    }

    RnnAppParamsCPU p{};
    p.width = gw;
    p.height = gh;
    p.flow_step = std::max(1, tile_size / 2);          // tile stride in guide px
    // Per-sample DNG noise of the camera-native guide -> variance of the quad
    // mean (R + 2 G + B) / 4 = (aR + 2 aG + aB) / 16, same for beta.
    p.noise_a = (cfg.alpha_dng[0] + 2.f * cfg.alpha_dng[1] + cfg.alpha_dng[2]) / 16.f;
    p.noise_b = (cfg.beta_dng[0] + 2.f * cfg.beta_dng[1] + cfg.beta_dng[2]) / 16.f;
    p.clip_level = 0.9f;                                // the value it was trained with
    p.flow_ny = (uint32_t)flow.ny;
    p.flow_nx = (uint32_t)flow.nx;
    p.tile_size = (float)tile_size;
    p.affine = use_affine ? 1u : 0u;
    p.homog = flow.has_global_h ? 1u : 0u;
    for (int i = 0; i < 9; ++i) p.hmat[i] = flow.global_h[i];
    p.sharp_lo = std::min(std::max(cfg.robust_nn_reject_below, 0.f), 1.f);
    p.sharp_hi = std::min(std::max(cfg.robust_nn_accept_above, 0.f), 1.f);   // hi <= lo: raw output

#if RNN_CTX > 0
    // v31 tile branch (core/robust_nn_shared.h): K1 per flow tile, then K2 over
    // the tile grid, encoded before the fused kernel in the same serial encoder.
    const int fs = p.flow_step;
    if (fs > kRnnTileMax) return false;               // the pool kernel's threadgroup tile cannot hold it
    const int nxg = (gw + fs - 1) / fs, nyg = (gh + fs - 1) / fs;
    const size_t tbytes = (size_t)nxg * (size_t)nyg * RNN_CTX * sizeof(float);
    if (!g_rnn_tileA || [g_rnn_tileA length] < tbytes) g_rnn_tileA = buf(nullptr, tbytes);
    if (!g_rnn_tileB || [g_rnn_tileB length] < tbytes) g_rnn_tileB = buf(nullptr, tbytes);
    id<MTLComputePipelineState> ppool = c.pipe("rnn_tile_pool"), pconv = c.pipe("rnn_tile_conv");
    if (!g_rnn_tileA || !g_rnn_tileB || !ppool || !pconv) return false;
#endif

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!enc) return false;
#if RNN_CTX > 0
    [enc setComputePipelineState:ppool];
    [enc setBuffer:g_rnn_ref_grey offset:0 atIndex:0];
    [enc setBuffer:b_comp_guide offset:0 atIndex:1];
    [enc setBuffer:g_rnn_r0 offset:0 atIndex:2];
    [enc setBuffer:g_rnn_tileA offset:0 atIndex:3];
    [enc setBuffer:b_flow offset:0 atIndex:4];
    [enc setBuffer:b_jac offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    {
        // One group per flow tile; the kernel strides its tile by the group's thread count (<= RNN_TPT).
        const NSUInteger tp = std::min<NSUInteger>((NSUInteger)kRnnTilePoolThreads, ppool.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nxg, (NSUInteger)nyg, 1) threadsPerThreadgroup:MTLSizeMake(tp, 1, 1)];
    }
    [enc setBuffer:g_rnn_tileA offset:0 atIndex:0];
    [enc setBuffer:g_rnn_tileB offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch2(enc, pconv, (NSUInteger)nxg, (NSUInteger)nyg);
#endif
    [enc setComputePipelineState:pso];
    [enc setBuffer:g_rnn_ref_grey offset:0 atIndex:0];
    [enc setBuffer:b_comp_guide offset:0 atIndex:1];
    [enc setBuffer:g_rnn_r0 offset:0 atIndex:2];
    [enc setBuffer:g_rnn_out offset:0 atIndex:3];
    [enc setBuffer:b_flow offset:0 atIndex:4];
    [enc setBuffer:b_jac offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
#if RNN_CTX > 0
    [enc setBuffer:g_rnn_tileB offset:0 atIndex:7];
#else
    [enc setBuffer:g_rnn_r0 offset:0 atIndex:7];      // declared by the kernel, never read
#endif
    // The kernel strides over its 16x16 tile, so any group size is correct.
    const NSUInteger total = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
    const MTLSize tg = (total >= 16) ? MTLSizeMake(16, total / 16, 1) : MTLSizeMake(total, 1, 1);
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)gw + 15) / 16, ((NSUInteger)gh + 15) / 16, 1)
        threadsPerThreadgroup:tg];
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:nn");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    const float* out = (const float*)[g_rnn_out contents];
    for (int y = 0; y < R.h; ++y) {
        const float* row = out + (size_t)std::min(y / 2, gh - 1) * gw;
        float* dst = R.data.data() + (size_t)y * R.w;
        for (int x = 0; x < R.w; ++x) dst[x] = row[std::min(x / 2, gw - 1)];
    }
    return true;
}

// ---- robust_nn v15: pixel-seeing refinement, banded (kernels rnn15_*) -------
// Mirrors Rnn15Band in HHSRKernels.metal.
struct Rnn15BandCPU {
    int32_t lo, hi, jb, jn, fb, fn, xb, xn, ib, in_, ob, on, layer, dil, _pad0, _pad1;
};
static_assert(sizeof(Rnn15BandCPU) == 64, "Rnn15BandCPU must mirror Rnn15Band");

// Output rows per band. Rows each stage computes beyond the band, per side: warped
// grey 13, features 9, inputs 8 (conv dilations 1+2+4+1), conv layers 7 / 5 / 1 / 0.
static const int kRnn15Band = 32;
static const int kRnn15HaloL[4] = {7, 5, 1, 0};

// Same contract as rnn_refine_raw_res (same inputs, output written back quad by
// quad); runs the v15 network. Returns false (R untouched) whenever it cannot run.
static bool rnn15_refine_raw_res(Image& R, id<MTLBuffer> b_comp_guide, int gh, int gw, int nch,
                                 const FlowField& flow, int tile_size, const Config& cfg,
                                 id<MTLBuffer> b_flow, id<MTLBuffer> b_jac, bool use_affine) {
    if (!cfg.robust_nn_v15_enabled || !rnn_domain_ok(cfg, nch) || cfg.dense_flow_enabled) return false;
    if (!g_rnn_ref_grey || g_rnn_h != gh || g_rnn_w != gw || !b_comp_guide) return false;
    if (R.c != 1 || R.h < 1 || R.w < 1 || R.data.empty()) return false;
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0 || !b_flow || !b_jac)
        return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pw = c.pipe("rnn15_warp"), pf = c.pipe("rnn15_feat"), pi = c.pipe("rnn15_inputs"),
                                pc = c.pipe("rnn15_conv"), po = c.pipe("rnn15_out");
    if (!pw || !pf || !pi || !pc || !po) return false;
    const size_t n = (size_t)gh * (size_t)gw, bytes = n * sizeof(float);
    if (!g_rnn_r0 || [g_rnn_r0 length] < bytes) g_rnn_r0 = buf(nullptr, bytes);
    if (!g_rnn_out || [g_rnn_out length] < bytes) g_rnn_out = buf(nullptr, bytes);
    const int B = kRnn15Band;
    const size_t row = (size_t)gw * sizeof(float);
    const size_t need_j = (size_t)(B + 26) * row, need_f = (size_t)RNN_NF * (B + 18) * row,
                 need_x = (size_t)RNN15_CIN * (B + 16) * row, need_a = (size_t)RNN15_CH * (B + 14) * row,
                 need_b = (size_t)RNN15_CH * (B + 10) * row;
    if (!g_r15_j || [g_r15_j length] < need_j) g_r15_j = buf(nullptr, need_j);
    if (!g_r15_f || [g_r15_f length] < need_f) g_r15_f = buf(nullptr, need_f);
    if (!g_r15_x || [g_r15_x length] < need_x) g_r15_x = buf(nullptr, need_x);
    if (!g_r15_a || [g_r15_a length] < need_a) g_r15_a = buf(nullptr, need_a);
    if (!g_r15_b || [g_r15_b length] < need_b) g_r15_b = buf(nullptr, need_b);
    if (!g_rnn_r0 || !g_rnn_out || !g_r15_j || !g_r15_f || !g_r15_x || !g_r15_a || !g_r15_b) return false;

    float* r0 = (float*)[g_rnn_r0 contents];
    for (int y = 0; y < gh; ++y) {
        const int ry = std::min(2 * y, R.h - 1);
        for (int x = 0; x < gw; ++x)
            r0[(size_t)y * gw + x] = R.data[(size_t)ry * R.w + std::min(2 * x, R.w - 1)];
    }
    RnnAppParamsCPU p{};
    p.width = gw;
    p.height = gh;
    p.flow_step = std::max(1, tile_size / 2);
    p.noise_a = (cfg.alpha_dng[0] + 2.f * cfg.alpha_dng[1] + cfg.alpha_dng[2]) / 16.f;
    p.noise_b = (cfg.beta_dng[0] + 2.f * cfg.beta_dng[1] + cfg.beta_dng[2]) / 16.f;
    p.clip_level = 0.9f;
    p.flow_ny = (uint32_t)flow.ny;
    p.flow_nx = (uint32_t)flow.nx;
    p.tile_size = (float)tile_size;
    p.affine = use_affine ? 1u : 0u;
    p.homog = flow.has_global_h ? 1u : 0u;
    for (int i = 0; i < 9; ++i) p.hmat[i] = flow.global_h[i];
    p.sharp_lo = std::min(std::max(cfg.robust_nn_reject_below, 0.f), 1.f);
    p.sharp_hi = std::min(std::max(cfg.robust_nn_accept_above, 0.f), 1.f);

    // One compute encoder (serial dispatch: each dispatch completes before the next),
    // so the band buffers can be reused band after band.
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!enc) return false;
    auto rows = [&](int a, int b) { return std::max(0, std::min(gh, b) - std::max(0, a)); };
    for (int y0 = 0; y0 < gh; y0 += B) {
        const int y1 = std::min(gh, y0 + B);
        Rnn15BandCPU bd{};
        bd.jb = std::max(0, y0 - 13); bd.jn = rows(y0 - 13, y1 + 13);
        bd.fb = std::max(0, y0 - 9);  bd.fn = rows(y0 - 9, y1 + 9);
        bd.xb = std::max(0, y0 - 8);  bd.xn = rows(y0 - 8, y1 + 8);
        const int ab = std::max(0, y0 - 7), an = rows(y0 - 7, y1 + 7);   // conv layers 1 and 3 write A
        const int bb = std::max(0, y0 - 5), bn = rows(y0 - 5, y1 + 5);   // conv layers 2 and 4 write B
        auto stage = [&](id<MTLComputePipelineState> ps, int band_index, int lo, int hi) {
            bd.lo = std::max(0, lo);
            bd.hi = std::min(gh, hi);
            [enc setBytes:&bd length:sizeof(bd) atIndex:band_index];
            dispatch2(enc, ps, (NSUInteger)gw, (NSUInteger)(bd.hi - bd.lo));
        };
        // 1) warped comparison grey
        [enc setBuffer:b_comp_guide offset:0 atIndex:0];
        [enc setBuffer:g_r15_j offset:0 atIndex:1];
        [enc setBuffer:b_flow offset:0 atIndex:2];
        [enc setBuffer:b_jac offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        stage(pw, 5, y0 - 13, y1 + 13);
        // 2) the 14 features
        [enc setBuffer:g_rnn_ref_grey offset:0 atIndex:0];
        [enc setBuffer:g_r15_j offset:0 atIndex:1];
        [enc setBuffer:g_rnn_r0 offset:0 atIndex:2];
        [enc setBuffer:g_r15_f offset:0 atIndex:3];
        [enc setBuffer:b_flow offset:0 atIndex:4];
        [enc setBuffer:b_jac offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        stage(pf, 7, y0 - 9, y1 + 9);
        // 3) the 19 inputs (standardised features, pixel channels, base logit)
        [enc setBuffer:g_rnn_ref_grey offset:0 atIndex:0];
        [enc setBuffer:g_r15_j offset:0 atIndex:1];
        [enc setBuffer:g_r15_f offset:0 atIndex:2];
        [enc setBuffer:g_rnn_r0 offset:0 atIndex:3];
        [enc setBuffer:g_r15_x offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        stage(pi, 6, y0 - 8, y1 + 8);
        // 4) four dilated convs: X -> A -> B -> A -> B
        const int dil[4] = {1, 2, 4, 1};
        for (int l = 0; l < 4; ++l) {
            const bool from_x = (l == 0), to_a = (l % 2 == 0);
            bd.layer = l + 1;
            bd.dil = dil[l];
            bd.ib = from_x ? bd.xb : (to_a ? bb : ab);
            bd.in_ = from_x ? bd.xn : (to_a ? bn : an);
            bd.ob = to_a ? ab : bb;
            bd.on = to_a ? an : bn;
            [enc setBuffer:(from_x ? g_r15_x : (to_a ? g_r15_b : g_r15_a)) offset:0 atIndex:0];
            [enc setBuffer:(to_a ? g_r15_a : g_r15_b) offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            stage(pc, 3, y0 - kRnn15HaloL[l], y1 + kRnn15HaloL[l]);
        }
        // 5) head: base logit + delta, sharpening, into the output plane
        bd.ib = bb;
        bd.in_ = bn;
        [enc setBuffer:g_r15_b offset:0 atIndex:0];
        [enc setBuffer:g_r15_x offset:0 atIndex:1];
        [enc setBuffer:g_rnn_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        stage(po, 4, y0, y1);
    }
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:nn15");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    const float* out = (const float*)[g_rnn_out contents];
    for (int y = 0; y < R.h; ++y) {
        const float* orow = out + (size_t)std::min(y / 2, gh - 1) * gw;
        float* dst = R.data.data() + (size_t)y * R.w;
        for (int x = 0; x < R.w; ++x) dst[x] = orow[std::min(x / 2, gw - 1)];
    }
    return true;
}

static RefStats init_robustness_metal_impl(const Image& ref_raw, const Config& cfg) {
    if (!metal_gpu_init() || ref_raw.h <= 0 || ref_raw.w <= 0) return RefStats();
    auto& c = ctx();
    clear_rob_ref_gpu();
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return RefStats();

    id<MTLBuffer> b_guide = nil, b_means = nil, b_vars = nil;
    int gh = 0, gw = 0, nch = 0;
    if (!rob_run_guide_stats(ref_raw, cfg, b_guide, b_means, b_vars, gh, gw, nch, cmd))
        return RefStats();

    // Must be encoded before the commit below: a committed MTLCommandBuffer
    // cannot accept further encoders, and doing so is a hard error rather than
    // a silent no-op. This block previously sat after the commit, which crashed
    // as soon as high-frequency rejection was switched on.
    id<MTLBuffer> b_ref_hf_loss = nil;
    if (cfg.hf_artifact_removal_enabled &&
        !rob_run_hf_loss(b_guide, b_means, b_vars, b_ref_hf_loss, gh, gw, nch, cfg, cmd))
        return RefStats();

    // robust_nn reads the reference grey itself, and this guide is gone after
    // this function. No-op unless Config::robust_nn_enabled.
    rnn_pin_ref_grey(b_guide, gh, gw, nch, cfg, cmd);

    // Dodgson-upscale the reference's own local stats to raw resolution once
    // per burst here, same reasoning as CPU init_robustness's means_hires/
    // stds_hires -- is_ref=true, so no flow warp, just the upscale.
    id<MTLBuffer> b_means_hires = nil, b_vars_hires = nil;
    int hires_h = 0, hires_w = 0;
    // Not with GCam: its operator reads only the reference's own gcam guide, and the
    // only readers of these buffers (the Wronski raw-res mask, the learned-mask host
    // fetch) never run on the GCam path. At 12MP x 3 channels they were ~290 MB pinned
    // for the whole burst for nothing. Same condition as the CPU init_robustness.
    if (cfg.robustness_raw_resolution_active() && !cfg.robustness_gcam_enabled) {
        int mh = 0, mw = 0, vh = 0, vw = 0;
        // GCam's SampleBicubic is a cubic B-spline, so force B-spline (not
        // Catmull-Rom) for the gcam stats upscale.
        const bool gcam_bicubic = cfg.robustness_bicubic_guide || cfg.robustness_gcam_enabled;
        if (!rob_dogson(b_means, b_means_hires, gh, gw, nch, /*is_ref=*/true,
                        nullptr, 0, mh, mw, cmd, false, /*use_affine=*/false,
                        /*use_dense=*/false, gcam_bicubic,
                        /*catmull=*/false) ||
            !rob_dogson(b_vars, b_vars_hires, gh, gw, nch, /*is_ref=*/true,
                       nullptr, 0, vh, vw, cmd, false, /*use_affine=*/false,
                       /*use_dense=*/false, gcam_bicubic,
                       /*catmull=*/false) ||
            mh != vh || mw != vw) {
            return RefStats();
        }
        hires_h = mh;
        hires_w = mw;
    }

    // No CPU readback follows. Commit without waiting; subsequent work on the
    // same queue observes these pinned buffers after this command completes.
    [cmd commit];
    g_rob_ref_cmd = cmd;

    g_rob_ref_hf = b_ref_hf_loss;
    g_rob_ref_hf_bytes = b_ref_hf_loss
        ? (size_t)gh * (size_t)gw * sizeof(float)
        : 0;

    // Pin guide-grid local stats for all comparison frames (460-main robustness).
    g_rob_ref_m = b_means;
    g_rob_ref_v = b_vars;
    g_rob_ref_h = gh;
    g_rob_ref_w = gw;
    g_rob_ref_c = nch;
    g_rob_ref_bytes = (size_t)gh * (size_t)gw * (size_t)nch * sizeof(float);
    g_rob_ref_m_hires = b_means_hires;
    g_rob_ref_v_hires = b_vars_hires;
    g_rob_ref_hires_h = hires_h;
    g_rob_ref_hires_w = hires_w;

    RefStats st;
    // Keep only dimensions on the CPU. The actual reference means/vars/HF loss
    // stay resident in pinned Metal buffers above; copying them back here is an
    // avoidable readback and peak-RAM spike on full-res bursts.
    st.means.h = gh;
    st.means.w = gw;
    st.means.c = nch;
    st.stds.h = gh;
    st.stds.w = gw;
    st.stds.c = nch;
    return st;
}

// Read the ACTIVE frame's resident raw plane back to a host Image (inverse of
// metal_frame_put_raw). Needed by the GCam SABRE path, whose sqrt guide is built
// on the host: on the capture path the Bayer frame is decoded straight into the
// GPU slot and the host Image is a header-only shell. Returns false (leaving out
// untouched) when residency is off or the slot has no raw.
bool metal_fetch_host_raw(Image& out) {
    if (!metal_gpu_init()) return false;
    const int slot = bf_active();
    if (slot < 0) return false;
    id<MTLBuffer> rb = bf_raw_buffer(slot);
    if (!rb) return false;
    const int h = g_bf.raw_h, w = g_bf.raw_w;
    if (h <= 0 || w <= 0) return false;
    const size_t need = (size_t)h * (size_t)w;
    if ([rb length] < (bf_raw_off(slot) + need) * sizeof(float)) return false;
    // The resident raw is written without a wait by the decode; ensure it landed.
    if (!metal_merge_wait_inflight()) return false;
    out = Image(h, w, 1);
    memcpy(out.data.data(),
           (const uint8_t*)[rb contents] + bf_raw_off(slot) * sizeof(float),
           need * sizeof(float));
    return true;
}

bool metal_fetch_host_ref_stats(RefStats& ref_stats) {
    if (!g_rob_ref_m || !g_rob_ref_v) return false;
    if (g_rob_ref_h <= 0 || g_rob_ref_w <= 0 || g_rob_ref_c <= 0) return false;
    const size_t bytes = (size_t)g_rob_ref_h * (size_t)g_rob_ref_w *
                         (size_t)g_rob_ref_c * sizeof(float);
    if (g_rob_ref_bytes != bytes) return false;
    // The stats are produced by a command buffer that was committed without a
    // wait, so make sure it has landed before reading the contents.
    if (!metal_merge_wait_inflight()) return false;
    if (g_rob_ref_cmd) {
        [g_rob_ref_cmd waitUntilCompleted];
        if (g_rob_ref_cmd.status != MTLCommandBufferStatusCompleted) return false;
    }
    Image m(g_rob_ref_h, g_rob_ref_w, g_rob_ref_c);
    Image v(g_rob_ref_h, g_rob_ref_w, g_rob_ref_c);
    memcpy(m.data.data(), [g_rob_ref_m contents], bytes);
    memcpy(v.data.data(), [g_rob_ref_v contents], bytes);
    ref_stats.means = std::move(m);
    ref_stats.stds = std::move(v);

    // The raw-resolution learned mask reads the Dodgson-upscaled statistics
    // too, and those are GPU-resident for the same reason. Only fetched when
    // they exist -- 2 x 12 MP x 3ch x f32 is ~292 MB, so this is not something
    // to pull across speculatively.
    if (g_rob_ref_m_hires && g_rob_ref_v_hires &&
        g_rob_ref_hires_h > 0 && g_rob_ref_hires_w > 0) {
        const size_t hb = (size_t)g_rob_ref_hires_h * (size_t)g_rob_ref_hires_w *
                          (size_t)g_rob_ref_c * sizeof(float);
        if ([g_rob_ref_m_hires length] >= hb && [g_rob_ref_v_hires length] >= hb) {
            Image mh(g_rob_ref_hires_h, g_rob_ref_hires_w, g_rob_ref_c);
            Image vh(g_rob_ref_hires_h, g_rob_ref_hires_w, g_rob_ref_c);
            memcpy(mh.data.data(), [g_rob_ref_m_hires contents], hb);
            memcpy(vh.data.data(), [g_rob_ref_v_hires contents], hb);
            ref_stats.means_hires = std::move(mh);
            ref_stats.stds_hires = std::move(vh);
        }
    }
    return true;
}

bool metal_fetch_ref_hf_loss(Image& out) {
    if (!g_rob_ref_hf || g_rob_ref_h <= 0 || g_rob_ref_w <= 0) return false;
    const size_t bytes = (size_t)g_rob_ref_h * (size_t)g_rob_ref_w * sizeof(float);
    if (g_rob_ref_hf_bytes != bytes || [g_rob_ref_hf length] < bytes) return false;
    if (!metal_merge_wait_inflight()) return false;
    // The map is written by the reference-statistics command, committed without a wait.
    if (g_rob_ref_cmd) {
        [g_rob_ref_cmd waitUntilCompleted];
        if (g_rob_ref_cmd.status != MTLCommandBufferStatusCompleted) return false;
    }
    Image m(g_rob_ref_h, g_rob_ref_w, 1);
    memcpy(m.data.data(), [g_rob_ref_hf contents], bytes);
    out = std::move(m);
    return true;
}

void metal_release_host_ref_stats(RefStats& ref_stats) {
    // Keep h/w/c for dimension checks; drop ~2× full-res 3ch float host copies.
    const int mh = ref_stats.means.h, mw = ref_stats.means.w, mc = ref_stats.means.c;
    const int sh = ref_stats.stds.h, sw = ref_stats.stds.w, sc = ref_stats.stds.c;
    ref_stats.means = Image();
    ref_stats.stds = Image();
    ref_stats.means.h = mh;
    ref_stats.means.w = mw;
    ref_stats.means.c = mc;
    ref_stats.stds.h = sh;
    ref_stats.stds.w = sw;
    ref_stats.stds.c = sc;
}

// Algorithm 6, read literally: d^2/sigma^2/R at RAW resolution, reached by
// Dodgson-quadratic upscaling the guide-resolution local stats (comp warped
// by the flow in the same pass) rather than computing everything directly
// at guide resolution the way compute_robustness_metal_impl below does. See
// Config::robustness_raw_resolution_enabled and the mirrored, more heavily
// commented CPU implementation, compute_robustness_raw_res in
// robustness.cpp. Supports hf_reject and edge_reject (mirroring the CPU raw
// path); still no aperture_limited/tile_residual_high, so
// compute_robustness_metal_impl only calls this when flow_reject_1d_enabled
// is off.
static Image compute_robustness_metal_raw_res_impl(const Image& comp_raw,
                                                    const FlowField& flow, int tile_size,
                                                    const Config& cfg, Image* s_select_out) {
    if (g_rob_ref_m_hires == nil || g_rob_ref_v_hires == nil ||
        g_rob_ref_hires_h <= 0 || g_rob_ref_hires_w <= 0)
        return Image();
    auto& c = ctx();

    std::vector<uint32_t> motion_irregular;
    // HF-artifact rejection reads the per-tile irregular-motion flags (r_Mt
    // test). Populate them only when the feature is on; otherwise the kernel's
    // hf branch is disabled and the buffer stays an inert zero field.
    std::vector<f32> S = rob_compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2,
                                       cfg.hf_artifact_removal_enabled ? &motion_irregular
                                                                       : nullptr);
    if (!cfg.hf_artifact_removal_enabled)
        motion_irregular.assign(S.size(), 0u);

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return Image();

    const int bf_slot_rr = bf_active();
    id<MTLBuffer> resident_raw_rr = (bf_slot_rr >= 0) ? bf_raw_buffer(bf_slot_rr) : nil;
    id<MTLBuffer> b_guide = nil, b_gmeans = nil, b_gvars = nil;
    int gh = 0, gw = 0, nch = 0;
    if (!rob_run_guide_stats(comp_raw, cfg, b_guide, b_gmeans, b_gvars, gh, gw, nch, cmd,
                             resident_raw_rr,
                             resident_raw_rr ? bf_raw_off(bf_slot_rr) : 0,
                             /*pooled*/resident_raw_rr != nil))
        return Image();
    if (gh != g_rob_ref_h || gw != g_rob_ref_w || nch != g_rob_ref_c)
        return Image();

    // GCam's SampleBicubic is a cubic B-spline, so force B-spline (not Catmull-Rom)
    // for the gcam comp-stats warp.
    const bool gcam_bicubic = cfg.robustness_bicubic_guide || cfg.robustness_gcam_enabled;
    id<MTLBuffer> b_comp_means_hires = nil;
    int ch_h = 0, ch_w = 0;
    if (!rob_dogson(b_gmeans, b_comp_means_hires, gh, gw, nch, /*is_ref=*/false,
                    &flow, tile_size, ch_h, ch_w, cmd,
                    cfg.gcam_flow_bilinear_active(), /*use_affine=*/cfg.affine_flow_enabled,
                    /*use_dense=*/cfg.dense_flow_enabled,
                    /*bicubic=*/gcam_bicubic,
                    /*catmull=*/false))
        return Image();
    if (ch_h != g_rob_ref_hires_h || ch_w != g_rob_ref_hires_w)
        return Image();

    // GCam-form robustness needs the comparison frame's local variance too, for
    // std_dev = max(min(std_ref, std_comp), min_std). Warp it the same way as
    // comp_means (opt-in RAM: one extra hires buffer). Inert dummy otherwise.
    id<MTLBuffer> b_comp_vars_hires = b_comp_means_hires;
    if (cfg.robustness_gcam_enabled) {
        int cvh = 0, cvw = 0;
        if (!rob_dogson(b_gvars, b_comp_vars_hires, gh, gw, nch, /*is_ref=*/false,
                        &flow, tile_size, cvh, cvw, cmd,
                        cfg.gcam_flow_bilinear_active(), /*use_affine=*/cfg.affine_flow_enabled,
                        /*use_dense=*/cfg.dense_flow_enabled,
                        /*bicubic=*/gcam_bicubic,
                        /*catmull=*/false))
            return Image();
    }

    const int curve_nch = std::max(1, std::min(3, nch));
    bool curves_stale = !g_rob_std_curve || !g_rob_diff_curve ||
        g_rob_curve_pixel4a != false ||
        g_rob_curve_pixel4a_iso != 0 ||
        g_rob_curve_perceptual != cfg.robustness_perceptual_sqrt;
    for (int ch = 0; ch < curve_nch && !curves_stale; ++ch) {
        const f32 a = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
        const f32 b = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
        if (g_rob_curve_alpha[ch] != a || g_rob_curve_beta[ch] != b) curves_stale = true;
    }
    if (curves_stale) {
        std::vector<f32> std_all, diff_all;
        size_t n = 0;
        for (int ch = 0; ch < curve_nch; ++ch) {
            std::vector<f32> std_curve, diff_curve;
            if (cfg.robustness_perceptual_sqrt) {
                // VST sqrt-space noise (same analytic term as the CPU path),
                // shaped into the curve the sqrt_index kernel will read.
                const f32 a = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
                const f32 b = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
                rob_build_vst_curve(a, b, 1001u, std_curve);
                diff_curve = std_curve;  // one VST noise for both floor and shrink
            } else if (curve_nch == 3)
                fetch_noise_curves_channel(cfg, ch, std_curve, diff_curve);
            else
                fetch_noise_curves(cfg, std_curve, diff_curve);
            if (std_curve.empty() || diff_curve.empty()) return Image();
            if (ch == 0) {
                n = std_curve.size();
                std_all.resize(n * (size_t)curve_nch);
                diff_all.resize(n * (size_t)curve_nch);
            } else if (std_curve.size() != n || diff_curve.size() != n) {
                return Image();
            }
            std::copy(std_curve.begin(), std_curve.end(), std_all.begin() + (size_t)ch * n);
            std::copy(diff_curve.begin(), diff_curve.end(), diff_all.begin() + (size_t)ch * n);
            g_rob_curve_alpha[ch] = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
            g_rob_curve_beta[ch] = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
        }
        g_rob_std_curve = buf(std_all.data(), std_all.size() * sizeof(float));
        g_rob_diff_curve = buf(diff_all.data(), diff_all.size() * sizeof(float));
        g_rob_curve_n = n;
        g_rob_curve_pixel4a = false;
        g_rob_curve_pixel4a_iso = 0;
        g_rob_curve_perceptual = cfg.robustness_perceptual_sqrt;
    }
    if (g_rob_curve_n == 0) return Image();

    // ISA per-channel R (Config::robustness_per_channel): a mask per guide channel.
    const uint32_t rob_nch = (cfg.robustness_per_channel && nch == 3) ? (uint32_t)nch : 1u;
    const size_t mask_b = (size_t)ch_h * (size_t)ch_w * sizeof(float);      // 1-ch (s_select)
    const size_t mask_b_r = mask_b * (size_t)rob_nch;                        // per-channel R
    id<MTLBuffer> b_S = buf(S.data(), S.size() * sizeof(float));
    id<MTLBuffer> b_R = buf(nullptr, mask_b_r);
    id<MTLBuffer> b_out = buf(nullptr, mask_b_r);
    const bool want_s_select = (s_select_out != nullptr);
    id<MTLBuffer> b_s_select = buf(nullptr, want_s_select ? mask_b : sizeof(float));
    const size_t n_tiles = (size_t)std::max(0, flow.ny) * (size_t)std::max(0, flow.nx);
    const bool amb_on = cfg.flow_reject_ambiguous_enabled &&
                        flow.match_ambiguous.size() == n_tiles;
    id<MTLBuffer> b_match_amb = amb_on
        ? buf(flow.match_ambiguous.data(), flow.match_ambiguous.size() * sizeof(uint32_t))
        : buf(nullptr, sizeof(uint32_t));
    // The kernel signature reserves slots for chain-consistency and
    // motion-magnitude reject inputs (features not present in this build);
    // bind inert dummies and leave their enables at 0 so the branches never
    // fire.
    id<MTLBuffer> b_chain = buf(nullptr, sizeof(uint32_t));
    id<MTLBuffer> b_magnitude = buf(nullptr, sizeof(uint32_t));
    id<MTLBuffer> b_motion = buf(motion_irregular.data(),
                                 motion_irregular.size() * sizeof(uint32_t));
    // Guide-resolution variance-loss map, prepared once per burst by
    // init_robustness alongside the guide-grid ref stats; the kernel reads
    // it at gid/2. Inert dummy when hf rejection is off.
    id<MTLBuffer> b_ref_hf = b_motion;
    if (cfg.hf_artifact_removal_enabled) {
        const size_t hf_b = (size_t)gh * (size_t)gw * sizeof(float);
        if (!g_rob_ref_hf || g_rob_ref_hf_bytes != hf_b) return Image();
        b_ref_hf = g_rob_ref_hf;
    }
    if (!b_S || !b_R || !b_out || !b_s_select || !b_match_amb || !b_chain ||
        !b_magnitude || !b_motion || !b_ref_hf)
        return Image();

    RobMaskRawParamsCPU mp{};
    mp.tile_off_x = flow.tile_off_x;   // the frame's flow-grid offset
    mp.tile_off_y = flow.tile_off_y;
    mp.h = (uint32_t)ch_h;
    mp.w = (uint32_t)ch_w;
    mp.nch = (uint32_t)nch;
    mp.tile_size = (uint32_t)tile_size;
    mp.flow_ny = (uint32_t)flow.ny;
    mp.flow_nx = (uint32_t)flow.nx;
    mp.curve_n = (uint32_t)g_rob_curve_n;
    mp.r_t = cfg.r_t;
    mp.r_s1 = cfg.r_s1;
    mp.save_s_select = want_s_select ? 1u : 0u;
    mp.ambiguous_enabled = amb_on ? 1u : 0u;
    mp.chain_reject_enabled = 0u;
    mp.r_s_chain = 0.f;
    mp.motion_magnitude_veto_enabled = 0u;
    mp.hf_enabled = cfg.hf_artifact_removal_enabled ? 1u : 0u;
    mp.hf_variance_loss_threshold = cfg.hf_variance_loss_threshold;
    mp.hf_h = (uint32_t)gh;
    mp.hf_w = (uint32_t)gw;
    // alpha/beta stay for the noise model (debug-gated accessors).
    mp.alpha = cfg.noise_alpha_robustness();
    mp.beta = cfg.noise_beta_robustness();
    mp.sqrt_index = (cfg.robustness_guide_sqrt_active() ||
                     cfg.robustness_perceptual_sqrt) ? 1u : 0u; // 1.4 parity / VST
    mp.per_pixel_s = false ? 1u : 0u; // Wronski per-pixel M
    mp.edge_misalign_enabled = cfg.edge_misalign_enabled ? 1u : 0u;
    mp.edge_misalign_radius = (uint32_t)std::max(1, std::min(cfg.edge_misalign_radius, 4));
    mp.edge_misalign_edge_snr = cfg.edge_misalign_edge_snr;
    mp.edge_misalign_shift_z = cfg.edge_misalign_shift_z;
    mp.edge_misalign_ghost_z = cfg.edge_misalign_ghost_z;
    mp.edge_misalign_min_conf = cfg.edge_misalign_min_conf;
    mp.per_channel = (rob_nch > 1u) ? 1u : 0u;
    mp.geom_reject_enabled = cfg.motion_geom_reject_enabled ? 1u : 0u;
    mp.geom_reject_threshold = cfg.motion_geom_reject_threshold;
    mp.geom_relative = cfg.motion_geom_relative ? 1u : 0u;
    mp.geom_noise_floor_mult = cfg.motion_geom_noise_floor_mult;
    mp.geom_reject_threshold_relative = cfg.motion_geom_reject_threshold_relative;
    const bool raw_geom_affine = cfg.affine_flow_enabled && flow.has_affine();
    mp.affine_flow = raw_geom_affine ? 1u : 0u;
    // GCam-form robustness: live on device via this (raw-res) path.
    mp.gcam_enabled = cfg.robustness_gcam_enabled ? 1u : 0u;
    mp.gcam_boost = cfg.gcam_boost;
    mp.gcam_tex_gate = cfg.gcam_tex_gate;
    mp.gcam_irr_gate = cfg.gcam_irr_gate;
    mp.gcam_mult = cfg.gcam_mult;
    mp.gcam_thresh = cfg.gcam_thresh;
    mp.gcam_green_k = cfg.gcam_green_k;
    // Per-channel noise variance (noise_var_rgb): robustness-scaled, green halved
    // in-kernel. Twin of guide_noise_var() in robustness.cpp.
    mp.gcam_na = cfg.noise_alpha_robustness();
    mp.gcam_nb = cfg.noise_beta_robustness();
    mp.gcam_fvs = cfg.gcam_filter_var_scale;
    // Flow (+ optional Jacobian) for the geometry test. Bound unconditionally
    // (the kernel declares them); inert single-element dummies when off.
    id<MTLBuffer> b_geom_flow = !flow.flow.empty()
        ? buf(flow.flow.data(), flow.flow.size() * sizeof(float))
        : buf(nullptr, sizeof(float) * 2);
    id<MTLBuffer> b_geom_affine = raw_geom_affine
        ? buf(flow.affine_jac.data(), flow.affine_jac.size() * sizeof(float))
        : b_geom_flow;
    if (!b_geom_flow || !b_geom_affine) return Image();

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return Image();
    [enc setBuffer:b_R offset:0 atIndex:0];
    [enc setBuffer:b_comp_means_hires offset:0 atIndex:1];
    [enc setBuffer:g_rob_ref_m_hires offset:0 atIndex:2];
    [enc setBuffer:g_rob_ref_v_hires offset:0 atIndex:3];
    [enc setBuffer:g_rob_std_curve offset:0 atIndex:4];
    [enc setBuffer:g_rob_diff_curve offset:0 atIndex:5];
    [enc setBuffer:b_S offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc setBuffer:b_s_select offset:0 atIndex:8];
    [enc setBuffer:b_match_amb offset:0 atIndex:9];
    [enc setBuffer:b_chain offset:0 atIndex:10];
    [enc setBuffer:b_magnitude offset:0 atIndex:11];
    [enc setBuffer:b_motion offset:0 atIndex:12];
    [enc setBuffer:b_ref_hf offset:0 atIndex:13];
    [enc setBuffer:b_geom_flow offset:0 atIndex:14];
    [enc setBuffer:b_geom_affine offset:0 atIndex:15];
    [enc setBuffer:b_comp_vars_hires offset:0 atIndex:16];  // GCam std_comp (inert dummy if off)
    dispatch2(enc, c.pipe("rob_make_mask_raw"), mp.w, mp.h);
    [enc endEncoding];

    // Eq. 9 runs on the CPU after readback (robustness_local_min_on_guide:
    // 2x2 min-reduce to the guide lattice, 5x5 min there = Wronski's
    // 10x10-raw footprint on Wronski's own grid, nearest-upsample back).
    // Kept off the GPU so the stage is one shared implementation with the
    // CPU path -- no new shader, bit-identical results.
    (void)b_out;
    prof_tag_gpu(cmd, "robustness:raw-res");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return Image();

    Image R_pre(ch_h, ch_w, (int)rob_nch);
    memcpy(R_pre.data.data(), [b_R contents], mask_b_r);
    // Eq.9 on the guide lattice. GCam uses its dilate GROW (weighted 5x5 sum of
    // (1-R)/3, re-inverted), blended by gcam_dilate_soft; non-GCam keeps the hard
    // nearest 5x5 min. (robustness_guide_res_bilinear does not reach this raw-res
    // path -- it routes to the guide-res mask, upsampled by the merge's bilinear
    // fetch.) Both defined in robustness.cpp.
    Image robustness_local_min_on_guide_grow(const Image& R, float soft);
    Image r;
    if (cfg.robustness_gcam_enabled)
        r = robustness_local_min_on_guide_grow(R_pre, cfg.gcam_dilate_soft);
    else
        r = robustness_local_min_on_guide(R_pre);   // channel-aware 5x5 min
    // Learned refinement of the finished mask (Config::robust_nn_enabled). The
    // comparison guide is still in b_guide; R stays analytic if it declines.
    // v15 (Config::robust_nn_v15_enabled) when it can run, else v14.
    if (rob_nch == 1u &&
        !rnn15_refine_raw_res(r, b_guide, gh, gw, nch, flow, tile_size, cfg, b_geom_flow, b_geom_affine,
                              raw_geom_affine))
        rnn_refine_raw_res(r, b_guide, gh, gw, nch, flow, tile_size, cfg, b_geom_flow, b_geom_affine,
                           raw_geom_affine);
    if (want_s_select) {
        *s_select_out = Image(ch_h, ch_w, 1);
        memcpy(s_select_out->data.data(), [b_s_select contents], mask_b);
    }
    return r;
}

// GCam SABRE operator on the GPU (Config::gcam_sabre_gpu). Self-contained: builds
// the 4-channel sqrt guides on the host (the verified compute_gcam_guide), runs the
// §5 ComputeFrameWeight as the rob_gcam_sabre kernel, reads back the pre-dilation
// keep mask, and applies the §7 dilation on the CPU (robustness_gcam_dilate). It
// deliberately avoids the resident-buffer / sticky-cache machinery of the other
// robustness paths: it returns a guide-resolution HOST mask the merge consumes
// exactly like the CPU operator's. Empty return -> caller falls back to the CPU
// operator. The kernel is looked up lazily (not in the required pipeline list), so
// if it is somehow absent Metal stays up for everything else and gcam uses the CPU.
// Host twin of GcamGuideParams (HHSRKernels.metal).
struct GcamGuideParamsCPU {
    uint32_t gh, gw, raw_w, use_mc;
    uint32_t cfa00, cfa01, cfa10, cfa11;
    float green_factor, clip_point, na, nb;
    float _p0, _p1, _p2, _p3;
};
static_assert(sizeof(GcamGuideParamsCPU) == 64, "GcamGuideParamsCPU layout");

// The 4-channel GCam guide of a Bayer raw, prefiltered (= compute_gcam_guide(raw, cfg,
// true)), built on the GPU by rob_gcam_guide + rob_gcam_prefilter: line-for-line twins of
// the host code, same order of operations and precise::sqrt (fast-math may differ in the
// last bit). Returns the (raw.h/2) x (raw.w/2) x 4 float buffer, or nil (kernels absent,
// not Bayer, no host pixels, GPU error) so the caller builds the guide on the host.
static id<MTLBuffer> gcam_guide_build_gpu(const Image& raw, const Config& cfg, const char* tag) {
    if (!cfg.bayer_mode || raw.h < 2 || raw.w < 2 ||
        raw.data.size() < (size_t)raw.h * (size_t)raw.w)
        return nil;
    auto& c = ctx();
    id<MTLComputePipelineState> gpipe = c.pipe("rob_gcam_guide");
    id<MTLComputePipelineState> fpipe = c.pipe("rob_gcam_prefilter");
    if (!gpipe || !fpipe) return nil;
    const int gh = raw.h / 2, gw = raw.w / 2;
    id<MTLBuffer> b_out = nil;
    bool gok = false;
    @autoreleasepool {
        const size_t gbytes = (size_t)gh * (size_t)gw * 4u * sizeof(float);
        id<MTLBuffer> b_raw = buf(raw.data.data(), (size_t)raw.h * (size_t)raw.w * sizeof(float));
        id<MTLBuffer> b_g0 = buf(nullptr, gbytes);
        b_out = buf(nullptr, gbytes);
        const GcamNoiseLut glut = cfg.gcam_sabre_noise_model ? build_gcam_noise_lut(cfg)
                                                             : GcamNoiseLut{};
        id<MTLBuffer> b_glut = buf(glut.v, sizeof(glut.v));
        GcamGuideParamsCPU gp{};
        gp.gh = (uint32_t)gh; gp.gw = (uint32_t)gw;
        gp.raw_w = (uint32_t)raw.w;
        gp.use_mc = cfg.gcam_sabre_noise_model ? 1u : 0u;
        gp.cfa00 = cfg.cfa.p[0][0]; gp.cfa01 = cfg.cfa.p[0][1];
        gp.cfa10 = cfg.cfa.p[1][0]; gp.cfa11 = cfg.cfa.p[1][1];
        gp.green_factor = cfg.gcam_sabre_green_factor;
        gp.clip_point = cfg.gcam_sabre_clip_point;
        gp.na = cfg.noise_alpha_robustness();
        gp.nb = cfg.noise_beta_robustness();
        const uint32_t dims[2] = {(uint32_t)gw, (uint32_t)gh};
        id<MTLCommandBuffer> gcmd = (b_raw && b_g0 && b_out && b_glut) ? [c.queue commandBuffer] : nil;
        if (gcmd) {
            id<MTLComputeCommandEncoder> e1 = [gcmd computeCommandEncoder];
            if (e1) {
                [e1 setBuffer:b_g0 offset:0 atIndex:0];
                [e1 setBuffer:b_raw offset:0 atIndex:1];
                [e1 setBuffer:b_glut offset:0 atIndex:2];
                [e1 setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch2(e1, gpipe, (NSUInteger)gw, (NSUInteger)gh);
                [e1 endEncoding];
            }
            id<MTLComputeCommandEncoder> e2 = e1 ? [gcmd computeCommandEncoder] : nil;
            if (e2) {
                [e2 setBuffer:b_out offset:0 atIndex:0];
                [e2 setBuffer:b_g0 offset:0 atIndex:1];
                [e2 setBytes:dims length:sizeof(dims) atIndex:2];
                dispatch2(e2, fpipe, (NSUInteger)gw, (NSUInteger)gh);
                [e2 endEncoding];
                prof_tag_gpu(gcmd, tag);
                [gcmd commit];
                [gcmd waitUntilCompleted];
                gok = gcmd.status == MTLCommandBufferStatusCompleted;
            }
        }
    }
    return gok ? b_out : nil;
}

Image compute_gcam_guide_metal(const Image& raw, const Config& cfg) {
  @autoreleasepool {
    if (!metal_gpu_init()) return Image();
    id<MTLBuffer> b = gcam_guide_build_gpu(raw, cfg, "robustness:gcam-guide(ref)");
    if (!b) return Image();
    Image g(raw.h / 2, raw.w / 2, 4);
    memcpy(g.data.data(), [b contents], g.data.size() * sizeof(float));
    return g;
  }
}

Image compute_robustness_gcam_sabre_metal(const Image& comp_raw, const RefStats& ref_stats,
                                          const FlowField& flow, int tile_size,
                                          const Config& cfg, Image* s_select_out) {
  @autoreleasepool {
    if (!metal_gpu_init() || comp_raw.w <= 0 || tile_size <= 0) return Image();
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty()) return Image();
    const Image& refg = ref_stats.gcam_guide;
    if (refg.h <= 0 || refg.w <= 0 || refg.c < 4) return Image();
    auto& c = ctx();
    id<MTLComputePipelineState> pipe = c.pipe("rob_gcam_sabre");
    if (!pipe) return Image();                 // kernel absent -> CPU fallback
    // gcam_sabre_raw_res: evaluate on the input-frame (raw) grid, Dodgson-upsampling the
    // guide stats (ref unwarped, comp warped), compg prefiltered to match ref. Twin of
    // the CPU compute_robustness_gcam_sabre.
    // merge_res wins over raw_res (mutually exclusive). resample (Dodgson, prefilter
    // both, hard 5x5) covers both the raw-grid and the 48MP merge-grid targets.
    const bool merge_res = cfg.gcam_sabre_merge_res;
    const bool raw_res = cfg.gcam_sabre_raw_res && !merge_res;
    const bool resample = raw_res || merge_res;
    // Prefilter BOTH guides identically (see compute_robustness_gcam_sabre): the ref
    // guide is always prefiltered, so prefilter the comp too, or identical frames
    // self-reject in guide-res. Was `resample` (asymmetric on the guide-res path).
    // The comparison guide is only needed until it is copied into its GPU buffer: build
    // it in a scope so its ~48 MB host copy is freed before the mask / dilate buffers
    // and the mask readback are allocated (lower per-frame peak, identical result).
    id<MTLBuffer> b_compg = nil;
    // Config::gcam_sabre_gpu_guide: build the comparison guide ON THE GPU
    // (rob_gcam_guide + rob_gcam_prefilter, line-for-line twins of compute_gcam_guide /
    // gcam_prefilter_ref) straight into the buffer the operator reads -- instead of
    // ~100+ ms of host work per frame plus the guide upload. Same order of operations
    // and precise::sqrt; Metal fast-math may still differ from the CPU in the last bit
    // (~1e-7 relative). Falls back to the host guide below if a kernel is unavailable.
    if (cfg.gcam_sabre_gpu_guide && cfg.bayer_mode &&
        comp_raw.h / 2 == refg.h && comp_raw.w / 2 == refg.w)
        b_compg = gcam_guide_build_gpu(comp_raw, cfg, "robustness:gcam-guide");
    if (!b_compg) {
        const Image compg = compute_gcam_guide(comp_raw, cfg, /*prefilter_ref=*/true);
        if (compg.h != refg.h || compg.w != refg.w || compg.c < 4) return Image();
        b_compg = buf(compg.data.data(), compg.data.size() * sizeof(float));
        if (!b_compg) return Image();
    }
    const int gh = refg.h, gw = refg.w;
    const int oh = (int)std::llround((double)comp_raw.h * (double)cfg.scale);
    const int ow = (int)std::llround((double)comp_raw.w * (double)cfg.scale);
    // target grid: merge-output (48MP) > raw > guide. merge_res computes R per output
    // pixel; the caller quantises the returned fp32 mask to 8-bit (Mask8, ~48MB/frame)
    // so the 48MP fp32 mask is transient (one frame) rather than cached for all frames.
    const int th = merge_res ? oh : (raw_res ? comp_raw.h : gh);
    const int tw = merge_res ? ow : (raw_res ? comp_raw.w : gw);
    const std::vector<f32> irr = compute_flow_irregularity(flow);  // §4.2 (raw px)
    if ((int)irr.size() != flow.ny * flow.nx) return Image();

    id<MTLBuffer> b_refg  = buf(refg.data.data(),  refg.data.size()  * sizeof(float));
    id<MTLBuffer> b_flow  = buf(flow.flow.data(),  flow.flow.size()  * sizeof(float));
    id<MTLBuffer> b_irr   = buf(irr.data(),        irr.size()        * sizeof(float));
    const size_t mask_b = (size_t)th * (size_t)tw * sizeof(float);   // target grid
    id<MTLBuffer> b_R    = buf(nullptr, mask_b);
    // §3 Monte-Carlo noise LUT (host-built, fixed seed -> matches the CPU operator
    // and the guides). Uploaded for the kernel's operator-noise term; a 1-float
    // dummy when the model is off (the kernel never reads it then).
    const bool noise_model = cfg.gcam_sabre_noise_model;
    GcamNoiseLut nlut = noise_model ? build_gcam_noise_lut(cfg) : GcamNoiseLut{};
    id<MTLBuffer> b_lut = noise_model ? buf(nlut.v, sizeof(nlut.v)) : buf(nullptr, sizeof(float));
    // SABRE Unblocker per tile (host; the comparison raw is on the host here).
    const std::vector<f32> unb = cfg.gcam_unblocker_enabled
        ? gcam_unblocker_map(comp_raw, flow, tile_size, cfg) : std::vector<f32>();
    const bool use_unb = unb.size() == (size_t)flow.ny * flow.nx && !unb.empty();
    id<MTLBuffer> b_unb = use_unb ? buf(unb.data(), unb.size() * sizeof(float)) : buf(nullptr, sizeof(float));
    if (!b_refg || !b_compg || !b_flow || !b_irr || !b_R || !b_lut || !b_unb) return Image();

    GcamSabreParamsCPU mp{};
    mp.tile_off_x = flow.tile_off_x;   // the frame's flow-grid offset
    mp.tile_off_y = flow.tile_off_y;
    mp.h = (uint32_t)gh; mp.w = (uint32_t)gw;
    mp.tile_size = (uint32_t)tile_size;
    mp.flow_ny = (uint32_t)flow.ny; mp.flow_nx = (uint32_t)flow.nx;
    mp.use_homography = flow.has_global_h ? 1u : 0u;
    for (int i = 0; i < 9; ++i) mp.hmat[i] = flow.global_h[i];
    // GCam sampler variant on EVERY path: off = SampleBicubicAbsolute + bicubic k;
    // on (REJECTION_ONLY) = SampleBiquadraticAbsolute + biquadratic k.
    const bool rej_only = cfg.gcam_sabre_rejection_only;
    mp.k_rgb   = rej_only ? cfg.gcam_sabre_k_rgb_biquad   : cfg.gcam_sabre_k_rgb;
    mp.k_green = rej_only ? cfg.gcam_sabre_k_green_biquad : cfg.gcam_sabre_k_green;
    mp.rob_noise = cfg.gcam_sabre_rob_noise;
    mp.mult_rgb = cfg.gcam_sabre_mult_rgb; mp.mult_green = cfg.gcam_sabre_mult_green;
    mp.boost = cfg.gcam_sabre_boost; mp.boost_var_mult = cfg.gcam_sabre_boost_var_mult;
    // Scale by OUR raw tile size x GCam's tiles-across (4128/16 = 258), NOT the frame
    // width, so the ×6 boost arms at GCam's flow gradient regardless of grid density
    // (half-tile/dense) or sensor resolution. Twin of compute_robustness_gcam_sabre.
    mp.motion_thresh = cfg.gcam_sabre_motion_thresh * (float)std::max(1, tile_size) * (4128.f / 16.f);
    mp.na = cfg.noise_alpha_robustness(); mp.nb = cfg.noise_beta_robustness();
    mp.noise_model = noise_model ? 1u : 0u;
    mp.out_h = (uint32_t)th; mp.out_w = (uint32_t)tw;
    mp.raw_res = resample ? 1u : 0u;   // "resample" flag: raw OR merge grid (Dodgson)
    mp.flow_bilinear = cfg.gcam_flow_bilinear_active() ? 1u : 0u;
    mp.rejection_only = rej_only ? 1u : 0u;
    mp.unblocker = use_unb ? 1u : 0u;

    // Each GPU pass runs in its own autorelease pool: a command buffer keeps every
    // buffer it referenced alive until IT is released, which without the inner pool
    // is the end of this function -- so the reference guide, the comparison guide, the
    // mask, the dilate output and the host readback (~48 MB each at 12MP) all
    // coexisted. Draining the pool right after the pass, then dropping the inputs,
    // frees them before the next allocation. Same kernels, same data, same result.
    bool op_ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (enc) {
            [enc setBuffer:b_R     offset:0 atIndex:0];
            [enc setBuffer:b_refg  offset:0 atIndex:1];
            [enc setBuffer:b_compg offset:0 atIndex:2];
            [enc setBuffer:b_flow  offset:0 atIndex:3];
            [enc setBuffer:b_irr   offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBuffer:b_lut   offset:0 atIndex:6];
            [enc setBuffer:b_unb   offset:0 atIndex:7];
            dispatch2(enc, pipe, (NSUInteger)tw, (NSUInteger)th);
            [enc endEncoding];
            prof_tag_gpu(cmd, "robustness:gcam-sabre");
            [cmd commit];
            [cmd waitUntilCompleted];
            op_ok = cmd.status == MTLCommandBufferStatusCompleted;
        }
    }
    // The operator's inputs are no longer needed (the two guides alone are ~96 MB).
    b_refg = nil; b_compg = nil; b_flow = nil; b_irr = nil; b_lut = nil; b_unb = nil;
    if (!op_ok) return Image();

    // §7 refinement = GCam soft reject-grow (DilateMask). Guide-res: run it on the GPU
    // (rob_gcam_dilate reads the GPU R buffer -- no R readback, no host dilate), CPU
    // fallback. Raw-res (soft dilate, 2x downsample off) and the opt-in extra n x n min
    // run on the host below.
    const int min_win = std::max(1, cfg.gcam_sabre_min_window);  // n x n window (default 5)
    Image dil;
    id<MTLComputePipelineState> dpipe = c.pipe("rob_gcam_dilate");
    // Run the soft §7 dilate on the GPU for BOTH guide-res and raw/merge-res (resample):
    // rob_gcam_dilate operates on b_R at its own dims, so it works at raw res too. The 2x
    // guide->quarter downsample is forced OFF on the resample path (already finer than the
    // guide), matching the host twin. The opt-in extra n x n min (gcam_sabre_min5x5) runs on
    // the host on the dilated readback, the same order as the host path.
    if (dpipe) {
        id<MTLBuffer> b_dil = buf(nullptr, mask_b);
        if (b_dil) {
            struct RobGcamDilateParamsCPU { uint32_t h, w, dilate_2x, _pad; float deadzone, div, _p1, _p2; };
            RobGcamDilateParamsCPU dp{};
            dp.h = (uint32_t)th; dp.w = (uint32_t)tw;
            dp.dilate_2x = (!resample && cfg.gcam_sabre_dilate_2x) ? 1u : 0u;
            dp.deadzone = cfg.gcam_sabre_dilate_deadzone; dp.div = cfg.gcam_sabre_dilate_div;
            bool dil_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cmd2 = [c.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = cmd2 ? [cmd2 computeCommandEncoder] : nil;
                if (enc2) {
                    [enc2 setBuffer:b_dil offset:0 atIndex:0];
                    [enc2 setBuffer:b_R   offset:0 atIndex:1];
                    [enc2 setBytes:&dp length:sizeof(dp) atIndex:2];
                    dispatch2(enc2, dpipe, (NSUInteger)tw, (NSUInteger)th);
                    [enc2 endEncoding];
                    prof_tag_gpu(cmd2, "robustness:gcam-dilate");
                    [cmd2 commit];
                    [cmd2 waitUntilCompleted];
                    dil_ok = cmd2.status == MTLCommandBufferStatusCompleted;
                }
            }
            if (dil_ok) {
                b_R = nil;   // undilated mask no longer needed: free it before the readback
                dil = Image(th, tw, 1);
                memcpy(dil.data.data(), [b_dil contents], mask_b);
                // Opt-in extra n x n min on top of the GPU dilate (same order as the host path).
                if (cfg.gcam_sabre_min5x5) dil = robustness_gcam_min_window(dil, min_win);
            }
        }
    }
    if (dil.h <= 0 || dil.w <= 0) {
        // GPU dilate not taken (resample / extra-min / kernel absent / error) -> host §7.
        Image R_pre(th, tw, 1);
        memcpy(R_pre.data.data(), [b_R contents], mask_b);
        b_R = nil;   // host copy taken; free the GPU mask before the host dilate allocates
        // §7 = GCam soft DilateMask in both cases (twin of compute_robustness_gcam_sabre).
        // Raw-res: the 2x guide->quarter downsample is forced OFF (already finer than guide).
        if (resample) {
            Config c2 = cfg; c2.gcam_sabre_dilate_2x = false;
            dil = robustness_gcam_dilate(R_pre, c2);
        } else {
            dil = robustness_gcam_dilate(R_pre, cfg);  // §7 (verified CPU helpers)
        }
        if (cfg.gcam_sabre_min5x5) dil = robustness_gcam_min_window(dil, min_win);
    }
    if (s_select_out) {
        *s_select_out = Image(dil.h, dil.w, 1);
        std::fill(s_select_out->data.begin(), s_select_out->data.end(), 1.f);
    }
    return dil;
  }
}

static Image compute_robustness_metal_impl(const Image& comp_raw, const RefStats& ref_stats,
                                           const FlowField& flow, int tile_size, const Config& cfg,
                                           Image* s_select_out, bool* refined_out) {
    if (!metal_gpu_init() || comp_raw.h <= 0 || comp_raw.w <= 0) return Image();
    if (ref_stats.means.h <= 0 || ref_stats.means.w <= 0) return Image();
    auto& c = ctx();

    // Raw-resolution path (Algorithm 6, literally). hf and motion-edge
    // rejection are supported in rob_make_mask_raw (fed from the
    // guide-resolution maps, mirroring compute_robustness_raw_res); only the
    // aperture/tile-residual rejection is not, so that flag alone still
    // falls back to the guide-resolution path below.
    if (cfg.robustness_raw_resolution_active() &&
        !false) {
        // No refine kernel for this path: rob_refine_mask is guide-resolution
        // only, so refined_out stays false and compute_robustness falls back to
        // refining on the CPU (which needs means_hires, and declines if the
        // hires statistics were never built).
        Image raw_res = compute_robustness_metal_raw_res_impl(comp_raw, flow, tile_size,
                                                               cfg, s_select_out);
        if (raw_res.h > 0 && raw_res.w > 0) return raw_res;
        // Falls through to the guide-resolution path below if the hires ref
        // stats weren't ready (e.g. robustness was off when the burst
        // started -- see init_robustness_metal_impl).
    }

    std::vector<uint32_t> motion_irregular;
    // HF-artifact rejection reads the per-tile irregular-motion flags (r_Mt
    // test). Populate them only when the feature is on; otherwise the kernel's
    // hf branch is disabled and the buffer stays an inert zero field.
    std::vector<f32> S = rob_compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2,
                                       cfg.hf_artifact_removal_enabled ? &motion_irregular
                                                                       : nullptr);
    if (!cfg.hf_artifact_removal_enabled)
        motion_irregular.assign(S.size(), 0u);

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return Image();

    // Resident frame: bind its slice instead of uploading the plane again. This
    // was the third upload of the same 48.8MB in one frame's analysis.
    const int bf_slot = bf_active();
    id<MTLBuffer> resident_raw = (bf_slot >= 0) ? bf_raw_buffer(bf_slot) : nil;
    const size_t resident_off = resident_raw ? bf_raw_off(bf_slot) : 0;

    id<MTLBuffer> b_guide = nil, b_gmeans = nil, b_gvars = nil;
    int gh = 0, gw = 0, nch = 0;
    if (!rob_run_guide_stats(comp_raw, cfg, b_guide, b_gmeans, b_gvars, gh, gw, nch, cmd,
                             resident_raw, resident_off, /*pooled*/resident_raw != nil))
        return Image();

    if (gh != ref_stats.means.h || gw != ref_stats.means.w || nch != ref_stats.means.c)
        return Image();

    const size_t ref_b = (size_t)gh * (size_t)gw * (size_t)nch * sizeof(float);
    // ISA per-channel R (Config::robustness_per_channel): a separate mask per
    // guide channel, only meaningful with the 3-channel Bayer guide. Off = 1.
    const uint32_t rob_nch = (cfg.robustness_per_channel && nch == 3) ? (uint32_t)nch : 1u;
    const size_t mask_b = (size_t)gh * (size_t)gw * sizeof(float);          // 1-ch (s_select)
    const size_t mask_b_r = mask_b * (size_t)rob_nch;                        // per-channel R
    id<MTLBuffer> b_ref_m = nil;
    id<MTLBuffer> b_ref_v = nil;
    if (g_rob_ref_m && g_rob_ref_v && g_rob_ref_bytes == ref_b &&
        g_rob_ref_h == gh && g_rob_ref_w == gw && g_rob_ref_c == nch) {
        b_ref_m = g_rob_ref_m;
        b_ref_v = g_rob_ref_v;
    } else if (!ref_stats.means.data.empty() && !ref_stats.stds.data.empty()) {
        b_ref_m = buf(ref_stats.means.data.data(), ref_b);
        b_ref_v = buf(ref_stats.stds.data.data(), ref_b);
    } else {
        return Image();
    }

    // nch guide channels -> nch curves fetched (3 for Bayer, 1 otherwise),
    // each channel scored against its own instead of all sharing the
    // cross-channel-mean curve. Cache key is per-channel alpha/beta so a
    // change in any one channel's WB-derived value rebuilds all of them
    // (curves are concatenated into one buffer, so a partial rebuild isn't
    // meaningfully cheaper).
    const int curve_nch = std::max(1, std::min(3, nch));
    bool curves_stale = !g_rob_std_curve || !g_rob_diff_curve ||
        g_rob_curve_pixel4a != false ||
        g_rob_curve_pixel4a_iso != 0 ||
        g_rob_curve_perceptual != cfg.robustness_perceptual_sqrt;
    for (int ch = 0; ch < curve_nch && !curves_stale; ++ch) {
        const f32 a = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
        const f32 b = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
        if (g_rob_curve_alpha[ch] != a || g_rob_curve_beta[ch] != b) curves_stale = true;
    }
    if (curves_stale) {
        std::vector<f32> std_all, diff_all;
        size_t n = 0;
        for (int ch = 0; ch < curve_nch; ++ch) {
            std::vector<f32> std_curve, diff_curve;
            if (cfg.robustness_perceptual_sqrt) {
                // VST sqrt-space noise (same analytic term as the CPU path),
                // shaped into the curve the sqrt_index kernel will read.
                const f32 a = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
                const f32 b = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
                rob_build_vst_curve(a, b, 1001u, std_curve);
                diff_curve = std_curve;  // one VST noise for both floor and shrink
            } else if (curve_nch == 3)
                fetch_noise_curves_channel(cfg, ch, std_curve, diff_curve);
            else
                fetch_noise_curves(cfg, std_curve, diff_curve);
            if (std_curve.empty() || diff_curve.empty()) return Image();
            if (ch == 0) {
                n = std_curve.size();
                std_all.resize(n * (size_t)curve_nch);
                diff_all.resize(n * (size_t)curve_nch);
            } else if (std_curve.size() != n || diff_curve.size() != n) {
                return Image();
            }
            std::copy(std_curve.begin(), std_curve.end(), std_all.begin() + (size_t)ch * n);
            std::copy(diff_curve.begin(), diff_curve.end(), diff_all.begin() + (size_t)ch * n);
            g_rob_curve_alpha[ch] = (curve_nch == 3) ? cfg.noise_alpha_ch_robustness(ch) : cfg.noise_alpha_robustness();
            g_rob_curve_beta[ch] = (curve_nch == 3) ? cfg.noise_beta_ch_robustness(ch) : cfg.noise_beta_robustness();
        }
        g_rob_std_curve = buf(std_all.data(), std_all.size() * sizeof(float));
        g_rob_diff_curve = buf(diff_all.data(), diff_all.size() * sizeof(float));
        g_rob_curve_n = n;
        g_rob_curve_pixel4a = false;
        g_rob_curve_pixel4a_iso = 0;
        g_rob_curve_perceptual = cfg.robustness_perceptual_sqrt;
    }
    if (g_rob_curve_n == 0) return Image();
    id<MTLBuffer> b_std = g_rob_std_curve;
    id<MTLBuffer> b_diff = g_rob_diff_curve;
    id<MTLBuffer> b_S = buf(S.data(), S.size() * sizeof(float));
    id<MTLBuffer> b_motion = buf(motion_irregular.data(), motion_irregular.size() * sizeof(uint32_t));
    const size_t n_tiles = (size_t)std::max(0, flow.ny) * (size_t)std::max(0, flow.nx);
    const bool aperture_reject_on =
        false &&
        flow.aperture_limited.size() == n_tiles;
    id<MTLBuffer> b_aperture = aperture_reject_on
        ? buf(flow.aperture_limited.data(), flow.aperture_limited.size() * sizeof(uint32_t))
        : b_motion;
    id<MTLBuffer> b_tile_residual_high = aperture_reject_on
        ? buf(nullptr, n_tiles * sizeof(uint32_t))
        : b_motion;

    const size_t hf_b = (size_t)gh * (size_t)gw * sizeof(float);
    id<MTLBuffer> b_ref_hf = b_ref_v;
    if (cfg.hf_artifact_removal_enabled) {
        if (!g_rob_ref_hf || g_rob_ref_hf_bytes != hf_b) return Image();
        b_ref_hf = g_rob_ref_hf;
    }
    id<MTLBuffer> b_flow = buf(flow.flow.data(), flow.flow.size() * sizeof(float));
    // Per-tile affine Jacobian (Config::affine_flow_enabled). Bound unconditionally
    // because the kernel declares the buffer; when off, b_flow stands in as a
    // non-null placeholder the shader never reads (p.affine_flow == 0).
    const bool rob_use_affine = cfg.affine_flow_enabled && flow.has_affine();
    id<MTLBuffer> b_affine = rob_use_affine
        ? buf(flow.affine_jac.data(), flow.affine_jac.size() * sizeof(float))
        : b_flow;
    // The mask before the 5x5 minimum is scratch; the result goes into the
    // frame's slice when it is resident, so the merge reads it where it lands.
    id<MTLBuffer> b_R = resident_raw ? c.scratch(c.rob_mask, c.rob_mask_b, mask_b_r)
                                     : buf(nullptr, mask_b_r);
    const bool rob_resident = resident_raw && g_bf.robs &&
                              g_bf.rob_h == gh && g_bf.rob_w == gw &&
                              g_bf.rob_nch == (int)rob_nch;
    id<MTLBuffer> b_out = rob_resident
        ? g_bf.robs
        : (resident_raw ? c.scratch(c.rob_mask_min, c.rob_mask_min_b, mask_b_r)
                        : buf(nullptr, mask_b_r));
    const size_t out_off_bytes = rob_resident ? bf_rob_off(bf_slot) * sizeof(float) : 0;
    // Bound unconditionally because the kernel declares it; sized for real only
    // when asked, so the off case costs 4 bytes rather than a full mask plane.
    const bool want_s_select = (s_select_out != nullptr);
    id<MTLBuffer> b_s_select = buf(nullptr, want_s_select ? mask_b : sizeof(float));
    if (!b_ref_m || !b_ref_v || !b_std || !b_diff ||
        !b_S || !b_motion || !b_aperture || !b_tile_residual_high || !b_flow ||
        !b_R || !b_out || !b_s_select)
        return Image();

    RobMaskParamsCPU mp{};
    mp.tile_off_x = flow.tile_off_x;   // the frame's flow-grid offset
    mp.tile_off_y = flow.tile_off_y;
    mp.h = (uint32_t)gh;
    mp.w = (uint32_t)gw;
    mp.nch = (uint32_t)nch;
    mp.tile_size = (uint32_t)tile_size;
    mp.flow_ny = (uint32_t)flow.ny;
    mp.flow_nx = (uint32_t)flow.nx;
    mp.curve_n = (uint32_t)g_rob_curve_n;
    mp.bayer = cfg.bayer_mode ? 1u : 0u;
    mp.r_t = cfg.r_t;
    mp.hf_enabled = cfg.hf_artifact_removal_enabled ? 1u : 0u;
    mp.hf_variance_loss_threshold = cfg.hf_variance_loss_threshold;
    mp.alpha = cfg.noise_alpha();
    mp.beta = cfg.noise_beta();
    mp.flow_reject_1d_residual_threshold = 0.f;
    mp.aperture_reject_enabled = aperture_reject_on ? 1u : 0u;
    mp.r_s1 = cfg.r_s1;
    mp.save_s_select = want_s_select ? 1u : 0u;
    const bool amb_on = cfg.flow_reject_ambiguous_enabled &&
                        flow.match_ambiguous.size() == n_tiles;
    mp.ambiguous_enabled = amb_on ? 1u : 0u;
    mp.flow_bilinear = cfg.gcam_flow_bilinear_active() ? 1u : 0u;
    mp.affine_flow = rob_use_affine ? 1u : 0u;
    mp.use_homography = flow.has_global_h ? 1u : 0u;
    for (int i = 0; i < 9; ++i) mp.hmat[i] = flow.global_h[i];
    mp.per_channel = (rob_nch > 1u) ? 1u : 0u;  // ISA per-channel R
    mp.gcam_enabled = cfg.robustness_gcam_enabled ? 1u : 0u;
    mp.gcam_boost = cfg.gcam_boost;
    mp.gcam_tex_gate = cfg.gcam_tex_gate;
    mp.gcam_irr_gate = cfg.gcam_irr_gate;
    mp.gcam_mult = cfg.gcam_mult;
    mp.gcam_thresh = cfg.gcam_thresh;
    mp.gcam_green_k = cfg.gcam_green_k;
    // Per-channel noise variance (noise_var_rgb): robustness-scaled, green halved
    // in-kernel. Twin of guide_noise_var() in robustness.cpp.
    mp.gcam_na = cfg.noise_alpha_robustness();
    mp.gcam_nb = cfg.noise_beta_robustness();
    mp.gcam_fvs = cfg.gcam_filter_var_scale;
    mp.guide_res_bilinear = cfg.robustness_guide_res_bilinear ? 1u : 0u;
    mp.sqrt_index = (cfg.robustness_guide_sqrt_active() ||
                     cfg.robustness_perceptual_sqrt) ? 1u : 0u; // 1.4 parity / VST
    mp.per_pixel_s = false ? 1u : 0u; // Wronski per-pixel M
    mp.geom_reject_enabled = cfg.motion_geom_reject_enabled ? 1u : 0u;
    mp.geom_reject_threshold = cfg.motion_geom_reject_threshold;
    mp.geom_relative = cfg.motion_geom_relative ? 1u : 0u;
    mp.geom_noise_floor_mult = cfg.motion_geom_noise_floor_mult;
    mp.geom_reject_threshold_relative = cfg.motion_geom_reject_threshold_relative;
    mp.edge_misalign_enabled = cfg.edge_misalign_enabled ? 1u : 0u;
    mp.edge_misalign_radius = (uint32_t)std::max(1, std::min(cfg.edge_misalign_radius, 4));
    mp.edge_misalign_edge_snr = cfg.edge_misalign_edge_snr;
    mp.edge_misalign_shift_z = cfg.edge_misalign_shift_z;
    mp.edge_misalign_ghost_z = cfg.edge_misalign_ghost_z;
    mp.edge_misalign_min_conf = cfg.edge_misalign_min_conf;
    id<MTLBuffer> b_match_amb = amb_on
        ? buf(flow.match_ambiguous.data(), flow.match_ambiguous.size() * sizeof(uint32_t))
        : b_motion;
    if (!b_match_amb) return Image();

    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return Image();
    if (aperture_reject_on) {
        [enc setBuffer:b_tile_residual_high offset:0 atIndex:0];
        [enc setBuffer:b_gmeans offset:0 atIndex:1];
        [enc setBuffer:b_ref_m offset:0 atIndex:2];
        [enc setBuffer:b_ref_v offset:0 atIndex:3];
        [enc setBuffer:b_std offset:0 atIndex:4];
        [enc setBuffer:b_diff offset:0 atIndex:5];
        [enc setBuffer:b_flow offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        dispatch2(enc, c.pipe("rob_tile_residual_high"), mp.flow_nx, mp.flow_ny);
        [enc endEncoding];

        enc = [cmd computeCommandEncoder];
        if (!enc) return Image();
    }
    [enc setBuffer:b_R offset:0 atIndex:0];
    [enc setBuffer:b_gmeans offset:0 atIndex:1];
    [enc setBuffer:b_ref_m offset:0 atIndex:3];
    [enc setBuffer:b_ref_v offset:0 atIndex:4];
    [enc setBuffer:b_std offset:0 atIndex:6];
    [enc setBuffer:b_diff offset:0 atIndex:7];
    [enc setBuffer:b_S offset:0 atIndex:8];
    [enc setBuffer:b_motion offset:0 atIndex:9];
    [enc setBuffer:b_ref_hf offset:0 atIndex:5];
    [enc setBuffer:b_flow offset:0 atIndex:10];
    [enc setBytes:&mp length:sizeof(mp) atIndex:11];
    [enc setBuffer:b_aperture offset:0 atIndex:12];
    [enc setBuffer:b_tile_residual_high offset:0 atIndex:13];
    [enc setBuffer:b_s_select offset:0 atIndex:14];
    [enc setBuffer:b_match_amb offset:0 atIndex:15];
    [enc setBuffer:b_affine offset:0 atIndex:16];
    // GCam std_comp at guide resolution: the comparison frame's local variance,
    // sampled warped inside the gcam branch (sec. 4-5). b_gvars is the same
    // guide-res variance the raw-res path Dodgson-upscales; here it stays at guide
    // res. Non-gcam paths never read it (p.gcam_enabled == 0).
    [enc setBuffer:b_gvars offset:0 atIndex:17];
    dispatch2(enc, c.pipe("rob_make_mask"), mp.w, mp.h);
    [enc endEncoding];

    RobStatsParamsCPU sp{};
    sp.h = (uint32_t)gh;
    sp.w = (uint32_t)gw;
    sp.nch = rob_nch;  // 5x5 min is taken per channel
    // GCam uses its own dilate pass (grow rejection by the weighted 5x5 sum/3),
    // blended by gcam_dilate_soft; all other paths keep the hard Eq.9 5x5 min (1.0).
    sp.gcam_dilate = cfg.robustness_gcam_enabled ? 1u : 0u;
    sp.dilate_soft = cfg.robustness_gcam_enabled ? cfg.gcam_dilate_soft : 1.0f;
    enc = [cmd computeCommandEncoder];
    if (!enc) return Image();
    [enc setBuffer:b_out offset:out_off_bytes atIndex:0];
    [enc setBuffer:b_R offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    dispatch2(enc, c.pipe("rob_local_min_5x5"), sp.w, sp.h);
    [enc endEncoding];

    // ---- learned refinement (Config::robustness_refine_nn_enabled) --------
    //
    // One extra kernel over the finished mask. No feature planes, no readback,
    // no Core ML: the network is pointwise, so its 24 features and both hidden
    // layers live in each thread's registers. The CPU twin
    // (apply_robustness_refinement) has to rebuild the guide, the local
    // statistics and Eq. 6 on the host because RefStats comes back from this
    // path with empty pixel vectors by design -- here all of that is already
    // in the buffers bound below.
    //
    // In place on the mask: each thread reads R only at its own pixel.
    //
    // Deliberately NOT in the pipeline list metal_gpu_init() requires, so a
    // missing rob_refine_mask leaves the whole Metal backend working and this
    // one stage off, rather than falling the entire pipeline back to the CPU.
    if (cfg.robustness_refine_nn_enabled) {
        id<MTLComputePipelineState> refine = c.pipe("rob_refine_mask");
        id<MTLBuffer> b_w = refine ? rob_refine_weights() : nil;
        if (refine && b_w) {
            RefineParams rp{};
            rp.h = gh;
            rp.w = gw;
            rp.nch = nch;
            rp.tile_size = tile_size;
            rp.flow_ny = flow.ny;
            rp.flow_nx = flow.nx;
            rp.curve_n = (int)g_rob_curve_n;
            rp.sqrt_index = cfg.robustness_guide_sqrt ? 1 : 0;
            rp.ambiguous_enabled = amb_on ? 1 : 0;
            rp.r_s1 = cfg.r_s1;
            rp.alpha = cfg.noise_alpha_robustness();
            rp.beta = cfg.noise_beta_robustness();
            rp.kappa = std::min(std::max(cfg.robustness_refine_max_reduction, 0.f), 1.f);
            rp.deadzone = std::min(std::max(cfg.robustness_refine_deadzone, 0.f), 1.f);
            // Handed over whether or not the geometry test is enabled: the
            // network is trained with its metric as guidance, so the channels
            // must carry the same numbers either way.
            rp.geom_relative = cfg.motion_geom_relative ? 1 : 0;
            rp.geom_threshold = cfg.motion_geom_reject_threshold;
            rp.geom_threshold_rel = cfg.motion_geom_reject_threshold_relative;
            rp.geom_noise_floor_mult = cfg.motion_geom_noise_floor_mult;
            rp.gate_px = cfg.robustness_refine_gate_px;
            rp.reg_gate_px = cfg.robustness_refine_regional_gate_px;
            enc = [cmd computeCommandEncoder];
            if (enc) {
                [enc setBuffer:b_out offset:out_off_bytes atIndex:0];
                [enc setBuffer:b_gmeans offset:0 atIndex:1];
                [enc setBuffer:b_ref_m offset:0 atIndex:2];
                [enc setBuffer:b_ref_v offset:0 atIndex:3];
                [enc setBuffer:b_std offset:0 atIndex:4];
                [enc setBuffer:b_diff offset:0 atIndex:5];
                [enc setBuffer:b_S offset:0 atIndex:6];
                [enc setBuffer:b_flow offset:0 atIndex:7];
                [enc setBuffer:b_match_amb offset:0 atIndex:8];
                [enc setBuffer:b_w offset:0 atIndex:9];
                [enc setBytes:&rp length:sizeof(rp) atIndex:10];
                dispatch2(enc, refine, (NSUInteger)rp.w, (NSUInteger)rp.h);
                [enc endEncoding];
                if (refined_out) *refined_out = true;
            }
        }
    }

    prof_tag_gpu(cmd, "robustness:all");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return Image();

    if (rob_resident) g_bf.have_rob[(size_t)bf_slot] = 1u;

    // The mask only comes back to the host when something on the CPU reads it:
    // the save-mask PGM export, the debug dumps, or the s1/s2 split. The merge
    // reads the slice.
    const bool want_host = !rob_resident || want_s_select ||
                           cfg.robustness_save_mask || debug_dumps_enabled();
    if (!want_host) {
        Image dims;
        dims.h = gh;
        dims.w = gw;
        dims.c = (int)rob_nch;
        return dims;
    }

    Image r(gh, gw, (int)rob_nch);
    memcpy(r.data.data(), (const uint8_t*)[b_out contents] + out_off_bytes, mask_b_r);
    // Taken from rob_make_mask's output, not rob_local_min_5x5's: the selector
    // is a per-pixel record of which prior was applied, and eroding it would
    // smear the boundary between the two regions.
    if (want_s_select) {
        *s_select_out = Image(gh, gw, 1);
        memcpy(s_select_out->data.data(), [b_s_select contents], mask_b);
    }
    return r;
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
    dispatch2(enc, c.pipe("pyr_conv_y"), (NSUInteger)tmp_w, (NSUInteger)tmp_h);

    PyrDownParamsCPU px = py;
    px.in_h = (uint32_t)tmp_h;
    px.in_w = (uint32_t)tmp_w;
    px.out_h = (uint32_t)filt_h;
    px.out_w = (uint32_t)filt_w;
    [enc setBuffer:b_tmp offset:0 atIndex:0];
    [enc setBuffer:b_filt offset:0 atIndex:1];
    [enc setBuffer:b_ker offset:0 atIndex:2];
    [enc setBytes:&px length:sizeof(px) atIndex:3];
    dispatch2(enc, c.pipe("pyr_conv_x"), (NSUInteger)filt_w, (NSUInteger)filt_h);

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
    dispatch2(enc, c.pipe("pyr_subsample"), (NSUInteger)dw, (NSUInteger)dh);
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:downsample");
    align_commit(cmd);
    dst = b_out;
    return true;
}

static bool l2_bufs(id<MTLBuffer> ref_img, id<MTLBuffer> mov_img, id<MTLBuffer> flow_b,
                    int ref_h, int ref_w, int mov_h, int mov_w,
                    int tile_size, int search_radius, int ny, int nx) {
    if (ny <= 0 || nx <= 0) return true;
    const int ts = tile_size, R = search_radius;
    const int N = 2 * R + ts;
    const int wh = N / 2 + 1;
    const uint32_t ntiles = (uint32_t)(ny * nx);
    const bool bluestein = (N & (N - 1)) != 0;
    __strong id<MTLCommandBuffer> pending[2] = {nil, nil};
    int slot = 0;
    auto wait_slot = [&](int s) -> bool {
        if (!pending[s]) return true;
        [pending[s] waitUntilCompleted];
        const bool ok = (pending[s].status == MTLCommandBufferStatusCompleted);
        pending[s] = nil;
        return ok;
    };
    for (uint32_t t0 = 0; t0 < ntiles; t0 += kL2TileChunk) {
        uint32_t tc = std::min(kL2TileChunk, ntiles - t0);
        if (bluestein) {
            if (!wait_slot(0) || !wait_slot(1)) return false;
        } else if (!wait_slot(slot)) {
            return false;
        }
        if (!l2_chunk(ref_img, mov_img, flow_b, ref_h, ref_w, mov_h, mov_w,
                      ts, R, N, wh, (uint32_t)ny, (uint32_t)nx, t0, tc,
                      slot, pending[slot]))
            return false;
        slot ^= 1;
    }
    return wait_slot(0) && wait_slot(1);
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
    dispatch2(enc, c.pipe("lk_refine_fresh"), (uint32_t)nx, (uint32_t)ny);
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
    dispatch2(enc, c.pipe("bm_subpixel_refine"), (uint32_t)nx, (uint32_t)ny);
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
    id<MTLComputePipelineState> pipe = c.pipe("align_local_search_460");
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

static bool l1_bufs(id<MTLBuffer> b_ref, id<MTLBuffer> b_mov, id<MTLBuffer> b_flow,
                    int ref_h, int ref_w, int mov_h, int mov_w,
                    int tile_size, int search_radius, int ny, int nx) {
    if (search_radius < 0) return false;
    if (tile_size == 16) {
        if (2 * search_radius + 16 > 32) return false;
    } else if (tile_size == 32 || tile_size == 64) {
        if (2 * search_radius > 16) return false;
    } else {
        return false;
    }
    if (ny <= 0 || nx <= 0) return true;
    auto& c = ctx();
    struct L1BmParamsCPU {
        uint32_t ref_h, ref_w, mov_h, mov_w;
        uint32_t ny, nx, ts, R;
    };
    static_assert(sizeof(L1BmParamsCPU) == 32, "L1BmParamsCPU layout");
    L1BmParamsCPU p{};
    p.ref_h = (uint32_t)ref_h;
    p.ref_w = (uint32_t)ref_w;
    p.mov_h = (uint32_t)mov_h;
    p.mov_w = (uint32_t)mov_w;
    p.ny = (uint32_t)ny;
    p.nx = (uint32_t)nx;
    p.ts = (uint32_t)tile_size;
    p.R = (uint32_t)search_radius;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_ref offset:0 atIndex:0];
    [enc setBuffer:b_mov offset:0 atIndex:1];
    [enc setBuffer:b_flow offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    const char* pipe_name = tile_size == 16 ? "l1_bm_ts16" :
                            tile_size == 32 ? "l1_bm_ts32" : "l1_bm_ts64";
    id<MTLComputePipelineState> pipe = c.pipe(pipe_name);
    if (!pipe) return false;
    [enc setComputePipelineState:pipe];
    const NSUInteger ntiles = (NSUInteger)ny * (NSUInteger)nx;
    NSUInteger tg = std::min(ntiles, (NSUInteger)pipe.maxTotalThreadsPerThreadgroup);
    if (tg == 0) tg = 1;
    [enc dispatchThreads:MTLSizeMake(ntiles, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    prof_tag_gpu(cmd, "align:l1-block-match");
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
    id<MTLComputePipelineState> pipe = c.pipe("ica_refine_tile");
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

bool block_match_level_L2_metal(const Image& ref, const Image& moving,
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

bool block_match_level_L1_metal(const Image& ref, const Image& moving,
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

bool ica_refine_level_metal(const Image& ref, const Image& gradx, const Image& grady,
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

bool downsample_by_metal(const Image& src, int factor, Image& out) {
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

    id<MTLComputePipelineState> px = c.pipe("align_sobel_x");
    id<MTLComputePipelineState> py = c.pipe("align_sobel_y");
    id<MTLComputePipelineState> ph = c.pipe("align_hessian");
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
    id<MTLComputePipelineState> pipe = c.pipe("align_upscale_flow_460");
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
    id<MTLComputePipelineState> pipe = c.pipe("align_upscale_flow_bilinear");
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

bool metal_normalize_band_rgb16(const Image& num_band, const Image& den_band,
                                const Config& cfg, std::vector<uint16_t>& row16) {
    const int bh = num_band.h, Ws = num_band.w, nch = num_band.c;
    if (bh <= 0 || Ws <= 0 || nch < 1) return false;
    if (den_band.h != bh || den_band.w != Ws || den_band.c != nch) return false;
    const size_t n = (size_t)bh * (size_t)Ws * (size_t)nch;
    if (num_band.data.size() < n || den_band.data.size() < n) return false;
    return metal_normalize_band_rgb16_ptr(num_band.data.data(), den_band.data.data(),
                                          bh, Ws, nch, cfg, row16);
}

namespace {

struct MergeNormParamsCPU {
    uint32_t bh, Ws, nch, bake;
    float wb0, wb1, wb2;
    float m00, m01, m02, m10, m11, m12, m20, m21, m22;
    float sg0, sg1, sg2;   // un-white-balance store gains (1 = off)
    // Preview grid; zeroed for the standalone normalise kernel, which has no
    // preview binding and never reads these.
    uint32_t y0 = 0;
    uint32_t prev_step = 0;
    uint32_t prev_h = 0, prev_w = 0;
    float prev_scale = 0.f;
    uint32_t _pad0 = 0, _pad1 = 0, _pad2 = 0, _pad3 = 0;
};
static_assert(sizeof(MergeNormParamsCPU) == 112, "MergeNormParamsCPU");

static MergeNormParamsCPU merge_norm_params(int bh, int Ws, int nch, const Config& cfg) {
    MergeNormParamsCPU p{};
    p.bh = (uint32_t)bh;
    p.Ws = (uint32_t)Ws;
    p.nch = (uint32_t)nch;
    p.bake = (cfg.bake_srgb && nch >= 3) ? 1u : 0u;
    p.wb0 = cfg.raw_prewhitened ? 1.f : cfg.white_balance[0];
    p.wb1 = cfg.raw_prewhitened ? 1.f : cfg.white_balance[1];
    p.wb2 = cfg.raw_prewhitened ? 1.f : cfg.white_balance[2];
    const float* m = cfg.cam_to_srgb;
    p.m00 = m[0]; p.m01 = m[1]; p.m02 = m[2];
    p.m10 = m[3]; p.m11 = m[4]; p.m12 = m[5];
    p.m20 = m[6]; p.m21 = m[7]; p.m22 = m[8];
    float sg[3];
    dng_unwhiten_gains(cfg, nch, sg);
    p.sg0 = sg[0]; p.sg1 = sg[1]; p.sg2 = sg[2];
    return p;
}

} // namespace

bool metal_normalize_band_rgb16_ptr(const float* num_p, const float* den_p,
                                    int bh, int Ws, int nch,
                                    const Config& cfg, std::vector<uint16_t>& row16) {
    if (!metal_gpu_init()) return false;
    if (!num_p || !den_p || bh <= 0 || Ws <= 0 || nch < 1) return false;
    const size_t n = (size_t)bh * (size_t)Ws * (size_t)nch;

    row16.resize((size_t)bh * (size_t)Ws * 3u);
    auto& c = ctx();
    const MergeNormParamsCPU p = merge_norm_params(bh, Ws, nch, cfg);

    id<MTLBuffer> b_num = buf(num_p, n * sizeof(float));
    id<MTLBuffer> b_den = buf(den_p, n * sizeof(float));
    id<MTLBuffer> b_out = buf(nullptr, row16.size() * sizeof(uint16_t));
    if (!b_num || !b_den || !b_out) return false;

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:b_num offset:0 atIndex:0];
    [enc setBuffer:b_den offset:0 atIndex:1];
    [enc setBuffer:b_out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    dispatch2(enc, c.pipe("merge_normalize_rgb16"), (NSUInteger)Ws, (NSUInteger)bh);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    memcpy(row16.data(), [b_out contents], row16.size() * sizeof(uint16_t));
    return true;
}


namespace {

// Must match HHSRKernels.metal MergeCompParams / MergeRefParams layout
// (including 16-byte padding for constant-buffer setBytes).
struct MergeCompParamsCPU {
    uint32_t band_h, Ws, y0, lr_h, lr_w;
    uint32_t rob_h, rob_w;
    uint32_t flow_ny, flow_nx, cov_h, cov_w;
    uint32_t nch, bayer, iso, tile_size;
    float scale;
    uint32_t cfa00, cfa01, cfa10, cfa11;
    // 1 = robustness is raw resolution this run (Config::
    // robustness_raw_resolution_active) -- was _pad0.
    uint32_t raw_res_robustness = 0;
    uint32_t flow_bilinear = 0;   // 1 = interpolate the tile flow (was _pad1)
    // 4 = legacy xx,xy,yx,yy covariance entries, 3 = xx,xy,yy. 0 reads as 4 in
    // the kernel, so a zero-initialised params block behaves as before.
    uint32_t cov_stride = 4;
    // 1 = sample R bilinearly rather than nearest (was _pad3). See
    // Config::merge_robustness_bilinear.
    uint32_t rob_bilinear = 0;
    // Element offsets into the burst-wide buffers, for the fused band kernel.
    // Zero for the single-frame kernels, which bind each frame's slice directly.
    uint32_t img_off = 0, flow_off = 0, cov_off = 0, rob_off = 0;
    // Per-tile affine motion model (Config::affine_flow_enabled). affine_off is
    // the element offset into the affines slice (4 floats/tile).
    uint32_t affine_flow = 0;
    uint32_t affine_off = 0;
    float    hmat[9] = {1,0,0, 0,1,0, 0,0,1};  // global homography (lr coords)
    uint32_t use_homography = 0;
    // Channels in the robustness buffer: 3 for ISA per-channel R (Config::
    // robustness_per_channel with a Bayer guide), else 1.
    uint32_t rob_nch = 1;
    // Dense per-pixel flow (Config::dense_flow_enabled). Keep last to match
    // MergeCompParams in HHSRKernels.metal. dense_w/h are grey-pixel dims,
    // dense_sx/sy the raw/grey scale.
    uint32_t dense_flow = 0;
    uint32_t dense_w = 0;
    uint32_t dense_h = 0;
    float    dense_sx = 1.f;
    float    dense_sy = 1.f;
    // 1 = robustness mask at the merge-OUTPUT grid (gcam_sabre_merge_res): read 1:1
    // (nearest) at the output pixel. Keep last to match MergeCompParams in the metal.
    uint32_t rob_output_res = 0;
    // 1 = GCam merge kernel (gcam_sabre_kernel): +5e-5 kernel epsilon + border MirrorUVs.
    uint32_t gcam_kernel = 0;
    // the frame's flow-grid offset (FlowField::tile_off_x / y, raw px). Keep in lockstep with the Metal struct.
    int32_t tile_off_x = 0, tile_off_y = 0;
    uint32_t _pad_to0 = 0, _pad_to1 = 0;
};
static_assert(sizeof(MergeCompParamsCPU) == 208, "MergeCompParamsCPU layout");

struct MergeRefParamsCPU {
    uint32_t band_h, Ws, y0, lr_h, lr_w;
    uint32_t cov_h, cov_w, acc_h, acc_w;
    uint32_t nch, bayer, iso, robustness_denoise, rad_max;
    float scale;
    float max_multiplier;
    float burst_frames;
    uint32_t cfa00, cfa01, cfa10, cfa11;
    uint32_t adaptive;
    float max_frame_count;
    // 1 = acc_rob is raw resolution this run (Config::
    // robustness_raw_resolution_active) -- was _pad0.
    uint32_t raw_res_robustness = 0;
    uint32_t cov_stride = 4;      // see MergeCompParamsCPU::cov_stride
    uint32_t gcam_kernel = 0;     // 1 = GCam merge kernel (precision cov, floor anchor, +eps)
    uint32_t ref_fallback = 0;    // demosaiced-reference fallback (was _pad2)
    float fb_lo = 0.5f, fb_hi = 0.9f;
    uint32_t uv_center = 0;       // 1 = rob84s: sample at (hr + 0.5) / scale - 0.5 (was _pad4)
    uint32_t _pad5 = 0, _pad6 = 0;
};
static_assert(sizeof(MergeRefParamsCPU) == 128, "MergeRefParamsCPU layout");

// Demosaiced-reference fallback (Config::ref_demosaic_fallback): the reference's
// demosaic as half RGB (lr_h x lr_w x 3), uploaded once per burst by
// metal_set_ref_demosaic and read by merge_ref_contrib.
static id<MTLBuffer> g_ref_demo = nil;
static int g_ref_demo_h = 0, g_ref_demo_w = 0;

}  // namespace -- the two entry points below are public (metal_gpu.h)

bool metal_set_ref_demosaic(const Image& rgb) {
    g_ref_demo = nil; g_ref_demo_h = g_ref_demo_w = 0;
    if (!metal_gpu_init() || rgb.c != 3 || rgb.h <= 0 || rgb.w <= 0 ||
        rgb.data.size() != (size_t)rgb.h * rgb.w * 3)
        return false;
    const size_t n = rgb.data.size();
    id<MTLBuffer> b = buf(nullptr, n * sizeof(__fp16));
    if (!b) return false;
    __fp16* d = (__fp16*)[b contents];
    const float* s = rgb.data.data();
    for (size_t i = 0; i < n; ++i) d[i] = (__fp16)std::min(s[i], 65504.f);
    g_ref_demo = b; g_ref_demo_h = rgb.h; g_ref_demo_w = rgb.w;
    return true;
}

void metal_clear_ref_demosaic() { g_ref_demo = nil; g_ref_demo_h = g_ref_demo_w = 0; }

namespace {

// Fills the fallback fields of a reference-merge params block; returns the buffer
// to bind (the demosaic, or `placeholder` when the fallback is off).
static id<MTLBuffer> ref_fallback_bind(MergeRefParamsCPU& p, const Config& cfg,
                                       id<MTLBuffer> placeholder) {
    const bool on = cfg.ref_demosaic_fallback && cfg.bayer_mode && g_ref_demo &&
                    p.nch == 3u && g_ref_demo_h == (int)p.lr_h && g_ref_demo_w == (int)p.lr_w;
    p.ref_fallback = on ? 1u : 0u;
    p.fb_lo = cfg.ref_demosaic_share_lo;
    p.fb_hi = cfg.ref_demosaic_share_hi;
    return on ? g_ref_demo : placeholder;
}

// Double-buffered GPU accumulators so band N+1 can run while CPU encodes band N.
struct MergeAccSlot {
    id<MTLBuffer> num = nil;
    id<MTLBuffer> den = nil;
    size_t capacity = 0;
    size_t bytes = 0;
};

struct MergeInflight {
    __strong id<MTLCommandBuffer> cmd = nil;
    int slot = -1;
    Image* num = nullptr;
    Image* den = nullptr;
};

// One GPU-resident copy per comparison frame (keeps buffers across bands).
struct MergeFrameGpu {
    int key = -1; // >=0: frame_id; -1: pointer-keyed
    int lr_h = 0, lr_w = 0;
    int rob_h = 0, rob_w = 0;
    int rob_nch = 1;  // ISA per-channel R: 3, else 1
    // Global pre-align homography captured at upload time. The prefetch path
    // clears the host flow after caching the frame, so the deferred merge can no
    // longer read flow.global_h from its argument -- it must come from here.
    int has_global_h = 0;
    float hmat[9] = {1,0,0, 0,1,0, 0,0,1};
    int tile_off_x = 0, tile_off_y = 0;   // FlowField::tile_off_x / y at upload (the prefetch path clears the flow)
    int flow_ny = 0, flow_nx = 0;
    int cov_h = 0, cov_w = 0;
    const f32* img = nullptr;
    const f32* flow = nullptr;
    const f32* cov = nullptr;
    const f32* rob = nullptr;
    // Per-tile affine Jacobian (Config::affine_flow_enabled), captured at upload
    // for the same reason as hmat above: the prefetch path clears the host flow,
    // so the deferred merge cannot read flow.affine_jac from its argument.
    const f32* affine = nullptr;
    id<MTLBuffer> b_img = nil;
    id<MTLBuffer> b_flow = nil;
    id<MTLBuffer> b_cov = nil;
    id<MTLBuffer> b_rob = nil;
    id<MTLBuffer> b_affine = nil;
    size_t img_b = 0, flow_b = 0, cov_b = 0, rob_b = 0, affine_b = 0;
    // Dense per-pixel flow (Config::dense_flow_enabled), fp16, captured at
    // upload like b_affine. dims/scale travel with it so the deferred merge can
    // fill the params from the cache entry on the prefetch path.
    id<MTLBuffer> b_dense = nil;
    int dense_w = 0, dense_h = 0;
    float dense_sx = 1.f, dense_sy = 1.f;
};

struct MergeRefGpu {
    const f32* img = nullptr;
    const f32* cov = nullptr;
    const f32* acc = nullptr;
    id<MTLBuffer> b_img = nil;
    id<MTLBuffer> b_cov = nil;
    id<MTLBuffer> b_acc = nil;
    size_t img_b = 0, cov_b = 0, acc_b = 0;
};

static MergeAccSlot g_merge_acc[2];
static int g_merge_write_slot = 0;
static bool g_merge_need_zero = false;
static bool g_merge_single_slot = false;
// Online merge: one accumulator that outlives its command buffer, so each frame
// can be committed and its GPU inputs released instead of every frame staying
// resident until the last band. Banded mode ties "new command buffer" to "zero
// the accumulator"; online has to separate the two.
static bool g_merge_online = false;
static bool g_merge_online_zeroed = false;
// Online carries its own output geometry, so the caller does not have to hold a
// full-size host image just to describe the accumulator's shape.
static int g_online_h = 0, g_online_w = 0, g_online_nch = 0;
static MergeInflight g_merge_inflight;
static std::vector<MergeFrameGpu> g_merge_frames;
static MergeRefGpu g_merge_ref;
static __strong id<MTLCommandBuffer> g_merge_band_cmd = nil;
static __strong id<MTLComputeCommandEncoder> g_merge_enc = nil;

static void merge_enc_close() {
    if (g_merge_enc) {
        [g_merge_enc endEncoding];
        g_merge_enc = nil;
    }
}

// Comparison frames are batched so a group shares one read-modify-write of the
// band accumulators instead of one each. See merge_accumulate_comp_x4: the
// addition order is unchanged, so this is bit-identical, it just stops pushing
// the accumulators through DRAM once per frame.
//
// 4 keeps the binding count at 20, well inside the limit, and already removes
// most of the traffic: 7 frames go from 7 accumulator round trips to 2.
static constexpr uint32_t kMergeFuseMax = 4u;
struct PendingMergeComp {
    id<MTLBuffer> img = nil, flow = nil, cov = nil, rob = nil, affine = nil;
    id<MTLBuffer> dense = nil;   // fp16 per-pixel flow (Config::dense_flow_enabled)
    MergeCompParamsCPU p{};
};
static std::vector<PendingMergeComp> g_merge_pending;

static void merge_band_cmd_reset() {
    g_merge_pending.clear();
    merge_enc_close();
    g_merge_band_cmd = nil;
}

static bool merge_band_cmd_ensure() {
    if (g_merge_band_cmd) return true;
    auto& c = ctx();
    g_merge_band_cmd = [c.queue commandBuffer];
    return g_merge_band_cmd != nil;
}

// One compute encoder for all comps + ref in a band (avoids N begin/end pairs).
// Accumulators are zeroed with a blit on this CB (not a CPU memset).
static bool merge_enc_ensure() {
    if (g_merge_enc) return true;
    if (!merge_band_cmd_ensure()) return false;
    if (g_merge_need_zero) {
        MergeAccSlot& slot = g_merge_acc[g_merge_write_slot];
        id<MTLBlitCommandEncoder> blit = [g_merge_band_cmd blitCommandEncoder];
        if (!blit) return false;
        [blit fillBuffer:slot.num range:NSMakeRange(0, slot.bytes) value:0];
        [blit fillBuffer:slot.den range:NSMakeRange(0, slot.bytes) value:0];
        [blit endEncoding];
        g_merge_need_zero = false;
    }
    g_merge_enc = [g_merge_band_cmd computeCommandEncoder];
    return g_merge_enc != nil;
}

// Comparison frames are batched so a group shares one read-modify-write of the
// band accumulators instead of one each. See merge_accumulate_comp_x4: the
// addition order is unchanged, so this is bit-identical, it just stops pushing
// the accumulators through DRAM once per frame.
static bool merge_flush_pending() {
    if (g_merge_pending.empty()) return true;
    auto& c = ctx();
    if (!merge_enc_ensure()) {
        g_merge_pending.clear();
        merge_band_cmd_reset();
        return false;
    }
    MergeAccSlot& slot = g_merge_acc[g_merge_write_slot];
    id<MTLComputeCommandEncoder> enc = g_merge_enc;
    const uint32_t nf = (uint32_t)g_merge_pending.size();

    // Metal requires every declared binding to be set even when the loop will
    // not read it, so unused slots repeat the last real frame. ps[0] also has
    // to be valid because the kernel takes the band geometry from it.
    MergeCompParamsCPU ps[kMergeFuseMax];
    for (uint32_t i = 0; i < kMergeFuseMax; ++i)
        ps[i] = g_merge_pending[std::min<uint32_t>(i, nf - 1u)].p;

    [enc setBuffer:slot.num offset:0 atIndex:0];
    [enc setBuffer:slot.den offset:0 atIndex:1];
    [enc setBytes:ps length:sizeof(ps) atIndex:2];
    [enc setBytes:&nf length:sizeof(nf) atIndex:3];
    for (uint32_t i = 0; i < kMergeFuseMax; ++i) {
        const PendingMergeComp& e = g_merge_pending[std::min<uint32_t>(i, nf - 1u)];
        [enc setBuffer:e.img  offset:0 atIndex:4u + i];
        [enc setBuffer:e.flow offset:0 atIndex:8u + i];
        [enc setBuffer:e.cov  offset:0 atIndex:12u + i];
        [enc setBuffer:e.rob  offset:0 atIndex:16u + i];
        // Affine Jacobian (buffers 20-23), carried per frame since build 90 --
        // residency has been off since build 70, so this banded/online path is
        // the one that actually merges on device and it must apply the affine
        // itself. The flow buffer stands in as a non-null placeholder when the
        // frame has no affine model (ps[].affine_flow == 0, kernel never reads).
        [enc setBuffer:(e.affine ? e.affine : e.flow) offset:0 atIndex:20u + i];
        // Dense per-pixel flow (buffers 24-27). The flow buffer stands in as a
        // non-null placeholder when the frame has no dense field (ps[].dense_flow
        // == 0, kernel never reads it as half). Bound to a half* arg, which
        // Metal accepts as a raw byte reinterpretation that is never read.
        [enc setBuffer:(e.dense ? e.dense : e.flow) offset:0 atIndex:24u + i];
    }
    dispatch2(enc, c.pipe("merge_accumulate_comp_x4"), ps[0].Ws, ps[0].band_h);
    g_merge_pending.clear();
    return true;
}

static bool merge_frame_resident(int frame_id) {
    if (frame_id < 0) return false;
    for (const MergeFrameGpu& e : g_merge_frames) {
        if (e.key == frame_id && e.b_img && e.b_flow && e.b_rob) return true;
    }
    return false;
}

static id<MTLBuffer> ensure_sized(__strong id<MTLBuffer>& slot, size_t nbytes) {
    if (nbytes == 0) return nil;
    if (slot && slot.length >= nbytes) return slot;
    slot = buf(nullptr, nbytes);
    return slot;
}

static bool copy_into(id<MTLBuffer> slot, const f32* data, size_t nbytes) {
    if (!slot || !data || nbytes == 0 || slot.length < nbytes) return false;
    memcpy([slot contents], data, nbytes);
    return true;
}

// Dense per-pixel flow (Config::dense_flow_enabled) is fp16 and one buffer per
// frame, held in the frame cache through the whole merge, so a long burst could
// OOM/jetsam. Cap the total resident: over budget a frame simply gets no dense
// buffer and the merge falls back to its tile/affine flow for that frame --
// correct, just not per-pixel there. Reset per burst in metal_merge_begin_burst.
static size_t g_dense_resident_bytes = 0;
static constexpr size_t kDenseResidentBudget = 900ull * 1024ull * 1024ull;

// fp16 (dx,dy) buffer from a float dense field; nil if absent or over budget.
static id<MTLBuffer> build_dense_fp16(const FlowField& flow) {
    if (!flow.has_dense()) return nil;
    const size_t n = flow.dense.size();                 // dh*dw*2
    const size_t bytes = n * sizeof(__fp16);
    if (g_dense_resident_bytes + bytes > kDenseResidentBudget) return nil;
    std::vector<__fp16> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = (__fp16)flow.dense[i];
    id<MTLBuffer> b = buf(tmp.data(), bytes);
    if (b) g_dense_resident_bytes += bytes;
    return b;
}

// Upload a host CovField (4 floats per entry: xx, xy, yx, yy) packed to the 3-float
// layout the merge kernels already support (cov_stride 3 = xx, xy, yy; cov_at maps
// idx 3 -> slot 2). xy == yx, so the kernel reads exactly the same values: bit-
// identical merge, 25% less GPU memory per frame's covariances (~12 MB at 12MP)
// for every comparison frame cached through the merge and the reference. Packed
// straight into the shared buffer -- no host temporary.
static id<MTLBuffer> buf_cov3(const f32* cp, size_t n_floats4) {
    const size_t n = n_floats4 / 4;
    if (!cp || n == 0) return nil;
    id<MTLBuffer> b = buf(nullptr, n * 3 * sizeof(float));
    if (!b) return nil;
    float* d = (float*)[b contents];
    for (size_t i = 0; i < n; ++i) {
        d[3 * i + 0] = cp[4 * i + 0];
        d[3 * i + 1] = cp[4 * i + 1];
        d[3 * i + 2] = cp[4 * i + 3];
    }
    return b;
}

// Resolve comparison-frame GPU buffers. Prefer frame_key (>=0) so streamed
// scratch Images (same CPU pointer, new pixels) still hit across bands.
// Cache hit does not require CPU img/flow/rob pointers (skip disk reload).
static bool acquire_frame_gpu(const Image& img, const FlowField& flow,
                              const CovField& covs, const Image& rob, int frame_key,
                              __strong id<MTLBuffer>& b_img, __strong id<MTLBuffer>& b_flow,
                              __strong id<MTLBuffer>& b_cov, __strong id<MTLBuffer>& b_rob,
                              __strong id<MTLBuffer>& b_affine,
                              __strong id<MTLBuffer>& b_dense) {
    const f32* ip = img.data.empty() ? nullptr : img.data.data();
    const f32* fp = flow.flow.empty() ? nullptr : flow.flow.data();
    const f32* cp = covs.cov.empty() ? nullptr : covs.cov.data();
    const f32* rp = rob.data.empty() ? nullptr : rob.data.data();
    const f32* ap = flow.has_affine() ? flow.affine_jac.data() : nullptr;
    const size_t img_b = img.data.size() * sizeof(float);
    const size_t flow_b = flow.flow.size() * sizeof(float);
    const size_t cov_b = covs.cov.size() * sizeof(float);
    const size_t rob_b = rob.data.size() * sizeof(float);
    const size_t affine_b = ap ? flow.affine_jac.size() * sizeof(float) : 0;
    // GCam robustness (rob84s): the quarter-resolution frame weight is uploaded with the replica's fetch table appended
    // (rob84s_fetch_shared.h), which merge_comp_contrib reads when rob_output_res == 2
    auto rob_buffer = [&]() -> id<MTLBuffer> {
        if (rp && rob.c == 1 && rob.data.size() == (size_t)rob.h * (size_t)rob.w)
            if (const std::vector<float>* t = rob84s::tail_for_mask(rob.w, rob.h)) {
                id<MTLBuffer> b = buf(nullptr, rob_b + t->size() * sizeof(float));
                if (!b) return nil;
                memcpy([b contents], rp, rob_b);
                memcpy((uint8_t*)[b contents] + rob_b, t->data(), t->size() * sizeof(float));
                return b;
            }
        return buf(rp, rob_b);
    };

    auto finish = [&](MergeFrameGpu& e) -> bool {
        b_img = e.b_img;
        b_flow = e.b_flow;
        b_cov = e.b_cov;
        b_rob = e.b_rob;
        b_affine = e.b_affine;   // nil when the burst has no affine model
        b_dense = e.b_dense;     // nil when the frame has no dense field / over budget
        if (!b_cov) {
            static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
            b_cov = buf(kDummyCov, sizeof(kDummyCov));
            e.b_cov = b_cov;
        }
        return b_img && b_flow && b_rob && b_cov;
    };

    // Stable frame id: upload once, reuse for every band.
    if (frame_key >= 0) {
        for (MergeFrameGpu& e : g_merge_frames) {
            if (e.key != frame_key) continue;
            if (e.b_img && e.b_flow && e.b_rob) return finish(e);
            break;
        }
        // Miss — need host data to upload.
        if (!ip || !fp || !rp || img_b == 0 || flow_b == 0 || rob_b == 0) return false;
        auto upload_into = [&](MergeFrameGpu& e) -> bool {
            e.key = frame_key;
            e.lr_h = img.h;
            e.lr_w = img.w;
            e.rob_h = rob.h;
            e.rob_w = rob.w;
            e.rob_nch = std::max(1, rob.c);
            e.has_global_h = flow.has_global_h ? 1 : 0;
            for (int i = 0; i < 9; ++i) e.hmat[i] = flow.global_h[i];
            e.tile_off_x = flow.tile_off_x;
            e.tile_off_y = flow.tile_off_y;
            e.flow_ny = flow.ny;
            e.flow_nx = flow.nx;
            e.cov_h = covs.h;
            e.cov_w = covs.w;
            e.img = ip;
            e.flow = fp;
            e.cov = cp;
            e.rob = rp;
            e.affine = ap;
            e.img_b = img_b;
            e.flow_b = flow_b;
            e.cov_b = cov_b;
            e.rob_b = rob_b;
            e.affine_b = affine_b;
            e.b_img = buf(ip, img_b);
            e.b_flow = buf(fp, flow_b);
            e.b_cov = cov_b ? buf_cov3(cp, cov_b / sizeof(float)) : nil;
            e.b_rob = rob_buffer();
            e.b_affine = affine_b ? buf(ap, affine_b) : nil;
            e.b_dense = build_dense_fp16(flow);  // nil = absent/over budget -> tile fallback
            e.dense_w = flow.has_dense() ? flow.dense_w : 0;
            e.dense_h = flow.has_dense() ? flow.dense_h : 0;
            e.dense_sx = flow.dense_sx;
            e.dense_sy = flow.dense_sy;
            if (!e.b_img || !e.b_flow || !e.b_rob) return false;
            if (affine_b && !e.b_affine) return false;
            if (!e.b_cov) {
                static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
                e.b_cov = buf(kDummyCov, sizeof(kDummyCov));
                if (!e.b_cov) return false;
            }
            return finish(e);
        };
        for (MergeFrameGpu& e : g_merge_frames) {
            if (e.key == frame_key) return upload_into(e);
        }
        MergeFrameGpu e;
        g_merge_frames.push_back(e);
        return upload_into(g_merge_frames.back());
    }

    if (!ip || !fp || !rp || img_b == 0 || flow_b == 0 || rob_b == 0) return false;

    for (MergeFrameGpu& e : g_merge_frames) {
        if (e.key >= 0 || e.img != ip) continue;
        const bool same_aux = (e.flow == fp && e.cov == cp && e.rob == rp &&
                               e.img_b == img_b && e.flow_b == flow_b &&
                               e.cov_b == cov_b && e.rob_b == rob_b);
        if (same_aux && e.b_img && e.b_flow && e.b_rob)
            return finish(e);
        // Same img allocation, new contents/aux (legacy streamed path).
        if (!ensure_sized(e.b_img, img_b) || !copy_into(e.b_img, ip, img_b)) return false;
        e.b_flow = buf(fp, flow_b);
        e.b_cov = cov_b ? buf_cov3(cp, cov_b / sizeof(float)) : nil;
        e.b_rob = rob_buffer();
        e.b_affine = affine_b ? buf(ap, affine_b) : nil;
        e.b_dense = build_dense_fp16(flow);
        e.dense_w = flow.has_dense() ? flow.dense_w : 0;
        e.dense_h = flow.has_dense() ? flow.dense_h : 0;
        e.dense_sx = flow.dense_sx;
        e.dense_sy = flow.dense_sy;
        e.rob_h = rob.h;
        e.rob_w = rob.w;
        e.rob_nch = std::max(1, rob.c);
        e.has_global_h = flow.has_global_h ? 1 : 0;
        for (int i = 0; i < 9; ++i) e.hmat[i] = flow.global_h[i];
        e.tile_off_x = flow.tile_off_x;
        e.tile_off_y = flow.tile_off_y;
        e.flow = fp;
        e.cov = cp;
        e.rob = rp;
        e.affine = ap;
        e.img_b = img_b;
        e.flow_b = flow_b;
        e.cov_b = cov_b;
        e.rob_b = rob_b;
        e.affine_b = affine_b;
        if (!e.b_flow || !e.b_rob) return false;
        if (affine_b && !e.b_affine) return false;
        if (!e.b_cov) {
            static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
            e.b_cov = buf(kDummyCov, sizeof(kDummyCov));
            if (!e.b_cov) return false;
        }
        return finish(e);
    }

    MergeFrameGpu e;
    e.key = -1;
    e.lr_h = img.h;
    e.lr_w = img.w;
    e.rob_h = rob.h;
    e.rob_w = rob.w;
    e.rob_nch = std::max(1, rob.c);
    e.has_global_h = flow.has_global_h ? 1 : 0;
    for (int i = 0; i < 9; ++i) e.hmat[i] = flow.global_h[i];
    e.tile_off_x = flow.tile_off_x;
    e.tile_off_y = flow.tile_off_y;
    e.flow_ny = flow.ny;
    e.flow_nx = flow.nx;
    e.cov_h = covs.h;
    e.cov_w = covs.w;
    e.img = ip;
    e.flow = fp;
    e.cov = cp;
    e.rob = rp;
    e.affine = ap;
    e.img_b = img_b;
    e.flow_b = flow_b;
    e.cov_b = cov_b;
    e.rob_b = rob_b;
    e.affine_b = affine_b;
    e.b_img = buf(ip, img_b);
    e.b_flow = buf(fp, flow_b);
    e.b_cov = cov_b ? buf_cov3(cp, cov_b / sizeof(float)) : nil;
    e.b_rob = rob_buffer();
    e.b_affine = affine_b ? buf(ap, affine_b) : nil;
    e.b_dense = build_dense_fp16(flow);
    e.dense_w = flow.has_dense() ? flow.dense_w : 0;
    e.dense_h = flow.has_dense() ? flow.dense_h : 0;
    e.dense_sx = flow.dense_sx;
    e.dense_sy = flow.dense_sy;
    if (!e.b_img || !e.b_flow || !e.b_rob) return false;
    if (affine_b && !e.b_affine) return false;
    if (!e.b_cov) {
        static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
        e.b_cov = buf(kDummyCov, sizeof(kDummyCov));
        if (!e.b_cov) return false;
    }
    g_merge_frames.push_back(e);
    return finish(g_merge_frames.back());
}

static bool acquire_ref_gpu(const Image& img, const CovField& covs, const Image* acc_rob,
                            bool denoise, __strong id<MTLBuffer>& b_img,
                            __strong id<MTLBuffer>& b_cov, __strong id<MTLBuffer>& b_acc) {
    const f32* ip = img.data.data();
    const f32* cp = covs.cov.data();
    const f32* ap = (denoise && acc_rob) ? acc_rob->data.data() : nullptr;
    const size_t img_b = img.data.size() * sizeof(float);
    const size_t cov_b = covs.cov.size() * sizeof(float);
    const size_t acc_b = (denoise && acc_rob) ? acc_rob->data.size() * sizeof(float) : sizeof(float);
    if (!ip || img_b == 0) return false;

    if (g_merge_ref.img == ip && g_merge_ref.cov == cp && g_merge_ref.acc == ap &&
        g_merge_ref.img_b == img_b && g_merge_ref.cov_b == cov_b &&
        g_merge_ref.acc_b == acc_b && g_merge_ref.b_img) {
        b_img = g_merge_ref.b_img;
        b_cov = g_merge_ref.b_cov;
        b_acc = g_merge_ref.b_acc;
        if (!b_cov) {
            static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
            b_cov = buf(kDummyCov, sizeof(kDummyCov));
            g_merge_ref.b_cov = b_cov;
        }
        return b_img && b_cov && b_acc;
    }

    g_merge_ref.img = ip;
    g_merge_ref.cov = cp;
    g_merge_ref.acc = ap;
    g_merge_ref.img_b = img_b;
    g_merge_ref.cov_b = cov_b;
    g_merge_ref.acc_b = acc_b;
    g_merge_ref.b_img = buf(ip, img_b);
    g_merge_ref.b_cov = cov_b ? buf_cov3(cp, cov_b / sizeof(float)) : nil;
    if (denoise && ap)
        g_merge_ref.b_acc = buf(ap, acc_b);
    else {
        static float kDummyRob = 0.f;
        g_merge_ref.b_acc = buf(&kDummyRob, sizeof(float));
    }
    if (!g_merge_ref.b_img || !g_merge_ref.b_acc) return false;
    if (!g_merge_ref.b_cov) {
        static float kDummyCov[4] = {1.f, 0.f, 1.f, 0.f};   // cov_stride 3: xx, xy, yy
        g_merge_ref.b_cov = buf(kDummyCov, sizeof(kDummyCov));
        if (!g_merge_ref.b_cov) return false;
    }
    b_img = g_merge_ref.b_img;
    b_cov = g_merge_ref.b_cov;
    b_acc = g_merge_ref.b_acc;
    return true;
}

static bool readback_slot(int slot_i, Image& num_band, Image& den_band);
static bool metal_merge_wait_inflight_impl();

// Grow-only per-slot GPU accumulators. Zero via blit when the band CB opens.
static bool ensure_acc_buffers(size_t nelem, bool start_band) {
    const size_t bytes = nelem * sizeof(float);
    if (bytes == 0) return false;
    auto& c = ctx();
    if (start_band) {
        if (g_merge_online) {
            // Same slot for the whole burst, zeroed only on the first open.
            // No wait here: the caller flushes explicitly after each frame, and
            // waiting through metal_merge_wait_inflight_impl would read the
            // whole accumulator back once per frame.
            g_merge_write_slot = 0;
            if (!g_merge_online_zeroed) {
                g_merge_need_zero = true;
                g_merge_online_zeroed = true;
            }
        } else if (g_merge_single_slot) {
            // One slot only: always wait previous before reusing (saves ~2× GPU RAM).
            if (g_merge_inflight.cmd) {
                if (!metal_merge_wait_inflight_impl()) return false;
            }
            g_merge_write_slot = 0;
        } else {
            // Ping-pong: free slot may still be in flight for encode overlap.
            g_merge_write_slot ^= 1;
            if (g_merge_inflight.cmd && g_merge_inflight.slot == g_merge_write_slot) {
                if (!metal_merge_wait_inflight_impl()) return false;
            }
        }
        // Banded opens a command buffer per band and accumulates every frame
        // into it, so "new command buffer" and "zero the accumulator" mean the
        // same thing there. Online commits after each frame -- it has to, or the
        // frame's GPU buffers cannot be freed -- so start_band is true on every
        // single frame, and zeroing here wiped everything merged so far. Each
        // frame erased its predecessors and only the reference, merged last,
        // survived into the output. The online branch above zeroes once.
        if (!g_merge_online) g_merge_need_zero = true;
    }
    MergeAccSlot& slot = g_merge_acc[g_merge_write_slot];
    if (!slot.num || !slot.den || slot.capacity < bytes) {
        slot.num = [c.device newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
        slot.den = [c.device newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
        slot.capacity = (slot.num && slot.den) ? bytes : 0;
        if (!slot.capacity) return false;
        g_merge_need_zero = true;
    }
    slot.bytes = bytes;
    return true;
}

static bool readback_slot(int slot_i, Image& num_band, Image& den_band) {
    if (slot_i < 0 || slot_i > 1) return false;
    MergeAccSlot& slot = g_merge_acc[slot_i];
    if (!slot.num || !slot.den) return false;
    const size_t bytes = slot.bytes;
    if (num_band.data.size() * sizeof(float) < bytes ||
        den_band.data.size() * sizeof(float) < bytes)
        return false;
    memcpy(num_band.data.data(), [slot.num contents], bytes);
    memcpy(den_band.data.data(), [slot.den contents], bytes);
    return true;
}

// Wait + readback the in-flight band into the Image* captured at commit time.
static bool metal_merge_wait_inflight_impl() {
    if (!g_merge_inflight.cmd) return true;
    [g_merge_inflight.cmd waitUntilCompleted];
    const bool ok = (g_merge_inflight.cmd.status == MTLCommandBufferStatusCompleted);
    Image* num = g_merge_inflight.num;
    Image* den = g_merge_inflight.den;
    const int slot = g_merge_inflight.slot;
    g_merge_inflight = {};
    if (!ok || !num || !den) return false;
    return readback_slot(slot, *num, *den);
}

} // namespace

bool metal_merge_has_frame(int frame_id) {
    return merge_frame_resident(frame_id);
}

bool metal_merge_wait_inflight() {
    return metal_merge_wait_inflight_impl();
}

void metal_merge_release_frame(int frame_id) {
    // acquire_frame_gpu caches uploads by frame id so every band can reuse
    // them. Online uses each frame exactly once, so without this the cache
    // would keep growing and the working set would still scale with the burst,
    // which is the whole thing online mode exists to avoid.
    for (size_t i = 0; i < g_merge_frames.size(); ++i) {
        if (g_merge_frames[i].key != frame_id) continue;
        g_merge_frames.erase(g_merge_frames.begin() + (long)i);
        return;
    }
}

void metal_merge_begin_online(int out_h, int out_w, int nch) {
    g_online_h = out_h;
    g_online_w = out_w;
    g_online_nch = nch;
    // Resolve anything banded still in flight before the accumulator changes
    // meaning, or its readback would land in a band image that has gone.
    (void)metal_merge_wait_inflight_impl();
    merge_band_cmd_reset();
    g_merge_online = true;
    g_merge_online_zeroed = false;
    g_merge_write_slot = 0;
    g_merge_need_zero = false;
}

// Accumulator slots are grow-only and shared with the banded path, so they are
// dropped rather than resized. Assigning {} nils the strong buffer refs, which
// under ARC releases them.
static void merge_release_acc_slots() {
    g_merge_acc[0] = {};
    g_merge_acc[1] = {};
    // Pooled band-sized 16-bit output (23.2MB at 48MP) goes with them: it is
    // merge-time only, and holding it across shots spends jetsam headroom the
    // next burst needs.
    auto& c = ctx();
    for (int i = 0; i < 2; ++i) {
        c.norm_out[i] = nil;
        c.norm_out_b[i] = 0;
    }
    c.merge_prev = nil;
    c.merge_prev_b = 0;
}

void metal_merge_end_online() {
    // Release the accumulator with the burst instead of leaving it for the next
    // begin_burst to clear. Online sizes it to the whole output -- 22MB per
    // output megapixel, ~1.1GB at 48MP -- so holding it until the following
    // capture meant the app idled at over a gigabyte, and every shot after the
    // first began with that much of the jetsam budget already spent. Measured:
    // burst:begin 1247.7MB against a ~150MB app, and the matching -1150MB drop
    // did not appear until begin_burst, one whole burst later.
    //
    // Safe at this point: flush_online commits and waits, so nothing is queued
    // against these buffers, and every caller has finished reading the mapping
    // from metal_merge_map_online -- the output path calls this only after the
    // encode loop, the rest are error exits that return immediately. The wait
    // and reset mirror begin_burst, which frees the same slots, and cover the
    // error paths that arrive with a band command buffer still open.
    (void)metal_merge_wait_inflight_impl();
    merge_band_cmd_reset();
    merge_release_acc_slots();
    g_merge_online = false;
    g_merge_online_zeroed = false;
    g_online_h = g_online_w = g_online_nch = 0;
}

bool metal_merge_map_online(const float** num, const float** den, size_t* nelem) {
    if (!g_merge_online || !num || !den) return false;
    if (!metal_merge_flush_online()) return false;
    if (!g_merge_online_zeroed) return false;      // nothing ever accumulated
    MergeAccSlot& slot = g_merge_acc[0];
    if (!slot.num || !slot.den) return false;
    // MTLResourceStorageModeShared: the contents are already CPU addressable, so
    // handing back the pointer instead of memcpying into a host image saves a
    // second copy of the largest allocation in the pipeline. Same bytes.
    *num = (const float*)[slot.num contents];
    *den = (const float*)[slot.den contents];
    if (nelem) *nelem = (size_t)g_online_h * (size_t)g_online_w * (size_t)g_online_nch;
    return *num != nullptr && *den != nullptr;
}

// Normalize straight out of the online accumulator. See the header: this exists
// because the pointer form below has to be given host pointers and therefore
// copies the accumulator into fresh buffers, which for a 48MP output is 232MB of
// allocate-and-copy per band.
bool metal_normalize_online_rows_rgb16(int y0, int bh, int Ws, int nch,
                                      const Config& cfg, const uint16_t** out_rows) {
    if (out_rows) *out_rows = nullptr;
    if (!out_rows || !metal_gpu_init()) return false;
    if (!g_merge_online) return false;
    if (y0 < 0 || bh <= 0 || Ws <= 0 || nch < 1) return false;
    MergeAccSlot& slot = g_merge_acc[0];
    if (!slot.num || !slot.den) return false;

    const size_t row_elems = (size_t)Ws * (size_t)nch;
    // Always a multiple of 4 bytes, which is what setBuffer:offset: requires.
    const size_t off_bytes = (size_t)y0 * row_elems * sizeof(float);
    const size_t span_bytes = (size_t)bh * row_elems * sizeof(float);
    if (off_bytes + span_bytes > slot.bytes) return false;

    auto& c = ctx();
    const size_t out_bytes = (size_t)bh * (size_t)Ws * 3u * sizeof(uint16_t);
    id<MTLBuffer> b_out = c.scratch(c.norm_out[0], c.norm_out_b[0], out_bytes);
    if (!b_out) return false;

    const MergeNormParamsCPU p = merge_norm_params(bh, Ws, nch, cfg);
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) return false;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setBuffer:slot.num offset:off_bytes atIndex:0];
    [enc setBuffer:slot.den offset:off_bytes atIndex:1];
    [enc setBuffer:b_out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    dispatch2(enc, c.pipe("merge_normalize_rgb16"), (NSUInteger)Ws, (NSUInteger)bh);
    [enc endEncoding];
    prof_tag_gpu(cmd, "merge:normalize-rgb16");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;

    *out_rows = (const uint16_t*)[b_out contents];
    return *out_rows != nullptr;
}


// ---------------------------------------------------------------------------
// Fused band merge. See metal_gpu.h.
// ---------------------------------------------------------------------------
static id<MTLBuffer> g_fused_diag = nil;
static constexpr uint32_t kFusedDiagSlots = 14u;

// The preview samples the fused kernel wrote, as normalized camera RGB in
// [prev_h][prev_w][3]. Cleared by reset, filled across the band loop.
const float* metal_merge_fused_preview() {
    auto& c = ctx();
    return c.merge_prev ? (const float*)[c.merge_prev contents] : nullptr;
}

void metal_merge_fused_reset_diag() {
    if (!metal_gpu_init()) return;
    auto& c = ctx();
    if (!g_fused_diag) {
        g_fused_diag = buf(nullptr, kFusedDiagSlots * sizeof(uint32_t));
    }
    if (!g_fused_diag) return;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = cmd ? [cmd blitCommandEncoder] : nil;
    if (!blit) return;
    [blit fillBuffer:g_fused_diag
               range:NSMakeRange(0, kFusedDiagSlots * sizeof(uint32_t))
               value:0];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
}

bool metal_merge_fused_read_diag(AccumDiag& diag, size_t pixels) {
    if (!g_fused_diag) return false;
    const uint32_t* v = (const uint32_t*)[g_fused_diag contents];
    if (!v) return false;
    // `pixels` is the output size: the kernel only counts anomalies, so counting
    // every pixel with an atomic would have cost more than the merge.
    diag.pixels += pixels;
    for (int ch = 0; ch < 3; ++ch) {
        diag.den_zero[ch]       += v[ch];
        diag.den_tiny[ch]       += v[3 + ch];
        diag.den_nonfinite[ch]  += v[6 + ch];
        diag.num_nonfinite[ch]  += v[9 + ch];
    }
    diag.only_green   += v[12];
    diag.rgb_all_zero += v[13];
    return true;
}

// Why the last metal_merge_band_fused refused. Every early exit below is a
// different bug that reaches the user as one message, and that message said
// "memory?" -- which cost real debugging time on a burst that had 1.5GB free.
static const char* g_fused_refusal = "";

const char* metal_merge_fused_refusal() {
    return (g_fused_refusal && *g_fused_refusal) ? g_fused_refusal : "none";
}

#define FUSED_REFUSE(why) do { g_fused_refusal = (why); return false; } while (0)

bool metal_merge_band_fused(const int* comp_slots, int n_comp, int ref_slot,
                            int y0, int bh, int Hs, int Ws, int nch,
                            int tile_size, const Config& cfg,
                            int prev_step, int prev_h, int prev_w, float prev_scale,
                            int out_slot, const uint16_t** out_rows) {
    g_fused_refusal = "";
    if (out_rows) *out_rows = nullptr;
    if (!out_rows) FUSED_REFUSE("out_rows null");
    if (!metal_gpu_init()) FUSED_REFUSE("gpu init");
    if (!g_bf.open || !g_bf.raws || !g_bf.covs || !g_bf.robs || !g_bf.flows)
        FUSED_REFUSE("residency closed");
    if (n_comp < 0 || y0 < 0 || bh <= 0 || Ws <= 0 || nch < 1)
        FUSED_REFUSE("band geometry");
    // The reference needs its plane and its covariances; it never has a mask or a
    // flow field, so metal_frame_merge_ready is the wrong test for it.
    if (!g_bf.valid_slot(ref_slot)) FUSED_REFUSE("ref slot invalid");
    if (!g_bf.have_raw[(size_t)ref_slot]) FUSED_REFUSE("ref raw slice unset");
    if (!g_bf.have_cov[(size_t)ref_slot]) FUSED_REFUSE("ref cov slice unset");
    // accumulate_ref's overwrite rule can only fire with the adaptive denoiser,
    // which this build never enables (robustness_denoise is always 0 below).
    // Discarding the comparison contributions would have no meaning here anyway:
    // by that point they are already summed in registers.

    auto& c = ctx();
    id<MTLComputePipelineState> pipe = c.pipe("merge_band_fused");
    if (!pipe) FUSED_REFUSE("no merge_band_fused pipeline");

    const size_t out_bytes = (size_t)bh * (size_t)Ws * 3u * sizeof(uint16_t);
    const int os = (out_slot & 1);
    id<MTLBuffer> b_out = c.scratch(c.norm_out[os], c.norm_out_b[os], out_bytes);
    if (!b_out) FUSED_REFUSE("out16 alloc");
    if (!g_fused_diag) g_fused_diag = buf(nullptr, kFusedDiagSlots * sizeof(uint32_t));
    if (!g_fused_diag) FUSED_REFUSE("diag alloc");

    // One params entry per comparison frame. Geometry fields are identical across
    // frames -- merge_comp_contrib reads band_h / Ws / y0 / nch from whichever
    // entry it is given, and the kernel takes the dispatch bounds from the
    // normalise params -- so they are filled the same way for every slot.
    std::vector<MergeCompParamsCPU> ps;
    ps.reserve((size_t)std::max(1, n_comp));
    for (int i = 0; i < n_comp; ++i) {
        const int slot = comp_slots[i];
        if (!metal_frame_merge_ready(slot)) {
            // Which of the four is missing, not just that one is.
            static char why[96];
            const bool vs = g_bf.valid_slot(slot);
            std::snprintf(why, sizeof(why),
                          "comp slot %d not ready (valid %d raw %d cov %d rob %d flow %d)",
                          slot, vs ? 1 : 0,
                          vs ? g_bf.have_raw[(size_t)slot] : 0,
                          vs ? g_bf.have_cov[(size_t)slot] : 0,
                          vs ? g_bf.have_rob[(size_t)slot] : 0,
                          vs ? g_bf.have_flow[(size_t)slot] : 0);
            FUSED_REFUSE(why);
        }
        MergeCompParamsCPU p{};
        p.band_h = (uint32_t)bh;
        p.Ws = (uint32_t)Ws;
        p.y0 = (uint32_t)y0;
        p.lr_h = (uint32_t)g_bf.raw_h;
        p.lr_w = (uint32_t)g_bf.raw_w;
        p.rob_h = (uint32_t)g_bf.rob_h;
        p.rob_w = (uint32_t)g_bf.rob_w;
        p.flow_ny = (uint32_t)g_bf.flow_ny;
        p.flow_nx = (uint32_t)g_bf.flow_nx;
        p.cov_h = (uint32_t)g_bf.cov_h;
        p.cov_w = (uint32_t)g_bf.cov_w;
        p.nch = (uint32_t)nch;
        p.bayer = cfg.bayer_mode ? 1u : 0u;
        p.iso = (cfg.kernel == KernelShape::Iso) ? 1u : 0u;
        p.tile_size = (uint32_t)tile_size;
        p.scale = cfg.scale;
        p.cfa00 = cfg.cfa.p[0][0];
        p.cfa01 = cfg.cfa.p[0][1];
        p.cfa10 = cfg.cfa.p[1][0];
        p.cfa11 = cfg.cfa.p[1][1];
        // Decided from the mask's ACTUAL dimensions, not the config flag -- the
        // raw-resolution path can silently fall back. Same test as
        // merge_comp_band_metal.
        p.raw_res_robustness =
            (p.rob_h == p.lr_h && p.rob_w == p.lr_w) ? 1u : 0u;
        // gcam_sabre_merge_res: mask at the output grid (lr * scale) -> read 1:1.
        p.rob_output_res =
            (p.rob_h == (uint32_t)std::llround((double)p.lr_h * (double)p.scale) &&
             p.rob_w == (uint32_t)std::llround((double)p.lr_w * (double)p.scale)) ? 1u : 0u;
        if (cfg.rob84s_mask_uv) p.rob_output_res = 2u;   // rob84s: quarter-res mask, bilinear at the output uv
        p.gcam_kernel = cfg.gcam_sabre_kernel ? 1u : 0u;
        p.flow_bilinear = cfg.gcam_flow_bilinear_active() ? 1u : 0u;   // gcam_sabre_flow_bilinear
        // robustness_guide_res_bilinear: bilinear fetch = the guide-res mask's
        // upsample to the merge grid.
        p.rob_bilinear = (cfg.merge_robustness_bilinear || cfg.robustness_guide_res_bilinear || cfg.gcam_sabre_merge_res || (cfg.gcam_sabre_bilinear_upscale && !cfg.gcam_sabre_raw_res)) ? 1u : 0u;
        p.cov_stride = g_bf.cov_stride;
        p.img_off  = (uint32_t)bf_raw_off(slot);
        p.flow_off = (uint32_t)bf_flow_off(slot);
        if (g_bf.tile_off.size() >= (size_t)(slot + 1) * 2u) {
            p.tile_off_x = g_bf.tile_off[(size_t)slot * 2u];
            p.tile_off_y = g_bf.tile_off[(size_t)slot * 2u + 1u];
        }
        p.cov_off  = (uint32_t)bf_cov_off(slot);
        p.rob_off  = (uint32_t)bf_rob_off(slot);
        p.affine_flow = cfg.affine_flow_enabled ? 1u : 0u;
        p.affine_off  = (uint32_t)bf_affine_off(slot);
        p.use_homography = (g_bf.have_homography.size() > (size_t)slot &&
                            g_bf.have_homography[(size_t)slot]) ? 1u : 0u;
        if (g_bf.homography.size() >= (size_t)(slot + 1) * 9u)
            for (int i = 0; i < 9; ++i) p.hmat[i] = g_bf.homography[(size_t)slot * 9u + i];
        // Resident rob slice stride already folds in rob_nch (bf_reserve), so
        // rob_off above lands on the right frame; tell the kernel the channel count.
        p.rob_nch = (uint32_t)std::max(1, g_bf.rob_nch);
        ps.push_back(p);
    }
    // Metal still requires the params binding to be non-empty.
    if (ps.empty()) {
        MergeCompParamsCPU p{};
        p.band_h = (uint32_t)bh;
        p.Ws = (uint32_t)Ws;
        p.nch = (uint32_t)nch;
        ps.push_back(p);
    }
    const uint32_t nframes = (uint32_t)std::max(0, n_comp);

    // Reference params: the same values merge_ref_band_metal fills, with the
    // adaptive denoiser off as it always is on this build.
    MergeRefParamsCPU rp{};
    rp.band_h = (uint32_t)bh;
    rp.Ws = (uint32_t)Ws;
    rp.y0 = (uint32_t)y0;
    rp.lr_h = (uint32_t)g_bf.raw_h;
    rp.lr_w = (uint32_t)g_bf.raw_w;
    rp.cov_h = (uint32_t)g_bf.cov_h;
    rp.cov_w = (uint32_t)g_bf.cov_w;
    rp.acc_h = 1u;
    rp.acc_w = 1u;
    rp.nch = (uint32_t)nch;
    rp.bayer = cfg.bayer_mode ? 1u : 0u;
    rp.iso = (cfg.kernel == KernelShape::Iso) ? 1u : 0u;
    rp.robustness_denoise = 0u;
    rp.rad_max = 0u;
    rp.scale = cfg.scale;
    rp.max_multiplier = 1.f;
    rp.burst_frames = (float)cfg.burst_frame_count;
    rp.adaptive = 0u;
    rp.max_frame_count = 0.f;
    rp.cfa00 = cfg.cfa.p[0][0];
    rp.cfa01 = cfg.cfa.p[0][1];
    rp.cfa10 = cfg.cfa.p[1][0];
    rp.cfa11 = cfg.cfa.p[1][1];
    rp.raw_res_robustness = 0u;
    rp.cov_stride = g_bf.cov_stride;
    rp.gcam_kernel = cfg.gcam_sabre_kernel ? 1u : 0u;
    rp.uv_center = cfg.rob84s_mask_uv ? 1u : 0u;
    id<MTLBuffer> b_ref_demo = ref_fallback_bind(rp, cfg, g_bf.affines);

    MergeNormParamsCPU np = merge_norm_params(bh, Ws, nch, cfg);
    np.y0 = (uint32_t)y0;
    np.prev_step = (uint32_t)std::max(0, prev_step);
    np.prev_h = (uint32_t)std::max(0, prev_h);
    np.prev_w = (uint32_t)std::max(0, prev_w);
    np.prev_scale = prev_scale;

    // Pooled preview target: the whole thumbnail, written sparsely across bands
    // and read once at the end. ph*pw*3 floats -- under a megabyte at any preview
    // size this app uses.
    const size_t prev_bytes =
        (size_t)std::max(1, prev_h) * (size_t)std::max(1, prev_w) * 3u * sizeof(float);
    id<MTLBuffer> b_prev = c.scratch(c.merge_prev, c.merge_prev_b, prev_bytes);
    if (!b_prev) FUSED_REFUSE("preview alloc");
    // Bands write the preview sparsely, so it has to start clean or a previous
    // burst's samples would show through wherever this one writes nothing. Safe
    // on the CPU here: each band waits for its own dispatch before returning, so
    // nothing is in flight against this buffer.
    if (y0 == 0) memset([b_prev contents], 0, prev_bytes);

    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    if (!cmd) FUSED_REFUSE("command buffer");
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) FUSED_REFUSE("encoder");
    [enc setBuffer:b_out offset:0 atIndex:0];
    [enc setBytes:ps.data() length:ps.size() * sizeof(MergeCompParamsCPU) atIndex:1];
    [enc setBytes:&nframes length:sizeof(nframes) atIndex:2];
    [enc setBuffer:g_bf.raws offset:0 atIndex:3];
    [enc setBuffer:g_bf.flows offset:0 atIndex:4];
    [enc setBuffer:g_bf.covs offset:0 atIndex:5];
    [enc setBuffer:g_bf.robs offset:0 atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    // The reference is reached by offset, so the kernel indexes it from zero.
    [enc setBuffer:g_bf.raws offset:bf_raw_off(ref_slot) * sizeof(float) atIndex:8];
    [enc setBuffer:g_bf.covs offset:bf_cov_off(ref_slot) * sizeof(float) atIndex:9];
    // acc_rob is dead on this path (robustness_denoise == 0) but must be bound.
    [enc setBuffer:g_bf.robs offset:0 atIndex:10];
    [enc setBytes:&np length:sizeof(np) atIndex:11];
    [enc setBuffer:g_fused_diag offset:0 atIndex:12];
    [enc setBuffer:b_prev offset:0 atIndex:13];
    [enc setBuffer:g_bf.affines offset:0 atIndex:14];
    // Dense per-pixel flow (buffer 15): the resident fused path does not support
    // dense (a per-pixel field for every frame as a burst-wide slice is
    // infeasible), and residency is off whenever dense is on (force-host), so
    // ps[].dense_flow stays 0 here and this buffer is a never-read placeholder.
    [enc setBuffer:g_bf.affines offset:0 atIndex:15];
    // Demosaiced-reference fallback plane (placeholder when off; unread then).
    [enc setBuffer:b_ref_demo offset:0 atIndex:16];
    dispatch2(enc, pipe, (NSUInteger)Ws, (NSUInteger)bh);
    [enc endEncoding];
    prof_tag_gpu(cmd, "merge:band-fused");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        static char why[128];
        std::snprintf(why, sizeof(why), "gpu status %ld%s%s", (long)cmd.status,
                      cmd.error ? ": " : "",
                      cmd.error ? cmd.error.localizedDescription.UTF8String : "");
        FUSED_REFUSE(why);
    }

    (void)Hs;
    *out_rows = (const uint16_t*)[b_out contents];
    if (!*out_rows) FUSED_REFUSE("out16 contents null");
    return true;
}

#undef FUSED_REFUSE

bool metal_merge_flush_online() {
    if (!g_merge_online) return false;
    if (!g_merge_band_cmd) return true;
    if (!merge_flush_pending()) { merge_band_cmd_reset(); return false; }
    merge_enc_close();
    prof_tag_gpu(g_merge_band_cmd, "merge:online-cb");
    id<MTLCommandBuffer> cmd = g_merge_band_cmd;
    [cmd commit];
    // Wait rather than pipeline: the point of committing per frame is to free
    // that frame's GPU buffers, which cannot happen while its work is queued.
    [cmd waitUntilCompleted];
    const bool ok = (cmd.status == MTLCommandBufferStatusCompleted);
    merge_band_cmd_reset();
    return ok;
}


void metal_merge_set_single_acc_slot(bool enabled) {
    g_merge_single_slot = enabled;
}

void metal_invalidate_sticky_grey() {
    if (!metal_gpu_init()) return;
    auto& c = ctx();
    c.sticky_grey = nil;
    c.sticky_grey_h = c.sticky_grey_w = 0;
}

void metal_trim_analyze_scratch() {
    auto& c = ctx();
    c.kern_raw = nil; c.kern_vst = nil; c.kern_grey = nil;
    c.kern_grad = nil; c.kern_cov = nil;
    c.kern_raw_b = c.kern_vst_b = c.kern_grey_b = 0;
    c.kern_grad_b = c.kern_cov_b = 0;
    c.l2[0] = {};
    c.l2[1] = {};
    // Grey-FFT pools are analyze-only (~190MB at 12MP); merge must not inherit them.
    c.fft_in = nil; c.fft_c0 = nil; c.fft_out = nil;
    c.fft_in_b = c.fft_c0_b = c.fft_out_b = 0;
    c.fft_pp = nil;
    c.fft_pp_b = 0;
    c.scratch_cols = nil;
    c.scratch_cols_bytes = 0;
    c.sticky_grey = nil;
    c.sticky_grey_h = c.sticky_grey_w = 0;
    for (int i = 0; i < MetalCtx::kIcaSlots; ++i) c.ica[i] = {};
    c.ica_next = 0;
    for (int i = 0; i < MetalCtx::kRefLevelSlots; ++i) c.ref_level[i] = {};
    c.ref_level_next = 0;
    clear_rob_ref_gpu();
}

void metal_merge_begin_burst(bool trim_analyze_scratch) {
    (void)metal_merge_wait_inflight_impl();
    merge_band_cmd_reset();
    // Clear online state here rather than trusting every exit path to do it.
    // Leaking it would make the next banded merge take its dispatch geometry
    // from the previous burst's output size, which is silent corruption.
    g_merge_online = false;
    g_merge_online_zeroed = false;
    g_online_h = g_online_w = g_online_nch = 0;
    g_merge_frames.clear();
    g_dense_resident_bytes = 0;   // dense buffers went with the frame cache
    g_merge_ref = {};
    // First band XORs to slot 0 when double-buffered.
    g_merge_write_slot = g_merge_single_slot ? 0 : 1;
    g_merge_need_zero = false;
    // Drop previous burst's grow-only acc slots (1× bands can be hundreds of MB;
    // keeping them across shots causes jetsam on the next full-res merge).
    // end_online now frees them as soon as the online output is encoded, so for
    // that path this is only a backstop; the banded path still has no end hook
    // and relies on this, one burst late.
    merge_release_acc_slots();
    // Drop analyze scratch so merge prefetch is not fighting L2/Alg. 5 temps.
    // Skipped when the caller opens the frame table before analysis: this also
    // clears the reference robustness statistics, whose host copy has already
    // been released by then.
    if (trim_analyze_scratch) metal_trim_analyze_scratch();
}

bool metal_merge_prefetch_frame(const Image& comp_raw, const FlowField& flow,
                                const CovField& covs, const Image& robustness,
                                int frame_id) {
    if (!metal_gpu_init() || frame_id < 0) return false;
    if (comp_raw.h <= 0 || comp_raw.w <= 0) return false;
    id<MTLBuffer> b_img = nil, b_flow = nil, b_cov = nil, b_rob = nil,
                  b_affine = nil, b_dense = nil;
    return acquire_frame_gpu(comp_raw, flow, covs, robustness, frame_id,
                             b_img, b_flow, b_cov, b_rob, b_affine, b_dense);
}

bool merge_comp_band_metal(const Image& comp_raw, const FlowField& flow,
                           const CovField& covs, const Image& robustness,
                           int tile_size, Image& num_band, Image& den_band,
                           int y0, const Config& cfg, int frame_id) {
    if (!metal_gpu_init()) return false;
    const int acc_h = g_merge_online ? g_online_h : num_band.h;
    const int acc_w = g_merge_online ? g_online_w : num_band.w;
    const int acc_c = g_merge_online ? g_online_nch : num_band.c;
    if (acc_h <= 0 || acc_w <= 0 || acc_c <= 0) return false;
    const bool resident = merge_frame_resident(frame_id);
    if (!resident && (comp_raw.h <= 0 || comp_raw.w <= 0)) return false;
    auto& c = ctx();

    // New band when no CB is open (previous band finished / burst begin).
    const bool start_band = (g_merge_band_cmd == nil);

    if (!ensure_acc_buffers((size_t)acc_h * acc_w * acc_c, start_band)) return false;

    id<MTLBuffer> b_img = nil, b_flow = nil, b_cov = nil, b_rob = nil,
                  b_affine = nil, b_dense = nil;
    if (!acquire_frame_gpu(comp_raw, flow, covs, robustness, frame_id,
                           b_img, b_flow, b_cov, b_rob, b_affine, b_dense))
        return false;

    MergeCompParamsCPU p{};
    p.cov_stride = 3u;   // acquire_frame_gpu uploads covariances packed (buf_cov3)
    p.band_h = (uint32_t)acc_h;
    p.Ws = (uint32_t)acc_w;
    p.y0 = (uint32_t)y0;
    p.nch = (uint32_t)acc_c;
    p.bayer = cfg.bayer_mode ? 1u : 0u;
    p.iso = (cfg.kernel == KernelShape::Iso) ? 1u : 0u;
    p.tile_size = (uint32_t)tile_size;
    p.scale = cfg.scale;
    p.cfa00 = cfg.cfa.p[0][0];
    p.cfa01 = cfg.cfa.p[0][1];
    p.cfa10 = cfg.cfa.p[1][0];
    p.cfa11 = cfg.cfa.p[1][1];
    // Derived from R's ACTUAL dimensions once BOTH branches below have filled
    // lr_* and rob_*, never from the config flag: the raw-res path silently
    // falls back to guide resolution when the reference's Dodgson-upscaled
    // stats are missing, so the flag can say "raw" while the mask is guide.
    // See accumulate_comp in merge.cpp.
    p.flow_bilinear = cfg.gcam_flow_bilinear_active() ? 1u : 0u;   // gcam_sabre_flow_bilinear
    // robustness_guide_res_bilinear: bilinear fetch of the guide-res mask = its
    // upsample to the merge grid.
    p.rob_bilinear = (cfg.merge_robustness_bilinear || cfg.robustness_guide_res_bilinear || cfg.gcam_sabre_merge_res || (cfg.gcam_sabre_bilinear_upscale && !cfg.gcam_sabre_raw_res)) ? 1u : 0u;

    if (comp_raw.h > 0 && comp_raw.w > 0) {
        p.lr_h = (uint32_t)comp_raw.h;
        p.lr_w = (uint32_t)comp_raw.w;
        p.rob_h = (uint32_t)robustness.h;
        p.rob_w = (uint32_t)robustness.w;
        p.rob_nch = (uint32_t)std::max(1, robustness.c);
        p.flow_ny = (uint32_t)flow.ny;
        p.flow_nx = (uint32_t)flow.nx;
        p.cov_h = covs.h > 0 ? (uint32_t)covs.h : 1u;
        p.cov_w = covs.w > 0 ? (uint32_t)covs.w : 1u;
    } else {
        const MergeFrameGpu* hit = nullptr;
        for (const MergeFrameGpu& e : g_merge_frames) {
            if (e.key == frame_id && e.b_img) { hit = &e; break; }
        }
        if (!hit || hit->lr_h <= 0 || hit->lr_w <= 0) return false;
        p.lr_h = (uint32_t)hit->lr_h;
        p.lr_w = (uint32_t)hit->lr_w;
        p.rob_h = (uint32_t)std::max(1, hit->rob_h);
        p.rob_w = (uint32_t)std::max(1, hit->rob_w);
        p.rob_nch = (uint32_t)std::max(1, hit->rob_nch);
        p.flow_ny = (uint32_t)std::max(1, hit->flow_ny);
        p.flow_nx = (uint32_t)std::max(1, hit->flow_nx);
        p.cov_h = hit->cov_h > 0 ? (uint32_t)hit->cov_h : 1u;
        p.cov_w = hit->cov_w > 0 ? (uint32_t)hit->cov_w : 1u;
    }
    // AFTER the branch, so the cached-frame case gets it too. It used to sit
    // inside the host-supplied branch only, leaving the flag at its initial 0
    // whenever the frame was already resident -- which is the common path, not
    // the rare one: pipeline_paths.cpp calls merge_comp_band with an empty
    // comp_raw for every frame metal_merge_has_frame already holds. The kernel
    // then applied the guide-lattice conversion (lr - 0.5)/2 to a
    // raw-resolution mask, so every pixel was graded by R at HALF its own
    // coordinates -- the mask's top-left quadrant stretched over the whole
    // frame. rob_h is the full raw height there, so nothing clamped and nothing
    // looked wrong. Invisible with a guide mask, where 0 is correct anyway.
    p.raw_res_robustness =
        (p.rob_h == p.lr_h && p.rob_w == p.lr_w) ? 1u : 0u;
    // gcam_sabre_merge_res: mask at the output grid (lr * scale) -> read 1:1.
    p.rob_output_res =
        (p.rob_h == (uint32_t)std::llround((double)p.lr_h * (double)p.scale) &&
         p.rob_w == (uint32_t)std::llround((double)p.lr_w * (double)p.scale)) ? 1u : 0u;
    if (cfg.rob84s_mask_uv) p.rob_output_res = 2u;   // rob84s: quarter-res mask, bilinear at the output uv
    p.gcam_kernel = cfg.gcam_sabre_kernel ? 1u : 0u;
    // Global pre-align homography: the comp pixels are fetched at comp_pos =
    // H*(lr+flow). Without it a pre-aligned burst is fetched in the wrong pose ->
    // ghosted/blurred output. The direct call has the frame's flow in hand, but
    // the PREFETCH path uploads the frame then clears the host flow, so the
    // deferred merge arrives with an empty flow arg -- then H has to come from the
    // cache entry captured at upload (acquire_frame_gpu). Identity when no global
    // transform was estimated, so pre-align-off is unchanged.
    bool hg = flow.has_global_h;
    const float* H = flow.global_h;
    if (!hg && frame_id >= 0) {
        for (const MergeFrameGpu& e : g_merge_frames)
            if (e.key == frame_id) { hg = (e.has_global_h != 0); H = e.hmat; break; }
    }
    p.use_homography = hg ? 1u : 0u;
    for (int i = 0; i < 9; ++i) p.hmat[i] = H[i];
    // the frame's flow-grid offset: from the live flow, or the cache entry when the prefetch path cleared it
    int tox = flow.tile_off_x, toy = flow.tile_off_y;
    if (flow.flow.empty() && frame_id >= 0) {
        for (const MergeFrameGpu& e : g_merge_frames)
            if (e.key == frame_id) { tox = e.tile_off_x; toy = e.tile_off_y; break; }
    }
    p.tile_off_x = tox;
    p.tile_off_y = toy;
    // Per-tile affine (Config::affine_flow_enabled) on the banded/online merge --
    // the path that actually runs with residency off. b_affine comes from
    // acquire_frame_gpu (and so from the cache entry on the prefetch path, the
    // same way hmat does). affine_off is 0 here: the banded path binds one
    // buffer per frame, unlike the resident fused path's slice offsets.
    p.affine_flow = (cfg.affine_flow_enabled && b_affine != nil) ? 1u : 0u;
    p.affine_off = 0u;
    // Dense per-pixel flow: b_dense came from acquire_frame_gpu (live or cache,
    // the same way b_affine does); the dims/scale come from the live flow, or
    // the cache entry on the prefetch path (like hmat). nil b_dense -> flag 0 ->
    // the kernel uses the tile/affine path for this frame.
    p.dense_flow = (cfg.dense_flow_enabled && b_dense != nil) ? 1u : 0u;
    if (p.dense_flow) {
        if (flow.has_dense()) {
            p.dense_w = (uint32_t)flow.dense_w; p.dense_h = (uint32_t)flow.dense_h;
            p.dense_sx = flow.dense_sx; p.dense_sy = flow.dense_sy;
        } else if (frame_id >= 0) {
            for (const MergeFrameGpu& e : g_merge_frames)
                if (e.key == frame_id) {
                    p.dense_w = (uint32_t)e.dense_w; p.dense_h = (uint32_t)e.dense_h;
                    p.dense_sx = e.dense_sx; p.dense_sy = e.dense_sy; break;
                }
        }
        if (p.dense_w == 0u || p.dense_h == 0u) p.dense_flow = 0u;  // no dims -> fall back
    }

    MergeAccSlot& slot = g_merge_acc[g_merge_write_slot];
    if (!merge_enc_ensure()) {
        merge_band_cmd_reset();
        return false;
    }
    (void)slot;
    PendingMergeComp pend;
    pend.img = b_img; pend.flow = b_flow; pend.cov = b_cov; pend.rob = b_rob;
    pend.affine = b_affine;
    pend.dense = b_dense;
    pend.p = p;
    g_merge_pending.push_back(pend);
    if (g_merge_pending.size() >= (size_t)kMergeFuseMax && !merge_flush_pending())
        return false;
    // Keep encoder open for remaining comps + ref in this band. Any tail group
    // is flushed by merge_ref_band_metal, which always runs after the comps.
    return true;
}

bool merge_ref_band_metal(const Image& ref_raw, const CovField& covs,
                          Image& num_band, Image& den_band, int y0,
                          const Config& cfg, const Image* acc_rob) {
    // Comps first, then ref -- same order the separate dispatches ran in.
    if (!merge_flush_pending()) return false;
    if (!metal_gpu_init()) return false;
    const int acc_h = g_merge_online ? g_online_h : num_band.h;
    const int acc_w = g_merge_online ? g_online_w : num_band.w;
    const int acc_c = g_merge_online ? g_online_nch : num_band.c;
    if (acc_h <= 0 || acc_w <= 0 || acc_c <= 0 || ref_raw.h <= 0) return false;
    auto& c = ctx();

    const bool start_band = (g_merge_band_cmd == nil);

    if (!ensure_acc_buffers((size_t)acc_h * acc_w * acc_c, start_band)) return false;

    // Adaptive denoiser removed: the reference merge never enlarges its kernel,
    // so denoise is always off and the acc_rob buffer is unused here. The kernel
    // keeps the (now-dead) branch behind p.robustness_denoise == 0.
    const bool denoise = false;
    (void)acc_rob;
    id<MTLBuffer> b_img = nil, b_cov = nil, b_acc = nil;
    if (!acquire_ref_gpu(ref_raw, covs, acc_rob, denoise, b_img, b_cov, b_acc))
        return false;

    MergeRefParamsCPU p{};
    p.cov_stride = 3u;   // acquire_ref_gpu uploads the covariances packed (buf_cov3)
    p.band_h = (uint32_t)acc_h;
    p.Ws = (uint32_t)acc_w;
    p.y0 = (uint32_t)y0;
    p.lr_h = (uint32_t)ref_raw.h;
    p.lr_w = (uint32_t)ref_raw.w;
    p.cov_h = covs.h > 0 ? (uint32_t)covs.h : 1u;
    p.cov_w = covs.w > 0 ? (uint32_t)covs.w : 1u;
    p.acc_h = denoise ? (uint32_t)acc_rob->h : 1u;
    p.acc_w = denoise ? (uint32_t)acc_rob->w : 1u;
    p.nch = (uint32_t)acc_c;
    p.bayer = cfg.bayer_mode ? 1u : 0u;
    p.iso = (cfg.kernel == KernelShape::Iso) ? 1u : 0u;
    p.robustness_denoise = 0u;
    p.rad_max = 0u;
    p.scale = cfg.scale;
    p.uv_center = cfg.rob84s_mask_uv ? 1u : 0u;
    p.max_multiplier = 1.f;
    p.burst_frames = (float)cfg.burst_frame_count;
    p.adaptive = 0u;
    p.max_frame_count = 0.f;
    p.cfa00 = cfg.cfa.p[0][0];
    p.cfa01 = cfg.cfa.p[0][1];
    p.cfa10 = cfg.cfa.p[1][0];
    p.cfa11 = cfg.cfa.p[1][1];
    // Decided from acc_rob's ACTUAL dimensions, not the config flag -- see
    // accumulate_ref in merge.cpp.
    p.raw_res_robustness =
        (denoise && p.acc_h == p.lr_h && p.acc_w == p.lr_w) ? 1u : 0u;
    // The resident-raw ref keeps lr dims in ref_raw.h/w (header shell), so the size
    // check inside matches the demosaic built from the same frame.
    id<MTLBuffer> b_demo = ref_fallback_bind(p, cfg, b_img);

    MergeAccSlot& slot = g_merge_acc[g_merge_write_slot];
    if (!merge_enc_ensure()) {
        merge_band_cmd_reset();
        return false;
    }
    id<MTLComputeCommandEncoder> enc = g_merge_enc;
    [enc setBuffer:slot.num offset:0 atIndex:0];
    [enc setBuffer:slot.den offset:0 atIndex:1];
    [enc setBuffer:b_img offset:0 atIndex:2];
    [enc setBuffer:b_cov offset:0 atIndex:3];
    [enc setBuffer:b_acc offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc setBuffer:b_demo offset:0 atIndex:6];
    dispatch2(enc, c.pipe("merge_accumulate_ref"), p.Ws, p.band_h);
    merge_enc_close();

    // Online: the reference is just the last contribution to a long-lived
    // accumulator, so leave the command buffer for metal_merge_map_online to
    // commit and read back exactly once.
    if (g_merge_online) return true;

    // One CB per band, covering every comp dispatch + the ref dispatch.
    prof_tag_gpu(g_merge_band_cmd, "merge:band-cb");
    [g_merge_band_cmd commit];
    // Resolve any previous in-flight band now (GPU current keeps running).
    if (g_merge_inflight.cmd) {
        if (!metal_merge_wait_inflight_impl()) {
            merge_band_cmd_reset();
            return false;
        }
    }
    g_merge_inflight.cmd = g_merge_band_cmd;
    g_merge_inflight.slot = g_merge_write_slot;
    g_merge_inflight.num = &num_band;
    g_merge_inflight.den = &den_band;
    merge_band_cmd_reset();
    // Caller must metal_merge_wait_inflight() before reading this band's host images,
    // or start the next band (which resolves this one when the following ref commits).
    return true;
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

CovField estimate_kernels_metal(const Image& raw, const Config& cfg) {
    @autoreleasepool { return estimate_kernels_metal_impl(raw, cfg); }
}

RefStats init_robustness_metal(const Image& ref_raw, const Config& cfg) {
    @autoreleasepool { return init_robustness_metal_impl(ref_raw, cfg); }
}

Image compute_robustness_metal(const Image& comp_raw, const RefStats& ref_stats,
                               const FlowField& flow, int tile_size, const Config& cfg,
                               Image* s_select_out, bool* refined_out) {
    @autoreleasepool {
        return compute_robustness_metal_impl(comp_raw, ref_stats, flow, tile_size, cfg,
                                             s_select_out, refined_out);
    }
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

// ============================================================================
// Structure tensors / GCam structure match on the GPU (sm_* kernels). Twins of
// structure_tensor_half (core/structure_map.cpp) and gcam_structure_match_apply
// (core/robustness.cpp): same grey, gradients, noise term, Gaussian taps (built
// here exactly as on the CPU), flow fetch, match formula and local min.
struct SmParamsCPU {
    uint32_t gh, gw, w, ntaps;
    uint32_t ts, fny, fnx, bil;
    uint32_t mwin_r, u0, u1, u2;
    float na, nb, kts, kta;
    float ksig, f0, f1, f2;
    float taps[16];
};
static_assert(sizeof(SmParamsCPU) == 144, "SmParamsCPU layout");

static bool sm_fill_params(SmParamsCPU& p, const Image& raw, const Config& cfg, float sigma) {
    if (raw.c != 1 || raw.h < 4 || raw.w < 4 ||
        raw.data.size() < (size_t)raw.h * (size_t)raw.w) return false;
    p = SmParamsCPU{};
    p.gh = (uint32_t)(raw.h / 2);
    p.gw = (uint32_t)(raw.w / 2);
    p.w = (uint32_t)raw.w;
    const float s = std::max(0.3f, sigma);
    const int kr = std::max(1, (int)std::ceil(3.f * s));
    if (kr + 1 > 16) return false;   // very wide integration scale: CPU twin
    float k[16];
    float ks = 0.f;
    for (int i = 0; i <= kr; ++i) {
        k[i] = std::exp(-0.5f * (float)(i * i) / (s * s));
        ks += (i == 0) ? k[0] : 2.f * k[i];
    }
    for (int i = 0; i <= kr; ++i) p.taps[i] = k[i] / ks;
    p.ntaps = (uint32_t)(kr + 1);
    p.na = std::max(0.f, cfg.alpha_dng[1]);
    p.nb = std::max(0.f, cfg.beta_dng[1]);
    return true;
}

// raw -> smoothed tensor in b_A (4 planes), b_B scratch. Encodes three dispatches.
static bool sm_encode_tensor(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> b_raw,
                             id<MTLBuffer> b_A, id<MTLBuffer> b_B, const SmParamsCPU& p) {
    auto& c = ctx();
    id<MTLComputePipelineState> pt = c.pipe("sm_tensor"), ph = c.pipe("sm_blur_h"),
        pv = c.pipe("sm_blur_v");
    if (!pt || !ph || !pv) return false;
    [enc setBuffer:b_raw offset:0 atIndex:0]; [enc setBuffer:b_B offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2]; dispatch2(enc, pt, p.gw, p.gh);
    [enc setBuffer:b_B offset:0 atIndex:0]; [enc setBuffer:b_A offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2]; dispatch2(enc, ph, p.gw, p.gh);
    [enc setBuffer:b_A offset:0 atIndex:0]; [enc setBuffer:b_B offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2]; dispatch2(enc, pv, p.gw, p.gh);
    return true;   // result in b_B
}

struct SmRefGpu {
    __strong id<MTLBuffer> J = nil;
    uint32_t gh = 0, gw = 0;
    uint64_t gen = 0;
};
static SmRefGpu g_sm_ref;
static uint64_t g_sm_gen = 0;

Image structure_tensor_metal(const Image& raw, const Config& cfg, float sigma) {
  @autoreleasepool {
    if (!metal_gpu_init()) return Image();
    SmParamsCPU p;
    if (!sm_fill_params(p, raw, cfg, sigma)) return Image();
    auto& c = ctx();
    const size_t plane = (size_t)p.gh * p.gw;
    id<MTLBuffer> b_raw = buf(raw.data.data(), (size_t)raw.h * raw.w * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, 4 * plane * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, 4 * plane * sizeof(float));
    if (!b_raw || !b_A || !b_B) return Image();
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!cmd || !enc) return Image();
    const bool ok = sm_encode_tensor(enc, b_raw, b_A, b_B, p);
    [enc endEncoding];
    if (!ok) return Image();
    prof_tag_gpu(cmd, "structure:tensor");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return Image();
    Image J((int)p.gh, (int)p.gw, 4);
    const float* src = (const float*)[b_B contents];
    for (size_t o = 0; o < plane; ++o)
        for (int ch = 0; ch < 4; ++ch) J.data[o * 4 + (size_t)ch] = src[(size_t)ch * plane + o];
    return J;
  }
}

uint64_t structure_ref_tensor_metal(const Image& ref_raw, const Config& cfg, float sigma) {
  @autoreleasepool {
    if (!metal_gpu_init()) return 0;
    SmParamsCPU p;
    if (!sm_fill_params(p, ref_raw, cfg, sigma)) return 0;
    auto& c = ctx();
    const size_t plane = (size_t)p.gh * p.gw;
    id<MTLBuffer> b_raw = buf(ref_raw.data.data(), (size_t)ref_raw.h * ref_raw.w * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, 4 * plane * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, 4 * plane * sizeof(float));
    if (!b_raw || !b_A || !b_B) return 0;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!cmd || !enc) return 0;
    const bool ok = sm_encode_tensor(enc, b_raw, b_A, b_B, p);
    [enc endEncoding];
    if (!ok) return 0;
    prof_tag_gpu(cmd, "robustness:structure-ref");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
    g_sm_ref.J = b_B;   // resident for the burst (replaced by the next reference)
    g_sm_ref.gh = p.gh;
    g_sm_ref.gw = p.gw;
    g_sm_ref.gen = ++g_sm_gen;
    return g_sm_ref.gen;
  }
}

bool structure_match_metal(const Image& comp_raw, uint64_t ref_gen, const FlowField& flow,
                           int tile_size, const Config& cfg, std::vector<float>& S_out,
                           int& gh, int& gw) {
  @autoreleasepool {
    gh = gw = 0;
    if (!metal_gpu_init() || ref_gen == 0 || ref_gen != g_sm_ref.gen || !g_sm_ref.J) return false;
    if (tile_size <= 0 || flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty()) return false;
    SmParamsCPU p;
    if (!sm_fill_params(p, comp_raw, cfg, cfg.gcam_structure_sigma)) return false;
    if (p.gh != g_sm_ref.gh || p.gw != g_sm_ref.gw) return false;
    p.ts = (uint32_t)tile_size;
    p.fny = (uint32_t)flow.ny;
    p.fnx = (uint32_t)flow.nx;
    p.bil = cfg.gcam_flow_bilinear_active() ? 1u : 0u;
    p.mwin_r = (uint32_t)std::max(0, cfg.gcam_structure_min_window / 2);
    p.kts = 1.f / std::max(1e-3f, cfg.gcam_structure_tau_strength);
    p.kta = 1.f / std::max(1e-3f, cfg.gcam_structure_tau_angle);
    p.ksig = std::max(0.f, cfg.gcam_structure_noise_k);
    auto& c = ctx();
    id<MTLComputePipelineState> pm = c.pipe("sm_match"), pmh = c.pipe("sm_min_h"),
        pmv = c.pipe("sm_min_v");
    if (!pm || !pmh || !pmv) return false;
    const size_t plane = (size_t)p.gh * p.gw;
    id<MTLBuffer> b_raw = buf(comp_raw.data.data(), (size_t)comp_raw.h * comp_raw.w * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, 4 * plane * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, 4 * plane * sizeof(float));
    id<MTLBuffer> b_flow = buf(flow.flow.data(), flow.flow.size() * sizeof(float));
    id<MTLBuffer> b_S = buf(nullptr, plane * sizeof(float));
    id<MTLBuffer> b_T = buf(nullptr, plane * sizeof(float));
    if (!b_raw || !b_A || !b_B || !b_flow || !b_S || !b_T) return false;
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!cmd || !enc) return false;
    if (!sm_encode_tensor(enc, b_raw, b_A, b_B, p)) { [enc endEncoding]; return false; }
    [enc setBuffer:g_sm_ref.J offset:0 atIndex:0];
    [enc setBuffer:b_B offset:0 atIndex:1];
    [enc setBuffer:b_flow offset:0 atIndex:2];
    [enc setBuffer:b_S offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    dispatch2(enc, pm, p.gw, p.gh);
    if (p.mwin_r > 0u) {
        [enc setBuffer:b_S offset:0 atIndex:0]; [enc setBuffer:b_T offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2]; dispatch2(enc, pmh, p.gw, p.gh);
        [enc setBuffer:b_T offset:0 atIndex:0]; [enc setBuffer:b_S offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2]; dispatch2(enc, pmv, p.gw, p.gh);
    }
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:structure-match");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    S_out.resize(plane);
    memcpy(S_out.data(), [b_S contents], plane * sizeof(float));
    gh = (int)p.gh;
    gw = (int)p.gw;
    return true;
  }
}

// ============================================================================
// Consensus refiner on the GPU (core/cref.cpp twin; kernels cref_*).
struct CrefParamsCPU {
    uint32_t w, h, rows, cin;
    uint32_t dil, y0, halo, slo;
    uint32_t srows, out_rows, vlo, vhi;
    float na, nb, nfr, f0;
};
static_assert(sizeof(CrefParamsCPU) == 64, "CrefParamsCPU layout");

bool cref_refine_bands_metal(const Image& ref_grey, const Image& comp_aligned, const Image& cons,
                             const Image& Rg, int n_frames, const std::vector<float>& tdis,
                             int ny, int nx, int tile_size, const Config& cfg, Image& Rout) {
  @autoreleasepool {
    if (!kCrefTrained || !metal_gpu_init()) return false;
    const int h = ref_grey.h, w = ref_grey.w;
    if (h <= 0 || w <= 0 || comp_aligned.h != h || cons.h != h || Rg.h != h || Rout.h != h ||
        comp_aligned.w != w || cons.w != w || Rg.w != w || Rout.w != w) return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pf = c.pipe("cref_feat"), pc = c.pipe("cref_conv"), ph = c.pipe("cref_head");
    if (!pf || !pc || !ph) return false;
    const int band = 256, halo = kCrefHalo;
    const int max_rows = band + 2 * halo, max_srows = band + 2 * halo + 2;
    const size_t W = (size_t)w;
    // Staged planes: ref, comp, cons, R (copies) + flow disagreement, HF loss (cref_aux_rows).
    id<MTLBuffer> b_stg = buf(nullptr, 6 * (size_t)max_srows * W * sizeof(float));
    id<MTLBuffer> b_F = buf(nullptr, (size_t)kCrefIn * (size_t)max_rows * W * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, 8 * (size_t)max_rows * W * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, 8 * (size_t)max_rows * W * sizeof(float));
    id<MTLBuffer> b_out = buf(nullptr, (size_t)band * W * sizeof(float));
    if (!b_stg || !b_F || !b_A || !b_B || !b_out) return false;
    const float* Ws[4] = {kCrefW0, kCrefW1, kCrefW2, kCrefW3};
    const float* Bs[4] = {kCrefB0, kCrefB1, kCrefB2, kCrefB3};
    const size_t wbytes[4] = {sizeof(kCrefW0), sizeof(kCrefW1), sizeof(kCrefW2), sizeof(kCrefW3)};
    const float bo = kCrefBO;
    const Image* src[4] = {&ref_grey, &comp_aligned, &cons, &Rg};
    for (int y0 = 0; y0 < h; y0 += band) {
        const int y1 = std::min(h, y0 + band);
        CrefParamsCPU p{};
        p.w = (uint32_t)w; p.h = (uint32_t)h;
        p.rows = (uint32_t)((y1 - y0) + 2 * halo);
        p.halo = (uint32_t)halo; p.y0 = (uint32_t)y0;
        const int slo = std::max(0, y0 - halo - 1), shi = std::min(h - 1, y1 + halo);
        p.slo = (uint32_t)slo; p.srows = (uint32_t)(shi - slo + 1);
        p.out_rows = (uint32_t)(y1 - y0);
        p.vlo = (uint32_t)std::max(0, halo - y0);
        p.vhi = (uint32_t)std::min((int)p.rows - 1, halo + (h - 1 - y0));
        p.na = std::max(0.f, cfg.alpha_dng[1]);
        p.nb = std::max(1e-12f, cfg.beta_dng[1]);
        p.nfr = (float)std::max(1, n_frames);
        float* stg = (float*)[b_stg contents];
        for (int pl = 0; pl < 4; ++pl)
            memcpy(stg + (size_t)pl * p.srows * W, src[pl]->data.data() + (size_t)slo * W,
                   (size_t)p.srows * W * sizeof(float));
        cref_aux_rows(ref_grey, tdis, ny, nx, tile_size, cfg, slo, slo + (int)p.srows,
                      stg + (size_t)4 * p.srows * W, stg + (size_t)5 * p.srows * W);
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) return false;
        [enc setBuffer:b_stg offset:0 atIndex:0]; [enc setBuffer:b_F offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch2(enc, pf, p.w, p.rows);
        id<MTLBuffer> ins[4] = {b_F, b_A, b_B, b_A};
        id<MTLBuffer> outs[4] = {b_A, b_B, b_A, b_B};
        for (int l = 0; l < 4; ++l) {
            CrefParamsCPU q = p;
            q.cin = (uint32_t)(l == 0 ? kCrefIn : kCrefCh);
            q.dil = (uint32_t)kCrefDil[l];
            [enc setBuffer:ins[l] offset:0 atIndex:0]; [enc setBuffer:outs[l] offset:0 atIndex:1];
            [enc setBytes:Ws[l] length:wbytes[l] atIndex:2];
            [enc setBytes:Bs[l] length:kCrefCh * sizeof(float) atIndex:3];
            [enc setBytes:&q length:sizeof(q) atIndex:4];
            dispatch2(enc, pc, q.w, q.rows);
        }
        [enc setBuffer:b_B offset:0 atIndex:0]; [enc setBuffer:b_F offset:0 atIndex:1];
        [enc setBuffer:b_out offset:0 atIndex:2];
        [enc setBytes:kCrefWO length:sizeof(kCrefWO) atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&bo length:sizeof(bo) atIndex:5];
        dispatch2(enc, ph, p.w, p.out_rows);
        [enc endEncoding];
        prof_tag_gpu(cmd, "robustness:cref");
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(Rout.data.data() + (size_t)y0 * W, [b_out contents], (size_t)(y1 - y0) * W * sizeof(float));
    }
    return true;
  }
}

// HF-artifact NN band on the GPU (core/hfnn.cpp twin): the host builds the band's
// features (kHfnnIn planes, rows x w); this runs the 3 convs with the cref_conv kernel
// and returns the head's delta per output pixel (without the logit/blend, which the
// host applies so it can restrict it to HF pixels).
bool hfnn_band_metal(const std::vector<float>& F, int rows, int w, int halo, int out_rows,
                     int vlo, int vhi, std::vector<float>& delta_out) {
  @autoreleasepool {
    if (!kHfnnTrained || !metal_gpu_init() || rows <= 0 || w <= 0 || out_rows <= 0) return false;
    if (F.size() != (size_t)kHfnnIn * rows * w) return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pc = c.pipe("cref_conv");
    if (!pc) return false;
    const size_t plane = (size_t)rows * (size_t)w;
    id<MTLBuffer> b_F = buf(F.data(), F.size() * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, (size_t)kHfnnCh * plane * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, (size_t)kHfnnCh * plane * sizeof(float));
    if (!b_F || !b_A || !b_B) return false;
    const float* Ws[kHfnnLayers] = {kHfnnW0, kHfnnW1, kHfnnW2};
    const float* Bs[kHfnnLayers] = {kHfnnB0, kHfnnB1, kHfnnB2};
    const size_t wbytes[kHfnnLayers] = {sizeof(kHfnnW0), sizeof(kHfnnW1), sizeof(kHfnnW2)};
    id<MTLBuffer> ins[kHfnnLayers] = {b_F, b_A, b_B};
    id<MTLBuffer> outs[kHfnnLayers] = {b_A, b_B, b_A};
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!cmd || !enc) return false;
    for (int l = 0; l < kHfnnLayers; ++l) {
        CrefParamsCPU q{};
        q.w = (uint32_t)w; q.rows = (uint32_t)rows;
        q.cin = (uint32_t)(l == 0 ? kHfnnIn : kHfnnCh);
        q.dil = (uint32_t)kHfnnDil[l];
        q.vlo = (uint32_t)vlo; q.vhi = (uint32_t)vhi;
        [enc setBuffer:ins[l] offset:0 atIndex:0]; [enc setBuffer:outs[l] offset:0 atIndex:1];
        [enc setBytes:Ws[l] length:wbytes[l] atIndex:2];
        [enc setBytes:Bs[l] length:kHfnnCh * sizeof(float) atIndex:3];
        [enc setBytes:&q length:sizeof(q) atIndex:4];
        dispatch2(enc, pc, q.w, q.rows);
    }
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:hfnn");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    // 1x1 head on the host (8 MACs per output pixel; the band is already read back).
    const float* act = (const float*)[b_A contents];
    delta_out.assign((size_t)out_rows * w, 0.f);
    for (int r = 0; r < out_rows; ++r)
        for (int x = 0; x < w; ++x) {
            const size_t q = (size_t)(r + halo) * w + x;
            float d = kHfnnBO;
            for (int ch = 0; ch < kHfnnCh; ++ch) d += kHfnnWO[ch] * act[(size_t)ch * plane + q];
            delta_out[(size_t)r * w + x] = d;
        }
    return true;
  }
}

bool mann_window_metal(const std::vector<float>& F, int rows, int cols, std::vector<float>& act_out) {
  @autoreleasepool {
    if (!kMannTrained || !metal_gpu_init() || rows <= 0 || cols <= 0) return false;
    if (F.size() != (size_t)kMannIn * rows * cols) return false;
    auto& c = ctx();
    id<MTLComputePipelineState> pc = c.pipe("cref_conv");
    if (!pc) return false;
    const size_t plane = (size_t)rows * (size_t)cols;
    id<MTLBuffer> b_F = buf(F.data(), F.size() * sizeof(float));
    id<MTLBuffer> b_A = buf(nullptr, (size_t)kMannCh * plane * sizeof(float));
    id<MTLBuffer> b_B = buf(nullptr, (size_t)kMannCh * plane * sizeof(float));
    if (!b_F || !b_A || !b_B) return false;
    const float* Ws[kMannLayers] = {kMannW0, kMannW1, kMannW2, kMannW3};
    const float* Bs[kMannLayers] = {kMannB0, kMannB1, kMannB2, kMannB3};
    const size_t wbytes[kMannLayers] = {sizeof(kMannW0), sizeof(kMannW1), sizeof(kMannW2), sizeof(kMannW3)};
    id<MTLBuffer> ins[kMannLayers] = {b_F, b_A, b_B, b_A};
    id<MTLBuffer> outs[kMannLayers] = {b_A, b_B, b_A, b_B};
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!cmd || !enc) return false;
    for (int l = 0; l < kMannLayers; ++l) {
        CrefParamsCPU q{};
        q.w = (uint32_t)cols; q.rows = (uint32_t)rows;
        q.cin = (uint32_t)(l == 0 ? kMannIn : kMannCh);
        q.dil = (uint32_t)kMannDil[l];
        q.vlo = 0u; q.vhi = (uint32_t)(rows - 1);
        [enc setBuffer:ins[l] offset:0 atIndex:0]; [enc setBuffer:outs[l] offset:0 atIndex:1];
        [enc setBytes:Ws[l] length:wbytes[l] atIndex:2];
        [enc setBytes:Bs[l] length:kMannCh * sizeof(float) atIndex:3];
        [enc setBytes:&q length:sizeof(q) atIndex:4];
        dispatch2(enc, pc, q.w, q.rows);
    }
    [enc endEncoding];
    prof_tag_gpu(cmd, "robustness:mann");
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    const float* act = (const float*)[b_B contents];
    act_out.assign(act, act + (size_t)kMannCh * plane);
    return true;
  }
}

float* metal_merge_frame_rob(int frame_id, int& h, int& w, int& c) {
    h = w = c = 0;
    if (frame_id < 0 || !metal_merge_wait_inflight()) return nullptr;
    for (MergeFrameGpu& e : g_merge_frames) {
        if (e.key != frame_id || !e.b_rob) continue;
        const size_t need = (size_t)e.rob_h * (size_t)e.rob_w * (size_t)std::max(1, e.rob_nch) * sizeof(float);
        if (e.rob_h <= 0 || e.rob_w <= 0 || [e.b_rob length] < need) return nullptr;
        h = e.rob_h; w = e.rob_w; c = std::max(1, e.rob_nch);
        return (float*)[e.b_rob contents];
    }
    return nullptr;
}

// ============================================================================ SABRE replica alignment (ga84): Metal
// Config::ga84_align_enabled ("SABRE Alignment and Flow"). core/ga84_align.cpp drives the levels; every per-pixel / per-tile stage runs here as one
// dispatch of a ga84_* kernel (HHSRKernels.metal, arithmetic in ga84_shared.h). Planes and the base products stay on the
// GPU for the whole burst; the small tile fields go back to the host after each stage (the coarse-to-fine driver and
// GCam's global estimate read them). The comparison frame's gray is built straight from its resident raw slice.
namespace {
class Ga84Metal : public ga84::Backend {
public:
    // The kernels are compiled at run time with fast math OFF (ga84_metal_src.h = ga84_shared.h + the ga84 kernels):
    // the default library is built with fast math, which may reassociate / contract and would break bit-identity with
    // the CPU backend and the replica. Once per process.
    bool init() {
        if (!metal_gpu_init()) return false;
        static std::mutex mu;
        static id<MTLComputePipelineState> s_pso[6] = {nil, nil, nil, nil, nil, nil};
        static bool tried = false;
        std::lock_guard<std::mutex> lk(mu);
        if (!tried) {
            tried = true;
            MetalCtx& c = ctx();
            NSMutableString* src = [NSMutableString string];
            for (int i = 0; kGa84MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kGa84MetalSrc[i]]];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) ||     (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000)
            if (@available(iOS 18.0, macOS 15.0, *)) {
                opt.mathMode = MTLMathModeSafe;
                opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
#endif
            NSError* err = nil;
            id<MTLLibrary> lib = [c.device newLibraryWithSource:src options:opt error:&err];
            if (!lib) {
                NSLog(@"[ga84] SABRE alignment kernels did not compile: %@", err);
                return false;
            }
            NSString* names[6] = {@"ga84_gray", @"ga84_down", @"ga84_products", @"ga84_l1", @"ga84_lk", @"ga84_up"};
            for (int i = 0; i < 6; ++i) {
                id<MTLFunction> f = [lib newFunctionWithName:names[i]];
                NSError* e = nil;
                s_pso[i] = f ? [c.device newComputePipelineStateWithFunction:f error:&e] : nil;
                if (!s_pso[i]) { NSLog(@"[ga84] pipeline %@ failed: %@", names[i], e); return false; }
            }
        }
        p_gray_ = s_pso[0]; p_down_ = s_pso[1]; p_prod_ = s_pso[2]; p_l1_ = s_pso[3]; p_lk_ = s_pso[4]; p_up_ = s_pso[5];
        return p_gray_ && p_down_ && p_prod_ && p_l1_ && p_lk_ && p_up_;
    }
    const char* name() const override { return "GPU"; }

    bool gray(int slot, const Image& raw, const ga_gray_p& p) override {
        MetalCtx& c = ctx();
        const size_t n = (size_t)p.raw_w * (size_t)p.raw_h;
        id<MTLBuffer> src = nil;
        size_t off = 0;
        if (raw.c == 1 && raw.w == p.raw_w && raw.h == p.raw_h && raw.data.size() >= n) {
            src = buffer(upload_, upload_cap_, n * sizeof(float));
            if (!src) return false;
            memcpy([src contents], raw.data.data(), n * sizeof(float));
        } else {
            // header-only host frame: its pixels are the active frame's resident slice (written by the decode, earlier
            // on the same queue)
            const int s = bf_active();
            id<MTLBuffer> rb = bf_raw_buffer(s);
            if (!rb || g_bf.raw_h != p.raw_h || g_bf.raw_w != p.raw_w) return false;
            if ([rb length] < (bf_raw_off(s) + n) * sizeof(float)) return false;
            src = rb;
            off = bf_raw_off(s) * sizeof(float);
        }
        id<MTLBuffer> dst = plane(slot, p.out);
        if (!dst) return false;
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:src offset:off atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch2(enc, p_gray_, (NSUInteger)p.out.w, (NSUInteger)p.out.h);
        return finish(cmd, enc);
    }
    bool down(int dst, int src, const ga_down_p& p) override {
        id<MTLBuffer> in = get(src, p.in);
        id<MTLBuffer> out = plane(dst, p.out);
        if (!in || !out) return false;
        id<MTLCommandBuffer> cmd = [ctx().queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:out offset:0 atIndex:0];
        [enc setBuffer:in offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch2(enc, p_down_, (NSUInteger)p.out.w, (NSUInteger)p.out.h);
        return finish(cmd, enc);
    }
    bool products(int base, int prod_slot, const ga_tile_p& p) override {
        id<MTLBuffer> b = get(base, p.g);
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        if (!b || nx <= 0 || ny <= 0 || p.np != nx * ny) return false;
        Prod& pr = prods_[prod_slot];
        pr.np = p.np;
        pr.b = buffer(pr.b, pr.cap, (size_t)5 * p.np * sizeof(float));
        if (!pr.b) return false;
        id<MTLCommandBuffer> cmd = [ctx().queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:pr.b offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch2(enc, p_prod_, (NSUInteger)nx, (NSUInteger)ny);
        return finish(cmd, enc);
    }
    bool l1(int base, int alt, const ga_tile_p& p, const ga84::Field& init, ga84::Field& out) override {
        id<MTLBuffer> b = get(base, p.g), a = get(alt, p.g);
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        if (!b || !a || nx <= 0 || ny <= 0 || p.radius > 3 || init.d.empty()) return false;
        id<MTLBuffer> in = put_field(fin_, fin_cap_, init);
        id<MTLBuffer> o = buffer(fout_, fout_cap_, (size_t)3 * nx * ny * sizeof(float));
        if (!in || !o) return false;
        id<MTLCommandBuffer> cmd = [ctx().queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:o offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:a offset:0 atIndex:2];
        [enc setBuffer:in offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch2(enc, p_l1_, (NSUInteger)nx, (NSUInteger)ny);
        if (!finish(cmd, enc)) return false;
        out.reset(p.box[0], p.box[1], nx, ny);
        memcpy(out.d.data(), [o contents], out.d.size() * sizeof(float));
        return true;
    }
    bool lk(int base, int alt, int prod_slot, const ga_tile_p& p, int iters, ga84::Field& f) override {
        id<MTLBuffer> b = get(base, p.g), a = get(alt, p.g);
        auto it = prods_.find(prod_slot);
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        if (!b || !a || it == prods_.end() || !it->second.b || it->second.np != nx * ny) return false;
        if (f.x0 != p.box[0] || f.y0 != p.box[1] || f.w != nx || f.h != ny) return false;
        id<MTLBuffer> fb = put_field(fout_, fout_cap_, f);
        if (!fb) return false;
        id<MTLCommandBuffer> cmd = [ctx().queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:fb offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:a offset:0 atIndex:2];
        [enc setBuffer:it->second.b offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&iters length:sizeof(iters) atIndex:5];
        dispatch2(enc, p_lk_, (NSUInteger)nx, (NSUInteger)ny);
        if (!finish(cmd, enc)) return false;
        memcpy(f.d.data(), [fb contents], (size_t)2 * nx * ny * sizeof(float));   // planes 0, 1 (plane 2 unchanged)
        return true;
    }
    bool up(int base, int alt, const ga_up_p& p, const ga84::Field& coarse, ga84::Field& out) override {
        id<MTLBuffer> b = get(base, p.g), a = get(alt, p.g);
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        if (!b || !a || nx <= 0 || ny <= 0 || p.rate <= 0 || coarse.d.empty()) return false;
        id<MTLBuffer> in = put_field(fin_, fin_cap_, coarse);
        id<MTLBuffer> o = buffer(fout_, fout_cap_, (size_t)3 * nx * ny * sizeof(float));
        if (!in || !o) return false;
        id<MTLCommandBuffer> cmd = [ctx().queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) return false;
        [enc setBuffer:o offset:0 atIndex:0];
        [enc setBuffer:in offset:0 atIndex:1];
        [enc setBuffer:b offset:0 atIndex:2];
        [enc setBuffer:a offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch2(enc, p_up_, (NSUInteger)nx, (NSUInteger)ny);
        if (!finish(cmd, enc)) return false;
        out.reset(p.box[0], p.box[1], nx, ny);
        memcpy(out.d.data(), [o contents], out.d.size() * sizeof(float));
        return true;
    }

private:
    struct Plane {
        ga_geom g{0, 0, 0, 0};
        id<MTLBuffer> b = nil;
        size_t cap = 0;
    };
    struct Prod {
        id<MTLBuffer> b = nil;
        size_t cap = 0;
        int np = 0;
    };
    static bool same(const ga_geom& a, const ga_geom& b) { return a.x0 == b.x0 && a.y0 == b.y0 && a.w == b.w && a.h == b.h; }
    // a shared buffer of at least `need` bytes, reusing the one held
    static id<MTLBuffer> buffer(__strong id<MTLBuffer>& b, size_t& cap, size_t need) {
        if (need == 0) need = 4;
        if (b && cap >= need) return b;
        b = [ctx().device newBufferWithLength:need options:MTLResourceStorageModeShared];
        cap = b ? need : 0;
        return b;
    }
    id<MTLBuffer> plane(int slot, const ga_geom& g) {
        Plane& pl = planes_[slot];
        pl.g = g;
        return buffer(pl.b, pl.cap, (size_t)g.w * (size_t)g.h * sizeof(int16_t));
    }
    id<MTLBuffer> get(int slot, const ga_geom& g) {
        auto it = planes_.find(slot);
        return (it != planes_.end() && same(it->second.g, g)) ? it->second.b : nil;
    }
    static id<MTLBuffer> put_field(__strong id<MTLBuffer>& b, size_t& cap, const ga84::Field& f) {
        id<MTLBuffer> o = buffer(b, cap, f.d.size() * sizeof(float));
        if (o && !f.d.empty()) memcpy([o contents], f.d.data(), f.d.size() * sizeof(float));
        return o;
    }
    static bool finish(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> enc) {
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
    id<MTLComputePipelineState> p_gray_ = nil, p_down_ = nil, p_prod_ = nil, p_l1_ = nil, p_lk_ = nil, p_up_ = nil;
    std::map<int, Plane> planes_;
    std::map<int, Prod> prods_;
    id<MTLBuffer> upload_ = nil, fin_ = nil, fout_ = nil;
    size_t upload_cap_ = 0, fin_cap_ = 0, fout_cap_ = 0;
};
}  // namespace

namespace ga84 {
std::unique_ptr<Backend> make_metal_backend() {
    std::unique_ptr<Ga84Metal> b(new Ga84Metal());
    if (!b->init()) return nullptr;
    return std::unique_ptr<Backend>(b.release());
}
}  // namespace ga84


} // namespace hhsr
