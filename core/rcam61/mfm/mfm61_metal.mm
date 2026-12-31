// mfm61_metal.mm - Metal device of the RCam 6.1 MFM engine, the FAST path (see mfm61_device.h / mfm61_metal.h).
//
// Kernels: gpu/Mfm61Kernels.metal + its headers, embedded as mfm61_metal_src.h (generated from core/rcam61/mfm/gpu/)
// and compiled HERE at run time with "#define SB61_FAST 1" prepended (native sqrt / rsqrt / exp2 / division, hardware
// fp16 conversions, float texture filtering with the reference's 8-bit sub-texel weights) and fast math on. The Wronski
// merge kernels (gpu/mfm61_wronski.h) are compiled only for a device made with them (wronski); otherwise
// "#define SB61_NO_WRONSKI 1" leaves the source the 6.1 kernels alone.
// The robustness mask's four passes (guide, rejection, dilate, accumulated weights) run from a second library, compiled
// with SB61_MASKS_ONLY and fast math off: the reference's exact rules (ALU tables), the same bits as the CPU device.
// Without it (compile error, no tables) the fast kernels take their place, noted in info().
// Buffers: shared storage (unified memory: the CPU writes inputs and reads outputs in place), default hazard tracking.
// All dispatches go to one serial compute encoder per command buffer, so each dispatch sees the previous one's writes;
// command buffers of the one queue run in commit order. commit() ends and commits the command buffer; wait() waits for
// every committed one, wait_oldest() for the oldest (double-buffered merge bands).
// Debug log: where the GPU can sample timestamps at encoder boundaries, each run of dispatches of one kernel gets its own
// (still serial) encoder with a start and an end sample; the ticks share out the command buffer's GPU time over the
// kernels (MfmDevice61::kernels). Elsewhere one encoder per command buffer and only the total is known.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mfm61_metal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <future>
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
    bool init(std::string *why, bool wronski, bool learned) {
        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) { if (why) *why = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
        const std::string gpu = ns_text(dev_.name);
        if (![dev_ supportsFamily:MTLGPUFamilyApple4]) { if (why) *why = "GPU older than Apple4: " + gpu; return false; }
        queue_ = [dev_ newCommandQueue];
        if (!queue_) { if (why) *why = "no Metal command queue on " + gpu; return false; }
        NSMutableString *src = [NSMutableString string];
        [src appendString:@"#define SB61_FAST 1\n"];
        if (!wronski) [src appendString:@"#define SB61_NO_WRONSKI 1\n"];
        if (learned) [src appendString:@"#define SB61_LEARNED 1\n"];
        for (int i = 0; kMfm61MetalSrc[i]; ++i) [src appendString:[NSString stringWithUTF8String:kMfm61MetalSrc[i]]];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = YES;
#pragma clang diagnostic pop
        // the exact mask kernels: compiled beside the main library
        // (tried with fused arithmetic also switched off by a pragma, which not every Metal version may know; without it
        // the code still leaves nothing to fuse)
        NSMutableString *msrc = [NSMutableString stringWithString:@"#define SB61_MASKS_ONLY 1\n#define SB61_NO_WRONSKI 1\n"];
        for (int i = 0; kMfm61MetalSrc[i]; ++i) [msrc appendString:[NSString stringWithUTF8String:kMfm61MetalSrc[i]]];
        NSError *mask_ns = nil;
        id<MTLDevice> mdev = dev_;
        std::future<id<MTLLibrary>> masks = std::async(std::launch::async, [mdev, msrc, &mask_ns]() -> id<MTLLibrary> {
            @autoreleasepool {
                MTLCompileOptions *mo = [MTLCompileOptions new];
                mo.languageVersion = MTLLanguageVersion2_4;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                mo.fastMathEnabled = NO;
#pragma clang diagnostic pop
                NSError *e = nil;
                id<MTLLibrary> l = [mdev newLibraryWithSource:[@"#define SB61_FP_CONTRACT_OFF 1\n" stringByAppendingString:msrc] options:mo error:&e];
                if (!l) l = [mdev newLibraryWithSource:msrc options:mo error:&e];
                if (!l) mask_ns = e;
                return l;
            }
        });
        NSError *err = nil;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            if (why) *why = "6.1 MFM kernels did not compile (run-time Metal compile on " + gpu + "):\n" + ns_error_text(err);
            return false;
        }
        std::string pso_err;
        id<MTLLibrary> from = lib;
        auto pso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [from newFunctionWithName:name];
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
        if (wronski) {
            k_[7] = pso(@"sb61_k_wr_cov");
            k_[8] = pso(@"sb61_k_wr_merge");
            k_[9] = pso(@"sb61_k_sr_green");
            k_[10] = pso(@"sb61_k_sr_colour");
            k_[11] = pso(@"sb61_k_sr_enlarge");
            k_[12] = pso(@"sb61_k_sr_gradient");
            k_[13] = pso(@"sb61_k_sr_tent_x");
            k_[14] = pso(@"sb61_k_sr_tent_y");
            k_[15] = pso(@"sb61_k_sr_step");
            k_[16] = pso(@"sb61_k_sr_sums");
            k_[17] = pso(@"sb61_k_sr_encode");
        }
        if (learned) {
            NSString *const lr[kLearned] = {@"sb61_k_lr_load", @"sb61_k_lr_sh", @"sb61_k_lr_sv", @"sb61_k_lr_base", @"sb61_k_lr_lh", @"sb61_k_lr_lv", @"sb61_k_lr_rh", @"sb61_k_lr_rv", @"sb61_k_lr_ph", @"sb61_k_lr_pv", @"sb61_k_lr_qh", @"sb61_k_lr_qv", @"sb61_k_lr_point"};
            for (int i = 0; i < kLearned; ++i) k_[kFirstLearned + i] = pso(lr[i]);
        }
        for (int i = 0; i < kKernels; ++i)
            if (!k_[i] && (i < 7 || (i < kFirstLearned ? wronski : learned))) {
                if (why) *why = "6.1 MFM pipeline creation failed on " + gpu + ": " + pso_err;
                return false;
            }
        // the four mask passes again, with the reference's exact rounding: IEEE operations only, nothing fused
        std::string mask_err;
        if (id<MTLLibrary> ml = masks.get()) {
            from = ml;
            pso_err.clear();
            NSString *const mk[4] = {@"sb61_k_guide", @"sb61_k_reject", @"sb61_k_dilate", @"sb61_k_accum"};
            for (int i = 0; i < 4; ++i) mask_[i] = pso(mk[i]);
            mask_err = pso_err;
        } else {
            mask_err = ns_error_text(mask_ns);
        }
        exact_masks_ = mask_[0] && mask_[1] && mask_[2] && mask_[3];
        if (!exact_masks_) note("the exact mask kernels are not available, fast ones used: " + mask_err.substr(0, 600));
        make_samples();
        gpu_seconds = 0.0;
        return true;
    }
    ~MetalDevice61() override {
        std::string w;
        wait(&w);
    }
    const char *name() const override { return exact_masks_ ? "Metal (fast, exact robustness mask)" : "Metal (fast)"; }
    bool exact_masks() const override { return exact_masks_; }
    void drop_exact_masks(const std::string &why) override {
        exact_masks_ = false;
        note("fast robustness mask: " + why);
    }

    // the engine relies on zero-filled buffers (accumulated weights)
    SbBuf61 alloc(size_t bytes) override {
        SbBuf61 b = alloc_uncleared(bytes);
        if (b) std::memset(b.cpu, 0, std::max<size_t>(bytes, 16));
        return b;
    }
    SbBuf61 alloc_uncleared(size_t bytes) override {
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
        id<MTLComputeCommandEncoder> e = enc(0, &p, sizeof p);
        bind(e, {alu, pk, lut, tcx, tcy, g, cov});
        dispatch(e, pipe(0), p.GW, p.GH);
    }
    void reject(const Sb61RejectP &p, SbBuf61 alu, SbBuf61 bg, SbBuf61 ag, SbBuf61 flow, SbBuf61 unb, SbBuf61 lut, SbBuf61 tcx,
                SbBuf61 tcy, SbBuf61 rej) override {
        id<MTLComputeCommandEncoder> e = enc(1, &p, sizeof p);
        bind(e, {alu, bg, ag, flow, unb, lut, tcx, tcy, rej});
        dispatch(e, pipe(1), p.GW, p.GH);
    }
    void dilate(const Sb61DilateP &p, SbBuf61 alu, SbBuf61 rej, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 dil) override {
        id<MTLComputeCommandEncoder> e = enc(2, &p, sizeof p);
        bind(e, {alu, rej, tcx, tcy, dil});
        dispatch(e, pipe(2), p.GW, p.GH);
    }
    void accum(const Sb61AccumP &p, SbBuf61 alu, SbBuf61 dil, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 accw) override {
        id<MTLComputeCommandEncoder> e = enc(3, &p, sizeof p);
        bind(e, {alu, dil, tcx, tcy, accw});
        dispatch(e, pipe(3), p.GW, p.GH);
    }
    void merge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov, SbBuf61 dil, SbBuf61 flow, SbBuf61 tox, SbBuf61 toy,
               SbBuf61 acc) override {
        id<MTLComputeCommandEncoder> e = enc(4, &p, sizeof p);
        bind(e, {alu, pk, cov, dil, flow, tox, toy, acc});
        dispatch(e, k_[4], p.VW, p.rows);
    }
    void basemerge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov0, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 acc,
                   SbBuf61 pl) override {
        id<MTLComputeCommandEncoder> e = enc(5, &p, sizeof p);
        bind(e, {alu, pk, cov0, accw, tox, toy, acc, pl});
        dispatch(e, k_[5], p.VW, p.rows);
    }
    void denoise(const Sb61DenoiseP &p, SbBuf61 alu, SbBuf61 in, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 out) override {
        id<MTLComputeCommandEncoder> e = enc(6, &p, sizeof p);
        bind(e, {alu, in, accw, tox, toy, out});
        dispatch(e, k_[6], p.VW, p.rows);
    }
    void wr_cov(const Sb61WrP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 cov) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(7, &p, sizeof p);
        bind(e, {dn, dn, dnl, cov});   // buffer(1) = the ALU slot, unused by the fast kernels
        dispatch(e, k_[7], p.gw, p.prows);
    }
    void wr_merge(const Sb61WrP &p, const Sb61WrF *f, int n, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow, SbBuf61 mask,
                  SbBuf61 cov, SbBuf61 tox, SbBuf61 toy, SbBuf61 out, SbBuf61 accw) override {
        if (!wr_ready()) return;
        if (n < 1 || (size_t)n * sizeof *f > 4096) {   // setBytes' limit
            if (wr_err_.empty()) wr_err_ = "the Wronski merge cannot take " + std::to_string(n) + " frames";
            return;
        }
        id<MTLComputeCommandEncoder> e = enc(8, &p, sizeof p);
        bind(e, {alu, dn, dnl, flow, mask, cov, tox, toy, out});
        [e setBytes:f length:(NSUInteger)((size_t)n * sizeof *f) atIndex:10];
        [e setBytes:&n length:sizeof n atIndex:11];
        [e setBuffer:(__bridge id<MTLBuffer>)accw.handle offset:accw.offset atIndex:12];
        dispatch(e, k_[8], p.ow, p.rows);
    }
    void sr_start(const Sb61SrP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 green, SbBuf61 colour, SbBuf61 y) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(9, &p, sizeof p);
        bind(e, {dn, dnl, green});
        dispatch(e, k_[9], p.w.W, p.nr);
        e = enc(10, &p, sizeof p);
        bind(e, {dn, dnl, green, colour});
        dispatch(e, k_[10], p.w.W, p.nr);
        e = enc(11, &p, sizeof p);
        bind(e, {colour, y});
        dispatch(e, k_[11], p.w.ow, p.w.rows);
    }
    void sr_gradient(const Sb61SrP &p, const Sb61WrF *f, int n, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow, SbBuf61 mask,
                     SbBuf61 tox, SbBuf61 toy, SbBuf61 y, SbBuf61 g) override {
        if (!wr_ready()) return;
        if (n < 1 || (size_t)n * sizeof *f > 4096) {   // setBytes' limit
            if (wr_err_.empty()) wr_err_ = "the SR merge cannot take " + std::to_string(n) + " frames";
            return;
        }
        id<MTLComputeCommandEncoder> e = enc(12, &p, sizeof p);
        bind(e, {alu, dn, dnl, flow, mask, tox, toy, y, g});
        [e setBytes:f length:(NSUInteger)((size_t)n * sizeof *f) atIndex:10];
        [e setBytes:&n length:sizeof n atIndex:11];
        dispatch(e, k_[12], p.w.ow, p.w.rows);
    }
    void sr_tent(const Sb61SrP &p, SbBuf61 in, SbBuf61 tmp, SbBuf61 out) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(13, &p, sizeof p);
        bind(e, {in, tmp});
        dispatch(e, k_[13], p.w.ow, p.w.rows);
        e = enc(14, &p, sizeof p);
        bind(e, {tmp, out});
        dispatch(e, k_[14], p.w.ow, p.w.rows);
    }
    void sr_step(const Sb61SrP &p, SbBuf61 s, SbBuf61 y) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(15, &p, sizeof p);
        bind(e, {s, y});
        dispatch(e, k_[15], p.w.ow, p.w.rows);
    }
    void sr_sums(const Sb61SrP &p, SbBuf61 a, SbBuf61 b, SbBuf61 c, SbBuf61 out) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(16, &p, sizeof p);
        bind(e, {a, b, c, out});
        dispatch(e, k_[16], 1, p.outn);
    }
    void sr_encode(const Sb61SrP &p, SbBuf61 y, SbBuf61 out) override {
        if (!wr_ready()) return;
        id<MTLComputeCommandEncoder> e = enc(17, &p, sizeof p);
        bind(e, {y, out});
        dispatch(e, k_[17], p.w.ow, p.outn);
    }
    bool learned_inputs(const Sb61LrP &p0, SbBuf61 dr, SbBuf61 dc, SbBuf61 flow, SbBuf61 tv, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 rc,
                        SbBuf61 work, SbBuf61 out) override {
        if (!k_[kFirstLearned]) return false;
        Sb61LrP p = p0;
        auto pass = [&](int i, std::initializer_list<SbBuf61> bufs) {
            id<MTLComputeCommandEncoder> e = enc(kFirstLearned + i, &p, sizeof p);
            bind(e, bufs);
            dispatch(e, k_[kFirstLearned + i], p.w, p.h);
        };
        pass(0, {dr, dc, flow, tcx, tcy, rc});
        pass(1, {rc, work});
        pass(2, {rc, work});
        pass(3, {rc, work});
        pass(4, {work});
        pass(5, {work, out});
        pass(6, {work});
        pass(7, {work, out});
        for (p.k = 5; p.k <= 17; p.k += 12) {
            pass(8, {work});
            pass(9, {rc, work, out});
            pass(10, {work});
            pass(11, {work, out});
        }
        pass(12, {rc, work, flow, tv, tcx, tcy, out});
        return true;
    }
    void commit() override {
        if (!cb_) return;
        if (ce_) [ce_ endEncoding];
        ce_ = nil;
        [cb_ commit];
        inflight_.push_back(cb_);
        inflight_segs_.push_back(segs_);
        segs_.clear();
        ce_kernel_ = -1;
        cb_ = nil;
    }
    bool wait(std::string *why) override {
        commit();
        bool ok = true;
        for (size_t i = 0; i < inflight_.size(); ++i) ok = finish(inflight_[i], inflight_segs_[i], why) && ok;
        inflight_.clear();
        inflight_segs_.clear();
        return wr_ok(why) && ok;
    }
    bool wait_oldest(std::string *why) override {
        commit();
        if (inflight_.empty()) return wr_ok(why);
        id<MTLCommandBuffer> c = inflight_.front();
        const std::vector<Seg> segs = inflight_segs_.front();
        inflight_.erase(inflight_.begin());
        inflight_segs_.erase(inflight_segs_.begin());
        const bool ok = finish(c, segs, why);
        return wr_ok(why) && ok;
    }
    bool wr_ok(std::string *why) {
        if (wr_err_.empty()) return true;
        if (why) *why = wr_err_;
        return false;
    }
    // the dispatches of one kernel in one encoder; its timestamps are samples first, first + 1 (first < 0: none)
    struct Seg {
        int kernel;
        long first, n;
    };
    bool finish(id<MTLCommandBuffer> c, const std::vector<Seg> &segs, std::string *why) {
        [c waitUntilCompleted];
        ++cbs_;
        const double ms = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
        if (ms > max_cb_ms_) max_cb_ms_ = ms;
        if (ms > 0.0) {
            gpu_ms_ += ms;
            gpu_seconds = gpu_ms_ / 1000.0;
            book_kernels(segs, ms / 1000.0);
        }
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
    // the Wronski merge kernels exist only on a device made with them: a dispatch without fails the run
    bool wr_ready() {
        if (k_[7] && k_[8]) return true;
        if (wr_err_.empty()) wr_err_ = "the Wronski merge kernels were not compiled for this Metal device";
        return false;
    }
    void make_samples() {
        if (![dev_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for (id<MTLCounterSet> cs in dev_.counterSets) {
            if (![cs.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = cs;
            d.label = @"hhsr kernels";
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = (NSUInteger)kSamples;
            NSError *e = nil;
            samples_ = [dev_ newCounterSampleBufferWithDescriptor:d error:&e];
            if (!samples_) note("no timestamp samples: " + ns_error_text(e).substr(0, 200));
            return;
        }
    }
    // the command buffer's GPU time over its kernels, by their ticks (no assumption about the tick length)
    void book_kernels(const std::vector<Seg> &segs, double seconds) {
        long first = -1, last = -1;
        for (const Seg &g : segs)
            if (g.first >= 0) {
                if (first < 0) first = g.first;
                last = g.first + 1;
            }
        if (!samples_ || first < 0) return;
        @autoreleasepool {
            NSData *d = [samples_ resolveCounterRange:NSMakeRange((NSUInteger)first, (NSUInteger)(last - first + 1))];
            if (!d || d.length < (NSUInteger)(last - first + 1) * sizeof(MTLCounterResultTimestamp)) return;
            const MTLCounterResultTimestamp *t = (const MTLCounterResultTimestamp *)d.bytes;
            std::vector<double> ticks(segs.size(), 0.0);
            double sum = 0.0;
            for (size_t i = 0; i < segs.size(); ++i) {
                if (segs[i].first < 0) continue;
                const uint64_t a = t[segs[i].first - first].timestamp, b = t[segs[i].first - first + 1].timestamp;
                if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b <= a) continue;
                ticks[i] = (double)(b - a);
                sum += ticks[i];
            }
            if (!(sum > 0.0)) return;
            static const char *const names[kKernels] = {
                "guide + kernel covariance", "rejection", "dilate", "accumulated weights", "per-frame merge", "base-frame merge",
                "denoise + final pass", "Wronski kernel covariance", "Wronski merge", "SR merge: green", "SR merge: colour",
                "SR merge: enlarge", "SR merge: gradient", "SR merge: smooth x", "SR merge: smooth y", "SR merge: step",
                "SR merge: step length", "SR merge: encoding",
                "learned robustness: fetch", "learned robustness: brightness x", "learned robustness: brightness y", "learned robustness: gradients", "learned robustness: shift x", "learned robustness: shift y", "learned robustness: leftover x", "learned robustness: leftover y", "learned robustness: colour shift x", "learned robustness: colour shift y", "learned robustness: colour leftover x", "learned robustness: colour leftover y", "learned robustness: small neighbourhoods"};
            for (size_t i = 0; i < segs.size(); ++i) kernels.add(names[segs[i].kernel], seconds * ticks[i] / sum, segs[i].n);
        }
    }
    id<MTLComputeCommandEncoder> enc(int ki, const void *params, size_t n) {
        if (!cb_) cb_ = [queue_ commandBuffer];
        if (samples_ && ce_ && ce_kernel_ != ki) {   // another kernel: its own encoder, for its own timestamps
            [ce_ endEncoding];
            ce_ = nil;
        }
        if (!ce_) {   // serial dispatch type: each dispatch sees the previous ones
            Seg g = {ki, -1, 0};
            if (samples_ && next_sample_ + 2 <= kSamples) {
                MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
                pd.dispatchType = MTLDispatchTypeSerial;
                pd.sampleBufferAttachments[0].sampleBuffer = samples_;
                pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)next_sample_;
                pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)next_sample_ + 1;
                ce_ = [cb_ computeCommandEncoderWithDescriptor:pd];
                g.first = next_sample_;
                next_sample_ += 2;
            } else {
                ce_ = [cb_ computeCommandEncoder];
            }
            segs_.push_back(g);
            ce_kernel_ = ki;
        }
        if (!segs_.empty()) ++segs_.back().n;
        [ce_ setComputePipelineState:pipe(ki)];
        [ce_ setBytes:params length:(NSUInteger)n atIndex:0];
        return ce_;
    }
    static void bind(id<MTLComputeCommandEncoder> e, std::initializer_list<SbBuf61> bufs) {
        NSUInteger i = 1;
        for (const SbBuf61 &b : bufs) {
            [e setBuffer:(__bridge id<MTLBuffer>)b.handle offset:(NSUInteger)b.offset atIndex:i];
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
    // timestamps per kernel (nil samples_: not supported). 4096 samples = the largest sample buffer (32 KB); a run uses
    // about two per kernel change, and encoders beyond them are just not timed
    static constexpr long kSamples = 4096;
    id<MTLCounterSampleBuffer> samples_ = nil;
    long next_sample_ = 0;
    std::vector<Seg> segs_;                       // of the open command buffer
    std::vector<std::vector<Seg>> inflight_segs_; // beside inflight_
    int ce_kernel_ = -1;
    std::string notes_;
    long dispatches_ = 0, cbs_ = 0;
    double gpu_ms_ = 0.0, max_cb_ms_ = 0.0;
    size_t cur_ = 0, peak_ = 0;
    static constexpr int kFirstLearned = 18, kLearned = 13, kKernels = kFirstLearned + kLearned;
    id<MTLComputePipelineState> k_[kKernels] = {};   // nil
    id<MTLComputePipelineState> mask_[4] = {};       // guide, reject, dilate, accum with the exact rules
    bool exact_masks_ = false;
    id<MTLComputePipelineState> pipe(int ki) const { return ki < 4 && exact_masks_ ? mask_[ki] : k_[ki]; }
    std::string wr_err_;
};

}  // namespace

std::unique_ptr<MfmDevice61> make_metal_device61(std::string *why, bool wronski, bool learned) {
    std::unique_ptr<MetalDevice61> d(new MetalDevice61());
    if (!d->init(why, wronski, learned)) return nullptr;
    return std::unique_ptr<MfmDevice61>(d.release());
}

}  // namespace mfm61
