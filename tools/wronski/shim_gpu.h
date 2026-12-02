// PC mirror of wr_metal.mm's MetalGpu: the device interface of core/wronski/wr_gpu_burst.h implemented
// with the msl_shim CPU run of WronskiKernels.metal. Kernels execute immediately, in the order the
// orchestration encodes them (= the Metal command order). GPU-only buffers / textures start filled with
// NaN (Metal private memory is uninitialised), so a missing clear shows up here.
#pragma once

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../core/wronski/wr_align_shared.h"
#include "../../core/wronski/wr_sabre_shared.h"
#include "shim_kernels.h"

class ShimGpu {
public:
    using Buf = std::shared_ptr<std::vector<float>>;
    using Tex = std::shared_ptr<mshim::TexStore>;
    using Cmd = int;

    size_t max_bytes = (size_t)1 << 30;   // device maxBufferLength stand-in (lower it to exercise banding)
    size_t allocated = 0, peak = 0;       // bytes of buffers + textures

    bool init(std::string&) { return true; }
    size_t max_buffer_bytes() const { return max_bytes; }
    int slots = 0;   // 0 = as MetalGpu (2 up to 64 MB per frame, else 1)
    int upload_slots(size_t raw_bytes) const { return slots ? slots : (raw_bytes <= ((size_t)64 << 20) ? 2 : 1); }
    Buf buffer(size_t bytes, bool shared) {
        Buf b = std::make_shared<std::vector<float>>((bytes + 3) / 4, shared ? 0.f : std::numeric_limits<float>::quiet_NaN());
        count(bytes);
        return b;
    }
    float* map(const Buf& b) { return b->data(); }
    Tex texture(int w, int h, int nc, const float* init) {
        Tex t = std::make_shared<mshim::TexStore>();
        t->alloc(w, h, nc, std::numeric_limits<float>::quiet_NaN());
        if (init) std::copy(init, init + (size_t)w * h * nc, t->d);
        count((size_t)w * h * nc * 4);
        return t;
    }
    void begin() {}
    Cmd commit() { return ++cmds_; }
    bool wait(Cmd) { return true; }
    bool failed() const { return false; }
    template <class F>
    bool call(F f) { return f(); }
    void zero(const Buf& b) { std::fill(b->begin(), b->end(), 0.f); }

    // kernels (WronskiKernels.metal), arguments in kernel order
    void unpack(const Buf& src, const Tex& raw, const WrUnpackParams& p) { mshim::k_unpack(p, src->data(), *raw); }
    void quad(const Tex& raw, const Buf& out, const WrPlaneParams& p) { mshim::k_quad(p, out->data(), *raw); }
    void conv_v(const Buf& in, const Buf& out, const WrPlaneParams& p) { mshim::k_conv_v(p, in->data(), out->data()); }
    void conv_h(const Buf& in, const Buf& out, const WrPlaneParams& p) { mshim::k_conv_h(p, in->data(), out->data()); }
    void halve(const Buf& src, const Buf& dst, const WrPlaneParams& p) { mshim::k_halve(p, src->data(), dst->data()); }
    void grad(const Buf& im, const Buf& gx, const Buf& gy, const WrPlaneParams& p) {
        mshim::k_grad(p, im->data(), gx->data(), gy->data());
    }
    void tensor(const Buf& gx, const Buf& gy, const Buf& sxx, const Buf& sxy, const Buf& syy, const WrTileParams& p) {
        mshim::k_tensor(p, gx->data(), gy->data(), sxx->data(), sxy->data(), syy->data());
    }
    void bm(const Buf& ref, const Buf& mov, const Buf& idx, const Buf& idy, const Buf& odx, const Buf& ody,
            const WrTileParams& p) {
        mshim::k_bm(p, ref->data(), mov->data(), idx->data(), idy->data(), odx->data(), ody->data());
    }
    void ica(const Buf& ref, const Buf& gx, const Buf& gy, const Buf& sxx, const Buf& sxy, const Buf& syy, const Buf& mov,
             const Buf& idx, const Buf& idy, const Buf& odx, const Buf& ody, const WrTileParams& p) {
        mshim::k_ica(p, ref->data(), gx->data(), gy->data(), sxx->data(), sxy->data(), syy->data(), mov->data(),
                     idx->data(), idy->data(), odx->data(), ody->data());
    }
    void transfer(const Buf& sdx, const Buf& sdy, const Buf& ref, const Buf& mov, const Buf& odx, const Buf& ody,
                  const WrTransferParams& p) {
        mshim::k_transfer(p, sdx->data(), sdy->data(), ref->data(), mov->data(), odx->data(), ody->data());
    }
    void median(const Buf& idx, const Buf& idy, const Buf& odx, const Buf& ody, const WrMedianParams& p) {
        mshim::k_median(p, idx->data(), idy->data(), odx->data(), ody->data());
    }
    void flowtex(const Buf& mu, const Buf& mv, const Tex& out, const WrPlaneParams& p) {
        mshim::k_flowtex(p, mu->data(), mv->data(), *out);
    }
    void fill(const Tex& t, const WrFillParams& p) { mshim::k_fill(p, *t); }
    void guide(const Tex& raw, const Tex& out, const WrGuideParams& p) { mshim::k_guide(p, *raw, *out); }
    void blur(const Tex& in, const Tex& out, const WrGuideParams& p) { mshim::k_blur(p, *in, *out); }
    void reject(const Tex& ref_stats, const Tex& mov_stats, const Tex& flow, const Tex& lut, const Tex& out,
                const Tex& unb, const WrRejectParams& p) {
        mshim::k_reject(p, *ref_stats, *mov_stats, *flow, *lut, *out, *unb);
    }
    void min5acc(const Tex& src, const Tex& out, const Tex& acc, const WrPlaneParams& p) {
        mshim::k_min5_acc(p, *src, *out, *acc);
    }
    void prec(const Tex& raw, const Tex& lut, const Tex& out, const WrPrecisionParams& p) {
        mshim::k_prec(p, *raw, *lut, *out);
    }
    void fusion(const Tex& raw, const Tex& flow, const Tex& precision, const Tex& rob, const Tex& acc, const Buf& num,
                const Buf& den, const WrFusionParams& p) {
        mshim::k_fusion(p, num->data(), den->data(), *raw, *flow, *precision, *rob, *acc);
    }
    void resolve(const Buf& num, const Buf& den, const Buf& out, const WrResolveParams& p) {
        mshim::k_resolve(p, num->data(), den->data(), out->data());
    }
    void acc_out(const Tex& acc, const Buf& out, const WrFlipParams& p) { mshim::k_acc_out(p, out->data(), *acc); }
    void sabre_guide(const Tex& raw, const Tex& lut, const Tex& out, const WrSabreParams& p) {
        mshim::k_sabre_guide(p, *raw, *lut, *out);
    }
    void sabre_base(const Tex& guide, const Tex& out, const WrSabreParams& p) { mshim::k_sabre_base(p, *guide, *out); }
    void sabre_reject(const Tex& base, const Tex& alt, const Tex& flow, const Tex& unb, const Tex& lut, const Tex& out,
                      const Buf& grey_ref, const Buf& gn, const Buf& warped, const WrSabreParams& p) {
        mshim::k_sabre_reject(p, grey_ref->data(), gn->data(), warped->data(), *base, *alt, *flow, *unb, *lut, *out);
    }
    void es_ref(const Buf& grey, const Buf& gn, const WrSabreParams& p) { mshim::k_es_ref(p, grey->data(), gn->data()); }
    void es_warp(const Buf& mov, const Buf& fdx, const Buf& fdy, const Tex& flow, const Buf& warped,
                 const WrSabreParams& p) {
        mshim::k_es_warp(p, mov->data(), fdx->data(), fdy->data(), warped->data(), *flow);
    }
    void sabre_dilate(const Tex& rej, const Tex& out, const Tex& acc, const WrSabreParams& p) {
        mshim::k_sabre_dilate(p, *rej, *out, *acc);
    }

private:
    void count(size_t bytes) {
        allocated += bytes;
        peak = std::max(peak, allocated);
    }
    int cmds_ = 0;
};
