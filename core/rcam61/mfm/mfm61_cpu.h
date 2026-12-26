// mfm61_cpu.h - MfmDevice61 on the CPU: the per-pixel functions the Metal kernels are built from
// (gpu/mfm61_passes.h, C++ branch), rows spread over threads. The EXACT path (Config::rcam61_exact, and every build
// without Metal): with the ALU blob it is bit-identical to the reference implementation. Every output texel is computed
// by the same operations whatever the thread count.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#include "mfm61_device.h"

namespace mfm61 {

class CpuDevice61 : public MfmDevice61 {
public:
    explicit CpuDevice61(int threads = 0) : threads_(threads) {}
    const char *name() const override { return "CPU (exact)"; }
    SbBuf61 alloc(size_t bytes) override {
        void *p = std::calloc(std::max<size_t>(bytes, 16), 1);
        SbBuf61 b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return b;
    }
    SbBuf61 alloc_uncleared(size_t bytes) override {
        void *p = std::malloc(std::max<size_t>(bytes, 16));
        SbBuf61 b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return b;
    }
    void release(SbBuf61 &b) override {
        if (b.handle) cur_ -= b.bytes;
        std::free(b.handle);
        b = SbBuf61();
    }
    void guide(const Sb61GuideP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 lut, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 g, SbBuf61 cov) override {
        Timer61 timer(kernels, "guide + kernel covariance");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        uint16_t *G = (uint16_t *)g.cpu, *C = (uint16_t *)cov.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                float o0[4], o1[3];
                sb61_guide_pixel(A, p, (const sb61_u8 *)pk.cpu, (const float *)lut.cpu, tx[x], ty[y], o0, o1);
                const size_t i = (size_t)y * p.GW + x;
                if (p.mode != 2)
                    for (int c = 0; c < 4; ++c) G[i * 4 + c] = (uint16_t)sb61_h(o0[c]);
                if (p.mode != 0)
                    for (int c = 0; c < 3; ++c) C[i * 3 + c] = (uint16_t)sb61_h(o1[c]);
            }
        });
    }
    void reject(const Sb61RejectP &p, SbBuf61 alu, SbBuf61 bg, SbBuf61 ag, SbBuf61 flow, SbBuf61 unb, SbBuf61 lut, SbBuf61 tcx,
                SbBuf61 tcy, SbBuf61 rej) override {
        Timer61 timer(kernels, "rejection");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb61_to_unorm8(
                    sb61_reject_pixel(A, p, (const sb61_u16 *)bg.cpu, (const sb61_u16 *)ag.cpu, (const sb61_u16 *)flow.cpu,
                                      (const sb61_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]));
        });
    }
    void dilate(const Sb61DilateP &p, SbBuf61 alu, SbBuf61 rej, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 dil) override {
        Timer61 timer(kernels, "dilate");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.GW + x] =
                    (uint8_t)sb61_to_unorm8(sb61_dilate_pixel(A, p, (const sb61_u8 *)rej.cpu, tx[x], ty[y]));
        });
    }
    void accum(const Sb61AccumP &p, SbBuf61 alu, SbBuf61 dil, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 accw) override {
        Timer61 timer(kernels, "accumulated weights");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                uint8_t &a = ((uint8_t *)accw.cpu)[(size_t)y * p.GW + x];
                a = (uint8_t)sb61_accum_pixel(A, p, (const sb61_u8 *)dil.cpu, tx[x], ty[y], (sb61_u32)a);
            }
        });
    }
    void merge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov, SbBuf61 dil, SbBuf61 flow, SbBuf61 tox, SbBuf61 toy,
               SbBuf61 acc) override {
        Timer61 timer(kernels, "per-frame merge");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        uint16_t *ac = (uint16_t *)acc.cpu;
        rows(p.rows, [&](int y) {
            const int vy = p.y0 + y;
            uint16_t *row = ac + ((size_t)(p.VY + vy - p.r0) * p.TWs + p.VX) * 6;
            for (int x = 0; x < p.VW; ++x) {
                float col[3], wts[3];
                sb61_merge_contrib(A, p, (const sb61_u8 *)pk.cpu, (const sb61_u16 *)cov.cpu, (const sb61_u8 *)dil.cpu,
                                   (const sb61_u16 *)flow.cpu, (const sb61_u8 *)dil.cpu, tx[x], ty[vy], col, wts);
#ifdef SB61_FAST
                if (wts[0] == 0.0f && wts[1] == 0.0f && wts[2] == 0.0f) continue;
#endif
                uint16_t *a = row + (size_t)x * 6;
                for (int c = 0; c < 3; ++c) {
                    a[c] = (uint16_t)sb61_blend_add16(a[c], col[c]);
                    a[3 + c] = (uint16_t)sb61_blend_add16(a[3 + c], wts[c]);
                }
            }
        });
    }
    void basemerge(const Sb61MergeP &p, SbBuf61 alu, SbBuf61 pk, SbBuf61 cov0, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 acc,
                   SbBuf61 pl) override {
        Timer61 timer(kernels, "base-frame merge");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        const uint16_t *ac = (const uint16_t *)acc.cpu;
        uint16_t *P = (uint16_t *)pl.cpu;
        rows(p.rows, [&](int y) {
            const int vy = p.y0 + y;
            for (int x = 0; x < p.VW; ++x) {
                const float tcx = tx[x], tcy = ty[vy];
                float col[3], wts[3];
                sb61_merge_contrib(A, p, (const sb61_u8 *)pk.cpu, (const sb61_u16 *)cov0.cpu, (const sb61_u8 *)accw.cpu,
                                   (const sb61_u16 *)acc.cpu, (const sb61_u8 *)accw.cpu, tcx, tcy, col, wts);
                const size_t o = (size_t)(p.VY + vy - p.r0) * p.TWs + p.VX + x;
                const float wcx = sb61_mad(tcx, p.its[0], p.ito[0]), wcy = sb61_mad(tcy, p.its[1], p.ito[1]);
                for (int c = 0; c < 3; ++c) {
                    const float s = sb61_band_nearest(ac, p.TWs, p.THs, p.r0, p.rows_buf, 6, 3 + c, wcx, wcy);
                    const float tw = s + wts[c];
                    const float sr = sb61_q16(sb61_g_rcp(A, tw)), sa = sb61_q16(col[c]);
                    P[o * 3 + c] = (uint16_t)sb61_blend_alpha_color16(sr, sa, ac[o * 6 + c]);
                }
            }
        });
    }
    void denoise(const Sb61DenoiseP &p, SbBuf61 alu, SbBuf61 in, SbBuf61 accw, SbBuf61 tox, SbBuf61 toy, SbBuf61 out) override {
        Timer61 timer(kernels, "denoise + final pass");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        uint16_t *O = (uint16_t *)out.cpu;
        rows(p.rows, [&](int y) {
            const int vy = p.y0 + y;
            for (int x = 0; x < p.VW; ++x) {
                float o[3];
                sb61_u32 v[3];
                sb61_denoise_pixel(A, p, (const sb61_u16 *)in.cpu, (const sb61_u8 *)accw.cpu, tx[x], ty[vy], o, v);
                if (p.final_out) {
                    const size_t i = ((size_t)y * p.VW + x) * 3;
                    for (int c = 0; c < 3; ++c) O[i + c] = (uint16_t)v[c];
                } else {
                    const size_t i = ((size_t)(p.VY + vy - p.ro0) * p.TWs + p.VX + x) * 3;
                    for (int c = 0; c < 3; ++c) O[i + c] = (uint16_t)sb61_h(o[c]);
                }
            }
        });
    }
    void wr_cov(const Sb61WrP &p, SbBuf61 dn, SbBuf61 dnl, SbBuf61 cov) override {
        Timer61 timer(kernels, "Wronski kernel covariance");
        rows(p.prows, [&](int ly) {
            for (int x = 0; x < p.gw; ++x)
                sb61_wr_cov_pixel(p, (const sb61_u16 *)dn.cpu, (const float *)dnl.cpu, x, ly, (float *)cov.cpu);
        });
    }
    void wr_merge(const Sb61WrP &p, const Sb61WrF *f, int n, SbBuf61 alu, SbBuf61 dn, SbBuf61 dnl, SbBuf61 flow, SbBuf61 mask,
                  SbBuf61 cov, SbBuf61 tox, SbBuf61 toy, SbBuf61 out) override {
        Timer61 timer(kernels, "Wronski merge");
        const sb61_u8 *A = (const sb61_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        uint16_t *O = (uint16_t *)out.cpu;
        std::vector<Sb61WrP> q((size_t)n);
        for (int k = 0; k < n; ++k) {
            q[(size_t)k] = sb61_wr_frame(p, f[k]);
            q[(size_t)k].is_ref = k == n - 1 ? 1 : 0;
        }
        rows(p.rows, [&](int y) {
            const int vy = p.y0 + y;
            for (int x = 0; x < p.ow; ++x) {
                float num[3] = {0.0f, 0.0f, 0.0f}, den[3] = {0.0f, 0.0f, 0.0f}, nd[6];
                for (int k = 0; k < n; ++k) {
                    if (!sb61_wr_fusion_pixel(A, q[(size_t)k], (const sb61_u16 *)dn.cpu + f[k].dn_o, (const float *)dnl.cpu + f[k].dnl_o,
                                              (const sb61_u16 *)flow.cpu + f[k].flow_o, (const sb61_u8 *)mask.cpu + f[k].mask_o,
                                              (const float *)cov.cpu + f[k].cov_o, tx[x], ty[vy], x, vy, nd))
                        continue;
                    for (int c = 0; c < 3; ++c) {
                        num[c] = num[c] + nd[c];
                        den[c] = den[c] + nd[3 + c];
                    }
                }
                sb61_u32 v[3];
                sb61_wr_resolve_pixel(p, num, den, v);
                const size_t i = ((size_t)y * p.ow + x) * 3;
                for (int c = 0; c < 3; ++c) O[i + c] = (uint16_t)v[c];
            }
        });
    }
    void commit() override {}
    bool wait(std::string *) override { return true; }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

private:
    void rows(int n, const std::function<void(int)> &f) const {
        const int hw = threads_ > 0 ? threads_ : (int)std::thread::hardware_concurrency();
        const int nt = std::max(1, std::min(n, hw));
        if (nt == 1) {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
        for (auto &x : th) x.join();
    }
    int threads_ = 0;
    size_t cur_ = 0, peak_ = 0;
};

}  // namespace mfm61
