// mfm98_cpu.h - MfmDevice98 on the CPU: the same per-pixel functions the Metal kernels are built from
// (gpu/sb98_passes.h, C++ branch), rows spread over threads. The device of the PC builds (tests, the PC mirror of the
// app); the phone runs the Metal device (mfm98_metal.h) and never this one. Every output texel is computed by the same
// operations whatever the thread count, so the result equals the Metal device's bit for bit (the engine's GPU
// self-check compares the two).
#pragma once
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#include "mfm98_device.h"

namespace mfm98 {
// the device resolve (gpu/sb98_resolve.h) on the CPU: pass 1 (green plane) over all its rows, then pass 2
template <class Rows>
inline void cpu_resolve98(const Sb98ResolveP &p, SbBuf98 norm, SbBuf98 g, SbBuf98 out, Rows &&rows) {
    const sb98_u16 *tex = (const sb98_u16 *)norm.cpu;
    short *gp = (short *)g.cpu;
    rows(p.gh, [&](int y) {
        for (int x = 0; x < p.gw; ++x) gp[(size_t)y * p.gw + x] = (short)sb98r_green(p, tex, p.gy0 + y, p.gx0 + x);
    });
    rows(p.rows, [&](int y) {
        uint16_t *o = (uint16_t *)out.cpu + (size_t)y * p.W * 3;
        for (int x = 0; x < p.W; ++x) {
            sb98_u32 o3[3];
            sb98r_output(p, tex, gp, p.y0 + y, x, o3);
            for (int c = 0; c < 3; ++c) o[(size_t)x * 3 + c] = (uint16_t)o3[c];
        }
    });
}

class CpuDevice98 : public MfmDevice98 {
public:
    const char *name() const override { return "CPU"; }
    SbBuf98 alloc(size_t bytes) override {
        void *p = std::calloc(std::max<size_t>(bytes, 16), 1);
        SbBuf98 b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return b;
    }
    void release(SbBuf98 &b) override {
        if (b.handle) cur_ -= b.bytes;
        std::free(b.handle);
        b = SbBuf98();
    }
    void guide(const Sb98GuideP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 lut, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 g,
               SbBuf98 cov) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb98_u32 g4[4], cc = 0;
                sb98_guide_pixel(A, p, (const sb98_u16 *)raw.cpu, (const float *)lut.cpu, tx[x], ty[y], g4, cc);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)g.cpu)[i * 4 + c] = (uint16_t)g4[c];
                ((uint32_t *)cov.cpu)[i] = cc;
            }
        });
    }
    void baseref(const Sb98BaseRefP &p, SbBuf98 alu, SbBuf98 guide0, SbBuf98 tcx, SbBuf98 tcy, SbBuf98 out) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb98_u32 o4[4];
                sb98_baseref_pixel(A, p, (const sb98_u16 *)guide0.cpu, tx[x], ty[y], o4);
                for (int c = 0; c < 4; ++c) ((uint16_t *)out.cpu)[((size_t)y * p.GW + x) * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    void reject(const Sb98RejectP &p, SbBuf98 alu, SbBuf98 baseref, SbBuf98 alt, SbBuf98 flow, SbBuf98 unb, SbBuf98 lut,
                SbBuf98 tcx, SbBuf98 tcy, SbBuf98 rej) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb98_reject_pixel(
                    A, p, (const sb98_u16 *)baseref.cpu, (const sb98_u16 *)alt.cpu, (const sb98_u16 *)flow.cpu,
                    (const sb98_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]);
        });
    }
    void dilate(const Sb98DilateP &p, SbBuf98 alu, SbBuf98 rej, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 dil) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        rows(p.QH, [&](int y) {
            for (int x = 0; x < p.QW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.QW + x] = (uint8_t)sb98_dilate_pixel(A, p, (const sb98_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    void accum(const Sb98AccumP &p, SbBuf98 alu, SbBuf98 dil, SbBuf98 tqx, SbBuf98 tqy, SbBuf98 acc) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        rows(p.QH, [&](int y) {
            for (int x = 0; x < p.QW; ++x) {
                uint8_t &a = ((uint8_t *)acc.cpu)[(size_t)y * p.QW + x];
                a = (uint8_t)sb98_accum_pixel(A, p, (const sb98_u8 *)dil.cpu, tx[x], ty[y], (sb98_u32)a);
            }
        });
    }
    void merge(const Sb98MergeP &p, SbBuf98 alu, SbBuf98 raw, SbBuf98 cov, SbBuf98 dil, SbBuf98 flow, SbBuf98 tox, SbBuf98 toy,
               SbBuf98 acc) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        rows(p.rows, [&](int y) {
            uint16_t *row = (uint16_t *)acc.cpu + (size_t)y * p.OW * 6;
            for (int x = 0; x < p.OW; ++x) {
                sb98_u32 a6[6];
                for (int c = 0; c < 6; ++c) a6[c] = row[(size_t)x * 6 + c];
                sb98_merge_pixel(A, p, (const sb98_u16 *)raw.cpu, (const sb98_u32 *)cov.cpu, (const sb98_u8 *)dil.cpu,
                                 (const sb98_u16 *)flow.cpu, tx[x], ty[p.y0 + y], a6);
                for (int c = 0; c < 6; ++c) row[(size_t)x * 6 + c] = (uint16_t)a6[c];
            }
        });
    }
    void norm(const Sb98NormP &p, SbBuf98 alu, SbBuf98 accum, SbBuf98 tox, SbBuf98 toy, SbBuf98 acc, SbBuf98 out) override {
        const sb98_u8 *A = (const sb98_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        rows(p.rows, [&](int y) {
            const uint16_t *row = (const uint16_t *)acc.cpu + (size_t)y * p.OW * 6;
            uint16_t *o = (uint16_t *)out.cpu + (size_t)y * p.OW * 4;
            for (int x = 0; x < p.OW; ++x) {
                sb98_u32 a6[6], o4[4];
                for (int c = 0; c < 6; ++c) a6[c] = row[(size_t)x * 6 + c];
                sb98_norm_pixel(A, p, (const sb98_u8 *)accum.cpu, tx[x], ty[p.y0 + y], a6, o4);
                for (int c = 0; c < 4; ++c) o[(size_t)x * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    bool has_resolve() const override { return true; }
    void resolve(const Sb98ResolveP &p, SbBuf98 norm, SbBuf98 g, SbBuf98 out) override { cpu_resolve98(p, norm, g, out, rows); }
    void commit() override {}
    bool wait(std::string *) override { return true; }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

private:
    static void rows(int n, const std::function<void(int)> &f) {
        const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
        for (auto &x : th) x.join();
    }
    size_t cur_ = 0, peak_ = 0;
};

}  // namespace mfm98
