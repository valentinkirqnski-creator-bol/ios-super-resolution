// mfm84_cpu.h - MfmDevice84 on the CPU: the same per-pixel functions the Metal kernels are built from
// (gpu/sb84_passes.h, C++ branch), rows spread over threads. The device of the PC builds (tests, the PC mirror of the
// app); the phone runs the Metal device (mfm84_metal.h) and never this one. Every output texel is computed by the same
// operations whatever the thread count, so the result equals the Metal device's bit for bit (the engine's GPU
// self-check compares the two).
#pragma once
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#include "mfm84_device.h"

namespace mfm84 {

class CpuDevice84 : public MfmDevice84 {
public:
    const char *name() const override { return "CPU"; }
    SbBuf84 alloc(size_t bytes) override {
        void *p = std::calloc(std::max<size_t>(bytes, 16), 1);
        SbBuf84 b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return b;
    }
    void release(SbBuf84 &b) override {
        if (b.handle) cur_ -= b.bytes;
        std::free(b.handle);
        b = SbBuf84();
    }
    void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 g,
               SbBuf84 cov) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 g4[4], cc = 0;
                sb84_guide_pixel(A, p, (const sb84_u16 *)raw.cpu, (const float *)lut.cpu, tx[x], ty[y], g4, cc);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)g.cpu)[i * 4 + c] = (uint16_t)g4[c];
                ((uint32_t *)cov.cpu)[i] = cc;
            }
        });
    }
    void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 o4[4];
                sb84_baseref_pixel(A, p, (const sb84_u16 *)guide0.cpu, tx[x], ty[y], o4);
                for (int c = 0; c < 4; ++c) ((uint16_t *)out.cpu)[((size_t)y * p.GW + x) * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut,
                SbBuf84 tcx, SbBuf84 tcy, SbBuf84 rej) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        rows(p.GH, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb84_reject_pixel(
                    A, p, (const sb84_u16 *)baseref.cpu, (const sb84_u16 *)alt.cpu, (const sb84_u16 *)flow.cpu,
                    (const sb84_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]);
        });
    }
    void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        rows(p.QH, [&](int y) {
            for (int x = 0; x < p.QW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.QW + x] = (uint8_t)sb84_dilate_pixel(A, p, (const sb84_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    void accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 acc) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        rows(p.QH, [&](int y) {
            for (int x = 0; x < p.QW; ++x) {
                uint8_t &a = ((uint8_t *)acc.cpu)[(size_t)y * p.QW + x];
                a = (uint8_t)sb84_accum_pixel(A, p, (const sb84_u8 *)dil.cpu, tx[x], ty[y], (sb84_u32)a);
            }
        });
    }
    void merge(const Sb84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow, SbBuf84 tox, SbBuf84 toy,
               SbBuf84 acc) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        rows(p.rows, [&](int y) {
            uint16_t *row = (uint16_t *)acc.cpu + (size_t)y * p.OW * 6;
            for (int x = 0; x < p.OW; ++x) {
                sb84_u32 a6[6];
                for (int c = 0; c < 6; ++c) a6[c] = row[(size_t)x * 6 + c];
                sb84_merge_pixel(A, p, (const sb84_u16 *)raw.cpu, (const sb84_u32 *)cov.cpu, (const sb84_u8 *)dil.cpu,
                                 (const sb84_u16 *)flow.cpu, tx[x], ty[p.y0 + y], a6);
                for (int c = 0; c < 6; ++c) row[(size_t)x * 6 + c] = (uint16_t)a6[c];
            }
        });
    }
    void norm(const Sb84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 acc, SbBuf84 out) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tox.cpu, *ty = (const float *)toy.cpu;
        rows(p.rows, [&](int y) {
            const uint16_t *row = (const uint16_t *)acc.cpu + (size_t)y * p.OW * 6;
            uint16_t *o = (uint16_t *)out.cpu + (size_t)y * p.OW * 4;
            for (int x = 0; x < p.OW; ++x) {
                sb84_u32 a6[6], o4[4];
                for (int c = 0; c < 6; ++c) a6[c] = row[(size_t)x * 6 + c];
                sb84_norm_pixel(A, p, (const sb84_u8 *)accum.cpu, tx[x], ty[p.y0 + y], a6, o4);
                for (int c = 0; c < 4; ++c) o[(size_t)x * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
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

}  // namespace mfm84
