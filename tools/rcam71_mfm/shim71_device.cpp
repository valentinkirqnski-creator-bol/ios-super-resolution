// shim71_device.cpp - see shim71_device.h
#include "shim71_device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace shim71 {
namespace {
void rows(int n, const std::function<void(int)> &f) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int y = t; y < n; y += nt) f(y); });
    for (auto &x : th) x.join();
}
template <class T> T *P(mfm71::Buf71 b) { return (T *)b.cpu; }

class ShimDevice71 : public mfm71::MfmDevice71 {
public:
    const char *name() const override { return "PC shim (Mfm71Kernels.metal as C++)"; }
    mfm71::Buf71 alloc(size_t bytes) override {
        mfm71::Buf71 b;
        b.cpu = std::calloc(std::max<size_t>(bytes, 16), 1);
        if (!b.cpu) return mfm71::Buf71();
        b.handle = b.cpu;
        b.bytes = bytes;
        cur_ += bytes;
        peak_ = std::max(peak_, cur_);
        return b;
    }
    void release(mfm71::Buf71 &b) override {
        if (b.handle) { std::free(b.handle); cur_ -= b.bytes; }
        b = mfm71::Buf71();
    }
    void guide(const Sb71GuideP &p, mfm71::Buf71 alu, mfm71::Buf71 raw, mfm71::Buf71 lut, mfm71::Buf71 tcx, mfm71::Buf71 tcy,
               mfm71::Buf71 g, mfm71::Buf71 cov) override {
        ++n_;
        rows(p.GH, [&](int y) {
            guide_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint16_t>(g),
                      P<uint32_t>(cov), y);
        });
    }
    void baseref(const Sb71BaseRefP &p, mfm71::Buf71 alu, mfm71::Buf71 g0, mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 out) override {
        ++n_;
        rows(p.GH, [&](int y) { baseref_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(g0), P<float>(tcx), P<float>(tcy), P<uint16_t>(out), y); });
    }
    void reject(const Sb71RejectP &p, mfm71::Buf71 alu, mfm71::Buf71 br, mfm71::Buf71 alt, mfm71::Buf71 flow, mfm71::Buf71 unb,
                mfm71::Buf71 lut, mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 rej) override {
        ++n_;
        rows(p.GH, [&](int y) {
            reject_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(br), P<uint16_t>(alt), P<uint16_t>(flow), P<uint8_t>(unb),
                       P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint8_t>(rej), y);
        });
    }
    void dilate(const Sb71DilateP &p, mfm71::Buf71 alu, mfm71::Buf71 rej, mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 dil) override {
        ++n_;
        rows(p.GH, [&](int y) { dilate_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(rej), P<float>(tcx), P<float>(tcy), P<uint8_t>(dil), y); });
    }
    void accum(const Sb71AccumP &p, mfm71::Buf71 alu, mfm71::Buf71 dil, mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 a) override {
        ++n_;
        rows(p.GH, [&](int y) { accum_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(dil), P<float>(tcx), P<float>(tcy), P<uint8_t>(a), y); });
    }
    void merge(const Sb71MergeP &p, mfm71::Buf71 alu, mfm71::Buf71 raw, mfm71::Buf71 cov, mfm71::Buf71 dil, mfm71::Buf71 flow,
               mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 acc) override {
        ++n_;
        rows(p.rows, [&](int y) {
            merge_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<uint32_t>(cov), P<uint8_t>(dil), P<uint16_t>(flow),
                      P<float>(tcx), P<float>(tcy), P<uint16_t>(acc), y);
        });
    }
    void norm(const Sb71NormP &p, mfm71::Buf71 alu, mfm71::Buf71 accum, mfm71::Buf71 tcx, mfm71::Buf71 tcy, mfm71::Buf71 acc,
              mfm71::Buf71 out) override {
        ++n_;
        rows(p.rows, [&](int y) {
            norm_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(accum), P<float>(tcx), P<float>(tcy), P<uint16_t>(acc), P<uint16_t>(out), y);
        });
    }
    void commit() override {}
    bool wait(std::string *) override { return true; }
    std::string info() override {
        char b[160];
        std::snprintf(b, sizeof b, "%s: %d dispatches, peak %.0f MB", name(), n_, (double)peak_ / 1048576.0);
        return b;
    }
    size_t peak_bytes() const override { return peak_; }

private:
    size_t cur_ = 0, peak_ = 0;
    int n_ = 0;
};
}  // namespace

std::unique_ptr<mfm71::MfmDevice71> make_shim_device71(std::string *) {
    return std::unique_ptr<mfm71::MfmDevice71>(new ShimDevice71());
}
}  // namespace shim71
