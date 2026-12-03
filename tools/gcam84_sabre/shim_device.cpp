// shim_device.cpp - see shim_device.h
#include "shim_device.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "shim_kernels.h"

namespace sabre84 {

namespace {
void rows(int n, const std::function<void(int)> &f) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int y = t; y < n; y += nt) f(y); });
    for (auto &x : th) x.join();
}
template <class T> T *P(SbBuf84 b) { return (T *)b.cpu; }
}  // namespace

SbBuf84 ShimDevice84::alloc(size_t bytes) {
    SbBuf84 b;
    b.cpu = std::calloc(std::max<size_t>(bytes, 16), 1);
    if (!b.cpu) return SbBuf84();
    b.handle = b.cpu;
    b.bytes = bytes;
    cur_ += bytes;
    peak_ = std::max(peak_, cur_);
    return b;
}
void ShimDevice84::release(SbBuf84 &b) {
    if (b.handle) {
        std::free(b.handle);
        cur_ -= b.bytes;
    }
    b = SbBuf84();
}
void ShimDevice84::guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 g, SbBuf84 cov) {
    rows(p.GH, [&](int y) {
        shim84::guide_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint16_t>(g),
                          P<uint32_t>(cov), y);
    });
}
void ShimDevice84::baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) {
    rows(p.GH, [&](int y) {
        shim84::baseref_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(guide0), P<float>(tcx), P<float>(tcy), P<uint16_t>(out), y);
    });
}
void ShimDevice84::reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut,
                          SbBuf84 tcx, SbBuf84 tcy, SbBuf84 rej) {
    rows(p.GH, [&](int y) {
        shim84::reject_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(baseref), P<uint16_t>(alt), P<uint16_t>(flow), P<uint8_t>(unb),
                           P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint8_t>(rej), y);
    });
}
void ShimDevice84::dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) {
    rows(p.QH, [&](int y) {
        shim84::dilate_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(rej), P<float>(tqx), P<float>(tqy), P<uint8_t>(dil), y);
    });
}
void ShimDevice84::accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 acc) {
    rows(p.QH, [&](int y) {
        shim84::accum_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(dil), P<float>(tqx), P<float>(tqy), P<uint8_t>(acc), y);
    });
}
void ShimDevice84::merge(const Sb84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow, SbBuf84 tox,
                         SbBuf84 toy, SbBuf84 acc) {
    if (p.y0 == broken_band_y0) return;   // test hook: the band's merge "did not run"
    rows(p.rows, [&](int y) {
        shim84::merge_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<uint32_t>(cov), P<uint8_t>(dil), P<uint16_t>(flow),
                          P<float>(tox), P<float>(toy), P<uint16_t>(acc), y);
    });
}
void ShimDevice84::norm(const Sb84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 acc, SbBuf84 out) {
    rows(p.rows, [&](int y) {
        shim84::norm_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(accum), P<float>(tox), P<float>(toy), P<uint16_t>(acc),
                         P<uint16_t>(out), y);
    });
}

}  // namespace sabre84
