// shim_device.cpp - see shim_device.h
#include "shim_device.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "shim_kernels.h"

namespace sabre63 {

namespace {
void rows(int n, const std::function<void(int)> &f) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int y = t; y < n; y += nt) f(y); });
    for (auto &x : th) x.join();
}
template <class T> T *P(SbBuf b) { return (T *)b.cpu; }
}  // namespace

SbBuf ShimDevice::alloc(size_t bytes) {
    SbBuf b;
    b.cpu = std::calloc(std::max<size_t>(bytes, 16), 1);
    if (!b.cpu) return SbBuf();
    b.handle = b.cpu;
    b.bytes = bytes;
    cur_ += bytes;
    peak_ = std::max(peak_, cur_);
    return b;
}
SbBuf ShimDevice::wrap(const void *data, size_t bytes) {
    SbBuf b;
    b.cpu = const_cast<void *>(data);
    b.handle = nullptr;   // not owned
    b.bytes = bytes;
    return b;
}
void ShimDevice::release(SbBuf &b) {
    if (b.handle) {
        std::free(b.handle);
        cur_ -= b.bytes;
    }
    b = SbBuf();
}
void ShimDevice::guide(const SbGuideP &p, SbBuf alu, SbBuf raw, SbBuf lut, SbBuf tcx, SbBuf tcy, SbBuf g, SbBuf cov) {
    rows(p.GH, [&](int y) {
        shim::guide_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint16_t>(g),
                        P<uint32_t>(cov), y);
    });
}
void ShimDevice::baseref(const SbBaseRefP &p, SbBuf alu, SbBuf guide0, SbBuf tcx, SbBuf tcy, SbBuf out) {
    rows(p.GH, [&](int y) {
        shim::baseref_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(guide0), P<float>(tcx), P<float>(tcy), P<uint16_t>(out), y);
    });
}
void ShimDevice::reject(const SbRejectP &p, SbBuf alu, SbBuf baseref, SbBuf alt, SbBuf flow, SbBuf unb, SbBuf lut, SbBuf tcx,
                        SbBuf tcy, SbBuf rej) {
    rows(p.GH, [&](int y) {
        shim::reject_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(baseref), P<uint16_t>(alt), P<uint16_t>(flow), P<uint8_t>(unb),
                         P<float>(lut), P<float>(tcx), P<float>(tcy), P<uint8_t>(rej), y);
    });
}
void ShimDevice::dilate(const SbDilateP &p, SbBuf alu, SbBuf rej, SbBuf tcx, SbBuf tcy, SbBuf dil) {
    rows(p.GH, [&](int y) {
        shim::dilate_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(rej), P<float>(tcx), P<float>(tcy), P<uint8_t>(dil), y);
    });
}
void ShimDevice::accum(const SbAccumP &p, int gw, int gh, SbBuf alu, SbBuf dil, SbBuf acc) {
    rows(gh, [&](int y) { shim::accum_row(&p, sizeof p, gw, P<uint8_t>(alu), P<uint8_t>(dil), P<uint8_t>(acc), y); });
}
void ShimDevice::merge(const SbMergeP &p, SbBuf alu, SbBuf raw, SbBuf cov, SbBuf dil, SbBuf flow, SbBuf tcx, SbBuf tcy, SbBuf acc) {
    rows(p.rows, [&](int y) {
        shim::merge_row(&p, sizeof p, P<uint8_t>(alu), P<uint16_t>(raw), P<uint32_t>(cov), P<uint8_t>(dil), P<uint16_t>(flow),
                        P<float>(tcx), P<float>(tcy), P<uint16_t>(acc), y);
    });
}
void ShimDevice::norm(const SbNormP &p, SbBuf alu, SbBuf accum, SbBuf tcx, SbBuf tcy, SbBuf acc, SbBuf out) {
    rows(p.rows, [&](int y) {
        shim::norm_row(&p, sizeof p, P<uint8_t>(alu), P<uint8_t>(accum), P<float>(tcx), P<float>(tcy), P<uint16_t>(acc),
                       P<uint16_t>(out), y);
    });
}

}  // namespace sabre63
