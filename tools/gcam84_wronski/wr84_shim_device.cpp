// wr84_shim_device.cpp - wr84::Device84 over the msl_shim build of Wronski84Kernels.metal (wr84_shim_kernels.cpp): the
// PC mirror of wr84_metal.mm. Synchronous; the rows of a dispatch are spread over threads (every texel is independent).
#include "wr84_shim_device.h"

#include <algorithm>
#include <functional>
#include <thread>
#include <vector>

#include "wr84_shim_kernels.h"

namespace wr84 {

namespace {

void rows(int n, const std::function<void(int)> &body) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) body(i); });
    for (auto &x : th) x.join();
}

class ShimDevice84 : public Device84 {
public:
    const char *name() const override { return "msl_shim (CPU)"; }
    void cov(const Wr84CovP &p, SbBuf84 raw, SbBuf84 cov) override {
        rows(p.GH, [&](int y) { wr84shim::cov_row(&p, sizeof p, (const uint16_t *)raw.cpu, (float *)cov.cpu, y); });
    }
    void comp(const Wr84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 flow, SbBuf84 dil, SbBuf84 tox, SbBuf84 toy,
              SbBuf84 nd) override {
        rows(p.rows, [&](int y) {
            wr84shim::comp_row(&p, sizeof p, (const uint8_t *)alu.cpu, (const uint16_t *)raw.cpu, (const float *)cov.cpu,
                               (const uint16_t *)flow.cpu, (const uint8_t *)dil.cpu, (const float *)tox.cpu, (const float *)toy.cpu,
                               (float *)nd.cpu, y);
        });
    }
    void ref(const Wr84MergeP &p, SbBuf84 raw, SbBuf84 cov, SbBuf84 nd) override {
        rows(p.rows, [&](int y) {
            wr84shim::ref_row(&p, sizeof p, (const uint16_t *)raw.cpu, (const float *)cov.cpu, (float *)nd.cpu, y);
        });
    }
    void norm(const Wr84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 out) override {
        rows(p.rows, [&](int y) {
            wr84shim::norm_row(&p, sizeof p, (const uint8_t *)alu.cpu, (const uint8_t *)accum.cpu, (const float *)tox.cpu,
                               (const float *)toy.cpu, (const float *)nd.cpu, (uint16_t *)out.cpu, y);
        });
    }
};

}  // namespace

std::unique_ptr<Device84> make_shim_device() { return std::unique_ptr<Device84>(new ShimDevice84()); }

}  // namespace wr84
