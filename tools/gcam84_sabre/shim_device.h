// shim_device.h - SabreDevice84 running Sabre84Kernels.metal on the CPU (msl_shim): the PC mirror of MetalDevice.
// Synchronous: each kernel runs when enqueued (rows across threads); commit / wait are no-ops. Tracks the allocated
// bytes and their peak (the memory measurement of the PC mirror).
#pragma once
#include <atomic>

#include "../../core/gcam84/sabre/sabre84_device.h"

namespace sabre84 {

class ShimDevice84 : public SabreDevice84 {
public:
    const char *name() const override { return "msl_shim (CPU)"; }
    SbBuf84 alloc(size_t bytes) override;
    void release(SbBuf84 &b) override;
    void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 guide, SbBuf84 cov) override;
    void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) override;
    void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut, SbBuf84 tcx,
                SbBuf84 tcy, SbBuf84 rej) override;
    void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) override;
    void accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 accum) override;
    void merge(const Sb84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow, SbBuf84 tox, SbBuf84 toy,
               SbBuf84 acc) override;
    void norm(const Sb84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 acc, SbBuf84 out) override;
    void commit() override {}
    bool wait(std::string *) override { return true; }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }
    // test hook: drop the merge of the band starting at this output row (the empty-output guard test); -1 = none
    int broken_band_y0 = -1;

private:
    size_t cur_ = 0, peak_ = 0;
};

}  // namespace sabre84
