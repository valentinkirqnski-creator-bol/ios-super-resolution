// shim_device.h - SabreDevice running Sabre63Kernels.metal on the CPU (msl_shim): the PC mirror of MetalDevice.
// Synchronous: each kernel runs when enqueued (rows across threads); commit / wait are no-ops.
#pragma once
#include "../../core/gcam63/sabre/sabre63_device.h"

namespace sabre63 {

class ShimDevice : public SabreDevice {
public:
    const char *name() const override { return "msl_shim (CPU)"; }
    SbBuf alloc(size_t bytes) override;
    SbBuf wrap(const void *data, size_t bytes) override;
    void release(SbBuf &b) override;
    void guide(const SbGuideP &p, SbBuf alu, SbBuf raw, SbBuf lut, SbBuf tcx, SbBuf tcy, SbBuf guide, SbBuf cov) override;
    void baseref(const SbBaseRefP &p, SbBuf alu, SbBuf guide0, SbBuf tcx, SbBuf tcy, SbBuf out) override;
    void reject(const SbRejectP &p, SbBuf alu, SbBuf baseref, SbBuf alt, SbBuf flow, SbBuf unb, SbBuf lut, SbBuf tcx, SbBuf tcy,
                SbBuf rej) override;
    void dilate(const SbDilateP &p, SbBuf alu, SbBuf rej, SbBuf tcx, SbBuf tcy, SbBuf dil) override;
    void accum(const SbAccumP &p, int gw, int gh, SbBuf alu, SbBuf dil, SbBuf accum) override;
    void merge(const SbMergeP &p, SbBuf alu, SbBuf raw, SbBuf cov, SbBuf dil, SbBuf flow, SbBuf tcx, SbBuf tcy, SbBuf acc) override;
    void norm(const SbNormP &p, SbBuf alu, SbBuf accum, SbBuf tcx, SbBuf tcy, SbBuf acc, SbBuf out) override;
    void commit() override {}
    bool wait(std::string *) override { return true; }
    size_t peak_bytes() const { return peak_; }
private:
    size_t cur_ = 0, peak_ = 0;
};

}  // namespace sabre63
