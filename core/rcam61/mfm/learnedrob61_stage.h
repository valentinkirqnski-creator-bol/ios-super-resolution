// learnedrob61_stage.h - the engine's Learned Robustness step (learnedrob61.h): frame by frame and tile by tile the device
// makes the network's inputs, and a thread of its own runs the network on the tile before and writes the weights over the
// frame's 6.1 weights. Two tiles are in memory at a time. If the network fails, the tiles left keep the 6.1 weights.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu/par61.h"
#include "learnedrob61.h"
#include "mfm61_device.h"
#include "prof61.h"

namespace mfm61 {

class LearnedStage61 {
public:
    static constexpr int kStrips = 2;   // a tile's inputs are made in two halves: half the scratch memory
    static constexpr int kRows = LearnedNet61::kTile / kStrips, kW = LearnedNet61::kTile + 2 * SB61_LR_MARGIN, kH = kRows + 2 * SB61_LR_MARGIN;

    LearnedStage61(MfmDevice61 &dev, LearnedNet61 &net, int GW, int GH) : dev_(dev), net_(net), GW_(GW), GH_(GH) {}
    ~LearnedStage61() {
        finish();
        for (SbBuf61 *b : {&rc_, &work_, &tv_[0], &tv_[1], &in_[0], &in_[1]})
            if (*b) dev_.release(*b);
    }
    LearnedStage61(const LearnedStage61 &) = delete;
    LearnedStage61 &operator=(const LearnedStage61 &) = delete;

    bool init(size_t tiles_of_flow) {
        const size_t px = (size_t)kW * kH, tile = (size_t)LearnedNet61::kTile * LearnedNet61::kTile * LearnedNet61::kIn * 2;
        rc_ = dev_.alloc_uncleared(px * 16);
        work_ = dev_.alloc_uncleared(px * SB61_LR_WORK * 4);
        for (int i = 0; i < 2; ++i) {
            in_[i] = dev_.alloc_uncleared(tile);
            tv_[i] = dev_.alloc_uncleared(tiles_of_flow * 4);
        }
        if (!rc_ || !work_ || !in_[0] || !in_[1] || !tv_[0] || !tv_[1]) return false;
        worker_ = std::thread([this] { work(); });
        return true;
    }

    // one comparison frame: p filled except for the window; flow: its texture (tw x th); mask: its GW x GH weights, already
    // holding the 6.1 ones once the submitted passes are done. false: the DEVICE failed (why)
    bool frame(Sb61LrP p, SbBuf61 dr, SbBuf61 dc, SbBuf61 flow, SbBuf61 tcx, SbBuf61 tcy, SbBuf61 mask, std::string *why) {
        if (failed_) return true;
        SbBuf61 &tvb = tv_[turn_ & 1];
        ++turn_;
        bool first = true;
        p.w = kW;
        p.h = kH;
        p.m = SB61_LR_MARGIN;
        p.on = p.ow = LearnedNet61::kTile;
        p.oh = kRows;
        for (int y = 0; y < GH_; y += LearnedNet61::kOut)
            for (int x = 0; x < GW_; x += LearnedNet61::kOut) {
                int slot;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return failed_ || !busy_[0] || !busy_[1]; });
                    if (failed_) return true;
                    slot = busy_[0] ? 1 : 0;
                }
                if (first) {   // the frame before the last is finished: nothing reads this table any more
                    spread(p, (const sb61_u16 *)flow.cpu, (float *)tvb.cpu);
                    first = false;
                }
                p.x0 = x - LearnedNet61::kHalo - p.m;
                for (int s = 0; s < kStrips; ++s) {
                    p.oy0 = s * kRows;
                    p.y0 = y - LearnedNet61::kHalo - p.m + p.oy0;
                    if (!dev_.learned_inputs(p, dr, dc, flow, tvb, tcx, tcy, rc_, work_, in_[slot])) {
                        fail("this device cannot make the network's inputs");
                        return true;
                    }
                }
                dev_.commit();
                if (!dev_.wait(why)) return false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    busy_[slot] = true;
                    jobs_.push_back(Job{slot, x, y, (uint8_t *)mask.cpu});
                }
                cv_.notify_all();
            }
        return true;
    }
    // waits for the network; the weights are final afterwards
    void finish() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            end_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    bool failed() const { return failed_; }
    const std::string &why() const { return why_; }
    int tiles() const { return done_; }
    double seconds() const { return seconds_; }   // in the network

private:
    struct Job {
        int slot, x, y;
        uint8_t *mask;
    };
    void fail(const char *why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!failed_) why_ = why;
        failed_ = true;
    }
    void work() {
        par61::raise_thread();
        std::vector<float> w((size_t)LearnedNet61::kOut * LearnedNet61::kOut);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return end_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                j = jobs_.front();
                jobs_.erase(jobs_.begin());
            }
            if (!failed_) {
                const double t = prof_now();
                const bool ok = net_.run((const uint16_t *)in_[j.slot].cpu, w.data());
                seconds_ += prof_now() - t;
                if (!ok) fail("the network stopped working");
                else store(j, w.data());
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_[j.slot] = false;
            }
            cv_.notify_all();
        }
    }
    void store(const Job &j, const float *w) {
        const int nx = std::min(LearnedNet61::kOut, GW_ - j.x), ny = std::min(LearnedNet61::kOut, GH_ - j.y);
        for (int y = 0; y < ny; ++y) {
            uint8_t *o = j.mask + (size_t)(j.y + y) * GW_ + j.x;
            const float *q = w + (size_t)y * LearnedNet61::kOut;
            for (int x = 0; x < nx; ++x) o[x] = q[x] > 0.0f ? (uint8_t)(std::min(q[x], 1.0f) * 255.0f + 0.5f) : (uint8_t)0;   // NaN: 0
        }
        ++done_;
    }
    // per tile: the spread of the motion over the 3 x 3 tiles around it, raw px
    static void spread(const Sb61LrP &p, const sb61_u16 *t, float *out) {
        for (int y = 0; y < p.th; ++y)
            for (int x = 0; x < p.tw; ++x) {
                float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) {
                        const size_t q = ((size_t)std::min(p.th - 1, std::max(0, y + j)) * p.tw + std::min(p.tw - 1, std::max(0, x + i))) * 4;
                        const float f[2] = {sb61_h2f((sb61_u32)t[q]) * (float)p.GW * 2.0f, sb61_h2f((sb61_u32)t[q + 1]) * (float)p.GH * 2.0f};
                        for (int c = 0; c < 2; ++c) {
                            lo[c] = std::min(lo[c], f[c]);
                            hi[c] = std::max(hi[c], f[c]);
                        }
                    }
                out[(size_t)y * p.tw + x] = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]));
            }
    }

    MfmDevice61 &dev_;
    LearnedNet61 &net_;
    const int GW_, GH_;
    SbBuf61 rc_, work_, tv_[2], in_[2];
    int turn_ = 0;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Job> jobs_;
    bool busy_[2] = {false, false}, end_ = false;
    std::atomic<bool> failed_{false};
    std::string why_;
    int done_ = 0;
    double seconds_ = 0;
};

}  // namespace mfm61
