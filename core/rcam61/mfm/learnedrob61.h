// learnedrob61.h - Learned Robustness (Config::rcam61_learned_rob): a small network decides, per guide pixel (one per Bayer
// quad) and comparison frame, how much of the frame is merged: 0 = nothing .. 1 = all. It replaces the weights of the
// 6.1 rejection; alignment and merge stay as they are.
//
// Its 68 inputs per pixel are made on the device, tile by tile (gpu/mfm61_learned.h, MfmDevice61::learned_inputs). The network
// itself is a LearnedNet61: on the phone Core ML on the Neural Engine (learnedrob61_coreml.mm).
#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace mfm61 {

class LearnedNet61 {
public:
    static constexpr int kTile = 544, kHalo = 20, kOut = kTile - 2 * kHalo, kIn = 68;   // guide pixels; halo: what one weight depends on
    virtual ~LearnedNet61() {}
    // in: kIn planes of kTile x kTile half floats (a page-aligned device buffer); weight: kOut x kOut, 0 .. 1. false: it failed
    virtual bool run(const uint16_t *in, float *weight) = 0;
};

// loads the network file (Resources/learned_rob/learned_rob_fast.bin); null + why: it cannot run on this device
std::unique_ptr<LearnedNet61> make_learned_net(const std::string &path, std::string *why);

}  // namespace mfm61
