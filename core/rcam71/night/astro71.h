// astro71.h - Astrophotography the way RCam 7.1.015 shoots it, on a phone whose longest exposure is about 1 s.
//
// 7.1's astro shot is its Low Light shot on a tripod: 15 equal frames of up to 16 s at up to 4 x the lowest gain, planned
// from a metering frame (ns71_plan), then its frame selection, long-exposure hot pixel removal (sr71), merge and finishing.
// A 16 s frame is made here of 16 frames of 1 s at 16 x the gain, added up as they arrive (FrameStack): the sum has the
// light and the level of the one long frame. From there on it is a 16 s frame for everything that follows.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../../rcam84_jpeg.h"

namespace hhsr {

struct AstroDevice {
    double min_exposure_s = 0, max_exposure_s = 0;
    float min_iso = 0, max_iso = 0;
};
struct AstroPlan {
    bool ok = false;
    std::string why, note;
    bool dark = false;           // dark enough for an astro shot (7.1's threshold)
    int frames = 0;              // long frames
    int parts = 1;               // exposures added up to one of them
    double part_s = 0;           // each of those exposures
    float iso = 0;               // and its ISO
    double frame_s = 0;          // a long frame's exposure, and
    float frame_gain = 0;        // its gain over ISO 50
    float short_tet = 0, long_tet = 0;   // the metering: ms at ISO 50
};
constexpr float kAstroBaseIso = 50.0f;   // gain 1 of the reference phone
// metering: a RAW frame at the exposure the camera's auto exposure chose. target_offset_ev: how far that is from the
// exposure it wanted (negative = darker), for the darkness test only.
AstroPlan astro_plan(const std::string& lib_path, const RcamBaseFrame& metering, const AstroDevice& dev,
                     float target_offset_ev);

// Adds up the exposures of the long frames, one after the other. The sums are returned as means (the same levels).
class FrameStack {
public:
    FrameStack(int w, int h, int parts);
    // one exposure, `stride` samples per row; true when it completed a long frame (take() it before the next add)
    bool add(const uint16_t* raw, size_t stride);
    void take(uint16_t* out);    // w x h
    int count() const { return n_; }   // exposures in the unfinished frame
    // A shot stopped before its second long frame: the unfinished one as two frames of half the exposures each (every
    // other exposure). false with fewer than 2 exposures. each: exposures in one half.
    bool take_halves(uint16_t* a, uint16_t* b, int& each);
    int width() const { return w_; }
    int height() const { return h_; }

private:
    int w_, h_, parts_, n_ = 0;
    std::vector<uint32_t> even_, odd_;
    void mean(const std::vector<uint32_t>& s, const std::vector<uint32_t>* t, int n, uint16_t* out) const;
};

}  // namespace hhsr
