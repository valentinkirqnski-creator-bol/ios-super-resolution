// mfm84_stream.h - the RCam 8.4.167 MFM merge of mfm84_engine.cpp (run_mfm84, default path: 1x, RCam's
// robustness / kernel / alignment-tile values, no pre-alignment, no Wronski) restructured to take its frames ONE AT A
// TIME (FuzeFrame's Astrophotography mode: hundreds of 1 s frames that cannot all be held in memory).
//
//   begin(base): shot setup for `planned_frames` frames, unblocker, guide 0 + base reference filter, the aligner's base
//                pyramid, and the base frame's merge into a whole-image accumulator (RCam merges the base frame first;
//                its contribution does not read the robustness masks, frame_w = 0)
//   add(frame):  per-frame values (shot84_frame), noise LUT, RCam 8.4 alignment, guide, rejection, dilate, accumulate,
//                merge into the accumulator; the frame's buffers are reused by the next frame (flat memory)
//   finish():    normalise (alpha from the accumulated mask and the number of frames merged), resolve, DNG
//
// Every per-pixel operation and the order of the fp16 accumulation (base, then frames 1, 2, ... in merge order) are the
// batch engine's, so for the same frames, order and planned_frames == the frames merged, the merge is bit-identical to
// run_mfm84 (PC: tools/lowlight84 + scratchpad nsapp, 8-frame bursts). RCam's N-dependent values (merge-kernel SNR
// curves over sqrt(N / 12) x SNR, accumulated_weight_scale(N): 255 for N >= 86) use planned_frames; the normalise and
// the resolve use the frames actually merged (a cancelled capture).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cpu/rawio.h"
#include "mfm84_device.h"
#include "mfm84_engine.h"
#include "mfm84_io.h"

namespace mfm84 {

struct StreamOptions84 {
    std::string lib_path;          // libgcastartup.so 8.4.167 (md5-checked)
    std::string alu_path;          // mfm84_alu.bin
    int planned_frames = 0;        // N of RCam's N-dependent parameters (>= 2); add() refuses frames beyond it
    int min_iso = 0;               // ISO of gain 1 in the exposure products (the batch engine: min over all frames); 0 = base's
    std::string dng_path;          // Adobe-layout linear DNG of the merge; "" = none
    std::vector<DngTag> dng_tags;  // IFD0 camera / colour tags
    std::string software = "GCam 8.4.167 SABRE (exact reproduction), streaming";
    bool keep_rgb = true;          // EngineResult::rgb (the finishing's input)
    int verify_stride = 4099;      // GPU self-check stride (0 = off), as EngineOptions::verify_stride
    int preview_max_side = 1024;
    int align_tile = 0;            // alignment tile size: 0 = RCam's SNR curve (exact), else forced 16 / 32 / 64
    float snr_scale = 1.0f;        // merge parameter SNR x this (setup_shot84); 1 = exact
    std::function<void(const std::string &, float)> progress;
};

class StreamMerge84 {
public:
    explicit StreamMerge84(MfmDevice84 &dev);
    ~StreamMerge84();
    // base: the reference frame (merge order 0); its pixels are moved in and kept (the aligner's base).
    bool begin(RawFrame &base, const StreamOptions84 &opt, std::string *why);
    // the next frame in merge order (k = frames()); its pixels are freed when this returns.
    bool add(RawFrame &frame, std::string *why);
    int frames() const;            // frames merged so far, base included
    float snr() const;             // the base frame's SNR (RCam's EstimateSnr)
    // normalise + resolve + DNG with the frames merged so far (>= 2). Fills res as run_mfm84 does (geometry, levels,
    // wb, snr, rgb, preview, self-check counts).
    bool finish(EngineResult &res, std::string *why);
    size_t device_bytes() const;   // allocated device memory now

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace mfm84
