// rob84s.h - "Newer Robustness (8.4)" (Config::rob84s_enabled, with the RCam robustness): the per-frame weight of
// RCam 8.4.167's MFM robustness, run on THIS app's frames and the SAME flow texture + flow_scale_offset the 6.3 path
// grades (rob63s builds them: RCam 6.3's aligner + the per-frame grid jitter). The per-pixel code is the RCam 8.4 MFM
// replica's own (core/rcam84/mfm: gpu/sb84_passes.h over gpu/sb84_gpu_model.h + Resources/rcam84/mfm84_alu.bin,
// cpu/unblocker84), so given the same frames and flow texture the rejection and dilated masks are the replica's bit
// for bit.
//
// Per burst (init_shot):    8.4 mean signal level (sqrt domain) + SNR -> force_reference_color_rgb (SNR <= 10),
//                           unblocker (8.4), base guide + base reference filter (B-spline bicubic).
// Per frame (frame_weight): the two-row noise LUT (reference / current model, 64 fixed normal samples), the frame's
//                           guide, rejection (kFilterVarianceScale 0.211665 green-only / 0.0898866 RGB), the 5x5 dilate
//                           at QUARTER resolution (1 - (sum - 0.2) / 2). The merge reads the quarter-res weight as the
//                           8.4 merge shader does (rob63s_fetch_shared.h: the same integer rule; rob63s builds the fetch
//                           table from this shot's unorm8 table and fixcoord()).
// Device: Metal on Apple (the replica's kernels, compiled at run time with fast math off), else the CPU (the same
// per-pixel functions). Exact GPU model only (no fast variant yet).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../types.h"

namespace rob84s {

struct Shot;

// Per burst. ref_raw: this app's reference frame (its sensor values: ref_raw.dn, else recovered). nullptr + why.
std::shared_ptr<Shot> init_shot(const hhsr::Image &ref_raw, const hhsr::Config &cfg, std::string *why = nullptr);

// Per comparison frame: the dilated weight, QH x QW (= raw / 4), values code / 255. tex = the flow texture the rejection
// reads (tw x th RGBA16F bits), fso = its flow_scale_offset. Empty image (+ why) on failure. pre_dilate (optional):
// called on the finished rejection (R8 codes of 1 - weight, GW x GH) before the dilate reads it
// (Config::rcam_hf_reject_enabled).
hhsr::Image frame_weight(const hhsr::Image &comp_raw, const Shot &shot, const uint16_t *tex, int tw, int th,
                         const float fso[4], const hhsr::Config &cfg, std::string *why = nullptr,
                         const std::function<void(uint8_t *, int, int)> *pre_dilate = nullptr);

// the quarter-resolution mask size
int mask_w(const Shot &shot);
int mask_h(const Shot &shot);
// the filtered-unorm8 table of the 8.4 GPU model (65281 values) -- the merge's fetch table
const std::vector<float> &unorm8_table(const Shot &shot);
// the texture unit's fixed-point coordinate i0 * 256 + k of u on an n-texel axis (sb84_fixcoord)
int fixq(float u, int n);
// build the variant's device off the shutter path (fast: the Metal kernels' run-time compile, once per process)
void prewarm(bool fast);

// the run's values, for the log
std::string describe(const Shot &shot);
// the variant that actually runs (fast kernels or the exact GPU model)
bool is_fast(const Shot &shot);

}  // namespace rob84s
