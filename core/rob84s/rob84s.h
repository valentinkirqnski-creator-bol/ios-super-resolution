// rob84s.h - "GCam SABRE Robustness" (Config::robustness_gcam_enabled): the per-frame weight of the FuzeFrame SABRE replica
// (GCam 8.4.167 SABRE reproduction, core/gcam84/sabre: gpu/sb84_passes.h + gpu/sb84_gpu_model.h + Resources/gcam84/
// sabre84_alu.bin, cpu/unblocker84), run on THIS app's frames and THIS app's tile flow. Same per-pixel code, same GPU
// arithmetic model and the same inputs as the replica, so the masks are the replica's bit for bit on the same flow.
//
// Per burst (init_shot):    noise LUT rows (DNG noise profile x base WB), base guide + base reference filter (bicubic),
//                           unblocker map (or zeros: Config::rob84_unblocker off), the replica's uniforms.
// Per frame (frame_weight): guide of the frame, flow texture (one texel per tile of this app's field, xy in guide UV,
//                           z = 3x3 extent, fp16 toward zero), rejection (R8 of 1 - w), dilate (5x5 at quarter
//                           resolution, R8). The merge reads the dilated weight itself at each OUTPUT pixel, as the
//                           replica's merge shader does (rob84s_fetch_shared.h: GPU fixed-point coordinate + the
//                           replica's filtered-unorm8 table).
// Device: Metal on Apple (the replica's kernels, compiled at run time with fast math off), else the CPU (the same
// per-pixel functions).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../types.h"

namespace rob84s {

struct Shot;

// Per burst. ref_raw: this app's reference frame. Its sensor values come from ref_raw.dn (the loader keeps them while
// GCam robustness is on), else they are recovered from the normalised values. nullptr (+ why) when it cannot run.
std::shared_ptr<Shot> init_shot(const hhsr::Image &ref_raw, const hhsr::Config &cfg, std::string *why = nullptr);

// Per comparison frame: the dilated weight, QH x QW (= raw / 4), values code / 255. The merge reads it with
// rob84s_fetch_shared.h (Config::rob84s_mask_uv), through the table merge_tail() returns.
hhsr::Image frame_weight(const hhsr::Image &comp_raw, const Shot &shot, const hhsr::FlowField &flow, int tile_size,
                         const hhsr::Config &cfg);

// The merge's fetch table for an output grid OW x OH (appended after the QH x QW mask in the merge's GPU buffer; the CPU
// merge reads it too): [OW, OH, 65281 filtered-unorm8 values, OW x-coordinates, OH y-coordinates] (rob84s_fetch_shared.h).
// Empty until init_shot ran.
const std::vector<float> &merge_tail(int OW, int OH);
// The tail init_shot built for this burst's output grid (OW, OH = the frame size x Config::scale), when the mask is
// qw x qh; nullptr otherwise. For the GPU merge upload, which has no Config.
const std::vector<float> *tail_for_mask(int qw, int qh);

// The replica's exposure normalisation of comp against ref (X_ref / X_comp, X = float(exposure ms) x float(ISO / min ISO)),
// the gain its aligner applies to the frame's gray; 1 when either frame has no shutter / ISO.
float exposure_gain(const hhsr::Image &ref, const hhsr::Image &comp);

// the robustness values a run used (GCam's or the Settings ones), for the log
std::string describe(const Shot &shot);

}  // namespace rob84s
