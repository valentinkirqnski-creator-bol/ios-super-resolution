// rob63s.h - "GCam SABRE Robustness" (Config::robustness_gcam_enabled): the per-frame weight of Google Camera
// 6.3.017's SABRE, exactly, run on THIS app's frames and THIS app's tile flow. The per-pixel code is the GCam 6.3
// SABRE engine's (git f2b29a7, vendored into core/gcam63/sabre: gpu/sb_passes.h over the GPU model gpu/sb_gpu_model.h +
// Resources/gcam63/sabre63_alu.bin, cpu/unblocker, cpu/noise_unb, cpu/preproc), which was verified bit-identical to
// Google's own run (masks + image). Given the same frames and the same flow texture, the rejection and dilated masks
// are GCam 6.3's bit for bit.
//
// Per burst (init_shot):    the base frame's sensor values -> mean signal level, EstimateSnr (force_reference_color_rgb),
//                           noise-estimates LUT (DNG noise profile x base AsShotNeutral gains, Monte-Carlo), unblocker,
//                           base guide + base reference filter (B-spline bicubic).
// Per frame (frame_weight): the frame's guide (its own sensor values; gains from exposure ms x ISO ratio against the
//                           base), the flow texture built from this app's tile flow (one texel per tile, GCam 6.3's
//                           ConvertAlignment format), rejection (R8 code of 1 - w) and the 5x5 dilate, both at GUIDE
//                           resolution (raw / 2). The merge reads the dilated weight itself at each OUTPUT pixel as GCam
//                           6.3's merge shader does: bilinear with the GPU's 8-bit fixed-point coordinate and its
//                           filtered-unorm8 rule (rob63s_fetch_shared.h).
// Device: Metal on Apple (the 6.3 kernels, compiled at run time with fast math off), else the CPU (the same per-pixel
// functions). GCam's 6.3 shaders are the BGGR variant only (as the engine): other CFAs return nullptr from init_shot.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../types.h"

namespace rob63s {

struct Shot;

// Per burst. ref_raw: this app's reference frame (= GCam's base frame). Its sensor values come from ref_raw.dn (the
// loader keeps them while GCam robustness is on), else they are recovered from the normalised values. nullptr (+ why)
// when it cannot run.
std::shared_ptr<Shot> init_shot(const hhsr::Image &ref_raw, const hhsr::Config &cfg, std::string *why = nullptr);

// Per comparison frame: the dilated weight, GH x GW (= raw / 2), values code / 255. The merge reads it with
// rob63s_fetch_shared.h (Config::rob63s_mask_uv), through the table merge_tail() returns.
hhsr::Image frame_weight(const hhsr::Image &comp_raw, const Shot &shot, const hhsr::FlowField &flow, int tile_size,
                         const hhsr::Config &cfg);

// The merge's fetch table for an output grid OW x OH (appended after the GH x GW mask in the merge's GPU buffer; the CPU
// merge reads it too): [OW, OH, 65281 filtered-unorm8 values, OW x-coordinates, OH y-coordinates] (rob63s_fetch_shared.h).
// Empty until init_shot ran.
const std::vector<float> &merge_tail(int OW, int OH);
// The tail init_shot built for this burst's output grid (OW, OH = the frame size x Config::scale), when the mask is
// gw x gh; nullptr otherwise. For the GPU merge upload, which has no Config.
const std::vector<float> *tail_for_mask(int gw, int gh);
// The guide row the merge's fetch at output row y (of OH) starts at (i0 of its fixed-point coordinate; the fetch reads
// rows i0 and i0 + 1, clamped). -1000 when there is no tail for OH. For the merge's band skip.
int fetch_row(int y, int OH);

// PC verification only: GCam 6.3's own flow for comparison frame k, as the 6.3 engine exported it (dir/flow_f<k>.u16 =
// its flow texture, dir/fso_f<k>.bin = int tw, th + float flow_scale_offset[4]), as a FlowField for a W x H frame:
// gcam_tex / gcam_tw / gcam_th / gcam_fso = the texture as is, dx / dy = each texel's vector in raw px
// (half -> float, x W or x H), no grid offset. False (+ why) when the files are missing or malformed.
bool inject_flow(const std::string &dir, int k, int W, int H, hhsr::FlowField &out, std::string *why = nullptr);
// GCam 6.3's flow-texture texel of output pixel x of n (sb_merge_pixel: sb_nearest_index(sb_mad(frag_tc(x, n), s, o), nt))
int gcam_texel(int x, int n, float s, float o, int nt);

// why the last init_shot / frame_weight of this process failed ("" after a success), for the app's error message
std::string last_error();

// the run's values (sizes, SNR, force_rgb, unblocker grid, device), for the log
std::string describe(const Shot &shot);

}  // namespace rob63s
