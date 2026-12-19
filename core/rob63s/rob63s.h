// rob63s.h - "RCam MFM Robustness" (Config::robustness_rcam_enabled): the per-frame weight of Google Camera
// 6.3.017's MFM, exactly, run on THIS app's frames and THIS app's tile flow. The per-pixel code is the RCam 6.3
// MFM engine's (git f2b29a7, vendored into core/rcam63/mfm: gpu/sb_passes.h over the GPU model gpu/sb_gpu_model.h +
// Resources/rcam63/mfm63_alu.bin, cpu/unblocker, cpu/noise_unb, cpu/preproc), which was verified bit-identical to
// Google's own run (masks + image). Given the same frames and the same flow texture, the rejection and dilated masks
// are RCam 6.3's bit for bit.
//
// Per burst (init_shot):    the base frame's sensor values -> mean signal level, EstimateSnr (force_reference_color_rgb),
//                           noise-estimates LUT (DNG noise profile x base AsShotNeutral gains, Monte-Carlo), unblocker,
//                           base guide + base reference filter (B-spline bicubic).
// Per frame (frame_weight): the frame's guide (its own sensor values; gains from exposure ms x ISO ratio against the
//                           base), the flow texture built from this app's tile flow (one texel per tile, RCam 6.3's
//                           ConvertAlignment format), rejection (R8 code of 1 - w) and the 5x5 dilate, both at GUIDE
//                           resolution (raw / 2). The merge reads the dilated weight itself at each OUTPUT pixel as RCam
//                           6.3's merge shader does: bilinear with the GPU's 8-bit fixed-point coordinate and its
//                           filtered-unorm8 rule (rob63s_fetch_shared.h).
// Device: Metal on Apple (the 6.3 kernels, compiled at run time with fast math off), else the CPU (the same per-pixel
// functions). RCam's 6.3 shaders are the BGGR variant only (as the engine): other CFAs return nullptr from init_shot.
//
// "RCam 6.3 Alignment (exact)" (Config::rcam63_align_enabled, only with the RCam robustness): the comparison frames are
// aligned by RCam 6.3.017 MFM's own aligner (core/rcam63/align, vendored from the 6.3 engine, git f2b29a7) instead of
// this app's, as the engine drives it (mfm63_engine.cpp run_mfm63 + cpu/noise_unb.cpp Aligner): base = this app's
// reference frame, the sensor values (Image::dn), the shot's TileLayout (make_tile_layout(raw/2, 16, 8): flow texture
// tw x th, raw origin -2 x layout offset), RCam's SNR-based alignment tile (16 / 32 / 64 gray px), the exposure
// normalisation gain X_base / X_k (1 when >= 4x apart). Plus, always, RCam 8.4's per-frame tile-grid jitter (8.4's
// default_grid_offset table and rule with the 6.3 grid's flow stride, grid_jitter): it moves the comparison frame's
// final flow grid (8.4's regrid rule) and the frame's flow_scale_offset carries it, so tile-border steps land in a
// different place in every frame (RCam 6.3 itself has none; jitter 0 = RCam 6.3 exactly). Its flow texture +
// flow_scale_offset reach the rejection as they are (frame_weight) and the merge reads each output pixel's vector from
// the texel RCam 6.3's merge shader reads through that frame's flow_scale_offset (texel_tail; rob63s_fetch_shared.h
// rob63s_texel_x / _y). On the CPU, as RCam (Halide); its row loops run on the app's thread pool (same results).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../types.h"
#include "../extflow/extflow.h"

namespace rob63s {

struct Shot;

// Per burst. ref_raw: this app's reference frame (= RCam's base frame). Its sensor values come from ref_raw.dn (the
// loader keeps them while RCam robustness is on), else they are recovered from the normalised values. nullptr (+ why)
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

// Config::rcam63_align_enabled: comparison frame comp aligned to the shot's base frame by RCam 6.3's aligner, as a
// FlowField (flow_from_texture). False (+ why, also last_error()) when it cannot run (the pipeline then fails the
// burst: no other aligner stands in). ms: the alignment's wall time.
// jitter_index: RCam 8.4's per-frame grid jitter (grid_jitter) of the frame at that position (>= 1 = comparison frame;
// 0 = none, RCam 6.3 exactly): the final flow grid moves by it and the returned FlowField's flow_scale_offset carries it.
bool align_frame(const hhsr::Image &comp, const Shot &shot, const hhsr::Config &cfg, hhsr::FlowField &out,
                 std::string *why = nullptr, double *ms = nullptr, int jitter_index = 0);
// RCam 8.4's default_grid_offset (rcam84_align.cpp; its 10 + 10 table = core/grid_offset.h kRcamGridOffsetX / Y): frame
// i <= 0 (the base) none, else round_half_away(table[(i - 1) % 10] x stride) gray px of the flow grid.
void grid_jitter(int i, int stride, int &jx, int &jy);
// The FlowField of a RCam 6.3 flow texture (tw x th RGBA16F bits, ConvertAlignment format) + its flow_scale_offset, for a
// W x H frame: rcam_tex / rcam_tw / rcam_th / rcam_fso = the texture as is, dx / dy = each texel's vector in raw px
// (half -> float, x W or x H); FlowField::tile_off_x / y stay 0 (any grid jitter is in fso). The one path align_frame and
// inject_flow both take.
void flow_from_texture(std::shared_ptr<const std::vector<uint16_t>> tex, int tw, int th, const float fso[4], int W, int H,
                       hhsr::FlowField &out);
// PC verification only (environment variable ROB63S_INJECT_DIR, pipeline): RCam 6.3's own flow for comparison frame k,
// as the 6.3 engine exported it (dir/flow_f<k>.u16 = its flow texture, dir/fso_f<k>.bin = int tw, th + float
// flow_scale_offset[4]), in place of align_frame's: the same flow_from_texture. Its grid and flow_scale_offset must be
// the shot's 6.3 layout (the merge's texel tables). False (+ why) when the files are missing, malformed or differ.
bool inject_flow(const std::string &dir, int k, const Shot &shot, hhsr::FlowField &out, std::string *why = nullptr);
// "External Flow Model" (Config::ext_flow_enabled, extflow.h): the imported flow model's per-pixel flow in place of
// align_frame's, in the same FlowField form so the rejection and the merge take it unchanged -- a "flow texture" of
// GW x GH texels (one per guide pixel = one per half-resolution Bayer-plane pixel) with flow_scale_offset (1, 1, 0, 0),
// so the rejection reads guide pixel g's own vector and the merge's texel rule gives output pixel x the plane pixel
// under it. x / y = the vector in texture units (guide px / GW, GH; IEEE half, round to nearest), z = the local extent
// (max - min per axis over the pixel and its neighbours 8 guide px away -- the 6.3 texture's spacing -- clamped, then
// sqrt(ex^2 + ey^2)), w = 0; dx / dy = the model's vector x 2 in raw px, exact (not via the half).
// ext_flow_base: the shot's base frame as the model's base (once per burst). ext_align_frame: one comparison frame (its
// exposure normalisation gain as align_frame's). False (+ why) when it cannot run: the pipeline then fails the burst.
bool ext_flow_base(const hhsr::Image &ref, const Shot &shot, const hhsr::Config &cfg, extflow::DenseFlow &df,
                   std::string *why = nullptr);
bool ext_align_frame(const hhsr::Image &comp, const Shot &shot, const hhsr::Config &cfg, extflow::DenseFlow &df,
                     hhsr::FlowField &out, std::string *why = nullptr, double *ms = nullptr,
                     extflow::FlowInfo *info = nullptr);
// The same FlowField with every vector 0 (Save Reference Frame's pass: the reference against its own copy).
void ext_zero_flow(const Shot &shot, hhsr::FlowField &out);
// After the frame's rejection ran (frame_weight): the texture's texels are no longer read (the merge reads dx / dy and
// the texture's size), so they are freed; the size stays.
void ext_drop_texels(hhsr::FlowField &flow);

// RCam 6.3's flow-texture texel of output pixel x of n (sb_merge_pixel: sb_nearest_index(sb_mad(frag_tc(x, n), s, o), nt))
int rcam_texel(int x, int n, float s, float o, int nt);
// The merge's per-frame tail for a RCam 6.3 flow texture (FlowField::rcam_tex; Config::rcam63_align_enabled): the fetch
// tail of a gw x gh mask (tail_for_mask) followed by THIS frame's texel tables (rob63s_fetch_shared.h rob63s_texel_x /
// _y; the texels through the frame's own flow_scale_offset, i.e. its grid jitter). The CPU merge reads it; the Metal
// merge uploads it after the frame's mask. False (out empty) without a texture or a tail.
bool texel_tail(const hhsr::FlowField &flow, int gw, int gh, std::vector<float> &out);

// why the last init_shot / frame_weight of this process failed ("" after a success), for the app's error message
std::string last_error();
// Builds the process's device for the fast (or exact) kernels now -- on Apple the run-time Metal compile of the 6.3
// kernels -- so the first burst does not pay it. Thread-safe; later calls return at once.
void prewarm(bool fast);

// the run's values (sizes, SNR, force_rgb, unblocker grid, device), for the log
std::string describe(const Shot &shot);

}  // namespace rob63s
