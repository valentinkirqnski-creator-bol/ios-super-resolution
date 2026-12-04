// rob84_88.h - the robustness of our GCam 8.4.167 SABRE replica inside the 88759c3 pipeline ("GCam SABRE Robustness"
// toggle = Config::robustness_gcam_enabled). Everything else of 88759c3 stays: its alignment (block matching + ICA,
// its 3x3 flow median on this toggle), its Wronski merge with the app's kernel values, its DNG writer and its UI.
//
// What runs here is the replica's own code, unchanged (core/gcam84/sabre, copied from the 8.4 app branch at b64aada):
// shot setup (gains, noise models, noise-estimate LUT, SNR, the merge params block, uniforms; cpu/shot84), the
// unblocker on the reference raw (cpu/unblocker84), and the GPU passes guide -> base reference filter -> rejection ->
// dilate -> accumulate (gpu/sb84_passes.h: Metal on the phone through sabre84_metal.mm, the same headers as C++ on the
// CPU device below). Google's constants are read from the user-imported libgcastartup.so (cpu/lib84.h, md5-checked);
// the GPU-model tables are Resources/gcam84/sabre84_alu.bin. Given the same raw frames, metadata and flow texture the
// rejection / dilated / accumulated masks are bit-identical to sabre84.exe (= Google's SabreProcessor::Run):
// tools/gcam84_rob88/test_rob84_exact.cpp.
//
// INPUT ADAPTER (88759c3 -> 8.4)
//  * raw: 8.4 consumes camera DN and applies its own gains (exposure ratio x WB / (white - black), shot84). The
//    pipeline's Image is pre-whitened and clamped at 0, which cannot be undone exactly, so the loaders keep the DN of
//    the same window beside it (hhsr::RawDN84, Image::dn84) while the toggle is on. The 8.4 view is the top-left
//    (w & ~3) x (h & ~3) of it (8.4's guide / quarter grids need multiples of 4; 4032 x 3024 is whole).
//  * frame 0 = 88759c3's reference; the comparison frames follow in 88759c3's processing order (position k = 1, 2,
//    ... in call order). Per-frame metadata: own black levels, exposure time and ISO (exposure ratio); WB, white level
//    and NoiseProfile of the reference (as 8.4: every uniform is derived from the base frame). 8.4 divides ISO by the
//    burst minimum; frames arrive one at a time here, so the reference's ISO is used as that minimum (identical
//    whenever no comparison frame has a lower ISO than the reference; otherwise a rounding-level difference in the
//    exposure products).
//  * flow: 88759c3's FlowField (tile_size raw px, raw-pixel vectors, already 3x3-median-filtered by this toggle's
//    median3x3_tile_flow) -> 8.4's flow texture: tw x th RGBA16F texels (8.4's TileLayout for this view), xy in UV
//    units (= raw px / view width | height), z = the 3x3 max - min extent of the median field (ConvertAlignment's
//    plane 2). Texel (i, j) is what 8.4's rejection fetches NEAREST for guide pixels [L i, L i + L) x [L j, L j + L)
//    (L = 8.4's flow stride, 8; flow_scale_offset with a zero grid offset: 88759c3's tile grid starts at raw (0, 0),
//    there is no per-frame jitter), i.e. raw [2L i, 2L i + 2L). Its vector is 88759c3's displacement at the centre of
//    that region, exactly as 88759c3's merge would fetch it there (same precedence: dense, affine, flow-bilinear,
//    else the tile of the nearest raw pixel; global homography composed). With 16-raw-px tiles (88759c3's default)
//    texel i == tile i, nothing is resampled. The texture is built WITHOUT another 3x3 median (ConvertAlignment's
//    median step): the field already is the median field, and a second median would make the mask grade vectors the
//    merge does not use; z is the 3x3 extent of that field as ConvertAlignment computes it.
//  * unblocker: on the reference raw (8.4's frame 0), as 8.4.
// OUTPUT ADAPTER (8.4 -> 88759c3)
//  * per frame: 8.4's dilated weight (quarter resolution, R8) -> 88759c3's robustness R at raw resolution:
//    R(x, y) = the SABRE merge's own fetch of the dilated texture (gpu bilinear with 8-bit sub-texel weights, unorm8;
//    sb84_sample_u8) at the raw pixel's fragment coordinate on the view (gpu::frag_tc). At 12MP (scale 1) each merge
//    output pixel IS a raw pixel, so R is exactly the weight GCam's merge gives that pixel; at 48MP (scale 2) 88759c3's
//    merge reads R of the nearest raw pixel (its raw-resolution mask path). (The flow texture is NEAREST; the dilated
//    weight is filtered: that is what sabre84's merge does.) 88759c3's merge kernel and accumulation are unchanged.
//  * accumulated mask: "Save robustness mask" writes 8.4's fraction_of_frames_merged PNG (post84.py encoding).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../../types.h"

namespace rob88 {

class Burst84;

// cfg.gcam84_lib_path / gcam84_alu_path present (the md5 is checked by begin_burst)
bool resources_present(const hhsr::Config &cfg, std::string *why);

// Loads Google's constants (md5-checked) and the ALU tables, creates the device (Metal on Apple, else the CPU device),
// sets up the shot from the reference (8.4's frame 0) and runs guide 0, the base reference filter and the unblocker.
// n_frames: the burst size (8.4's N: accumulated-weight scale). nullptr + why on failure.
std::shared_ptr<Burst84> begin_burst(const hhsr::RawDN84 &ref, int n_frames, const hhsr::Config &cfg, std::string *why);

// The values one run used (GCam's or the tuned ones), for the diagnostics.
struct Values84 {
    float mult_rgb = 0, mult_green = 0, boost = 0, boost_var = 0, motion_thresh = 0, unb_thresh = 0, unb_scale = 0,
          unb_offset = 0, fvs_green = 0, fvs_rgb = 0, green_ratio = 0, dilate_bias = 0, dilate_div = 0, noise_mult = 1,
          weight_scale = 0, msl = 0, snr = 0;
};

class Burst84 {
public:
    ~Burst84();
    // geometry of the 8.4 view (raw W x H, guide GW x GH, quarter QW x QH, flow texture tw x th, flow stride)
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, tw = 0, th = 0, flow_stride = 8, NF = 0;
    Values84 values;
    std::string device_name;

    // 88759c3's flow of one comparison frame -> 8.4 flow texture (tw x th x 4 fp16 bits), grid offset (0, 0).
    // dense / affine / bilinear / homography handling = 88759c3's merge fetch (cfg flags as the merge reads them).
    std::vector<uint16_t> flow_texture_from(const hhsr::FlowField &flow, int tile_size, const hhsr::Config &cfg) const;
    // 8.4's own per-frame grid offset of merge position k (the jitter GCam's aligner uses), for 8.4's own flow
    void gcam_jitter(int k, int &jx, int &jy) const;

    // One comparison frame (the next merge position): guide, rejection, dilate, accumulate. flow_tex: tw x th x 4.
    // jx, jy: the flow texture's grid offset in gray px (0 for 88759c3's flow). false + why on a device error.
    bool frame(const hhsr::RawDN84 &comp, const std::vector<uint16_t> &flow_tex, int jx, int jy, std::string *why);
    int frames_done() const { return k_; }

    // the last frame's textures (GW x GH rejection = 1 - weight, QW x QH dilated weight) and the accumulated mask
    const uint8_t *rej() const;
    const uint8_t *dil() const;
    const uint8_t *accum() const;
    // the last frame's dilated weight as 88759c3's raw-resolution robustness mask (rh x rw = the pipeline frame)
    hhsr::Image weight_raw(int rh, int rw, int num_threads) const;
    // fraction of frames merged (post84.py: a / 255 x weight_scale / (N - 1), clipped, u8(rint(x 255))), QW x QH;
    // frames = the comparison frames accumulated (N - 1 in GCam)
    std::vector<uint8_t> fraction_u8(double *mean) const;
    bool write_fraction_png(const std::string &path, double *mean) const;
    // sparse CPU re-computation of the device's textures (every 4099th texel, as the 8.4 engine's self-check)
    long long verify_checked = 0, verify_mismatch = 0;
    std::string verify_first;
    std::string diag() const;

    struct Impl;
    std::unique_ptr<Impl> d;

private:
    int k_ = 0;
};

// The last notice of the toggle (library missing -> fell back to toggle-off, a device error, ...); "" = none.
// The pipeline reports it through the progress callback; SRBridge shows it after the shot.
std::string last_notice();
void set_notice(const std::string &s);
std::string last_diag();
void set_diag(const std::string &s);

// PC test / tools: DNG tags 8.4 reads (AsShotNeutral, NoiseProfile, ExposureTime, ISO) straight from the file
// (the reference's own reader, cpu/rawio.cpp of sabre84). false when the file is not a TIFF / DNG.
bool read_dng_tags84(const std::string &path, hhsr::RawDN84 &dn);

}  // namespace rob88
