#pragma once
//
// GCam 8.4.167 SABRE robustness, implemented from the written specification
// ROBUSTNESS_8.4_COMPLETE.md (and the unblocker summary it cites, unblocker/SPEC.md)
// only -- an independent clean-room implementation. Section numbers (§) below refer
// to that document. Every place where the document leaves a choice open is marked
// "ASSUMPTION" and listed in rob84md.cpp's header comment.
//
// This header is self-contained (plain arrays, no app types) so the same code runs in
// the app (core/rob84md/rob84md_app.cpp adapts it to 88759c3's Image / FlowField /
// Config) and in an off-line test harness that feeds it externally produced flow.
//
// Grids (§ "Units"):  raw  W x H sensor pixels
//                     guide GW x GH = W/2 x H/2 (one texel per 2x2 Bayer quad)
//                     quarter QW x QH = GW/2 x GH/2
//
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace hhsr {
namespace rob84md {

enum class Cfa { RGGB = 0, BGGR = 1, GRBG = 2, GBRG = 3 };

// One burst frame as the camera delivered it (DN values) plus its exposure metadata.
struct RawFrame {
    const uint16_t* dn = nullptr;   // W x H, row stride `stride` elements
    int w = 0, h = 0;
    size_t stride = 0;
    float exposure_ms = 0.f;        // ExposureTime in milliseconds (§1.2)
    float iso = 0.f;                // ISO (§1.2)
    float black[4] = {0.f, 0.f, 0.f, 0.f};   // per CFA site, raster order (0,0) (0,1) (1,0) (1,1)
};

// Shot metadata that comes from the BASE frame's DNG.
struct Camera {
    Cfa cfa = Cfa::RGGB;
    float white_level = 0.f;
    float wb[3] = {1.f, 1.f, 1.f};          // 1 / AsShotNeutral, per colour R, G, B (§1.2)
    float noise_s[3] = {0.f, 0.f, 0.f};     // DNG NoiseProfile S (shot), per colour R, G, B
    float noise_o[3] = {0.f, 0.f, 0.f};     // DNG NoiseProfile O (read), per colour R, G, B
    float min_iso = 0.f;                    // minimum ISO of the burst (0 = use the frames' own)
};

// §5 flow texture: per texel R = dx, G = dy (UV), B = local flow variation (UV), every
// value already held at fp16 precision. Looked up NEAREST at tc * scale + jitter.
struct FlowTexture {
    int tw = 0, th = 0;
    std::vector<float> rgb;                 // tw * th * 3, row-major
    float scale_x = 1.f, scale_y = 1.f;
    float jitter_x = 0.f, jitter_y = 0.f;   // already in UV (jitter / GW, jitter / GH)
};

// §5 conversion of a per-tile flow field (raw pixels, the comparison sample sits at
// reference position + flow) on a regular tile grid into the flow texture. The field is
// taken as given (the caller has already applied the 3x3 median of §5); B is the length
// of the max-min extents of dx and dy over the 3x3 tile neighbourhood.
FlowTexture flow_texture_from_tiles(const float* dxdy, int nx, int ny, int tile_raw_px,
                                    int raw_w, int raw_h);

// Shot-level values of §1 (for logging / tests).
struct ShotInfo {
    double msl = 0.0, snr = 0.0;
    float motion_threshold = 0.f, unblocker_threshold = 0.f;
    int weight_scale = 1;
    int n_frames = 0;
    float unb_shot = 0.f, unb_read = 0.f, unb_black = 0.f;
};

class Robustness {
public:
    Robustness();
    ~Robustness();
    Robustness(const Robustness&) = delete;
    Robustness& operator=(const Robustness&) = delete;

    // Shot setup (§1) + per-shot base-frame work: base guide (§3), base reference
    // filter (§4), unblocker (§6). n_frames = burst size N (base included).
    bool init(const RawFrame& base, const Camera& cam, int n_frames, int num_threads);

    // One alternate frame: guide (§3), rejection (§7), dilate (§8), accumulate (§9).
    // rej_out (GW*GH, stored 1 - weight) and dil_out (QW*QH, frame weight) are optional.
    bool process(const RawFrame& frame, const FlowTexture& flow,
                 std::vector<uint8_t>* rej_out, std::vector<uint8_t>* dil_out);

    // §10: merge weight of the last processed frame at UV (u, v): bilinear sample of the
    // dilated texture.
    float merge_weight(float u, float v) const;
    // Fills a out_h x out_w plane with merge_weight at each pixel centre.
    void merge_weight_plane(int out_h, int out_w, float* dst) const;

    // §9 accumulated texture (fp16 values held in float, QW*QH) and GCam's "fraction of
    // frames merged" = accum * weight_scale / N + 1 / N.
    const std::vector<float>& accumulated() const;
    std::vector<uint8_t> fraction_u8() const;
    bool write_fraction_png(const std::string& path) const;

    const ShotInfo& shot() const;
    int guide_w() const;
    int guide_h() const;
    int quarter_w() const;
    int quarter_h() const;
    // Test access to the intermediate textures (fp16 bit patterns).
    const std::vector<uint16_t>& base_guide_half() const;   // GW*GH*4 (freed after init unless keep)
    const std::vector<uint16_t>& base_ref_half() const;     // GW*GH*4
    const std::vector<uint16_t>& last_guide_half() const;   // GW*GH*4 of the last processed frame
    const std::vector<uint8_t>& unblocker() const;          // OW*OH
    int unblocker_w() const;
    int unblocker_h() const;
    const std::vector<float>& last_lut() const;             // 2*10*4
    void set_keep_intermediates(bool keep);
    // Frees every texture except the accumulated mask (shot info stays).
    void release_textures();
    // Test hooks (black-box cross-check): replace the base reference, or run §7-§9 on a
    // given guide texture and noise LUT instead of the ones computed here.
    void test_set_base_ref(const std::vector<uint16_t>& half_rgba);
    std::vector<uint16_t> test_base_reference(const std::vector<uint16_t>& guide_half_rgba) const;
    bool test_process_textures(const std::vector<uint16_t>& guide_half_rgba, const float* lut2x10x4,
                               const FlowTexture& flow, std::vector<uint8_t>* rej_out,
                               std::vector<uint8_t>* dil_out);

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

// Minimal PNG writer (8-bit grey, stored deflate blocks).
bool write_png_gray8(const std::string& path, const uint8_t* px, int w, int h);

} // namespace rob84md
} // namespace hhsr
