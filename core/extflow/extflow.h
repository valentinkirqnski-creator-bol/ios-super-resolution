// extflow.h - "External Flow Model" (Config::ext_flow_enabled, research option): one motion vector per half-resolution
// Bayer-plane pixel from a compiled Core ML flow model the user imports in Settings (md5-checked, extflow_import.h), in
// place of the alignment of whichever merge runs (the burst merge: rob63s.h ext_align_frame; HDR mode: hdrplus.h
// merge_dense). Nothing of the model is part of the app or its sources. No fallback: when it cannot run, the photo
// fails with the reason.
//
// The model contract (checked when it loads; anything else is refused):
//   inputs  "image_base", "image": [1, 1, 4, T, T] (float16 or float32) -- the four Bayer planes R, G1, G2, B (G1 = the
//           first green in row-major 2 x 2 CFA order) of one T x T tile of the half-resolution plane grid, each
//           (sensor value - that site's black level) / (white level - black level), clipped to 0..1
//   output  "offsets": [1, 1, 2, C, C] -- per plane pixel of the tile's centred C x C core (P = (T - C) / 2 px in from every
//           side): (dx, dy) in plane px with image(p) = image_base(p + d)
// The plane grid is covered by tiles stepped by C; the first tile starts P px before the frame and the frame's edge pixels
// are repeated outside it. The comparison frame goes in as "image_base", the base frame as "image", so the offsets are the
// gather flow a merge applies: base plane pixel q shows the scene the frame shows at q + d.
//
// Global pre-alignment (DenseFlow, on by default): the network alone loses large handheld motion, so the comparison
// frame's planes are first warped onto the base by this app's global homography (core/global_homography.h, estimated on
// the plane grey = sum of the four planes), the network gives the residual r on the warped planes, and the flow is
// composed: d(q) = H(q + r(q)) - q. A burst the estimate finds still (identity) runs the network on the frame as is.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace extflow {

// one network evaluation: two 4 x T x T float planes in, 2 x C x C offsets out (plane px)
struct TileRunner {
    virtual ~TileRunner() = default;
    virtual int in_size() const = 0;    // T
    virtual int out_size() const = 0;   // C (T - C even, >= 0)
    virtual bool run(const float *image_base, const float *image, float *offsets, std::string *why) = 0;
};

// a W x H mosaic of sensor values (W, H even) and how to normalise it
struct Mosaic {
    const uint16_t *px = nullptr;
    int W = 0, H = 0;
    int cfa[2][2] = {{0, 1}, {1, 2}};   // colour of each CFA site (row-major 2 x 2): 0 R, 1 G, 2 B
    float black[4] = {0, 0, 0, 0};      // black level of each CFA site (row-major 2 x 2)
    float white = 65535.0f;
    float gain = 1.0f;                  // exposure normalisation to the base frame (1 = none)
};

// the Bayer planes of m: 4 x (W / 2) x (H / 2), order R, G1, G2, B, values clip((v - black) x gain / (white - black), 0, 1);
// false (+ why) if the CFA is not one red, two greens and one blue
bool bayer_planes(const Mosaic &m, std::vector<float> &planes, std::string *why);

// IEEE half of f (round to nearest even, subnormals kept), and back
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

// what one flow() call did
struct FlowInfo {
    bool prealigned = false;    // the frame was warped by a global homography before the network
    float H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // base plane px -> frame plane px
    int tiles = 0;
    double ms_prealign = 0.0, ms_model = 0.0;
};

// The dense flow of comparison frames against one base frame, over a tile runner. flow() may be called from several
// threads at once (network evaluations are serialised process-wide).
class DenseFlow {
public:
    explicit DenseFlow(std::shared_ptr<TileRunner> runner, bool prealign = true);
    // the base frame (once per burst)
    bool set_base(const Mosaic &base, std::string *why);
    // dxdy: PW x PH x 2 floats (plane px, interleaved dx, dy), the gather flow on the base grid
    bool flow(const Mosaic &frame, std::vector<float> &dxdy, std::string *why, FlowInfo *info = nullptr);
    int plane_w() const { return PW_; }
    int plane_h() const { return PH_; }

    // PC verification: the planes the network gets for a frame (warped when pre-aligned), and the homography
    bool network_input(const Mosaic &frame, std::vector<float> &planes, FlowInfo *info, std::string *why);

private:
    bool tiles(const std::vector<float> &frame, std::vector<float> &dxdy, int *ntiles, std::string *why);
    bool prepare(const Mosaic &frame, std::vector<float> &src, FlowInfo &fi, std::string *why);
    std::shared_ptr<TileRunner> run_;
    bool prealign_ = true;
    std::vector<float> base_;   // 4 planes
    std::vector<float> grey_;   // sum of the 4 base planes (the homography's reference)
    int PW_ = 0, PH_ = 0;
};

// The tile runner for an imported model folder (*.mlmodelc): Core ML on Apple devices; elsewhere only a runner a
// verification harness installed (set_runner_factory). nullptr + why when it cannot be made.
std::shared_ptr<TileRunner> make_runner(const std::string &model_dir, std::string *why);
// drops the runner make_runner keeps for the last folder (the model was removed or replaced)
void release_runners();
using RunnerFactory = std::function<std::shared_ptr<TileRunner>(const std::string &model_dir, std::string *why)>;
void set_runner_factory(RunnerFactory f);   // PC verification only

#if defined(__APPLE__)
// extflow_coreml.mm: loads the compiled model folder and checks the contract above
std::shared_ptr<TileRunner> make_coreml_runner(const std::string &mlmodelc_path, std::string *why);
#endif

}  // namespace extflow
