// rob_cnn.h - CNN Robustness (Config::rob_cnn_enabled, Settings > Robustness "CNN Robustness"): a small learned
// network grades every comparison frame per guide pixel from the reference and the frame's guide at the merge's own
// displacement, after removing the expected noise, and its weight replaces the 6.3 / 8.4 robustness mask (core/rob63s,
// core/rob84s write it where "Robustness" off writes 255). Alignment and merge are unchanged.
//
// Host side (rob_cnn.cpp): the guides (the training's exact recipe: sqrt of white-balanced R, (Gr + Gb) / 2, B per
// CFA quad, 1-2-1 filtered with mirrored borders), the comparison guide sampled with the interpolating cubic B-spline
// at p + f / 2 (f = the merge's displacement, raw px), the flow-variation map (max - min of f over 48 x 48 guide px).
// The network (rob_cnn_net.inc): Metal on Apple (rob_cnn_metal.mm; no CPU stand-in there), threaded CPU elsewhere.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace robcnn {

// The network's device: four planar float buffers it reads / writes (host-visible) and the run.
class Gpu {
public:
    virtual ~Gpu() {}
    virtual float *R() = 0;     // 3 x GH x GW, the reference guide
    virtual float *C() = 0;     // 3 x GH x GW, the comparison guide at the merge's displacement
    virtual float *Z() = 0;     // GH x GW, flow variation (raw px)
    virtual float *out() = 0;   // GH x GW, the weight
    // g = white-balance gains (R, G, B; G = 1), S / O = the DNG noise profile
    virtual bool run(const float g[3], float S, float O, std::string *why) = 0;
    virtual const char *name() const = 0;
};
#if defined(__APPLE__)
std::unique_ptr<Gpu> make_metal(int GW, int GH, std::string *why);   // rob_cnn_metal.mm
#endif

// Per burst: the reference's guide on the device, the sensor constants.
struct Ctx {
    int W = 0, H = 0, GW = 0, GH = 0;
    int site[4] = {3, 2, 1, 0};   // CFA site (row-major 2x2: 0 = (0,0), 1 = (0,1), 2 = (1,0), 3 = (1,1)) of R, Gr, Gb, B
    float black[4] = {0, 0, 0, 0};   // per CFA site
    float white = 0;
    float g[3] = {1, 1, 1};       // white-balance gains R, G, B relative to green (1 / AsShotNeutral)
    float S = 0, O = 0;           // DNG NoiseProfile (first plane)
    std::unique_ptr<Gpu> gpu;
    double ms_guides = 0, ms_net = 0;   // diagnostics (last frame)
};

// dn = the reference's sensor values (W x H), site / black / white as above, wb = gains R, Gr, Gb, B (1 / neutral)
std::shared_ptr<Ctx> begin_shot(const uint16_t *dn, int W, int H, const int site[4], const float black[4], float white,
                                const float wb[4], double S, double O, std::string *why);

// One comparison frame: dn = its sensor values, gain = its exposure normalisation to the reference (X_ref / X_k),
// fx / fy = the merge's displacement at every guide pixel (GH x GW, raw px: the mean over the quad's four raw pixels).
// mask = GH x GW weights in [0, 1].
bool frame_mask(Ctx &c, const uint16_t *dn, float gain, const float *fx, const float *fy, std::vector<float> &mask,
                std::string *why);

// The weights into an 8-bit robustness mask of dw x dh: 1:1 (dw = GW) or the 2 x 2 mean (dw = GW / 2, the 8.4 mask).
bool write_u8(const std::vector<float> &mask, int GW, int GH, uint8_t *dst, int dw, int dh);

}  // namespace robcnn
