// fewframe61.h - Few-Frame Clean-Up (Config::rcam61_few_frame): a small convolutional network over the FINAL merged 2x image
// of the Wronski merge, for the areas where only the reference or few frames were merged. No raw data and no demosaic: it
// reads the merged rows, the number of frames merged at each pixel and the noise the noise model expects there, and adds a
// correction that is full where up to 2 other frames were merged, fades out, and is exactly nothing from 4 on. With
// Setup::everywhere it is full on the whole image, however many frames were merged.
//
// The image is cut into 4 x 4 cells (one Bayer quad on the 2x grid): 48 samples + frame count + 3 noise levels -> 96
// channels -> 8 residual blocks (5x5 per channel, 1x1 to 192, GELU, 1x1 to 96) -> 48 corrections. 404,496 weights, trained
// on this app's own merges of real bursts. Works in square root, white balanced. The network itself is a FewFrameNet61: on
// the phone Core ML on the Neural Engine (fewframe61_coreml.mm). If it fails, the rest of the image passes unchanged.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mfm61 {

// The network on one tile of kTile x kTile cells, planes of 32-bit floats: 52 in, 48 out (the outer kHalo cells of the
// output are not used). run() is called from lanes() threads at once, each with its own lane number.
class FewFrameNet61 {
public:
    static constexpr int kTile = 192, kHalo = 18, kIn = 52, kChange = 48;   // halo: what one output cell depends on
    virtual ~FewFrameNet61() {}
    virtual int lanes() const = 0;
    virtual bool run(int lane, const float *in, float *change) = 0;
};

// loads the network file (Resources/few_frame/few_frame_clean.bin); null + why: it cannot run on this device
std::unique_ptr<FewFrameNet61> make_few_frame_net(const std::string &path, std::string *why);

class FewFrame61 {
public:
    struct Setup {
        int W = 0, H = 0;               // output size (multiples of 4)
        const uint8_t *acc = nullptr;   // merged weight of the other frames, W/4 x H/4, 255 = 25 frames
        float alpha = 0, beta = 0;      // noise model of one raw sample, values in [0, 1]
        float sg[3] = {1, 1, 1};        // stored value = white-balanced value x sg
        FewFrameNet61 *net = nullptr;   // required
        bool everywhere = false;        // full strength on every pixel, not only where few frames were merged
        int bayer = 2;                  // the view's layout: 2 BGGR (as trained), 1 RGGB (the image turned by 180 degrees)
    };
    using Sink = std::function<bool(const uint16_t *rgb, int y0, int rows)>;
    FewFrame61(const Setup &s, Sink sink);
    // the next rows of the image, top to bottom; finished rows go to the sink in order (up to 700 rows later)
    bool push(const uint16_t *rgb, int rows);
    bool failed() const { return failed_; }   // the network did not run on some tiles
    double changed_fraction() const;    // share of the image's cells the network worked on

private:
    static constexpr int kTile = FewFrameNet61::kTile, kHalo = FewFrameNet61::kHalo, kIn = FewFrameNet61::kIn,
                         kChange = FewFrameNet61::kChange, kOut = kTile - 2 * kHalo;
    bool flush(int y_to);
    bool tile(int lane, int cx, int cy, int nx, int ny, uint16_t *out, int out_y0, std::vector<float> &mem) const;
    Setup s_;
    Sink sink_;
    std::vector<float> act_;            // strength per cell
    std::vector<uint16_t> in_, out_;    // rows kept: [in_y0_, in_y1_)
    int in_y0_ = 0, in_y1_ = 0, done_ = 0;
    std::vector<std::vector<float>> lanes_;   // a tile's planes per lane
    std::atomic<long long> worked_{0};
    std::atomic<bool> failed_{false};
};

}  // namespace mfm61
