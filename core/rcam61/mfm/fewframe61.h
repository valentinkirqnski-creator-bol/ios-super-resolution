// fewframe61.h - Few-Frame Clean-Up (Config::rcam61_few_frame): a small convolutional network over the FINAL merged 2x image
// of the Wronski merge, for the areas where only the reference or few frames were merged. No raw data and no demosaic: it
// reads the merged rows, the number of frames merged at each pixel and the noise the noise model expects there, and adds a
// correction that is full where up to 2 other frames were merged, fades out, and is exactly nothing from 4 on.
//
// The image is cut into 4 x 4 cells (one Bayer quad on the 2x grid): 48 samples + frame count + 3 noise levels -> 48
// channels -> 4 residual blocks (3x3 per channel, 1x1 to 96, ReLU, 1x1 to 48) -> 48 corrections. 82,656 weights
// (fewframe61_weights.h, trained on this app's own merges of real bursts). Works in square root, white balanced.
// Runs on the CPU over all cores; tiles without work are skipped.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace mfm61 {

class FewFrame61 {
public:
    struct Setup {
        int W = 0, H = 0;               // output size (multiples of 4)
        const uint8_t *acc = nullptr;   // merged weight of the other frames, W/4 x H/4, 255 = 25 frames
        float alpha = 0, beta = 0;      // noise model of one raw sample, values in [0, 1]
        float sg[3] = {1, 1, 1};        // stored value = white-balanced value x sg
        int bayer = 2;                  // the view's layout: 2 BGGR (as trained), 1 RGGB (the image turned by 180 degrees)
    };
    using Sink = std::function<bool(const uint16_t *rgb, int y0, int rows)>;
    FewFrame61(const Setup &s, Sink sink);
    // the next rows of the image, top to bottom; finished rows go to the sink in order (up to 24 rows later)
    bool push(const uint16_t *rgb, int rows);
    double changed_fraction() const;    // share of the image's cells the network worked on

private:
    static constexpr int kHalo = 6, kTileX = 52, kTileY = 64;   // cells: what one output cell depends on / a tile (52 + 2 x 6 = 64 wide)
    bool flush(int y_to);
    void tile(int cx, int cy, int nx, int ny, uint16_t *out, int out_y0, std::vector<float> &mem) const;
    Setup s_;
    Sink sink_;
    std::vector<float> act_;            // strength per cell
    std::vector<uint16_t> in_, out_;    // rows kept: [in_y0_, in_y1_)
    int in_y0_ = 0, in_y1_ = 0, done_ = 0;
    long long worked_ = 0;
};

}  // namespace mfm61
