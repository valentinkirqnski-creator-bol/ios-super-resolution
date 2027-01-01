// resolve61.h - RCam 9.8's resolve (Config::rcam61_resolve) behind either merge of this engine (RCam 6.1 or Wronski).
//
// Where 3 frames or fewer were merged at a pixel (the base frame included) its colour is replaced by a demosaic of the
// merged image's own mosaic (every pixel keeps one colour, green is rebuilt along the edges, red and blue follow green);
// from 3 to 4 frames the two are blended, from 4 on the merged pixel is kept as it is. The demosaic is 9.8's integer one,
// value for value. What differs from 9.8 is the interface alone: it reads the merged 16-bit rows (not a half-float
// texture), takes the frame count from the 6.1 accumulated weight, never shifts the image (9.8 moves it by one pixel on
// BGGR sensors at 1x) and leaves pixels it does not blend untouched.
//
// Runs on the CPU over all cores as the rows leave the merge, 4 rows behind; tiles without work are copied.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace mfm61 {

class Resolve61 {
public:
    struct Setup {
        int W = 0, H = 0;               // output size
        const uint8_t *acc = nullptr;   // merged weight of the other frames, GW x GH, 255 = 25 frames
        int GW = 0, GH = 0;
        const float *tox = nullptr, *toy = nullptr;   // texture coordinate of every output column / row on that map
        float black = 0, white = 65535; // the rows' black and white level
        float sg[3] = {1, 1, 1};        // stored value - black = white-balanced value x sg
        int oy = 0, ox = 0;             // the mosaic: red at (oy, ox) (mod 2), blue diagonal to it
        float snr = 0;                  // the shot's SNR (how far the two greens are evened out)
    };
    using Sink = std::function<bool(const uint16_t *rgb, int y0, int rows)>;
    Resolve61(const Setup &s, Sink sink);
    // the next rows of the image, top to bottom; finished rows go to the sink in order (up to 4 rows later)
    bool push(const uint16_t *rgb, int rows);
    double changed_fraction() const;    // share of the image's tiles the demosaic ran on

    // red site offset of a view's Bayer layout at 1x (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG); 2x grids use (0, 0)
    static void red_site(int bayer, int &oy, int &ox);
    static float green_keep(float snr);

private:
    static constexpr int kHalo = 4, kTile = 64;
    bool flush(int y_to);
    void tile(int tx, int ty, int nx, int ny, uint16_t *out, std::vector<int32_t> &mem) const;
    Setup s_;
    Sink sink_;
    float scale_ = 0;                   // demosaic units per white-balanced 1.0
    float to_dem_[3], from_dem_[3];
    uint32_t keep_ = 0;
    std::vector<int> gx_, gy_;          // per column / row: the map cell left of / above it
    std::vector<float> fx_, fy_;
    std::vector<uint16_t> in_, out_;    // rows kept: [in_y0_, in_y1_)
    int in_y0_ = 0, in_y1_ = 0, done_ = 0;
    long long worked_ = 0;
};

// the demosaic alone, for tests: M = mosaic values of rows / columns [-4, n + 4) around the tile, stride nx + 8 (its first
// value at (-4, -4)); (sy, sx): red site parity relative to the tile's origin. out: R G B per pixel, ny x nx
void resolve61_demosaic_tile(const int32_t *M, int nx, int ny, int sy, int sx, uint32_t keep, int32_t *G, int32_t *out);

}  // namespace mfm61
