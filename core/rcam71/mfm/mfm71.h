// mfm71.h - RCam 7.1.015's MFM merge for the app: raw frames in merge order (reference first) -> camera RGB rows at the
// reference's output levels (black 1024, white 16383, not white balanced) + the accumulated robustness mask.
//
// Alignment (tile based, with 7.1's own per-frame tile-grid offsets), guide, robustness, merge kernels, resolve and all
// tuning are 7.1's; the tuning is read at run time from the 7.1.015 library the user imported (cpu/lib71.h). The shaders of
// 7.1 know RGGB and BGGR mosaics only.
//
// scale 1: the reference's merge. scale 2: the same merge shader, kernels and resolve on a grid twice as dense, which the
// reference has code for but never uses on a phone.
//
// The alignment runs on the CPU, frames in parallel; everything else on the device: the robustness passes frame by frame
// as each alignment is ready, then strips of output rows with all frames at once.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mfm71 {

class MfmDevice71;

struct Frame {
    const uint16_t *raw = nullptr;   // mosaic (sensor values), width samples per row
    int width = 0, height = 0;
    float black[4] = {0, 0, 0, 0};   // per CFA site, row-major 2x2
    int white = 1023;
    int bayer = 0;                   // 1 RGGB, 2 BGGR
    double exposure_s = 0;
    int iso = 100;
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_s = 0, noise_o = 0; // DNG NoiseProfile, first pair
};

struct Options {
    std::string lib_path;            // libgcastartup.so 7.1.015
    int scale = 1;                   // output grid / raw grid: 1 or 2
    int band_rows = 256;
    bool rigid_flow = false;         // not part of the reference: tiles rotate as well as shift (cpu/rcam71_align.h)
    std::function<void(int)> release_input;   // frame k's samples are not read any more
    std::function<bool()> on_size;            // the Result's sizes are set; false stops
    std::function<bool(const uint16_t *rgb, int y0, int rows)> on_rows;   // finished rows, top to bottom; false stops
    std::function<void(const std::string &, float)> progress;
};

struct Result {
    int W = 0, H = 0;                // output size
    int black = 1024, white = 16383;
    int GW = 0, GH = 0;              // mask size (half the raw size)
    std::vector<uint8_t> accumulated;   // sum of the other frames' weights: 255 = weight_scale frames
    float weight_scale = 3;
    float msl = 0, snr = 0;
    int frames = 0, align_tile = 0;
    std::vector<float> roll;         // Rigid Flow: each frame's roll against the reference (degrees)
    double t_setup = 0, t_passes = 0, t_wait_align = 0, t_merge = 0, t_rows = 0, t_total = 0;   // seconds
    std::string info;                // device line
};

bool merge(const std::vector<Frame> &frames, const Options &opt, MfmDevice71 &dev, Result &res, std::string &err);

}  // namespace mfm71
