// RCam 8.4.167 AWB (FFCC, blueline model) reproduction: the whole AwbHdrPlusHelper::Run chain (n84_awb.cpp).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace f84 {
class Lib;
struct NightAwb;

namespace awb {

struct AwbTrace {                // intermediates (tests)
    std::vector<float> stats;    // 3 x oh x ow AwbStatsRawHalide output (R, G, B)
    std::vector<float> img;      // 3 x oh x ow after the forward colour transform
    std::vector<float> hist;     // 4 x 64 x 64 histograms
    std::vector<float> map;      // 64 x 64 EvaluateModel map
    float weights[4] = {0, 0, 0, 0}, out5[5] = {0, 0, 0, 0, 0}, mu[2] = {0, 0}, rb[2] = {0, 0}, lsb = 0;
};

class Model {
public:
    struct Impl;
    Model();
    ~Model();
    // helper init: model JSON + tables from the library TOC, colour transform, CCM table (golden calibration)
    bool load(const Lib& lib, std::string& err);
    // AwbHdrPlusHelper::Run on a raw frame already in the model's sensor format (10-bit for blueline):
    // raw (w x h, stride in elements), bayer (RCam enum), black[4] per raw plane position (2*(y&1)+(x&1)),
    // white level, exposure (ms; TET = exposure x analog x digital gain = exposure in the harness),
    // gain map interleaved gh x gw x 4 (nullptr: unity 17 x 13).
    bool run(const uint16_t* raw, int w, int h, int stride, int bayer, const float black[4], int white,
             float exposure_ms, const float* gain_map, int gw, int gh, NightAwb& out, AwbTrace* tr,
             std::string& err) const;
private:
    std::unique_ptr<Impl> d;
};

}  // namespace awb
}  // namespace f84
