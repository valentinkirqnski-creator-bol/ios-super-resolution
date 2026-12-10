// RCam 7.1.015 sky segmentation: the SkySegmenter network ("FluidLadderResidualBottleneckV2Float16") read at run
// time from the user's libgcastartup.so 7.1.015 (file TOC entry 0x238ae80,
// "fluid_ladder_residual_bottleneck_v2_float16.tflite", a TFLite flatbuffer with float16 weights).  Nothing of the
// model is stored in our sources: the flatbuffer is parsed here (own minimal reader of the TFLite schema).
//
// Graph (975 TFLite ops, 461 compute ops after the float16 -> float32 DEQUANTIZE of the weights):
//   input  "images"      1 x 256 x 256 x 3 float32 (u8 sRGB-ish values v mapped to v / 128 - 1)
//   output "predictions" 1 x 256 x 256 x 1 float32 (LOGISTIC)
//   ops: CONV_2D 133, DEPTHWISE_CONV_2D 34, ADD 159, MUL 96, PAD 15, MAX_POOL_2D 8 (1x1 / stride 2),
//        RESIZE_BILINEAR 15, LOGISTIC 1.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {
namespace sky {

enum class Op { Add, Mul, Conv2D, DepthwiseConv2D, Pad, MaxPool2D, ResizeBilinear, Logistic };

struct Tensor {
    std::string name;
    std::vector<int> shape;          // NHWC (TFLite order)
    bool is_const = false;
    std::vector<float> f;            // constant float data (weights dequantized from float16, biases, BN params)
    std::vector<int32_t> i;          // constant int32 data (paddings, resize sizes)
    size_t count() const { size_t n = 1; for (int s : shape) n *= (size_t)s; return n; }
};

struct Node {
    Op op;
    int in0 = -1, in1 = -1, in2 = -1;   // tensor indices (in1 = weights / second operand, in2 = bias)
    int out = -1;
    // options
    bool relu = false;                 // fused activation RELU (the model uses only NONE / RELU)
    bool same_padding = false;         // CONV / DEPTHWISE / POOL padding (TFLite: SAME = 0, VALID = 1)
    int stride = 1;                    // stride_h == stride_w in this model
    int depth_multiplier = 1;
    int pool = 1;                      // MAX_POOL filter size (1 here)
    bool align_corners = false, half_pixel = false;
    int tflite_index = -1;             // op index in the flatbuffer (for per-op comparison)
};

struct Model {
    std::vector<Tensor> tensors;
    std::vector<Node> nodes;           // execution order (the flatbuffer order, DEQUANTIZE folded into constants)
    int input = -1, output = -1;
    std::string description;
    uint64_t file_vaddr = 0, file_size = 0;
};

// Locates the model in the library's file TOC and parses it. Returns false + err on any mismatch.
bool load_model(const Lib& lib, Model& m, std::string& err);

// Parses a TFLite flatbuffer held in memory (used by load_model; exposed for tests).
bool parse_tflite(const uint8_t* buf, size_t size, Model& m, std::string& err);

}  // namespace sky
}  // namespace f71
