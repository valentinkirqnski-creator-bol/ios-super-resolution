// SkySegmenter network inference: executes the parsed TFLite graph (sky71_model.h) node by node with the layer
// kernels of sky71_layers.h.  Input 1x256x256x3 float32, output 1x256x256x1 float32 (sky probability).
//
// Compute cost (counted from the model): 1.366 G multiply-accumulates (CONV_2D 1.365 G, DEPTHWISE 0.001 G),
// 1.49 M parameters (2.98 MB as float16), 461 compute nodes; activations: largest single tensor 256x256x25 f32
// (6.5 MB), sum over all node outputs 492 MB (peak live set much smaller; this runner frees each tensor after its last
// use).
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "sky71_layers.h"
#include "sky71_model.h"

namespace f71 {
namespace sky {

// Optional observer: called after every node with (node, output data, element count).
using NodeHook = std::function<void(const Node&, const float*, size_t)>;

// Runs the graph. in: 256*256*3 floats (NHWC), out: resized to 256*256. Returns false + err on shape errors.
bool run_network(const Model& m, const std::vector<float>& in, std::vector<float>& out, Arith arith,
                 std::string& err, const NodeHook& hook = nullptr);

}  // namespace sky
}  // namespace f71
