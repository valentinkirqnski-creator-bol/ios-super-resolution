// Layer kernels of the SkySegmenter network (sky71_model.h), one standalone function per layer type with explicit
// inputs (NHWC float32 buffers, shapes, weights, options).  The layer math (indexing, padding, window, broadcast) is
// written once; the arithmetic rules that make a result bit-identical to a particular executor are isolated in an
// Arith policy passed as a template parameter:
//
//   ArithTFLiteCPU  - exactly what RCam 7.1.015's TFLite CPU kernels compute on ARM64 (the oracle: the emulated
//                     library runs the CPU path because the device has no OpenCL), established op by op against
//                     the reference's code in the emulator:
//                       CONV_2D: ruy KernelFloatNeon (8x8 blocks, acc = 0, fused multiply-add over the depth in the
//                                kernel's register-pipelined order, + bias, clamp);
//                       DEPTHWISE_CONV_2D: optimized float depthwise (acc = bias, acc + x*w unfused, ky-major);
//                       RESIZE_BILINEAR: align_corners -> generic kernel (4 corner weights, unfused accumulate);
//                                        2x upscale without align_corners -> 2x2 kernel ((a+b)*0.5, ((a+c)+(b+d))*0.25);
//                       LOGISTIC: Eigen 3.3 scalar_logistic_op<float> (x clamped to +-18, rational approximation, FMA,
//                                 result clamped to [0, 1]; scalar head/tail 1 / (1 + expf(-x)));
//                       ADD / MUL / PAD / MAX_POOL: plain float32.
//   ArithNative     - plain sequential float32 (for a fast native port, e.g. Metal fp16/fp32, to be checked against
//                     the exact path; it is not bit-exact to the oracle).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace f71 {
namespace sky {

struct Shape4 { int n = 1, h = 1, w = 1, c = 1; size_t count() const { return (size_t)n * h * w * c; } };

enum class Arith { TFLiteCPU, Native };

// out = act(conv(in, w) + bias); w layout OHWI (TFLite); explicit zero padding pad_t / pad_l (bottom/right implied).
void conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias, int stride,
            int pad_t, int pad_l, bool relu, float* out, Shape4 os);
// depthwise: w layout 1 x KH x KW x (C * depth_multiplier); output channel o reads input channel o / dm.
void depthwise_conv2d(Arith a, const float* in, Shape4 is, const float* w, int kh, int kw, const float* bias,
                      int stride, int pad_t, int pad_l, int depth_multiplier, bool relu, float* out, Shape4 os);
// elementwise with broadcasting of b (same shape, per-channel [C], or scalar [1])
void add(Arith a, const float* x, Shape4 xs, const float* b, size_t bn, bool relu, float* out);
void mul(Arith a, const float* x, Shape4 xs, const float* b, size_t bn, bool relu, float* out);
void pad(const float* in, Shape4 is, const int32_t* paddings /*4x2*/, float* out, Shape4 os);
void max_pool(const float* in, Shape4 is, int k, int stride, int pad_t, int pad_l, bool relu, float* out, Shape4 os);
void resize_bilinear(Arith a, const float* in, Shape4 is, bool align_corners, bool half_pixel, float* out, Shape4 os);
void logistic(Arith a, const float* in, size_t n, float* out);

// the scalar arithmetic primitives of ArithTFLiteCPU (exposed for tests and for other stages that reuse them)
float eigen_logistic_vec(float x);
float eigen_logistic_scalar(float x);

}  // namespace sky
}  // namespace f71
