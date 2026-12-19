// tuning61.h - the reference's tuning numbers of the RCam 6.1 MFM, embedded as float bit patterns (value in the
// comment): merge-parameter defaults and SNR curves, denoise defaults and curves, the denoiser's YUV noise-model
// constants, output levels, the noise-LUT Monte-Carlo constants and the unblocker constants.
#pragma once
#include <cstdint>

namespace rcam61t {
constexpr uint32_t kParamDefaults[20] = {0x3e800000u, 0x40800000u, 0x3a83126fu, 0x3be56042u, 0x40800000u, 0x40000000u, 0x40800000u, 0x3e99999au, 0x3f800000u, 0x00000000u, 0x41200000u, 0x40c00000u, 0x40a00000u, 0x38d1b717u, 0x3f800000u, 0x3d800000u, 0x41000000u, 0x3ecccccdu, 0x00000000u, 0x3f800000u};  // 0.25 4 0.00100000005 0.00700000022 4 2 4 0.300000012 1 0 10 6 5 9.99999975e-05 1 0.0625 8 0.400000006 0 1
constexpr uint32_t kCurve0[4] = {0x41000000u, 0x3ea8f5c3u, 0x41800000u, 0x3e800000u};  // 8 0.330000013 16 0.25
constexpr uint32_t kCurve3[4] = {0x40c00000u, 0x40a00000u, 0x41400000u, 0x40800000u};  // 6 5 12 4
constexpr uint32_t kCurve6[8] = {0x3f800000u, 0x3c23d70au, 0x40c00000u, 0x3bc49ba6u, 0x41600000u, 0x3a83126fu, 0x41f00000u, 0x3a83126fu};  // 1 0.00999999978 6 0.00600000005 14 0.00100000005 30 0.00100000005
constexpr uint32_t kCurve9[8] = {0x3f800000u, 0x3ca3d70au, 0x40c00000u, 0x3c75c28fu, 0x41400000u, 0x3c1374bcu, 0x41f00000u, 0x3bc49ba6u};  // 1 0.0199999996 6 0.0149999997 12 0.00899999961 30 0.00600000005
constexpr uint32_t kCurve27[4] = {0x3f800000u, 0x00000000u, 0x41000000u, 0x3dcccccdu};  // 1 0 8 0.100000001
constexpr uint32_t kDenoiseDefaults[4] = {0x3f800000u, 0x3d800000u, 0x41000000u, 0x3ecccccdu};  // 1 0.0625 8 0.400000006
constexpr uint32_t kYuvK[3] = {0x3e59be0au, 0x3f37154du, 0x3d93d98eu};  // 0.212639004 0.715168774 0.0721922964
constexpr uint32_t kYuvM0[1] = {0x3f800000u};  // 1
constexpr uint32_t kYuvM1[1] = {0x3f800000u};  // 1
constexpr uint32_t kYuvM2[1] = {0x3f800000u};  // 1
constexpr uint32_t kYuvM3[1] = {0xbf800000u};  // -1
constexpr uint32_t kYuvM4[1] = {0x3e983b3fu};  // 0.297327012
constexpr uint32_t kYuvM5[1] = {0x00000000u};  // 0
constexpr uint32_t kYuvM7[1] = {0x3dcebbbau};  // 0.100943998
constexpr uint32_t kRefWidth[1] = {0x44fc0000u};  // 2016
constexpr uint32_t kUnbReduce[1] = {0x38d1b717u};  // 9.99999975e-05
constexpr uint32_t kBlackOut[1] = {0x44800000u};  // 1024
constexpr uint32_t kWhiteOut[1] = {0x467ffc00u};  // 16383
constexpr uint32_t kU32ToUnit[1] = {0x2f800000u};  // 2.32830644e-10
constexpr uint32_t kBinom9[8] = {0x3d800000u, 0x3e000000u, 0x3d800000u, 0x3e000000u, 0x3e800000u, 0x3e000000u, 0x3d800000u, 0x3e000000u};  // 0.0625 0.125 0.0625 0.125 0.25 0.125 0.0625 0.125
constexpr uint32_t kUnbScale[1] = {0x3e4ccccdu};  // 0.200000003
constexpr uint32_t kUnbOffset[1] = {0x3d4ccccdu};  // 0.0500000007
constexpr uint32_t kUnbK[1] = {0x3e401ebdu};  // 0.187617257
constexpr uint32_t kUnb255[1] = {0x437f0000u};  // 255
}  // namespace rcam61t
