// shim71_device.h - the PC mirror of the 7.1 merge's Metal device: Mfm71Kernels.metal compiled as C++ (msl_shim) and
// run on the CPU, rows spread over threads. Used by the i71 harness (--gpu) to prove the GPU path == the CPU emulation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "../../core/rcam71/mfm/mfm71_device.h"
#include "shim71_kernels.h"

namespace shim71 {
std::unique_ptr<mfm71::MfmDevice71> make_shim_device71(std::string *why);
}  // namespace shim71
