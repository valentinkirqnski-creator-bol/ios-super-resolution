// mfm63_metal.h - the Metal MfmDevice (mfm63_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "mfm63_device.h"

namespace mfm63 {

// Compiles the MFM kernels (mfm63_metal_src.h) at run time with fast math OFF; nullptr + why on failure
// (no Metal, compile error, Apple GPU older than family 4).
// fast = the SB_FAST kernels (native math, no ALU tables; sb_gpu_model.h), else the exact GPU model
std::unique_ptr<MfmDevice> make_metal_device(std::string *why, bool fast = false);

}  // namespace mfm63
