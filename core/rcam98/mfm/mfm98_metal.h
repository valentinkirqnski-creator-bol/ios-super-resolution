// mfm98_metal.h - the Metal MfmDevice98 (mfm98_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "mfm98_device.h"

namespace mfm98 {

// Compiles the MFM kernels (mfm98_metal_src.h) at run time with fast math OFF; nullptr + why on failure
// (no Metal, compile error, Apple GPU older than family 4).
// fast = the SB98_FAST kernels (native math, no ALU tables; sb98_gpu_model.h) with fast math, else the exact GPU model
std::unique_ptr<MfmDevice98> make_metal_device(std::string *why, bool fast = false);

}  // namespace mfm98
