// sabre63_metal.h - the Metal SabreDevice (sabre63_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "sabre63_device.h"

namespace sabre63 {

// Compiles the SABRE kernels (sabre63_metal_src.h) at run time with fast math OFF; nullptr + why on failure
// (no Metal, compile error, Apple GPU older than family 4).
// fast = the SB_FAST kernels (native math, no ALU tables; sb_gpu_model.h), else the exact GPU model
std::unique_ptr<SabreDevice> make_metal_device(std::string *why, bool fast = false);

}  // namespace sabre63
