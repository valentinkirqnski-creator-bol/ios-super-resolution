// mfm84_metal.h - the Metal MfmDevice84 (mfm84_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "mfm84_device.h"

namespace mfm84 {

// Compiles the MFM kernels (mfm84_metal_src.h) at run time with fast math OFF; nullptr + why on failure
// (no Metal, compile error, Apple GPU older than family 4).
std::unique_ptr<MfmDevice84> make_metal_device(std::string *why);

}  // namespace mfm84
