// sabre84_metal.h - the Metal SabreDevice84 (sabre84_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "sabre84_device.h"

namespace sabre84 {

// Compiles the SABRE kernels (sabre84_metal_src.h) at run time with fast math OFF; nullptr + why on failure
// (no Metal, compile error, Apple GPU older than family 4).
std::unique_ptr<SabreDevice84> make_metal_device(std::string *why);

}  // namespace sabre84
