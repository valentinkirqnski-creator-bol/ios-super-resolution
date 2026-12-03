// wr84_metal.h - the Metal Device84 of the Wronski merge on GCam 8.4 (wr84_metal.mm). Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "wr84_merge.h"

namespace wr84 {

// Compiles the Wronski kernels (wr84_metal_src.h) at run time with fast math OFF on the system default MTLDevice (the
// one the SABRE engine's MetalDevice84 allocates its shared buffers on), own command queue. nullptr + why on failure.
std::unique_ptr<Device84> make_metal_device(std::string *why);

}  // namespace wr84
