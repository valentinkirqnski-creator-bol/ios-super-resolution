// wr84_shim_device.h - the Wronski merge's Metal kernels run on the CPU through msl_shim (PC mirror of wr84_metal.mm).
#pragma once
#include <memory>

#include "../../core/gcam84/wronski/wr84_merge.h"

namespace wr84 {
std::unique_ptr<Device84> make_shim_device();
}
