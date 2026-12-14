// learned_rob_coreml.h - the Learned Robustness runner on Apple devices: a compiled Core ML model (.mlmodelc folder,
// imported by the user, never bundled) with the interface core/learned_rob.h describes:
//   inputs  "image_base", "image" (1 x 1 x 4 x H x W), "offsets" (1 x 1 x 2 x H x W), "dummy" (1 x 1, fed 0)
//   output  "weights" (1 x 1 x 4 x H x W), H x W = learned_rob::kTileH x kTileW, Float16 or Float32
#pragma once

#include <string>

namespace learned_rob {

// Load the model at mlmodelc_dir, check its interface and register it as the runner (learned_rob::set_runner).
// false + why when it cannot (the previous runner, if any, is removed).
bool coreml_install(const std::string &mlmodelc_dir, std::string *why);
// Remove the runner and free the model.
void coreml_uninstall();

}  // namespace learned_rob
