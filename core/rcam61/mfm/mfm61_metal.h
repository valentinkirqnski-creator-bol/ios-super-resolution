// mfm61_metal.h - the Metal MfmDevice61 (mfm61_metal.mm): the FAST path. Apple platforms only.
#pragma once
#include <memory>
#include <string>

#include "mfm61_device.h"

namespace mfm61 {

// Compiles the MFM kernels (mfm61_metal_src.h) at run time with SB61_FAST (native math, float filtering, no ALU
// tables) and the four robustness mask passes with the exact rules (exact_masks()); nullptr + why on failure (no Metal, compile error, Apple GPU older than family 4). The exact path is the CPU
// device (mfm61_cpu.h): it needs double precision in the base merge's blend rule, which Metal has not.
// wronski: also compile the Wronski merge kernels (EngineOptions::wronski_merge); off = the 6.1 kernels alone.
// learned: also compile the Learned Robustness inputs (EngineOptions::learned_rob).
std::unique_ptr<MfmDevice61> make_metal_device61(std::string *why, bool wronski = false, bool learned = false);

}  // namespace mfm61
