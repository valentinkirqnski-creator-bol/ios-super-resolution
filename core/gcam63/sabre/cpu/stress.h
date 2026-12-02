// stress.h - "Robustness stress test": GCam 6.3.017's own alignment-corruption debug hook, reproduced exactly.
//
// Derived from libgcam_jni.so 6.3.017 (md5 6e0c8ea2...), CreateAlignTexture (vaddr 0x144e57c; Ghidra 0x154e57c),
// see core/gcam63/sabre/README.md "Stress test" for the full derivation. In short:
//   * two absl::Flag<float> globals (vaddr 0x1ad11f8 = corrupted fraction p, 0x1ad1270 = noise sigma; names
//     stripped, defaults 0.0f, read with absl GetFlag 0x169dc14) enable it when p > 0 or sigma > 0;
//   * a function-static std::minstd_rand (state, u64 at vaddr 0x1b7cd10, seeded 1 by the static initialiser
//     0x14503bc, NEVER reseeded: the state runs on across frames and shots of the process), a static
//     uniform_real_distribution<float>(0, 1) and a static normal_distribution<float>(0, 1) whose polar-method
//     cached second value (flag 0x1b7ccec, value 0x1b7ccf8) also persists;
//   * per alternate frame, before ConvertAlignmentHalide builds the flow texture, over the float alignment buffer
//     (planes dx, dy in gray px), tile rows outer, tile columns inner:
//         u = (float)(x - 1) * 2^-31 * 1.0f + 0.0f        (x = next minstd value)
//         if (u < p) { dx = ((N * 1) + 0) * 64 + dx;  dy = ((N * 1) + 0) * 64 + dy; }
//         dx = sigma * ((N * 1) + 0) + dx;  dy = sigma * ((N * 1) + 0) + dy;
//     every operation a separately rounded float op (no fused multiply-add in the shipped code);
//   * N = Marsaglia polar: a = 2 u1 - 1, b = 2 u2 - 1 (u = (float)(x - 1) * 2^-31), s = a*a + b*b until
//     0 < s <= 1; f = sqrt((logf(s) * -2) / s); returns a*f, caches b*f for the next call.
// The app starts every shot with a fresh state (seed 1, no cached value) = Google's process on its first shot,
// which is what the emulated ground truth runs.
#pragma once
#include <cstdint>

#include "../../../gcam63_align.h"

namespace sabre63 {

struct StressRng {
    uint64_t x = 1;          // minstd_rand state (seed 1)
    bool hot = false;        // normal_distribution: second polar value cached
    float cached = 0.0f;
};

// logf as Google's emulated run evaluates it: (float)log((double)s) with the PC's double log (UCRT), rounded to
// nearest; exact on every float s in (0, 1] on any platform (hard cases tabulated, tools/gcam63_sabre/gen_logf_hard.cpp)
float stress_logf(float s);
// one N(0, 1) draw (libc++ normal_distribution, polar method)
float stress_normal(StressRng &r);
// corrupts the alignment field (planes 0 / 1 = dx / dy, tile grid w x h) in GCam's order
void stress_corrupt(gcam63::Flow &f, float p, float sigma, StressRng &r);

}  // namespace sabre63
