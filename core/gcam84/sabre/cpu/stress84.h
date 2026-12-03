// COPIED from C:/Users/valen/gcam84_repro/sabre/src/stress84.h (the reference program sabre84, our own clean-room C++,
// 2026-12-03) unchanged, for the app (Config::gcam84_stress -> EngineOptions::flow_hook in sabre84_app.cpp).
// stress84.h - "Robustness stress test": GCam 8.4.167's own alignment-corruption debug hook, reproduced exactly.
//
// Found in libgcastartup.so 8.4.167 (md5 f5e5c600084a1f5cbd2214ad9884e179) at the start of ConvertAlignment
// (vaddr 0x282c328, inlined there; SabreProcessor::Run calls it at 0x280e724 once per ALTERNATE frame, merge order
// k = 1 .. N-1, before the 3x3 median + uv scaling + fp16 flow texture). Behaviour (no code copied):
//   * gate: two absl Flag<float> objects, names stripped, default 0.0f (default generators 0x282c290 / 0x282c320):
//     p = 0x5ccbf90 (GOT 0x2ea1700), sigma = 0x5ccbfe8 (GOT 0x2ea1708), read through the flag's cached value word
//     (flag + 0x50, cold path getter 0x2d85a4c). The hook runs iff (p > 0 or not sigma <= 0) and not (p <= 0 and
//     sigma <= 0); i.e. for real values iff p > 0 or sigma > 0. Never set by the app (debug command-line flags).
//   * RNG: std::minstd_rand state (u64 at 0x5ccc040, constant-initialised to 1 in .data: no static initialiser) and the
//     cached second value of normal_distribution<float> (flag byte 0x5f510ac, value 0x5f510a8, .bss): function
//     statics, NEVER reseeded -- they run on across frames and shots of the process. The uniform(0, 1) and normal
//     (0, 1) parameters are compile-time constants.
//   * per call, over the alignment slice (tile rows outer, tile columns inner; planes dx, dy in gray px):
//         u = (float)(x - 1) * 2^-31 + 0.0f                 (x = next minstd value)
//         if (u < p) { dx = dx + (N + 0.0f) * 64;  dy = dy + (N + 0.0f) * 64; }
//         dx = dx + (N + 0.0f) * sigma;  dy = dy + (N + 0.0f) * sigma;      (always: 4 normals even when sigma = 0)
//     N = Marsaglia polar: a = 2u1 - 1, b = 2u2 - 1 (u = (float)(x - 1) * 2^-31; then u + u, + -1), s = a*a + b*b
//     until 0 < s <= 1; f = sqrtf((logf(s) * -2) / s); returns a*f and caches b*f for the next draw.
//     Every operation is a separately rounded float op (checked instruction by instruction, 0x282c530..0x282ca04:
//     fmul / fadd / fdiv / fsqrt only, no fused multiply-add).
// Same mechanism and the same arithmetic results as GCam 6.3.017's hook (the former 6.3 port, git tag pre-gcam84), which sat
// in CreateAlignTexture; 8.4 folds the distribution parameters (u + 0 instead of u * 1 + 0; same values).
// The reproduction starts every run with a fresh state (seed 1, no cached value) = Google's process on its first shot
// (what the emulated ground truth runs), and corrupts frame k from the state GCam would have after frames 1 .. k-1
// whatever order the alignment workers call it in (the draws do not depend on the flow values).
#pragma once
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "gcam84_align.h"

namespace gcam84 {

struct Stress84Rng {
    uint64_t x = 1;          // minstd_rand state (seed 1)
    bool hot = false;        // normal_distribution: second polar value cached
    float cached = 0.0f;
};

// logf as Google's emulated run evaluates it: (float)log((double)s), the PC's double log (UCRT), round to nearest;
// any accurate libm gives the same on every float s in (0, 1] (hard cases tabulated in stress84_logf_hard.h)
float stress84_logf(float s);
// one N(0, 1) draw (libc++ normal_distribution, polar method)
float stress84_normal(Stress84Rng &r);
// GCam's gate (see above)
bool stress84_enabled(float p, float sigma);
// one ConvertAlignment call: corrupts planes 0 / 1 (dx / dy) of the w x h tile field in GCam's order
void stress84_corrupt(Flow &f, float p, float sigma, Stress84Rng &r);
// the same draws for a w x h field without a field (advances r exactly as stress84_corrupt would)
void stress84_skip(int w, int h, float p, float sigma, Stress84Rng &r);

// Per-run hook state: thread-safe, any call order; frame k (merge order, k >= 1) sees the RNG state after frames
// 1 .. k-1 (all frames share the tile grid size).
class Stress84Hook {
public:
    Stress84Hook(float p, float sigma) : p_(p), sigma_(sigma) {}
    void operator()(int k, Flow &f);
    // RNG state at the entry of frame k (valid after frame k or a later one was corrupted; for diagnostics)
    bool entry_state(int k, Stress84Rng &r);

private:
    float p_, sigma_;
    std::mutex mu_;
    std::vector<Stress84Rng> start_;   // start_[k] = state at the entry of frame k (index 0 unused)
};

// A fresh hook for one engine run (the RNG restarts per run: a robustness ON and OFF run corrupt identically).
// Returns an empty function when the gate is off.
std::function<void(int, Flow &)> make_stress84_hook(float p, float sigma);

}  // namespace gcam84
