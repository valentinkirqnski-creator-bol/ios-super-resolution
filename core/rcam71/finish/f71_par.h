// f71_par.h - row parallelism for the 7.1 finishing stages (app speed; NOT part of RCam's arithmetic).
// the reference runs these Halide pipelines tiled over a thread pool; ours split the output rows over std::threads. Every
// output pixel is computed by the same code from the same inputs whichever thread computes it, so the results are
// bit-identical to the single-threaded loops (PC check: the i71 harness JPEG md5s).
#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace f71 {

// threads used by par_rows (0 = hardware concurrency); set once by the caller (f71::NightShot71::threads)
inline int &par_threads() { static int n = 0; return n; }

// body(y0, y1) over [0, n) in chunks of `grain` rows, on up to par_threads() threads
template <class F> void par_rows(int n, F &&body, int grain = 16) {
    if (n <= 0) return;
    int nt = par_threads() > 0 ? par_threads() : (int)std::thread::hardware_concurrency();
    const int chunks = (n + grain - 1) / grain;
    nt = std::max(1, std::min(nt, chunks));
    if (nt == 1) { body(0, n); return; }
    std::atomic<int> next{0};
    auto run = [&] {
        for (int c; (c = next.fetch_add(1)) < chunks;) body(c * grain, std::min(n, (c + 1) * grain));
    };
    std::vector<std::thread> th;
    th.reserve((size_t)nt - 1);
    for (int t = 1; t < nt; ++t) th.emplace_back(run);
    run();
    for (auto &x : th) x.join();
}

}  // namespace f71
