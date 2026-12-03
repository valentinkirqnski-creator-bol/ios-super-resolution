// FuzeFrame app addition (not in gcam84_repro/finish): row-parallel loops for the finishing.
// Only used on loops whose iterations write disjoint outputs and read nothing another iteration writes, so the
// result is the same bytes for any thread count (checked: tools/gcam84_sabre finish84_app_pc vs finish84.exe).
// Threads are plain std::thread with no large stack objects (iOS worker threads have 512 KB stacks).
#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace f84 {

// Number of worker threads (0 = hardware concurrency, capped at 6). Set once before finishing.
inline int& par_threads_setting() {
    static int n = 0;
    return n;
}
inline int par_threads() {
    int n = par_threads_setting();
    if (n <= 0) {
        n = (int)std::thread::hardware_concurrency();
        if (n <= 0) n = 1;
        n = std::min(n, 6);
    }
    return n;
}

// Calls fn(i0, i1) on disjoint chunks covering [0, n); chunks of `grain` items handed out dynamically.
template <class F>
void parallel_chunks(int n, int grain, F&& fn) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    const int nt = std::min(par_threads(), (n + grain - 1) / grain);
    if (nt <= 1) { fn(0, n); return; }
    std::atomic<int> next(0);
    auto work = [&]() {
        for (;;) {
            const int i0 = next.fetch_add(grain);
            if (i0 >= n) break;
            fn(i0, std::min(n, i0 + grain));
        }
    };
    std::vector<std::thread> th;
    th.reserve((size_t)nt - 1);
    for (int t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

// fn(y) for every row y in [0, n).
template <class F>
void parallel_rows(int n, F&& fn, int grain = 16) {
    parallel_chunks(n, grain, [&](int a, int b) {
        for (int y = a; y < b; ++y) fn(y);
    });
}

}  // namespace f84
