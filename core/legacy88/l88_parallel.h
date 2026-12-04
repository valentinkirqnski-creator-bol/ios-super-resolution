// Vendored from FuzeFrame commit 88759c3 (core/parallel.h) for the 'Alignment from 88759c3' option of the GCam 8.4 app.
// Namespace renamed hhsr -> hhsr88; every __APPLE__ / Metal branch compiled out (CPU path only).
#pragma once
//
// Row-parallel for loops. On Apple platforms uses GCD (reuses a worker pool);
// std::thread per call was spawning hundreds of threads during band merge.
//
#include <functional>
#include <algorithm>
#include <thread>
#include <vector>

#ifdef L88_NEVER
#include <dispatch/dispatch.h>
#endif

namespace hhsr88 {

inline int resolve_threads(int requested) {
    if (requested > 0) return requested;
    unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 4 : (int)hc;
}

inline void parallel_rows(int rows, int num_threads, const std::function<void(int)>& body) {
    if (rows <= 0) return;
#ifdef L88_NEVER
    (void)num_threads;
    dispatch_apply((size_t)rows,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t y) { body((int)y); });
#else
    int nt = resolve_threads(num_threads);
    if (nt <= 1 || rows <= 1) {
        for (int y = 0; y < rows; ++y) body(y);
        return;
    }
    nt = std::min(nt, rows);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    int chunk = (rows + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        int y0 = t * chunk;
        int y1 = std::min(y0 + chunk, rows);
        if (y0 >= y1) break;
        pool.emplace_back([y0, y1, &body]() {
            for (int y = y0; y < y1; ++y) body(y);
        });
    }
    for (auto& th : pool) th.join();
#endif
}

} // namespace hhsr88
