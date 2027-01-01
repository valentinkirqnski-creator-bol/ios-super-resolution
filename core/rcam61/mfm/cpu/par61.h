// par61.h - work of one step spread over the CPU cores. rows(n, grain, f) calls f(a, b) for consecutive ranges covering
// [0, n), `grain` items each, in any order and on any thread: f may only write what belongs to its own range, so the
// result never depends on the number of cores. Not to be nested.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#endif

namespace par61 {

inline int &max_threads() {   // 1 = everything on the calling thread; 0 = all cores
    static int n = 0;
    return n;
}

// a thread started by the engine: the priority of the work it shares with the other cores
inline void raise_thread() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

template <class F>
inline void rows(int n, int grain, const F &f) {
    if (n <= 0) return;
    grain = std::max(1, grain);
    const int chunks = (n + grain - 1) / grain;
    if (chunks == 1 || max_threads() == 1) {
        f(0, n);
        return;
    }
#ifdef __APPLE__
    const F *pf = &f;
    dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int a = (int)i * grain;
        (*pf)(a, std::min(n, a + grain));
    });
#else
    int nt = max_threads() > 0 ? max_threads() : (int)std::max(1u, std::thread::hardware_concurrency());
    nt = std::min(nt, chunks);
    std::atomic<int> next{0};
    auto work = [&]() {
        for (int i; (i = next.fetch_add(1)) < chunks;) f(i * grain, std::min(n, i * grain + grain));
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto &t : th) t.join();
#endif
}

// memset of a large buffer
inline void zero(void *p, size_t bytes) {
    const size_t block = (size_t)1 << 20;
    rows((int)((bytes + block - 1) / block), 2, [&](int a, int b) {
        const size_t x = (size_t)a * block, y = std::min(bytes, (size_t)b * block);
        std::memset((char *)p + x, 0, y - x);
    });
}

}  // namespace par61
