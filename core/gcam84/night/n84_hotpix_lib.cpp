// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09; nightsight84.exe, bit-exact vs Google) for
// the app's Night Sight mode (core/nightsight84_app.h).
#include "n84_hotpix_lib.h"

#include <cstring>

#include "ns84_lib.h"

namespace n84 {

bool load_hotpix_tuning(const std::string& lib_path, HotPixelTuning& t, std::string& err) {
    const ns84lib::Lib* L = ns84lib::get(lib_path, err);
    if (!L) return false;
    uint64_t v = 0;
    int64_t k = 0;
    uint32_t tgt = 0;
    if (!L->movz(0x1ecab00, v) || !L->movk(0x1ecab04, v) || !L->mov_imm(0x1ecab10, k) ||
        !L->adrp_ldr_target(0x1ecdacc, 0x1ecdafc, tgt)) {
        err = "hot-pixel constants not found (not libgcastartup.so 8.4.167?)";
        return false;
    }
    const uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    std::memcpy(&t.t_lo, &lo, 4);
    std::memcpy(&t.t_hi, &hi, 4);
    t.kth_base = (int)k;
    {
        uint64_t b = 0;
        double d = 0;
        if (!L->movz(0x1fc5aa0, b) || !L->movk(0x1fc5aa4, b) || !L->fmov_imm(0x1fc5ad4, d)) {
            err = "burst hot-pixel constants not found"; return false;
        }
        const uint32_t u = (uint32_t)b;
        std::memcpy(&t.burst_t_lo, &u, 4);
        t.burst_t_hi_per_frame = (float)d;
    }
    t.burst_exp_ms[0] = L->f32(tgt);
    t.burst_exp_ms[1] = L->f32(tgt + 4);
    return true;
}

int hot_pixel_burst_mode(const HotPixelTuning& t, size_t n, const std::function<float(size_t)>& e) {
    bool any_hi = false, any_lo = false;
    for (size_t i = 0; i < n; ++i) {
        const float x = e(i);
        any_hi |= x > t.burst_exp_ms[0];      // fcmgt (strict)
        any_lo |= x > t.burst_exp_ms[1];
    }
    return any_hi ? 2 : (any_lo ? 1 : 0);
}

}  // namespace n84
