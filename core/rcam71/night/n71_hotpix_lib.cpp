#include "n71_hotpix_lib.h"

#include <cstring>

#include "sr71_lib.h"

namespace n71 {

bool load_hotpix_tuning(const std::string& lib_path, HotPixelTuning& t, std::string& err) {
    const sr71lib::Lib* L = sr71lib::get(lib_path, err);
    if (!L) return false;
    uint32_t tgt = 0, got = 0;
    uint64_t gp = 0;
    int64_t blv = 0;
    int64_t k = 0, kb = 0;
    double th = 0;
    if (!L->adrp_ldr_target(0xc2d6ac, 0xc2d6b0, tgt) || !L->mov_any(0xc2d6d8, k) ||
        !L->adrp_ldr_target(0xc2ff14, 0xc2ff18, got) || !L->reloc_target(got, gp) ||
        !L->mov_any(0xcccaa0, blv) || !L->fmov_imm_or_zero(0xcccac8, th) || !L->mov_any(0xcccad0, kb)) {
        err = "hot-pixel constants not found (not libgcastartup.so 7.1.015?)";
        return false;
    }
    t.t_lo = L->f32(tgt);
    t.t_hi = L->f32(tgt + 4);
    t.kth_base = (int)k;
    t.burst_exp_ms = L->f32((uint32_t)gp);
    const uint32_t u = (uint32_t)blv;
    std::memcpy(&t.burst_t_lo, &u, 4);
    t.burst_t_hi_per_frame = (float)th;
    t.burst_kth = (int)kb;
    return true;
}

bool hot_pixel_burst_mode(const HotPixelTuning& t, size_t n, const std::function<float(size_t)>& e) {
    for (size_t i = 0; i < n; ++i)
        if (e(i) > t.burst_exp_ms) return true;      // fcmp + b.gt (strict; NaN false)
    return false;
}

}  // namespace n71
