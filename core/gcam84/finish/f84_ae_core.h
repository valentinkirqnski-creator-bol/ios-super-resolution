// GCam 8.4 AE core: constants read from the library and the RunAe-level functions (see f84_ae_internal.h).
#pragma once
#include "f84_ae_internal.h"

namespace f84 {
namespace ae {

struct Consts {
    // fast log (0x29848f0..0x2984924)
    float lg_c0, lg_c1, lg_c2, lg_c3, lg_c4, lg_ln2;
    float hist_lo, hist_hi, min_wsum, k32767, k_neg_black, lb_milli, lb_scale_div, lb_eps, q_tail;
    int hist_n[3], hist_off[3];
    float run_rel_thr[2], run_lb_win[2];
    float wm_prm[2][4], wm_flat;
    uint16_t bin_w[2][28];
    float inv_wsum[2];
    float res_c[7], res_l[2], res_sixth, res_norm;
    bool load(const Lib& lib);
};
const Consts* consts(const Lib& lib);
float fast_log_c(const Consts& K, float x);
float long_residual(const Lib& lib, const Feature& f);   // 0x2a63acc

// RunAe (ae.cc 0x2983ac4) result, the 7 floats GCam writes at its output (short: AeResults+0, long: +0x1c)
struct RunResult {
    float tet = 0;        // +0x00 AvgLdrValueToTet(T)
    float ratio = 0;      // +0x08 long: portrait / HDR factor from the exemplars (short: 0)
    float T = 0;          // +0x0c target average LDR value (kNN over the exemplars)
    float max_sim = 0;    // +0x10
    float log_brightness = 0;   // +0x14
    float resid = -1;     // +0x18 long: 0x2a63acc residual; short: -1
};
// Everything of RunAe except the final AvgLdrValueToTet (tet left 0).
bool run_ae_T(const Lib& lib, int which, float tet_scale, const SplitHdr& s, const float* wmap2,
              const Training& tr, RunResult* r, Feature* feat_out = nullptr);

}  // namespace ae
}  // namespace f84
