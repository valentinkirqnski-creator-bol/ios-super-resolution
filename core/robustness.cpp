#include "stages.h"
#include "grid_offset.h"
#include "rob63s/rob63s.h"
#include "robustness_nn.h"
#include "robustness_refine_shared.h"
#include "rob_mask_nn.h"
#include "parallel.h"
#include "pixel4a_noise_curves.h"
#include "prof.h"
#include "structure_map.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>
#include <utility>
#include <thread>
#ifdef __APPLE__
#include "metal_gpu.h"
#endif

namespace hhsr {

namespace {

static inline f32 dogson_quadratic(f32 x) {
    // Matches dogson_quadratic_kernel in utils_image.py
    f32 ax = std::fabs(x);
    if (ax <= 0.5f) return -2.f * ax * ax + 1.f;
    if (ax <= 1.5f) return ax * ax - 2.5f * ax + 1.5f;
    return 0.f;
}

struct NoiseCurves {
    std::vector<f32> std_curve;
    std::vector<f32> diff_curve;
};

// Mirrors fast_monte_carlo.py
static constexpr int k_n_patches = 100000; // n_patches = int(1e5)
static constexpr int k_n_brightness = 1000;
static constexpr f32 k_tol = 3.f;

// ============================================================================
// NumPy RandomState (legacy / frozen @ 1.16) — MT19937 + polar Box-Muller.
// Same generator family as np.random.randn. Seeded per brightness for a
// deterministic app default.
//
// Stock Python run_fast_MC is *unseeded* + multiprocessed, so curves differ
// every Python run. Bit-match a specific Python run by loading a dump:
//   HHSR_NOISE_CURVES_DIR=/path  with std_curve.bin + diff_curve.bin
//   (1001 float32 each) and optional meta.txt (alpha=… / beta=…).
// Export without editing the Python package:
//   tools/export_noise_curves.py
//   tools/run_sr_dump_noise_curves.py  (captures curves from one pipeline run)
// ============================================================================
struct NumpyRandomState {
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfu;
    static constexpr uint32_t UPPER_MASK = 0x80000000u;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffu;

    uint32_t key[N]{};
    int pos = N;
    int has_gauss = 0;
    double gauss = 0.0;

    explicit NumpyRandomState(uint32_t seed) { rk_seed(seed); }

    void rk_seed(uint32_t seed) {
        seed &= 0xffffffffu;
        for (int i = 0; i < N; ++i) {
            key[i] = seed;
            seed = (1812433253u * (seed ^ (seed >> 30)) + (uint32_t)i + 1u) & 0xffffffffu;
        }
        pos = N;
        has_gauss = 0;
        gauss = 0.0;
    }

    uint32_t rk_random() {
        uint32_t y;
        if (pos == N) {
            int i;
            for (i = 0; i < N - M; ++i) {
                y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
                key[i] = key[i + M] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            }
            for (; i < N - 1; ++i) {
                y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
                key[i] = key[i + (M - N)] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            }
            y = (key[N - 1] & UPPER_MASK) | (key[0] & LOWER_MASK);
            key[N - 1] = key[M - 1] ^ (y >> 1) ^ ((y & 1u) ? MATRIX_A : 0u);
            pos = 0;
        }
        y = key[pos++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    double rk_double() {
        // NumPy randomkit: (a*2^26 + b) / 2^53
        long a = (long)(rk_random() >> 5);
        long b = (long)(rk_random() >> 6);
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    double rk_gauss() {
        if (has_gauss) {
            const double tmp = gauss;
            gauss = 0.0;
            has_gauss = 0;
            return tmp;
        }
        double f, x1, x2, r2;
        do {
            x1 = 2.0 * rk_double() - 1.0;
            x2 = 2.0 * rk_double() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        f = std::sqrt(-2.0 * std::log(r2) / r2);
        gauss = f * x1;
        has_gauss = 1;
        return f * x2;
    }
};

static void get_non_linearity_bound(f32 alpha, f32 beta, f32 tol, f32& xmin, f32& xmax) {
    // float64 like NumPy for the bound indices
    double a = (double)alpha, b = (double)beta, t = (double)tol;
    double tol_sq = t * t;
    xmin = (f32)(tol_sq / 2.0 * (a + std::sqrt(tol_sq * a * a + 4.0 * b)));
    double inner = std::pow(2.0 + tol_sq * a, 2.0) - 4.0 * (1.0 + tol_sq * b);
    xmax = (f32)((2.0 + tol_sq * a - std::sqrt(std::max(0.0, inner))) / 2.0);
}

static void unitary_MC(f32 alpha, f32 beta, f32 b, f32& diff_mean, f32& std_mean,
                       bool sqrt_domain = false) {
    // Same estimator as fast_monte_carlo.unitary_MC (population std, |Δμ|),
    // same draw order (all patch1 then all patch2). RNG seed is C++-only.
    // sqrt_domain: 1.4's cuda_compute_guide_image applies sqrt to the clipped
    // raw before the 3x3 patch statistics, so the curve here must too --
    // stored at the LATENT brightness bin b; the mask indexes it by the guide
    // mean SQUARED (guide = sqrt(latent)). See Config::robustness_guide_sqrt.
    const double bd = (double)b;
    const double scale = std::sqrt(std::max(0.0, (double)alpha * bd + (double)beta));
    const uint32_t seed = 1337u + (uint32_t)std::lround(bd * (double)k_n_brightness);
    NumpyRandomState rng(seed);

    const int n = k_n_patches;
    auto fill_patch_stats = [&](std::vector<double>& means, std::vector<double>& stds) {
        // resize() on an already-large vector is a no-op, which is the point:
        // the four buffers below are thread_local scratch (see the call site),
        // so a 70-bin curve stops allocating and freeing 4 x 800KB per bin.
        means.resize((size_t)n);
        stds.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            double p[9];
            double m = 0.0;
            for (int j = 0; j < 9; ++j) {
                double v = bd + scale * rng.rk_gauss();
                v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                if (sqrt_domain) v = std::sqrt(v);
                p[j] = v;
                m += p[j];
            }
            m /= 9.0;
            double s = 0.0;
            for (int j = 0; j < 9; ++j) {
                double d = p[j] - m;
                s += d * d;
            }
            means[(size_t)i] = m;
            stds[(size_t)i] = std::sqrt(s / 9.0);
        }
    };

    // C-order (N,3,3): entire patch1 stream, then patch2 — same as NumPy randn.
    //
    // thread_local, not local: build_noise_curves_batch runs one bin per
    // worker thread, and a 70-bin curve allocated and freed 4 x 800KB per bin
    // on the same allocate-and-touch path that costs ~1.24 GB/s on device.
    // Reused across bins on the same thread; the contents are fully
    // overwritten by fill_patch_stats before any read, so nothing carries over.
    static thread_local std::vector<double> m1, s1, m2, s2;
    fill_patch_stats(m1, s1);
    fill_patch_stats(m2, s2);

    double sum_std = 0.0;
    double sum_diff = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_std += 0.5 * (s1[(size_t)i] + s2[(size_t)i]);
        sum_diff += std::fabs(m1[(size_t)i] - m2[(size_t)i]);
    }

    diff_mean = (f32)(sum_diff / n);
    std_mean = (f32)(sum_std / n);
}

// Matches fast_monte_carlo.interp_MC + run_fast_MC overwrite of [imin:imax].
static void interp_MC_range(NoiseCurves& nc, int imin, int imax) {
    f32 s_min = nc.std_curve[imin];
    f32 s_max = nc.std_curve[imax];
    f32 d_min = nc.diff_curve[imin];
    f32 d_max = nc.diff_curve[imax];
    // Python: brightness_l = brightness[imin-1:imax+2], norm vs endpoints
    f32 b0 = (imin - 1) / (f32)k_n_brightness;
    f32 b1 = (imax + 1) / (f32)k_n_brightness;
    f32 denom = b1 - b0;

    f32 s2_min = s_min * s_min;
    f32 s2_max = s_max * s_max;
    f32 d2_min = d_min * d_min;
    f32 d2_max = d_max * d_max;

    for (int i = imin; i <= imax; ++i) {
        f32 b = i / (f32)k_n_brightness;
        f32 norm_b = (b - b0) / denom;
        f32 s2 = norm_b * (s2_max - s2_min) + s2_min;
        f32 d2 = norm_b * (d2_max - d2_min) + d2_min;
        nc.std_curve[i] = std::sqrt(std::max(0.f, s2));
        nc.diff_curve[i] = std::sqrt(std::max(0.f, d2));
    }
}

static bool read_f32_bin(const std::string& path, std::vector<f32>& out, size_t expect) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.resize(expect);
    size_t n = std::fread(out.data(), sizeof(f32), expect, f);
    std::fclose(f);
    return n == expect;
}

static bool meta_matches(const std::string& dir, f32 alpha, f32 beta) {
    std::string path = dir + "/meta.txt";
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return true; // no meta → accept dump as authoritative
    double a = 0.0, b = 0.0;
    char line[256];
    bool got_a = false, got_b = false;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "alpha=%lf", &a) == 1) got_a = true;
        if (std::sscanf(line, "beta=%lf", &b) == 1) got_b = true;
    }
    std::fclose(f);
    if (!got_a || !got_b) return true;
    // Relative tolerance — DNG α/β are float32-ish.
    auto close = [](double x, double y) {
        double d = std::fabs(x - y);
        return d <= 1e-9 || d <= 1e-5 * std::max(std::fabs(x), std::fabs(y));
    };
    return close(a, (double)alpha) && close(b, (double)beta);
}

static std::string noise_curves_search_dir() {
    if (const char* env = std::getenv("HHSR_NOISE_CURVES_DIR"))
        return std::string(env);
    if (const char* dbg = std::getenv("HHSR_DEBUG_DIR"))
        return std::string(dbg) + "/noise_curves";
#ifdef __APPLE__
    if (const char* home = std::getenv("HOME"))
        return std::string(home) + "/Documents/noise_curves";
#endif
    return "noise_curves";
}

// Load Python-dumped curves (same unseeded np.random stream as that run).
static bool try_load_python_noise_curves(f32 alpha, f32 beta, NoiseCurves& nc) {
    const std::string dir = noise_curves_search_dir();
    if (!meta_matches(dir, alpha, beta)) return false;
    const size_t n = (size_t)k_n_brightness + 1;
    std::vector<f32> stdc, diffc;
    if (!read_f32_bin(dir + "/std_curve.bin", stdc, n)) return false;
    if (!read_f32_bin(dir + "/diff_curve.bin", diffc, n)) return false;
    nc.std_curve = std::move(stdc);
    nc.diff_curve = std::move(diffc);
    std::printf("[noise] Loaded Python curves from %s (%zu bins)\n", dir.c_str(), n);
    return true;
}

static int closest_pixel4a_curve_iso(int iso) {
    int best = pixel4a_noise::kIsos[0];
    int best_d = std::abs(iso - best);
    for (int i = 1; i < pixel4a_noise::kIsoCount; ++i) {
        int d = std::abs(iso - pixel4a_noise::kIsos[i]);
        if (d < best_d) {
            best = pixel4a_noise::kIsos[i];
            best_d = d;
        }
    }
    return best;
}

static bool load_bundled_pixel4a_noise_curves(int iso, NoiseCurves& nc) {
    iso = closest_pixel4a_curve_iso(iso);
    int idx = pixel4a_noise::index_for_iso(iso);
    if (idx < 0) return false;
    const float* std_curve = pixel4a_noise::kStdCurves[idx];
    const float* diff_curve = pixel4a_noise::kDiffCurves[idx];
    nc.std_curve.assign(std_curve, std_curve + pixel4a_noise::kBins);
    nc.diff_curve.assign(diff_curve, diff_curve + pixel4a_noise::kBins);
    return true;
}

// Pure builder, no caching -- shared by the single-slot and per-channel
// cache wrappers below so the ~1e5-patch Monte Carlo logic exists once.
// sqrt_domain: build the curve in 1.4's sqrt-guide domain (a separate LUT
// from the linear one SNR/kernel tuning use). The interpolation shortcut is
// domain-agnostic (it lerps sigma^2/d^2 between the MC'd non-linear ends),
// so sqrt uses it too; only the Python-dump load is linear-only.
// One curve to fill. Several are prepared together so their Monte-Carlo bins
// can share a single parallel dispatch -- see build_noise_curves_batch.
struct CurveBuildSpec {
    NoiseCurves* out = nullptr;
    f32 alpha = 0.f;
    f32 beta = 0.f;
    bool sqrt_domain = false;
    bool needs_mc = false;   // false when zeros or a Python dump already filled it
    bool full_mc = false;
    int imin = 0;
    int imax = 0;
};

// Everything that decides WHICH bins need the Monte Carlo, without running it.
// Returns with spec.out already filled when no MC is needed at all.
static void prepare_noise_curve_spec(CurveBuildSpec& spec) {
    NoiseCurves& nc = *spec.out;
    nc = NoiseCurves();

    // No noise model (alpha = beta = 0, e.g. Disable Noise Model): every
    // sample equals the brightness, so patch std and diff are exactly 0 in
    // both domains. Return zeros WITHOUT running the ~1e5-patch MC over 1001
    // bins -- that build produced only zeros yet stalled the first
    // comparison frame ("Frame 2: analyze" hang), most visibly on the sqrt
    // path, which used to force the full-bin MC.
    if (!(spec.alpha > 0.f) && !(spec.beta > 0.f)) {
        nc.std_curve.assign((size_t)k_n_brightness + 1, 0.f);
        nc.diff_curve.assign((size_t)k_n_brightness + 1, 0.f);
        spec.needs_mc = false;
        return;
    }

    if (!spec.sqrt_domain && try_load_python_noise_curves(spec.alpha, spec.beta, nc)) {
        spec.needs_mc = false;
        return;
    }

    nc.std_curve.resize((size_t)k_n_brightness + 1);
    nc.diff_curve.resize((size_t)k_n_brightness + 1);

    f32 xmin, xmax;
    get_non_linearity_bound(spec.alpha, spec.beta, k_tol, xmin, xmax);

    spec.imin = (int)std::ceil(xmin * (f32)k_n_brightness) + 1;
    spec.imax = (int)std::floor(xmax * (f32)k_n_brightness) - 1;
    // Python run_fast_MC: only this gate triggers full regular MC
    spec.full_mc = (spec.imin > k_n_brightness);
    spec.needs_mc = true;
}

// Build any number of curves in ONE parallel dispatch over the bins that
// actually run the Monte Carlo.
//
// The previous form dispatched 1001 iterations per curve, of which only the
// non-linear ends -- about 70 bins at moderate ISO, ~210 at high ISO -- did
// any work, and those sit at i <= imin and i >= imax, i.e. at the two ENDS of
// the index range. dispatch_apply hands out contiguous ranges, so one or two
// workers received every heavy bin while the rest returned immediately. With
// three guide channels built one after another that happened three times over.
//
// Here the work is enumerated first and dispatched as a flat job list, so
// every worker gets an equal share and all three channels overlap. Purely a
// scheduling change: each job calls the same unitary_MC with the same
// (alpha, beta, bin), whose RNG is seeded from the bin alone
// (1337 + lround(b * 1000)), and writes only its own two slots. Bit-identical
// to the serial result, in any execution order.
static void build_noise_curves_batch(CurveBuildSpec* specs, int n) {
    if (!specs || n <= 0) return;
    const double t0 = prof_now_ms();

    struct Job { int spec; int bin; };
    std::vector<Job> jobs;
    jobs.reserve((size_t)n * 256u);

    for (int s = 0; s < n; ++s) {
        prepare_noise_curve_spec(specs[s]);
        if (!specs[s].needs_mc) continue;
        const CurveBuildSpec& sp = specs[s];
        for (int i = 0; i <= k_n_brightness; ++i) {
            // Same predicate as the two branches it replaces.
            if (sp.full_mc || i <= sp.imin || i >= sp.imax)
                jobs.push_back(Job{s, i});
        }
    }

    if (!jobs.empty()) {
        parallel_rows((int)jobs.size(), 0, [&](int j) {
            const Job& job = jobs[(size_t)j];
            const CurveBuildSpec& sp = specs[job.spec];
            const f32 b = job.bin / (f32)k_n_brightness;
            unitary_MC(sp.alpha, sp.beta, b,
                       sp.out->diff_curve[(size_t)job.bin],
                       sp.out->std_curve[(size_t)job.bin],
                       sp.sqrt_domain);
        });
    }

    for (int s = 0; s < n; ++s) {
        // Overwrite [imin, imax] inclusive (matches run_fast_MC)
        if (specs[s].needs_mc && !specs[s].full_mc)
            interp_MC_range(*specs[s].out, specs[s].imin, specs[s].imax);
    }

    if (!jobs.empty()) {
        prof_add_cpu("robustness:noise-curves(mc)", prof_now_ms() - t0);
        prof_add_cpu("robustness:noise-curves#bins", (double)jobs.size());
    }
}

// ---------------------------------------------------------------------------
// Curve cache.
//
// One append-only table keyed by (alpha, beta, sqrt_domain), shared by the
// single-slot and per-channel accessors. Three properties matter:
//
//   Never evicted. The accessors hand back a reference that compute_robustness
//   holds across a whole frame, so a slot that could be rebuilt underneath it
//   would dangle. Entries are ~8KB (two 1001-float curves), so a session's
//   worth costs well under a megabyte -- and a burst at an ISO already seen
//   finds its curves built, which is most of what made repeat shots fast and
//   first-of-a-new-ISO shots slow.
//
//   Deduplicated on the key, not the channel. The channel index only selects
//   which alpha/beta to ask for; two channels with equal parameters (the
//   debug_noise_model_disabled case, where both are 0) now share one build
//   instead of producing two identical ones.
//
//   Locked across the build, not just the lookup. prewarm_noise_curves runs on
//   a background thread while the first comparison frame may ask for the same
//   curve on the pipeline thread; without the lock both would run the same
//   Monte Carlo. Holding it means the pipeline thread waits for the prewarm
//   rather than duplicating it, which is the intended behaviour.
// ---------------------------------------------------------------------------
struct CurveCacheEntry {
    f32 alpha = 0.f;
    f32 beta = 0.f;
    bool sqrt_domain = false;
    NoiseCurves nc;
};

static std::mutex g_curve_mu;
// unique_ptr so appending cannot move the entries a caller already holds.
static std::vector<std::unique_ptr<CurveCacheEntry>> g_curve_cache;

static const NoiseCurves* curve_lookup_locked(f32 alpha, f32 beta, bool sqrt_domain) {
    for (const auto& e : g_curve_cache) {
        // Exact float equality, matching the previous per-slot caches: these
        // keys are derived deterministically from the same Config fields.
        if (e->alpha == alpha && e->beta == beta && e->sqrt_domain == sqrt_domain)
            return &e->nc;
    }
    return nullptr;
}

// Build every requested key that is not cached yet, in ONE batch so their
// Monte-Carlo bins share a single parallel dispatch. Caller holds g_curve_mu.
static void curve_build_missing_locked(const f32* alphas, const f32* betas,
                                       const bool* sqrts, int n) {
    std::vector<CurveCacheEntry*> fresh;
    std::vector<CurveBuildSpec> specs;
    fresh.reserve((size_t)n);
    specs.reserve((size_t)n);

    for (int i = 0; i < n; ++i) {
        if (curve_lookup_locked(alphas[i], betas[i], sqrts[i])) continue;
        // Another entry queued in this same call with the same key.
        bool dup = false;
        for (CurveCacheEntry* f : fresh) {
            if (f->alpha == alphas[i] && f->beta == betas[i] &&
                f->sqrt_domain == sqrts[i]) { dup = true; break; }
        }
        if (dup) continue;
        g_curve_cache.push_back(std::unique_ptr<CurveCacheEntry>(new CurveCacheEntry()));
        CurveCacheEntry* e = g_curve_cache.back().get();
        e->alpha = alphas[i];
        e->beta = betas[i];
        e->sqrt_domain = sqrts[i];
        fresh.push_back(e);
    }
    if (fresh.empty()) return;

    for (CurveCacheEntry* e : fresh) {
        CurveBuildSpec spec;
        spec.out = &e->nc;
        spec.alpha = e->alpha;
        spec.beta = e->beta;
        spec.sqrt_domain = e->sqrt_domain;
        specs.push_back(spec);
    }
    build_noise_curves_batch(specs.data(), (int)specs.size());
}

static const NoiseCurves& noise_curves_cached(f32 alpha, f32 beta, bool sqrt_domain) {
    std::lock_guard<std::mutex> lk(g_curve_mu);
    if (const NoiseCurves* hit = curve_lookup_locked(alpha, beta, sqrt_domain))
        return *hit;
    curve_build_missing_locked(&alpha, &beta, &sqrt_domain, 1);
    const NoiseCurves* built = curve_lookup_locked(alpha, beta, sqrt_domain);
    // curve_build_missing_locked always appends on a miss; the fallback keeps
    // the reference valid rather than dereferencing null if that ever changes.
    static const NoiseCurves kEmpty;
    return built ? *built : kEmpty;
}

static const NoiseCurves& make_noise_curves(f32 alpha, f32 beta) {
    return noise_curves_cached(alpha, beta, /*sqrt_domain=*/false);
}

static const NoiseCurves& make_noise_curves(const Config& cfg) {
    return make_noise_curves(cfg.noise_alpha(), cfg.noise_beta());
}

// Per-guide-channel curve, 3 independently cached slots (one per CFA colour)
// rather than routing through the single-slot cache above: R/G/B typically
// have different alpha'/beta' after white balance, so 3 calls through a
// 1-slot cache would evict and rebuild the Monte Carlo curve on every call --
// 3x the cost every frame instead of once per burst. debug_pixel4a_noise_
// profile has no per-channel data (it's a fixed bundled table for parity
// checks against the reference implementation), so every channel shares
// that one curve, same as before this function existed.
static const NoiseCurves& make_noise_curves_channel(f32 alpha, f32 beta, int ch) {
    // ch is no longer a cache dimension: the shared table keys on
    // (alpha, beta, sqrt_domain), which is all the channel index ever selected.
    (void)ch;
    return noise_curves_cached(alpha, beta, /*sqrt_domain=*/false);
}

static const NoiseCurves& make_noise_curves_channel(const Config& cfg, int ch) {
    // WB-scaled per-channel alpha/beta, matching the WB'd guide. Only mask
    // paths call this wrapper.
    return make_noise_curves_channel(cfg.noise_alpha_ch_robustness(ch),
                                     cfg.noise_beta_ch_robustness(ch), ch);
}

// 1.4 sqrt-guide parity: SEPARATE sqrt-domain caches (single-slot and
// per-channel), so the robustness curves live in the sqrt domain while the
// linear curves SNR/kernel tuning share stay untouched.
static const NoiseCurves& make_noise_curves_sqrt(f32 alpha, f32 beta) {
    return noise_curves_cached(alpha, beta, /*sqrt_domain=*/true);
}
static const NoiseCurves& make_noise_curves_channel_sqrt(f32 alpha, f32 beta, int ch) {
    (void)ch;   // see make_noise_curves_channel
    return noise_curves_cached(alpha, beta, /*sqrt_domain=*/true);
}

// Mask-only variants: honour Config::debug_noise_model_disabled by building
// the curves from alpha = beta = 0 (so sigma_t = d_t = 0 in every bin),
// while make_noise_curves(cfg) itself stays ungated -- it is shared with SNR
// auto-tuning via noise_std_at_brightness, and gating it there changed the
// alignment tile size and merge constants along with the mask (measured:
// tile 16 -> 32), which is exactly what a diagnostic probe must not do.
// robustness_guide_sqrt routes to the sqrt-domain caches (1.4 parity).
static const NoiseCurves& mask_noise_curves(const Config& cfg) {
    const bool sq = cfg.robustness_guide_sqrt_active();
    if (cfg.debug_noise_model_disabled)
        return sq ? make_noise_curves_sqrt(0.f, 0.f) : make_noise_curves(0.f, 0.f);
    const f32 a = cfg.noise_alpha_robustness(), b = cfg.noise_beta_robustness();
    return sq ? make_noise_curves_sqrt(a, b) : make_noise_curves(a, b);
}
static const NoiseCurves& mask_noise_curves_channel(const Config& cfg, int ch) {
    const bool sq = cfg.robustness_guide_sqrt_active();
    if (cfg.debug_noise_model_disabled)
        return sq ? make_noise_curves_channel_sqrt(0.f, 0.f, ch)
                  : make_noise_curves_channel(0.f, 0.f, ch);
    return sq ? make_noise_curves_channel_sqrt(cfg.noise_alpha_ch_robustness(ch),
                                               cfg.noise_beta_ch_robustness(ch), ch)
              : make_noise_curves_channel(cfg, ch);
}

} // namespace

// Python indexes std_curve[round(1000*brightness)] with no clamp, which is safe
// there only because the loader clipped every sample to [0,1]. Now that white
// balance is applied without an upper clip -- a 2x red gain puts any raw value
// above 0.49 past 1.0 -- the frame mean these are called with can exceed 1 on a
// bright scene, and the curve has 1001 entries. Clamped rather than left to
// read past the end.
static inline size_t noise_curve_index(f32 brightness, size_t n) {
    if (!std::isfinite(brightness) || n == 0) return 0;
    const long id = std::lround(1000.f * brightness);
    if (id < 0) return 0;
    return (size_t)std::min<long>(id, (long)n - 1);
}

// One entry of the linear noise curve, computed directly. SNR tuning and the status
// line read exactly one bin, but used to build the whole 1001-bin curve first (~80
// Monte-Carlo bins, ~1 s on device, under the curve lock the status line then waited
// on). Bit-identical to std_curve[i] of the full build: the same spec decides whether
// bin i is Monte-Carlo (i < imin, i > imax, or full_mc) or interpolated (imin..imax,
// from the Monte-Carlo values at imin and imax with interp_MC_range's arithmetic),
// and each Monte-Carlo bin is seeded from its own index, so it does not depend on
// which other bins are built. Uses the full curve when it is already cached.
static f32 noise_std_single(f32 alpha, f32 beta, f32 brightness) {
    const size_t n = (size_t)k_n_brightness + 1;
    const size_t idx = noise_curve_index(brightness, n);
    {
        std::lock_guard<std::mutex> lk(g_curve_mu);
        if (const NoiseCurves* hit = curve_lookup_locked(alpha, beta, /*sqrt_domain=*/false))
            if (hit->std_curve.size() == n) return hit->std_curve[idx];
    }
    struct Memo { f32 a, b; size_t i; f32 v; };
    static std::mutex memo_mu;
    static std::vector<Memo> memo;
    {
        std::lock_guard<std::mutex> lk(memo_mu);
        for (const Memo& m : memo)
            if (m.a == alpha && m.b == beta && m.i == idx) return m.v;
    }
    NoiseCurves tmp;
    CurveBuildSpec spec;
    spec.out = &tmp;
    spec.alpha = alpha;
    spec.beta = beta;
    spec.sqrt_domain = false;
    prepare_noise_curve_spec(spec);
    f32 v;
    const int i = (int)idx;
    if (!spec.needs_mc) {
        v = tmp.std_curve[idx];                      // zeros, or a Python dump
    } else if (spec.full_mc || i < spec.imin || i > spec.imax) {
        f32 d, s;
        unitary_MC(alpha, beta, i / (f32)k_n_brightness, d, s, false);
        v = s;
    } else {
        f32 d_lo, s_lo, d_hi, s_hi;
        const int imin = spec.imin, imax = spec.imax;
        std::thread th([&]() { unitary_MC(alpha, beta, imax / (f32)k_n_brightness, d_hi, s_hi, false); });
        unitary_MC(alpha, beta, imin / (f32)k_n_brightness, d_lo, s_lo, false);
        th.join();
        // interp_MC_range, std half, for bin i.
        const f32 b0 = (imin - 1) / (f32)k_n_brightness;
        const f32 b1 = (imax + 1) / (f32)k_n_brightness;
        const f32 denom = b1 - b0;
        const f32 s2_min = s_lo * s_lo;
        const f32 s2_max = s_hi * s_hi;
        const f32 b = i / (f32)k_n_brightness;
        const f32 norm_b = (b - b0) / denom;
        const f32 s2 = norm_b * (s2_max - s2_min) + s2_min;
        v = std::sqrt(std::max(0.f, s2));
    }
    {
        std::lock_guard<std::mutex> lk(memo_mu);
        memo.push_back(Memo{alpha, beta, idx, v});
        if (memo.size() > 64) memo.erase(memo.begin());
    }
    return v;
}

f32 noise_std_at_brightness(f32 brightness, f32 alpha, f32 beta) {
    return noise_std_single(alpha, beta, brightness);
}

f32 noise_std_at_brightness(f32 brightness, const Config& cfg) {
    return noise_std_single(cfg.noise_alpha(), cfg.noise_beta(), brightness);
}

void fetch_noise_curves(f32 alpha, f32 beta,
                        std::vector<f32>& std_curve, std::vector<f32>& diff_curve) {
    const NoiseCurves& nc = make_noise_curves(alpha, beta);
    std_curve = nc.std_curve;
    diff_curve = nc.diff_curve;
}

// Only the Metal robustness-mask host consumes these two, so they honour the
// mask-only noise-model kill switch; SNR reads noise_std_at_brightness, which
// stays ungated.
void fetch_noise_curves(const Config& cfg,
                        std::vector<f32>& std_curve, std::vector<f32>& diff_curve) {
    const NoiseCurves& nc = mask_noise_curves(cfg);
    std_curve = nc.std_curve;
    diff_curve = nc.diff_curve;
}

void fetch_noise_curves_channel(const Config& cfg, int ch,
                                std::vector<f32>& std_curve, std::vector<f32>& diff_curve) {
    const NoiseCurves& nc = mask_noise_curves_channel(cfg, ch);
    std_curve = nc.std_curve;
    diff_curve = nc.diff_curve;
}

// Build every noise curve this burst will ask for, in one batch, ahead of the
// stage that needs it.
//
// This is the largest single cost in the burst and it used to land on the first
// comparison frame: ~1.8 million seeded Gaussian draws per brightness bin,
// over the ~70 non-linear bins (more at high ISO), once per guide channel,
// plus the linear curve noise_std_at_brightness needs for the status line.
// Neither was inside a profiler bucket.
//
// It is also why repeat shots were fast and the first shot at a new ISO was
// slow: the cache key is the WB-scaled per-channel alpha/beta, so any change
// in ISO or white balance was a miss.
//
// Nothing here depends on pixel data -- only on the reference frame's
// NoiseProfile and white balance -- so the caller runs it on a background
// thread as soon as the reference metadata is known, and it overlaps the
// reference grey, pyramid, statistics and kernels. The cache lock makes the
// first comparison frame wait for this rather than duplicate it.
//
// Idempotent, and bit-identical to building the curves lazily: same keys, same
// per-bin seeds, same arithmetic.
void prewarm_noise_curves(const Config& cfg) {
    // Mirror exactly which keys the burst requests. Order does not matter --
    // the batch dedupes -- but the set has to match, or a curve still builds
    // on the shutter path.
    // The linear curve goes first, in its own lock scope. The pipeline thread
    // asks for it within milliseconds of this starting -- the status line calls
    // noise_std_at_brightness, and so does tune_config_snr when SNR auto-tuning
    // is on -- and it must not end up waiting behind the three mask curves it
    // does not need. One batch under one lock would have done exactly that.
    // (The linear curve is no longer built here: noise_std_at_brightness computes the
    // one value it needs directly, see noise_std_single.)

    // RCam robustness replaces the mask that reads these curves (it has its own
    // Monte-Carlo LUT, build_rcam_noise_lut), so skip ~1 s of background Monte Carlo that
    // competed with the reference stage for the CPU. A fallback to the standard mask
    // (no RCam reference guide) still builds them lazily, with identical results.
    if (cfg.robustness_rcam_enabled) return;
    // The mask's curves: mask_noise_curves_channel / mask_noise_curves. Not
    // needed until the first comparison frame is scored, which is several
    // hundred milliseconds of reference work away.
    f32 a[4], b[4];
    bool sq[4];
    int n = 0;
    const bool msq = cfg.robustness_guide_sqrt_active();
    if (cfg.debug_noise_model_disabled) {
        a[n] = 0.f; b[n] = 0.f; sq[n] = msq; ++n;
    } else if (cfg.bayer_mode) {
        for (int ch = 0; ch < 3; ++ch) {
            a[n] = cfg.noise_alpha_ch_robustness(ch);
            b[n] = cfg.noise_beta_ch_robustness(ch);
            sq[n] = msq;
            ++n;
        }
    } else {
        a[n] = cfg.noise_alpha_robustness();
        b[n] = cfg.noise_beta_robustness();
        sq[n] = msq;
        ++n;
    }

    std::lock_guard<std::mutex> lk(g_curve_mu);
    curve_build_missing_locked(a, b, sq, n);
}

// Not in the anonymous namespace below: neural_flow's caller (pipeline_paths.cpp)
// needs the exact same guide image the classical robustness path scores
// against, rather than re-deriving its own and risking the two drifting.

// Algorithm 7 (ComputeGuideImage) -- the ONE and only guide. For a Bayer frame:
// a half-res 3-channel guide, G(x,y) = [ R, mean(the two greens), B ], read
// straight off the raw 2x2 cell by CFA colour. There is no FFT guide, no sqrt/
// gamma/sRGB transfer curve, no colour matrix and no real-RGB variant any more --
// every one of those alternate paths was removed so the guide is unconditional.
//
// The one adjustment vs the literal pseudocode: the loader prewhitens the raw
// (site *= white_balance[c]/white_balance[1]), so the guide un-prewhitens
// (undo = wb[1]/wb[c]) to recover the camera-native samples Algorithm 7 reads.
// With a raw that was never prewhitened this is identity and the guide is the
// pseudocode verbatim.
Image compute_guide(const Image& raw, const Config& cfg) {
    // Perceptual-space robustness (Config::robustness_perceptual_sqrt): map the
    // guide to the variance-stabilised / perceptual domain g = sqrt(max(x,0))
    // BEFORE any local statistic, so the local std and the colour distance are
    // both measured there. Applied to the finished guide below.
    auto to_perceptual = [&](Image& img) {
        if (!cfg.robustness_perceptual_sqrt) return;
        for (f32& v : img.data) v = std::sqrt(std::max(v, 0.f));
    };
    if (!cfg.bayer_mode) {
        // Non-Bayer degenerate case: the guide is the single-channel frame itself
        // (460's guide_img = raw.reshape((1, H, W))). Algorithm 7 is Bayer-only.
        Image g(raw.h, raw.w, 1);
        g.data = raw.data;
        to_perceptual(g);
        return g;
    }
    const int gh = raw.h / 2, gw = raw.w / 2;
    Image guide(gh, gw, 3);
    // Per-colour divisor from the CFA: green = mean of its two samples, R/B single.
    f32 inv[3];
    for (int c = 0; c < 3; ++c) {
        const int n = cfg.cfa.count((uint8_t)c);
        inv[c] = (n > 0) ? 1.f / (f32)n : 0.f;
    }
    // Un-prewhiten to camera-native so the guide equals 460-main's / Algorithm 7's.
    f32 wbu[3] = {1.f, 1.f, 1.f};
    if (cfg.raw_prewhitened) {
        const f32 g = cfg.white_balance[1];
        for (int c = 0; c < 3; ++c) {
            const f32 wc = cfg.white_balance[c];
            wbu[c] = (std::isfinite(g) && std::isfinite(wc) && wc > 0.f) ? (g / wc) : 1.f;
        }
    }
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 sum[3] = {0.f, 0.f, 0.f};
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    const uint8_t c = cfg.cfa.p[i][j];
                    if (c < 3) sum[c] += raw.at(2 * y + i, 2 * x + j);
                }
            }
            for (int c = 0; c < 3; ++c)
                guide.at(y, x, c) = sum[c] * inv[c] * wbu[c];
        }
    }
    to_perceptual(guide);
    return guide;
}

namespace {

static Image local_lowpass_gaussian5x5(const Image& guide) {
    static constexpr f32 k[5] = {1.f, 4.f, 6.f, 4.f, 1.f};
    Image out(guide.h, guide.w, guide.c);
    for (int ch = 0; ch < guide.c; ++ch) {
        for (int y = 0; y < guide.h; ++y) {
            for (int x = 0; x < guide.w; ++x) {
                f32 s = 0.f;
                for (int i = -2; i <= 2; ++i) {
                    int yy = (int)clampf((f32)(y + i), 0.f, (f32)(guide.h - 1));
                    f32 wy = k[i + 2];
                    for (int j = -2; j <= 2; ++j) {
                        int xx = (int)clampf((f32)(x + j), 0.f, (f32)(guide.w - 1));
                        s += wy * k[j + 2] * guide.at(yy, xx, ch);
                    }
                }
                out.at(y, x, ch) = s / 256.f;
            }
        }
    }
    return out;
}

// Defined below, next to the other noise-model helpers.
static f32 guide_noise_var(const Config& cfg, int nch, int ch, f32 brightness);

static Image high_frequency_loss_map_adaptive(const Image& means, const Image& vars,
                                              const Image& lp_vars, const Config& cfg) {
    Image loss(vars.h, vars.w, 1);
    constexpr f32 kLocalVarianceNoiseScale = 8.f / 9.f;
    constexpr f32 kGaussian5x5NoiseEnergy = 4900.f / 65536.f;
    const f32 kMinTextureSnr = std::max(cfg.hf_min_texture_snr, 0.f);
    for (int y = 0; y < vars.h; ++y) {
        for (int x = 0; x < vars.w; ++x) {
            f32 var = 0.f, lp_var = 0.f;
            f32 noise_var = 0.f, lp_noise_var = 0.f;
            for (int ch = 0; ch < vars.c; ++ch) {
                var += std::max(vars.at(y, x, ch), 0.f);
                lp_var += std::max(lp_vars.at(y, x, ch), 0.f);
                const f32 n = guide_noise_var(cfg, vars.c, ch, means.at(y, x, ch));
                noise_var += kLocalVarianceNoiseScale * n;
                lp_noise_var += kLocalVarianceNoiseScale * kGaussian5x5NoiseEnergy * n;
            }
            const f32 signal_var = std::max(var - noise_var, 0.f);
            const f32 signal_lp_var = std::max(lp_var - lp_noise_var, 0.f);
            const f32 min_signal_var = kMinTextureSnr * std::max(noise_var, 1.0e-20f);
            loss.at(y, x) = (signal_var > min_signal_var)
                ? std::max((signal_var - signal_lp_var) / signal_var, 0.f)
                : 0.f;
        }
    }
    return loss;
}

static void local_stats_3x3(const Image& guide, Image& means, Image& vars) {
    means = Image(guide.h, guide.w, guide.c);
    vars  = Image(guide.h, guide.w, guide.c);
    for (int ch = 0; ch < guide.c; ++ch) {
        for (int y = 0; y < guide.h; ++y) {
            for (int x = 0; x < guide.w; ++x) {
                f32 s = 0.f, s2 = 0.f;
                for (int i = -1; i <= 1; ++i) {
                    int yy = (int)clampf((f32)(y + i), 0.f, (f32)(guide.h - 1));
                    for (int j = -1; j <= 1; ++j) {
                        int xx = (int)clampf((f32)(x + j), 0.f, (f32)(guide.w - 1));
                        f32 v = guide.at(yy, xx, ch);
                        s += v;
                        s2 += v * v;
                    }
                }
                f32 m = s / 9.f;
                means.at(y, x, ch) = m;
                // Stored variance (sigma^2), same as Python local_stds
                vars.at(y, x, ch) = s2 / 9.f - m * m;
            }
        }
    }
}

static f32 guide_noise_var(const Config& cfg, int nch, int ch, f32 brightness) {
    if (!std::isfinite(brightness)) brightness = 0.f;
    brightness = clampf(brightness, 0.f, 1.f);
    f32 v = std::max(cfg.noise_alpha_robustness() * brightness +
                     cfg.noise_beta_robustness(), 0.f);
    if (nch == 3 && ch == 1)
        v *= 0.5f; // green guide channel is the average of two Bayer greens.
    return v;
}

static f32 guide_brightness(const Image& means, int y, int x) {
    if (means.h <= 0 || means.w <= 0 || means.c <= 0 ||
        y < 0 || y >= means.h || x < 0 || x >= means.w)
        return 0.f;
    f32 sum = 0.f;
    for (int ch = 0; ch < means.c; ++ch)
        sum += means.at(y, x, ch);
    return clampf(sum / (f32)means.c, 0.f, 1.f);
}

static f32 sample_bilinear_or_inf(const Image& img, f32 y, f32 x, int ch) {
    if (!(y >= 0.f && y < (f32)img.h && x >= 0.f && x < (f32)img.w))
        return std::numeric_limits<f32>::infinity();
    const int y0 = (int)std::floor(y);
    const int x0 = (int)std::floor(x);
    const int y1 = std::min(y0 + 1, img.h - 1);
    const int x1 = std::min(x0 + 1, img.w - 1);
    const f32 fy = y - (f32)y0;
    const f32 fx = x - (f32)x0;
    const f32 top = img.at(y0, x0, ch) +
                    (img.at(y0, x1, ch) - img.at(y0, x0, ch)) * fx;
    const f32 bot = img.at(y1, x0, ch) +
                    (img.at(y1, x1, ch) - img.at(y1, x0, ch)) * fx;
    return top + (bot - top) * fy;
}

// 460-parity robustness color-distance sampling: 460 fetches the comp local-mean
// at round(idx+flow) (nearest), inbound-tested on the rounded index, else +inf
// so R = 0. 460's round() is numba-CUDA device round (halfway away from zero),
// which std::lround matches. See cuda_compute_patch_dist in robustness.py.
static f32 sample_nearest_or_inf(const Image& img, f32 y, f32 x, int ch) {
    const int yi = (int)std::lround(y);
    const int xi = (int)std::lround(x);
    if (!(yi >= 0 && yi < img.h && xi >= 0 && xi < img.w))
        return std::numeric_limits<f32>::infinity();
    return img.at(yi, xi, ch);
}

static f32 sample_dogson(const Image& stats, f32 LR_y, f32 LR_x, int ch) {
    // Python OOB: HR[...] = 1/0  (+inf)
    if (!(LR_y >= 0.f && LR_y < (f32)stats.h && LR_x >= 0.f && LR_x < (f32)stats.w))
        return std::numeric_limits<f32>::infinity();

    // CUDA round / std::lround: half away from zero
    int center_y = (int)std::lround(LR_y);
    int center_x = (int)std::lround(LR_x);
    f32 w_acc = 0.f, buf = 0.f;
    for (int i = -1; i <= 1; ++i) {
        int y_ = (int)clampf((f32)(center_y + i), 0.f, (f32)(stats.h - 1));
        f32 dy = (f32)y_ - LR_y;
        f32 wy = dogson_quadratic(dy);
        for (int j = -1; j <= 1; ++j) {
            int x_ = (int)clampf((f32)(center_x + j), 0.f, (f32)(stats.w - 1));
            f32 dx = (f32)x_ - LR_x;
            f32 w = wy * dogson_quadratic(dx);
            buf += stats.at(y_, x_, ch) * w;
            w_acc += w;
        }
    }
    // Python: buffer[c] / w_acc (no zero check)
    return buf / w_acc;
}

// RCam SampleBiquadraticAbsolute (the REJECTION_ONLY BaseFrameRefColor filter):
// Dodgson's approximating biquadratic, implemented EXACTLY as the shader's 4-bilinear-
// tap ABS form. gy/gx are guide texel coordinates (texel i centred at i). The shader
// works in GL texel space P = coord + 0.5, computes c = fract(P)^2 - fract(P) + 0.5,
// and takes 4 bilinear taps at coord +-c, abs each, average. OOB (centre outside the
// guide) -> +inf (R=0), matching sample_dogson's Python semantics.
static f32 sample_biquad_abs(const Image& g, f32 gy, f32 gx, int ch) {
    if (!(gy >= 0.f && gy < (f32)g.h && gx >= 0.f && gx < (f32)g.w))
        return std::numeric_limits<f32>::infinity();
    auto bilin = [&](f32 y, f32 x) -> f32 {
        y = clampf(y, 0.f, (f32)(g.h - 1)); x = clampf(x, 0.f, (f32)(g.w - 1));
        const int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
        const int y1 = std::min(y0 + 1, g.h - 1), x1 = std::min(x0 + 1, g.w - 1);
        const f32 fy = y - (f32)y0, fx = x - (f32)x0;
        const f32 a = g.at(y0, x0, ch), b = g.at(y0, x1, ch);
        const f32 c = g.at(y1, x0, ch), d = g.at(y1, x1, ch);
        const f32 top = a + (b - a) * fx, bot = c + (d - c) * fx;
        return top + (bot - top) * fy;
    };
    const f32 Py = gy + 0.5f, Px = gx + 0.5f;
    const f32 fy = Py - std::floor(Py), fx = Px - std::floor(Px);
    const f32 cy = fy * fy - fy + 0.5f, cx = fx * fx - fx + 0.5f;
    const f32 y0 = gy - cy, y1 = gy + cy, x0 = gx - cx, x1 = gx + cx;
    // Shader tap order: (w0.x,w0.y),(w0.x,w1.y),(w1.x,w1.y),(w1.x,w0.y).
    const f32 s = std::fabs(bilin(y0, x0)) + std::fabs(bilin(y1, x0)) +
                  std::fabs(bilin(y1, x1)) + std::fabs(bilin(y0, x1));
    return s * 0.25f;
}

// Cubic B-spline basis weights for fractional offset a in [0,1), exactly the
// w0..w3 of MFM's SampleBicubic (a smoothing/approximating spline; all four
// weights are non-negative, so no overshoot). Sum to 1.
static inline void cubic_bspline_w(f32 a, f32 w[4]) {
    w[0] = (1.f / 6.f) * (a * (a * (-a + 3.f) - 3.f) + 1.f);  // (1-a)^3 / 6
    w[1] = (1.f / 6.f) * (a * a * (3.f * a - 6.f) + 4.f);
    w[2] = (1.f / 6.f) * (a * (a * (-3.f * a + 3.f) + 3.f) + 1.f);
    w[3] = (1.f / 6.f) * (a * a * a);
}

// Catmull-Rom cubic weights (a = -0.5 cubic convolution): the INTERPOLATING
// bicubic that passes through the sample points, sums to 1, can go slightly
// negative. NOTE: this is NOT RCam's SampleBicubic -- the recovered shader's
// ComputeBicubicParameters uses the cubic B-SPLINE weights (cubic_bspline_w
// above), which RCam's own comment calls "B-Spline bicubic". This Catmull helper
// is retained only for experiments; the faithful RCam sampler is cubic_bspline_w
// (bicubic) and sample_biquad_abs (the REJECTION_ONLY biquadratic variant).
// Twin of cubic_catmull_w in HHSRKernels.metal.
static inline void cubic_catmull_w(f32 a, f32 w[4]) {
    const f32 a2 = a * a, a3 = a2 * a;
    w[0] = 0.5f * (-a3 + 2.f * a2 - a);
    w[1] = 0.5f * (3.f * a3 - 5.f * a2 + 2.f);
    w[2] = 0.5f * (-3.f * a3 + 4.f * a2 + a);
    w[3] = 0.5f * (a3 - a2);
}

// Bicubic Catmull-Rom sampling of the half-res guide stats (RCam SampleBicubic).
// Same OOB semantics as sample_dogson (+inf -> R=0). Twin of
// rob_sample_catmull_or_inf in HHSRKernels.metal.
static f32 sample_catmull(const Image& stats, f32 LR_y, f32 LR_x, int ch) {
    if (!(LR_y >= 0.f && LR_y < (f32)stats.h && LR_x >= 0.f && LR_x < (f32)stats.w))
        return std::numeric_limits<f32>::infinity();
    const int iy = (int)std::floor(LR_y), ix = (int)std::floor(LR_x);
    f32 wy[4], wx[4];
    cubic_catmull_w(LR_y - (f32)iy, wy);
    cubic_catmull_w(LR_x - (f32)ix, wx);
    f32 buf = 0.f;
    for (int m = 0; m < 4; ++m) {
        const int y_ = (int)clampf((f32)(iy - 1 + m), 0.f, (f32)(stats.h - 1));
        for (int n = 0; n < 4; ++n) {
            const int x_ = (int)clampf((f32)(ix - 1 + n), 0.f, (f32)(stats.w - 1));
            buf += stats.at(y_, x_, ch) * (wy[m] * wx[n]);
        }
    }
    return buf;  // Catmull-Rom weights sum to 1 exactly; no renormalisation.
}

// Cubic B-spline sampling of the half-res guide stats (MFM SampleBicubic). The
// GPU trick folds the 16-tap cubic into 4 hardware-bilinear fetches; our buffers
// are not sampler textures, so this is the mathematically identical 16-tap form
// with the same weights. Same OOB semantics as sample_dogson (+inf -> R=0).
static f32 sample_bicubic(const Image& stats, f32 LR_y, f32 LR_x, int ch) {
    if (!(LR_y >= 0.f && LR_y < (f32)stats.h && LR_x >= 0.f && LR_x < (f32)stats.w))
        return std::numeric_limits<f32>::infinity();
    const int iy = (int)std::floor(LR_y), ix = (int)std::floor(LR_x);
    f32 wy[4], wx[4];
    cubic_bspline_w(LR_y - (f32)iy, wy);
    cubic_bspline_w(LR_x - (f32)ix, wx);
    f32 buf = 0.f, w_acc = 0.f;
    for (int m = 0; m < 4; ++m) {
        const int y_ = (int)clampf((f32)(iy - 1 + m), 0.f, (f32)(stats.h - 1));
        for (int n = 0; n < 4; ++n) {
            const int x_ = (int)clampf((f32)(ix - 1 + n), 0.f, (f32)(stats.w - 1));
            const f32 w = wy[m] * wx[n];
            buf += stats.at(y_, x_, ch) * w;
            w_acc += w;
        }
    }
    return buf / w_acc;
}

static Image upscale_warp_stats(const Image& guide_stats,
                                bool is_ref, const FlowField* flow, int tile_size,
                                int num_threads, bool bilinear_flow,
                                bool use_affine = false, bool bicubic = false,
                                bool catmull = false) {
    const int nc = guide_stats.c;
    // Match Python upscale_warp_stats sizing: 3ch -> 2x, else same size
    const int out_h = (nc == 3) ? guide_stats.h * 2 : guide_stats.h;
    const int out_w = (nc == 3) ? guide_stats.w * 2 : guide_stats.w;
    // Match Python cuda_uspcale_dogson which hardcodes s = 2
    const f32 s = 2.f;
    Image out(out_h, out_w, nc);

    parallel_rows(out_h, num_threads, [&](int y) {
        for (int x = 0; x < out_w; ++x) {
            f32 flow_x = 0.f, flow_y = 0.f;
            if (!is_ref && flow && tile_size > 0 && flow->ny > 0 && flow->nx > 0 &&
                !flow->flow.empty()) {
                // y, x are RAW here, so sample_bilinear takes them directly.
                if (flow->has_dense()) {
                    // Dense per-pixel flow: grade exactly the correspondence the
                    // merge fetches (FlowField::sample_dense), per pixel.
                    flow->sample_dense((f32)y, (f32)x, flow_x, flow_y);
                } else if (use_affine && flow->has_affine()) {
                    // Per-tile affine (Config::affine_flow_enabled): warp the
                    // comparison statistics with the SAME per-pixel displacement
                    // the merge fetches (FlowField::sample_affine), so the mask
                    // scores exactly the merge's correspondence. Without this the
                    // mask scored the tile-constant vector while the merge used
                    // the affine one -- a mask/merge parity break under rotation.
                    flow->sample_affine((f32)y, (f32)x, tile_size, flow_x, flow_y);
                } else if (bilinear_flow) {
                    flow->sample_bilinear((f32)y, (f32)x, tile_size, flow_x, flow_y);
                } else {
                    // Python: patch_idy = int(y // tile_size)  (no clamp); through the frame's grid offset
                    int patch_idy = y / tile_size;
                    int patch_idx = x / tile_size;
                    if (flow->tile_off_x || flow->tile_off_y) {
                        patch_idy = offset_tile((f32)y, flow->tile_off_y, tile_size, flow->ny);
                        patch_idx = offset_tile((f32)x, flow->tile_off_x, tile_size, flow->nx);
                    }
                    if (patch_idy >= 0 && patch_idy < flow->ny &&
                        patch_idx >= 0 && patch_idx < flow->nx) {
                        flow_x = flow->dx(patch_idy, patch_idx);
                        flow_y = flow->dy(patch_idy, patch_idx);
                    }
                }
            }
            // comp_pos = global_h * (raw + flow), then /s for the half-res guide.
            // Composing the global pre-align transform here keeps the raw-res
            // (Dodgson) robustness correct under a warped comp (ISA / homography
            // pre-align); identity when no global transform was estimated.
            f32 cxp = (f32)x + flow_x, cyp = (f32)y + flow_y;
            if (!is_ref && flow && flow->has_global_h) {
                f32 hx, hy;
                apply_homography(flow->global_h, cxp, cyp, hx, hy);
                cxp = hx; cyp = hy;
            }
            f32 LR_y = (cyp + 0.5f) / s - 0.5f;
            f32 LR_x = (cxp + 0.5f) / s - 0.5f;
            for (int ch = 0; ch < nc; ++ch) {
                out.at(y, x, ch) = catmull
                    ? sample_catmull(guide_stats, LR_y, LR_x, ch)
                    : (bicubic ? sample_bicubic(guide_stats, LR_y, LR_x, ch)
                               : sample_dogson(guide_stats, LR_y, LR_x, ch));
            }
        }
    });
    return out;
}

// nc_ch: one curve pointer per guide channel (ref_means.c of them -- 3 for
// Bayer, 1 otherwise), each channel scored against its own curve rather
// than all channels sharing one built from the cross-channel mean of
// alpha'/beta'. See Config::noise_alpha_ch/noise_beta_ch and
// make_noise_curves_channel.
// Precomputed 1.4 single-curve noise LUT (monte_carlo.py NoiseLut). sigma_sq /
// d_sq already encode the 3-channel SUM, indexed by the mean sqrt-domain guide
// brightness. Loaded once from a raw .bin (magic "N14L", int32 bins, f32
// alpha_rgbg[4], f32 beta_rgbg[4], f32 sigma_noise_sq[bins], f32 d_noise_sq[bins]).
struct NoiseLut14 {
    bool valid = false;
    int  bins = 0;
    f32  alpha_rgbg[4] = {0,0,0,0};
    f32  beta_rgbg[4]  = {0,0,0,0};
    std::vector<f32> sigma_sq;
    std::vector<f32> d_sq;
};

static bool load_noise_lut14_file(const std::string& path, NoiseLut14& lut) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4]; int32_t bins = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "N14L", 4) == 0 &&
              std::fread(&bins, sizeof(int32_t), 1, f) == 1 && bins > 1 && bins < 100000;
    if (ok) {
        lut.bins = bins;
        lut.sigma_sq.resize((size_t)bins);
        lut.d_sq.resize((size_t)bins);
        ok = std::fread(lut.alpha_rgbg, sizeof(f32), 4, f) == 4 &&
             std::fread(lut.beta_rgbg,  sizeof(f32), 4, f) == 4 &&
             std::fread(lut.sigma_sq.data(), sizeof(f32), (size_t)bins, f) == (size_t)bins &&
             std::fread(lut.d_sq.data(),     sizeof(f32), (size_t)bins, f) == (size_t)bins;
    }
    std::fclose(f);
    lut.valid = ok;
    return ok;
}

// Cached once: HHSR_NOISE_LUT14, else <noise_curves_search_dir>/noise_lut.bin.
// Invalid (absent) -> the per-channel runtime model is used instead.
static const NoiseLut14& active_noise_lut14() {
    static NoiseLut14 lut;
    static bool tried = false;
    if (!tried) {
        tried = true;
        std::string path;
        if (const char* e = std::getenv("HHSR_NOISE_LUT14")) path = e;
        else path = noise_curves_search_dir() + "/noise_lut.bin";
        if (load_noise_lut14_file(path, lut))
            std::printf("[noise] Loaded 1.4 noise LUT (%d bins) from %s\n",
                        lut.bins, path.c_str());
    }
    return lut;
}

static void apply_noise_model(const Image& d_p, const Image& ref_means, const Image& ref_vars,
                              const NoiseCurves* const nc_ch[3], Image& d_sq, Image& sigma_sq,
                              bool sqrt_index = false,
                              Image* d_sq_ch = nullptr, Image* sigma_sq_ch = nullptr) {
    const int n_ch = ref_means.c;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    // Optional PER-CHANNEL d^2/sigma^2 (ISA-style per-channel robustness). The
    // 1-channel summed outputs above (Wronski Eq. 6 L2 norm) are unchanged and
    // still feed the motion-irregular ratio and the refine NN.
    if (d_sq_ch) *d_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    if (sigma_sq_ch) *sigma_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    for (int y = 0; y < ref_means.h; ++y) {
        for (int x = 0; x < ref_means.w; ++x) {
            // 460-main cuda_apply_noise_model: apply max(measured, noise-floor)
            // and the Wiener shrink PER CHANNEL, then sum over channels.
            f32 sigma_sq_ = 0.f, d_sq_ = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const NoiseCurves& nc = *nc_ch[ch];
                f32 brightness = ref_means.at(y, x, ch);
                // sqrt guide (1.4): the curve is keyed by LATENT brightness,
                // and the guide mean is sqrt(latent), so index by mean^2.
                f32 bidx = sqrt_index ? brightness * brightness : brightness;
                int id_noise = (int)std::lround(1000.f * bidx);
                // Host: same bins as Python for finite brightness in range; avoid crash on +inf.
                if (!std::isfinite(bidx))
                    id_noise = 0;
                else if (id_noise < 0)
                    id_noise = 0;
                else if (id_noise >= (int)nc.std_curve.size())
                    id_noise = (int)nc.std_curve.size() - 1;
                f32 sigma_t = nc.std_curve[(size_t)id_noise];
                f32 d_t = nc.diff_curve[(size_t)id_noise];
                const f32 sigma_p_sq = ref_vars.at(y, x, ch);
                const f32 sigma_c = std::max(sigma_p_sq, sigma_t * sigma_t);
                sigma_sq_ += sigma_c;
                const f32 d_p_ = d_p.at(y, x, ch);
                const f32 d_p_sq = d_p_ * d_p_;
                const f32 denom = d_p_sq + d_t * d_t;
                const f32 shrink = (denom > 0.f) ? d_p_sq / denom : 0.f;
                const f32 d_c = d_p_sq * shrink * shrink;
                d_sq_ += d_c;
                if (d_sq_ch) d_sq_ch->at(y, x, ch) = d_c;
                if (sigma_sq_ch) sigma_sq_ch->at(y, x, ch) = sigma_c;
            }
            d_sq.at(y, x) = d_sq_;
            sigma_sq.at(y, x) = sigma_sq_;
        }
    }
}

// 1.4's noise correction (monte_carlo.py + cuda_compute_d_sigma) via the
// precomputed single-curve LUT: d^2 = Σ_c (Δμ_c)^2 with a Wiener shrink toward
// d_noise_sq(mean brightness); σ^2 = max(Σ_c var_c, sigma_noise_sq(mean
// brightness)). The LUT curves already encode the 3-channel sum and are indexed
// by the mean sqrt-domain guide brightness (round((bins-1)*mean)), so this is
// bit-identical to 1.4 when the LUT is 1.4's own output. Drop-in for
// apply_noise_model when a 1.4 LUT is loaded (per-channel model is the fallback).
static void apply_noise_model_1p4(const Image& d_p, const Image& ref_means,
                                  const Image& ref_vars, const NoiseLut14& lut,
                                  Image& d_sq, Image& sigma_sq) {
    const int n_ch = ref_means.c;
    const int bins = lut.bins;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    for (int y = 0; y < ref_means.h; ++y) {
        for (int x = 0; x < ref_means.w; ++x) {
            f32 dq = 0.f, sq = 0.f, bright = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const f32 dpc = d_p.at(y, x, ch);
                dq += dpc * dpc;
                sq += ref_vars.at(y, x, ch);
                bright += ref_means.at(y, x, ch);
            }
            bright /= (f32)n_ch;
            if (!std::isfinite(bright)) bright = 0.f;
            bright = bright < 0.f ? 0.f : (bright > 1.f ? 1.f : bright);
            int idx = (int)std::lround((f32)(bins - 1) * bright);
            if (idx < 0) idx = 0; else if (idx >= bins) idx = bins - 1;
            sq = std::max(sq, lut.sigma_sq[(size_t)idx]);
            // dq stays +inf for an out-of-bounds sample -> exp(-inf)=0 -> R=0.
            if (std::isfinite(dq) && dq > 0.f) {
                const f32 shrink = dq / (dq + lut.d_sq[(size_t)idx]);
                dq *= shrink * shrink;
            }
            d_sq.at(y, x) = dq;
            sigma_sq.at(y, x) = sq;
        }
    }
}

// Same computation as apply_noise_model, with the d_p array folded in: the
// per-channel |ref - comp| is derived inline from ref_means/comp_means rather
// than read from a materialised buffer. At raw resolution that buffer is
// H*W*3 floats (146 MB on a 12 MP frame) written once and read once by the
// very next stage -- the single biggest allocation in the raw-resolution
// robustness path, and the one that pushed a multi-frame burst past the
// memory ceiling. Arithmetic is identical to apply_noise_model above
// (same sum-across-channels-then-combine-once order); an out-of-bounds
// Dodgson sample arrives as +inf in comp_means and must stay +inf in the
// difference so R lands at 0 downstream.
static void apply_noise_model_fused(const Image& ref_means, const Image& comp_means,
                                    const Image& ref_vars,
                                    const NoiseCurves* const nc_ch[3],
                                    Image& d_sq, Image& sigma_sq, int num_threads,
                                    bool sqrt_index = false,
                                    Image* d_sq_ch = nullptr, Image* sigma_sq_ch = nullptr) {
    const int n_ch = ref_means.c;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    if (d_sq_ch) *d_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    if (sigma_sq_ch) *sigma_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    parallel_rows(ref_means.h, num_threads, [&](int y) {
        for (int x = 0; x < ref_means.w; ++x) {
            // 460-main: per-channel max() and Wiener shrink, then sum.
            f32 sigma_sq_ = 0.f, d_sq_ = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const NoiseCurves& nc = *nc_ch[ch];
                f32 brightness = ref_means.at(y, x, ch);
                // sqrt guide (1.4): index by mean^2 -- see apply_noise_model.
                f32 bidx = sqrt_index ? brightness * brightness : brightness;
                int id_noise = (int)std::lround(1000.f * bidx);
                if (!std::isfinite(bidx))
                    id_noise = 0;
                else if (id_noise < 0)
                    id_noise = 0;
                else if (id_noise >= (int)nc.std_curve.size())
                    id_noise = (int)nc.std_curve.size() - 1;
                f32 sigma_t = nc.std_curve[(size_t)id_noise];
                f32 d_t = nc.diff_curve[(size_t)id_noise];
                const f32 sigma_p_sq = ref_vars.at(y, x, ch);
                const f32 sigma_c = std::max(sigma_p_sq, sigma_t * sigma_t);
                sigma_sq_ += sigma_c;
                const f32 comp = comp_means.at(y, x, ch);
                const f32 d_p_ = std::isfinite(comp)
                    ? std::fabs(brightness - comp)
                    : std::numeric_limits<f32>::infinity();
                const f32 d_p_sq = d_p_ * d_p_;
                const f32 denom = d_p_sq + d_t * d_t;
                const f32 shrink = (denom > 0.f) ? d_p_sq / denom : 0.f;
                const f32 d_c = d_p_sq * shrink * shrink;
                d_sq_ += d_c;
                if (d_sq_ch) d_sq_ch->at(y, x, ch) = d_c;
                if (sigma_sq_ch) sigma_sq_ch->at(y, x, ch) = sigma_c;
            }
            d_sq.at(y, x) = d_sq_;
            sigma_sq.at(y, x) = sigma_sq_;
        }
    });
}

// ---- Perceptual-space (VST sqrt) robustness noise term ----------------------
// Config::robustness_perceptual_sqrt. The guide has been mapped to g=sqrt(max(x,0))
// before the local statistics, so the local mean mu, the measured local variance
// var_p and the colour difference diff are all in sqrt space. The sensor noise in
// that space, by the delta method for y=sqrt(x) with var(x)=a*x+b, is
// nvar = (a*x+b)/(4x), x=mu^2 the reconstructed linear mean. Same 460 Wiener
// structure as apply_noise_model_fused -- a measured-or-model sigma and a distance
// shrunk by dp^2/(dp^2+nvar) -- but with that single sqrt-space noise variance in
// place of the separate linear std/diff curves (which no longer apply once the
// guide is non-linear). a==b==0 (debug_noise_model_disabled) degenerates to the
// raw variance + raw squared difference, exactly as the linear path does.
static inline void perceptual_sqrt_term(f32 mu, f32 diff, f32 var_p,
                                        f32 a, f32 b, f32& d_c, f32& sigma_c) {
    const f32 x = std::max(mu * mu, 1.0e-6f);
    f32 nvar = (std::max(a, 0.f) * x + std::max(b, 0.f)) / (4.f * x);
    if (!std::isfinite(nvar) || nvar < 0.f) nvar = 0.f;
    sigma_c = std::max(var_p, nvar);
    if (!std::isfinite(diff)) { d_c = std::numeric_limits<f32>::infinity(); return; }
    const f32 dp2 = diff * diff;
    const f32 denom = dp2 + nvar;
    const f32 shrink = (denom > 0.f) ? dp2 / denom : 0.f;
    d_c = dp2 * shrink * shrink;
}

// Raw-res twin (fused: derive diff inline from ref/comp means), mirroring
// apply_noise_model_fused's signature so it is a drop-in under the flag.
static void apply_noise_model_fused_perceptual(
    const Image& ref_means, const Image& comp_means, const Image& ref_vars,
    const Config& cfg, Image& d_sq, Image& sigma_sq, int num_threads,
    Image* d_sq_ch, Image* sigma_sq_ch) {
    const int n_ch = ref_means.c;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    if (d_sq_ch) *d_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    if (sigma_sq_ch) *sigma_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    parallel_rows(ref_means.h, num_threads, [&](int y) {
        for (int x = 0; x < ref_means.w; ++x) {
            f32 d_sum = 0.f, s_sum = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const f32 a = (n_ch == 3) ? cfg.noise_alpha_ch_robustness(ch)
                                          : cfg.noise_alpha_robustness();
                const f32 b = (n_ch == 3) ? cfg.noise_beta_ch_robustness(ch)
                                          : cfg.noise_beta_robustness();
                const f32 mu = ref_means.at(y, x, ch);
                const f32 comp = comp_means.at(y, x, ch);
                const f32 diff = std::isfinite(comp)
                    ? std::fabs(mu - comp)
                    : std::numeric_limits<f32>::infinity();
                f32 d_c, s_c;
                perceptual_sqrt_term(mu, diff, ref_vars.at(y, x, ch), a, b, d_c, s_c);
                d_sum += d_c; s_sum += s_c;
                if (d_sq_ch) d_sq_ch->at(y, x, ch) = d_c;
                if (sigma_sq_ch) sigma_sq_ch->at(y, x, ch) = s_c;
            }
            d_sq.at(y, x) = d_sum;
            sigma_sq.at(y, x) = s_sum;
        }
    });
}

// Guide-res twin (takes the precomputed per-channel |ref-comp| difference image),
// mirroring apply_noise_model's signature.
static void apply_noise_model_perceptual(
    const Image& d_p, const Image& ref_means, const Image& ref_vars,
    const Config& cfg, Image& d_sq, Image& sigma_sq,
    Image* d_sq_ch, Image* sigma_sq_ch) {
    const int n_ch = ref_means.c;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    if (d_sq_ch) *d_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    if (sigma_sq_ch) *sigma_sq_ch = Image(ref_means.h, ref_means.w, n_ch);
    for (int y = 0; y < ref_means.h; ++y)
        for (int x = 0; x < ref_means.w; ++x) {
            f32 d_sum = 0.f, s_sum = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const f32 a = (n_ch == 3) ? cfg.noise_alpha_ch_robustness(ch)
                                          : cfg.noise_alpha_robustness();
                const f32 b = (n_ch == 3) ? cfg.noise_beta_ch_robustness(ch)
                                          : cfg.noise_beta_robustness();
                f32 d_c, s_c;
                perceptual_sqrt_term(ref_means.at(y, x, ch), d_p.at(y, x, ch),
                                     ref_vars.at(y, x, ch), a, b, d_c, s_c);
                d_sum += d_c; s_sum += s_c;
                if (d_sq_ch) d_sq_ch->at(y, x, ch) = d_c;
                if (sigma_sq_ch) sigma_sq_ch->at(y, x, ch) = s_c;
            }
            d_sq.at(y, x) = d_sum;
            sigma_sq.at(y, x) = s_sum;
        }
}

// 1.4 single-curve noise correction, fused (Δμ derived inline from ref/comp
// means, no materialised d_p). Raw-resolution twin of apply_noise_model_1p4.
static void apply_noise_model_fused_1p4(const Image& ref_means, const Image& comp_means,
                                        const Image& ref_vars, const NoiseLut14& lut,
                                        Image& d_sq, Image& sigma_sq, int num_threads) {
    const int n_ch = ref_means.c;
    const int bins = lut.bins;
    d_sq = Image(ref_means.h, ref_means.w, 1);
    sigma_sq = Image(ref_means.h, ref_means.w, 1);
    parallel_rows(ref_means.h, num_threads, [&](int y) {
        for (int x = 0; x < ref_means.w; ++x) {
            f32 dq = 0.f, sq = 0.f, bright = 0.f;
            for (int ch = 0; ch < n_ch; ++ch) {
                const f32 r = ref_means.at(y, x, ch);
                const f32 comp = comp_means.at(y, x, ch);
                const f32 dpc = std::isfinite(comp) ? std::fabs(r - comp)
                                                    : std::numeric_limits<f32>::infinity();
                dq += dpc * dpc;
                sq += ref_vars.at(y, x, ch);
                bright += r;
            }
            bright /= (f32)n_ch;
            if (!std::isfinite(bright)) bright = 0.f;
            bright = bright < 0.f ? 0.f : (bright > 1.f ? 1.f : bright);
            int idx = (int)std::lround((f32)(bins - 1) * bright);
            if (idx < 0) idx = 0; else if (idx >= bins) idx = bins - 1;
            sq = std::max(sq, lut.sigma_sq[(size_t)idx]);
            if (std::isfinite(dq) && dq > 0.f) {
                const f32 shrink = dq / (dq + lut.d_sq[(size_t)idx]);
                dq *= shrink * shrink;
            }
            d_sq.at(y, x) = dq;
            sigma_sq.at(y, x) = sq;
        }
    });
}

static std::vector<uint32_t> compute_tile_residual_high(const Image& d_sq,
                                                        const Image& sigma_sq,
                                                        const FlowField& flow,
                                                        int tile_size,
                                                        int guide_channels,
                                                        f32 residual_threshold,
                                                        bool already_raw_res = false) {
    const size_t n_tiles = (size_t)std::max(0, flow.ny) * (size_t)std::max(0, flow.nx);
    std::vector<uint32_t> out(n_tiles, 0u);
    if (n_tiles == 0 || tile_size <= 0 || !std::isfinite(residual_threshold))
        return out;

    std::vector<uint32_t> count(n_tiles, 0u);
    std::vector<uint32_t> high_count(n_tiles, 0u);
    for (int y = 0; y < d_sq.h; ++y) {
        for (int x = 0; x < d_sq.w; ++x) {
            int ty, tx;
            // already_raw_res: d_sq/sigma_sq were computed directly at raw
            // resolution (Config::robustness_raw_resolution_active), so the
            // guide->raw 2x+0.5 conversion below would double-scale them --
            // a plain tile_size divide is already the raw tile grid.
            if (!already_raw_res && guide_channels == 3) {
                ty = (int)((2.f * (f32)y + 0.5f) / (f32)tile_size);
                tx = (int)((2.f * (f32)x + 0.5f) / (f32)tile_size);
            } else {
                ty = y / tile_size;
                tx = x / tile_size;
            }
            if (ty < 0 || ty >= flow.ny || tx < 0 || tx >= flow.nx) continue;
            const size_t pidx = (size_t)ty * flow.nx + tx;
            const f32 sig = sigma_sq.at(y, x);
            const f32 dsq = d_sq.at(y, x);
            const f32 ratio = (sig > 0.f && std::isfinite(sig))
                ? dsq / sig
                : (dsq > 0.f ? std::numeric_limits<f32>::infinity() : 0.f);
            if (!std::isfinite(ratio)) continue;
            ++count[pidx];
            if (ratio > residual_threshold) ++high_count[pidx];
        }
    }

    for (size_t i = 0; i < n_tiles; ++i) {
        if (count[i] == 0) continue;
        const uint32_t need = std::max<uint32_t>(
            2u, (uint32_t)std::ceil((double)count[i] * 0.10));
        out[i] = high_count[i] >= need ? 1u : 0u;
    }
    return out;
}

static std::vector<f32> compute_s(const FlowField& flow, f32 Mt, f32 s1, f32 s2,
                                  std::vector<uint32_t>* irregular_out = nullptr) {
    const f32 inf = std::numeric_limits<f32>::infinity();
    std::vector<f32> S((size_t)flow.ny * flow.nx, s2);
    if (irregular_out) irregular_out->assign((size_t)flow.ny * flow.nx, 0u);
    // Measured on the alignment grid by mark_motion_irregular_tiles and carried
    // through flow_to_raw_tile_grid. Re-deriving it from a field whose tiles
    // have been duplicated 2x and whose displacements have been scaled 2x
    // measures a different span; see the note on FlowField::motion_irregular.
    if (flow.has_motion_prior()) {
        for (size_t i = 0; i < S.size(); ++i) {
            const bool irregular = flow.motion_irregular[i] != 0u;
            S[i] = irregular ? s1 : s2;
            if (irregular_out) (*irregular_out)[i] = irregular ? 1u : 0u;
        }
        return S;
    }
    for (int ty = 0; ty < flow.ny; ++ty) {
        for (int tx = 0; tx < flow.nx; ++tx) {
            // Python: mini = +1/0, maxi = -1/0
            f32 mnx = inf, mny = inf, mxx = -inf, mxy = -inf;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int yy = ty + i, xx = tx + j;
                    if (yy < 0 || yy >= flow.ny || xx < 0 || xx >= flow.nx) continue;
                    f32 fx = flow.dx(yy, xx), fy = flow.dy(yy, xx);
                    mnx = std::min(mnx, fx);
                    mxx = std::max(mxx, fx);
                    mny = std::min(mny, fy);
                    mxy = std::max(mxy, fy);
                }
            }
            f32 d0 = mxx - mnx, d1 = mxy - mny;
            const bool irregular = d0 * d0 + d1 * d1 > Mt * Mt;
            const size_t idx = (size_t)ty * flow.nx + tx;
            S[idx] = irregular ? s1 : s2;
            if (irregular_out) (*irregular_out)[idx] = irregular ? 1u : 0u;
        }
    }
    return S;
}

// Bilinear sample of the per-tile motion scale S at a tile coordinate (already
// tile-centred: tc = raw_pos/tile_size - 0.5, same convention as
// FlowField::sample_bilinear). Turns the per-tile s into the per-pixel s the
// paper specifies (Config::robustness_per_pixel_s), removing the tile-block seam.
static inline f32 sample_s_bilinear(const std::vector<f32>& S, int ny, int nx,
                                    f32 tcy, f32 tcx) {
    if (ny <= 0 || nx <= 0) return 0.f;
    const int y0 = (int)std::floor(tcy), x0 = (int)std::floor(tcx);
    const f32 ay = tcy - (f32)y0, ax = tcx - (f32)x0;
    auto cl = [](int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); };
    const int iy0 = cl(y0, ny), iy1 = cl(y0 + 1, ny);
    const int ix0 = cl(x0, nx), ix1 = cl(x0 + 1, nx);
    const f32 s00 = S[(size_t)iy0 * nx + ix0], s01 = S[(size_t)iy0 * nx + ix1];
    const f32 s10 = S[(size_t)iy1 * nx + ix0], s11 = S[(size_t)iy1 * nx + ix1];
    const f32 top = s00 + (s01 - s00) * ax;
    const f32 bot = s10 + (s11 - s10) * ax;
    return top + (bot - top) * ay;
}

static Image local_min_5x5(const Image& R) {
    const int nc = R.c;
    Image r(R.h, R.w, nc);
    const f32 inf = std::numeric_limits<f32>::infinity();
    for (int y = 0; y < R.h; ++y) {
        for (int x = 0; x < R.w; ++x) {
            for (int ch = 0; ch < nc; ++ch) {
                f32 mn = inf;
                for (int i = -2; i <= 2; ++i) {
                    int yy = (int)clampf((f32)(y + i), 0.f, (f32)(R.h - 1));
                    for (int j = -2; j <= 2; ++j) {
                        int xx = (int)clampf((f32)(x + j), 0.f, (f32)(R.w - 1));
                        mn = std::min(mn, R.at(yy, xx, ch));
                    }
                }
                r.at(y, x, ch) = mn;
            }
        }
    }
    return r;
}

} // namespace

// Raw-resolution Eq. 9: the min is computed on the GUIDE lattice -- exactly
// where Wronski computes it, with his 5x5-guide = 10x10-raw footprint --
// then nearest-upsampled back to raw. The raw-res R first collapses
// 2x2 -> guide by MIN, so the denser raw-resolution detections are
// preserved (one rejected raw pixel still darkens its guide cell). Net:
// R is evaluated per raw pixel (the toggle's point), but the spatial
// safety margin is Wronski's own, on Wronski's own grid.
static Image local_min_5x5_on_guide(const Image& R);
// Soft version for the RCam path: blends the hard 5x5-min with the pre-dilation
// value (soft in [0,1]; 1 = hard min). See Config::rcam_dilate_soft.
static Image local_min_5x5_on_guide_soft(const Image& R, f32 soft);
// Bilinear-upsample version (paper step 3): same 2x2-reduce + 5x5 guide min, but
// bilinearly upsampled back to raw instead of nearest. See
// Config::robustness_guide_res_bilinear.
static Image local_min_5x5_on_guide_bilinear(const Image& R);
// RCam dilate pass: GROW rejection by a weighted 5x5 sum of (1-R)/3, re-invert.
// _grow_direct runs at R's own resolution (guide-res path); _on_guide_grow does
// the 2x2 min-reduce to the guide lattice first (raw-res path). See the exact
// formula in local_min_5x5_grow_direct.
static Image local_min_5x5_grow_direct(const Image& R, f32 soft);
static Image local_min_5x5_on_guide_grow(const Image& R, f32 soft);

// ======================================================================
// RCam MFM EXACT robustness (MFM_robustness_exact_instructions.md).
// A self-contained reimplementation of RCam's ComputeFrameWeight, active only
// when Config::robustness_rcam_enabled. It replaces the standard Eq.5-9 mask,
// the learned mask, and the earlier rcam approximation entirely, and runs in
// SQUARE-ROOT colour space on its own 4-channel guide (rgb + signed variance).
// ======================================================================

// §3.3-3.4 reconstructed noise read. row 0 = reference, row 1 = comparison; we
// have one calibration so both rows share our affine model (alpha*b+beta),
// evaluated per guide channel. Returns per-channel VARIANCE at the given luma.
// guide_noise_var already halves green (the guide green is the mean of two Bayer
// greens). The ROBUSTNESS operator scales this by rcam_mfm_rob_noise (0 on the
// measured device, §3.6); the GUIDE's green-only decision uses it unscaled.
// NOTE: our model is linear-domain affine indexed here by a sqrt-space luma -- an
// approximation the spec itself flags (the MC generator is reconstructed, only
// the read path is exact). It only sets the green-only gate scale; with the
// operator noise-blind by default it does not enter the rejection arithmetic.
static void rcam_noise_lut(const Config& cfg, f32 luma, f32 out[3]) {
    for (int c = 0; c < 3; ++c)
        out[c] = std::max(guide_noise_var(cfg, 3, c, luma), 0.f);
}

// §3 Monte-Carlo noise LUT builder (Config::rcam_mfm_noise_model). For each of
// 10 sqrt-space luma bins L = i/9 and each guide channel, propagate the raw noise
// variance S*p+O through the WB gain, white clip, sqrt, and (for green) the
// two-green average, by Monte Carlo -- the nonlinear steps (clip, sqrt) are why a
// closed form can't be used. S = noise_alpha, O = noise_beta (per channel, on the
// pre-WB normalized [0,1] signal); g = per-channel WB gain (green is the WB
// reference, g=1). The green column stores the averaged-green variance (= half the
// individual; the guide reads it x2). Fixed RNG seed so every build -- reference
// guide, comparison guide, CPU operator, GPU upload -- is bit-identical. Rows 0
// (reference) and 1 (comparison) are identical here (single ISO/exposure).
RcamNoiseLut build_rcam_noise_lut(const Config& cfg) {
    RcamNoiseLut lut{};
    constexpr int kTrials = 20000;
    f32 S[3], O[3], g[3];
    for (int c = 0; c < 3; ++c) {
        S[c] = std::max(cfg.noise_alpha_ch_robustness(c), 0.f);
        O[c] = std::max(cfg.noise_beta_ch_robustness(c), 0.f);
        f32 gc = 1.f;
        if (cfg.raw_prewhitened) {
            const f32 wg = cfg.white_balance[1], wc = cfg.white_balance[c];
            if (std::isfinite(wg) && std::isfinite(wc) && wg > 0.f && wc > 0.f) gc = wc / wg;
        }
        g[c] = (gc > 1e-6f) ? gc : 1.f;
    }
    // Memo: the table is a pure function of these nine numbers (fixed-seed Monte Carlo),
    // and it was rebuilt for every comparison frame -- twice (guide + operator), ~1.6M
    // normal draws each. Return the previous table when the inputs are bit-identical.
    static std::mutex s_lut_mu;
    static bool s_lut_have = false;
    static f32 s_lut_key[9];
    static RcamNoiseLut s_lut;
    f32 key[9];
    for (int c = 0; c < 3; ++c) { key[c] = S[c]; key[3 + c] = O[c]; key[6 + c] = g[c]; }
    {
        std::lock_guard<std::mutex> lk(s_lut_mu);
        if (s_lut_have && std::memcmp(key, s_lut_key, sizeof key) == 0) return s_lut;
    }
    std::mt19937 rng(12345u);
    std::normal_distribution<f32> N(0.f, 1.f);
    for (int i = 0; i < 10; ++i) {
        const f32 L = (f32)i / 9.f;
        const f32 v = L * L;                       // WB-linear target signal
        for (int c = 0; c < 3; ++c) {
            const f32 p = v / g[c];                // pre-WB normalized
            const f32 sigma = std::sqrt(std::max(0.f, g[c] * g[c] * (S[c] * p + O[c])));
            double m = 0.0, m2 = 0.0;
            for (int t = 0; t < kTrials; ++t) {
                f32 s;
                if (c == 1) {                      // green: average of two independent sqrt-greens
                    const f32 gr = clampf(v + sigma * N(rng), 0.f, 1.f);
                    const f32 gb = clampf(v + sigma * N(rng), 0.f, 1.f);
                    s = 0.5f * (std::sqrt(gr) + std::sqrt(gb));
                } else {
                    s = std::sqrt(clampf(v + sigma * N(rng), 0.f, 1.f));
                }
                m += s; m2 += (double)s * s;
            }
            m /= kTrials; m2 /= kTrials;
            const f32 var = (f32)std::max(0.0, m2 - m * m);
            lut.v[(0 * 10 + i) * 4 + c] = var;     // row 0 (reference)
            lut.v[(1 * 10 + i) * 4 + c] = var;     // row 1 (comparison) -- same ISO
        }
    }
    {
        std::lock_guard<std::mutex> lk(s_lut_mu);
        std::memcpy(s_lut_key, key, sizeof key);
        s_lut = lut;
        s_lut_have = true;
    }
    return lut;
}

// §5 LUT read: uv.x = luma*0.9+0.05 -> texel position 9*luma over the 10 columns;
// bilinear. row 0 = reference, row 1 = comparison. Twin of rcam_lut_sample in
// HHSRKernels.metal.
static f32 rcam_lut_sample(const RcamNoiseLut& lut, f32 luma, int row, int ch) {
    const f32 tx = clampf(9.f * luma, 0.f, 9.f);
    const int i0 = (int)std::floor(tx);
    const int i1 = std::min(i0 + 1, 9);
    const f32 f = tx - (f32)i0;
    const f32 a = lut.v[(row * 10 + i0) * 4 + ch];
    const f32 b = lut.v[(row * 10 + i1) * 4 + ch];
    return a + (b - a) * f;
}

// §2.10 reference pre-filter: a sign-preserving cubic B-spline at the guide's own
// grid (fract=0 -> the separable [1,4,1]/6 smoothing), abs() of each tap (the
// variance channel's sign carries the green-only flag), sign restored from the
// center's original variance. So the operator reads the reference with a plain
// lookup and still gets the B-spline-filtered base RCam assumes.
static Image rcam_prefilter_ref(const Image& g) {
    static constexpr f32 w1d[3] = {1.f / 6.f, 4.f / 6.f, 1.f / 6.f};
    Image out(g.h, g.w, g.c);
    const int vch = g.c - 1;                  // variance channel
    parallel_rows(g.h, 0, [&](int y) {
        for (int x = 0; x < g.w; ++x) {
            // Interior pixels skip the per-tap edge clamp (identical taps, identical
            // summation order -> bit-identical); the border keeps the clamped form.
            const bool inner = y > 0 && y < g.h - 1 && x > 0 && x < g.w - 1;
            for (int ch = 0; ch < g.c; ++ch) {
                f32 s = 0.f;
                if (inner) {
                    for (int i = -1; i <= 1; ++i)
                        for (int j = -1; j <= 1; ++j)
                            s += w1d[i + 1] * w1d[j + 1] * std::fabs(g.at(y + i, x + j, ch));
                } else {
                    for (int i = -1; i <= 1; ++i) {
                        const int yy = (int)clampf((f32)(y + i), 0.f, (f32)(g.h - 1));
                        for (int j = -1; j <= 1; ++j) {
                            const int xx = (int)clampf((f32)(x + j), 0.f, (f32)(g.w - 1));
                            s += w1d[i + 1] * w1d[j + 1] * std::fabs(g.at(yy, xx, ch));
                        }
                    }
                }
                out.at(y, x, ch) = s;
            }
            // Re-sign the variance channel (negative = green-only flag) in the same pass.
            if (g.at(y, x, vch) < 0.f) out.at(y, x, vch) = -out.at(y, x, vch);
        }
    });
    return out;
}

// §2 the dedicated 4-channel sqrt guide. Per half-res guide pixel (one 2x2 Bayer
// quad), over the 3x3 neighbourhood of quads: rgb=(sR, mean(sGr,sGb), sB) in sqrt
// space, a 1-2-1 center-weighted mean colour, the unweighted 3x3 colour variance,
// the 18-sample green variance, the green-only sign-flag branch, and the clipped-
// highlight guard. Channel 3 is the SIGNED reference variance (negative =
// green-only). prefilter_ref applies §2.10 (reference frame only).
Image compute_rcam_guide(const Image& raw, const Config& cfg, bool prefilter_ref) {
    // The guide is built from host pixels. On the capture path the Bayer frame is
    // decoded straight into the GPU slot, leaving a header-only host shell (h/w set,
    // data empty) -- reading raw.at() there is a null deref. Bail to an empty guide
    // so the caller falls back rather than crashing; the callers fetch the resident
    // raw back to the host before calling this on that path.
    if (raw.h <= 0 || raw.w <= 0 || raw.data.size() < (size_t)raw.h * (size_t)raw.w)
        return Image();
    if (!cfg.bayer_mode) {
        Image g(raw.h, raw.w, 4);             // degenerate grey: sqrt plane, var 0
        for (int y = 0; y < raw.h; ++y)
            for (int x = 0; x < raw.w; ++x) {
                // +1e-4 is applied in the sensor domain at raw load (raw_io.cpp).
                const f32 s = std::sqrt(std::max(0.f, raw.at(y, x)));
                g.at(y, x, 0) = s; g.at(y, x, 1) = s; g.at(y, x, 2) = s; g.at(y, x, 3) = 0.f;
            }
        return prefilter_ref ? rcam_prefilter_ref(g) : g;
    }
    const int gh = raw.h / 2, gw = raw.w / 2;
    Image guide(gh, gw, 4);
    static constexpr f32 W[3] = {0.25f, 0.5f, 0.25f};   // separable 1-2-1 / 4
    auto quad = [&](int qy, int qx, f32& sR, f32& sGr, f32& sGb, f32& sB) {
        qy = (int)clampf((f32)qy, 0.f, (f32)(gh - 1));
        qx = (int)clampf((f32)qx, 0.f, (f32)(gw - 1));
        f32 vR = 0.f, vB = 0.f, g0 = 0.f, g1 = 0.f; int gi = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const uint8_t c = cfg.cfa.p[i][j];
                const f32 v = raw.at(2 * qy + i, 2 * qx + j);
                if (c == 0) vR = v; else if (c == 2) vB = v;
                else { if (gi == 0) g0 = v; else g1 = v; ++gi; }
            }
        // RCam parity: ExtractBayer's +1e-4 is applied in the SENSOR domain at raw
        // load (raw_io.cpp), so it is already baked into these values -- do NOT add
        // it again here (that would be ~1000x RCam's floor). Plain sqrt, matching
        // ComputeGuideImage's sqrt(max(0, rggb)).
        sR  = std::sqrt(std::max(0.f, vR));
        sB  = std::sqrt(std::max(0.f, vB));
        sGr = std::sqrt(std::max(0.f, g0));
        sGb = std::sqrt(std::max(0.f, g1));
    };
    // §3/§6: the green-only gate's noise comes from the Monte-Carlo LUT when the
    // noise model is on, else the reconstructed affine stand-in. Built once here
    // (fixed seed), outside the pixel loop.
    const bool use_mc = cfg.rcam_mfm_noise_model;
    const RcamNoiseLut mc_lut = use_mc ? build_rcam_noise_lut(cfg) : RcamNoiseLut{};
    // Per-guide-pixel stats in bands of guide rows (bands independent -> parallel;
    // dispatch_apply on Apple). Each quad's four square roots used to be recomputed by
    // all nine neighbours that read it; now a band first computes them once for its
    // rows +-1 (edge-clamped exactly like quad()) into a small band buffer (~1 MB),
    // and the 3x3 loop below reads them in the same order -> bit-identical output.
    constexpr int kBand = 32;
    const int n_bands = (gh + kBand - 1) / kBand;
    parallel_rows(n_bands, cfg.num_threads, [&](int bi) {
      const int by0 = bi * kBand, by1 = std::min(gh, by0 + kBand);
      const int qr0 = by0 - 1, qnr = (by1 - by0) + 2;
      std::vector<f32> Q((size_t)qnr * gw * 4);
      for (int r = 0; r < qnr; ++r) {
          f32* qrow = &Q[(size_t)r * gw * 4];
          for (int qx = 0; qx < gw; ++qx)
              quad(qr0 + r, qx, qrow[4 * qx + 0], qrow[4 * qx + 1], qrow[4 * qx + 2], qrow[4 * qx + 3]);
      }
      for (int y = by0; y < by1; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 avg[3] = {0, 0, 0};                      // 1-2-1 weighted mean colour
            f32 m0[3] = {0, 0, 0}, m1[3] = {0, 0, 0};    // unweighted colour moments
            f32 gm0 = 0.f, gm1 = 0.f;                    // 18-sample green moments
            f32 center_green = 0.f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int qx = std::min(gw - 1, std::max(0, x + dx));
                    const f32* qv = &Q[((size_t)(y + dy - qr0) * gw + qx) * 4];
                    const f32 sR = qv[0], sGr = qv[1], sGb = qv[2], sB = qv[3];
                    const f32 rgb[3] = {sR, 0.5f * (sGr + sGb), sB};
                    const f32 wq = W[dy + 1] * W[dx + 1];
                    for (int c = 0; c < 3; ++c) {
                        avg[c] += wq * rgb[c];
                        m0[c]  += rgb[c];
                        m1[c]  += rgb[c] * rgb[c];
                    }
                    gm0 += sGr + sGb;
                    gm1 += sGr * sGr + sGb * sGb;
                    if (dy == 0 && dx == 0) center_green = rgb[1];
                }
            f32 rgb_var[3];
            for (int c = 0; c < 3; ++c) {
                const f32 mean = m0[c] / 9.f;
                rgb_var[c] = std::max(0.f, m1[c] / 9.f - mean * mean);
            }
            const f32 gmean = gm0 / 18.f;
            const f32 green_var = std::max(0.f, gm1 / 18.f - gmean * gmean);
            const f32 avg_luma = 0.25f * avg[0] + 0.5f * avg[1] + 0.25f * avg[2];
            f32 green_noise;                             // §2.6 recover per-green variance (x2)
            if (use_mc) {
                green_noise = 2.f * rcam_lut_sample(mc_lut, avg_luma, /*row=*/1, /*ch=*/1);
            } else {
                f32 nl[3]; rcam_noise_lut(cfg, avg_luma, nl);
                green_noise = 2.f * nl[1];
            }
            f32 col[3], var;
            if (green_var > cfg.rcam_mfm_green_factor * green_noise) {   // §2.7 green-only
                col[0] = avg[0]; col[1] = center_green; col[2] = avg[2];
                var = -std::max(rgb_var[1], green_var);   // NEGATIVE = green-only flag
            } else {
                col[0] = avg[0]; col[1] = avg[1]; col[2] = avg[2];
                var = (rgb_var[0] + rgb_var[1] + rgb_var[2]) / 3.f;        // POSITIVE
            }
            if (center_green >= cfg.rcam_mfm_clip_point)                 // §2.8 clip guard
                col[0] = col[1] = col[2] = 10000.f;
            guide.at(y, x, 0) = col[0];
            guide.at(y, x, 1) = col[1];
            guide.at(y, x, 2) = col[2];
            guide.at(y, x, 3) = var;
        }
      }
    });
    return prefilter_ref ? rcam_prefilter_ref(guide) : guide;
}

// RCam ComputeGuideImage SECOND output (o_gauss_cov): the merge KERNEL covariance from
// local structure-tensor analysis, in sqrt (perceptual) space. EXACT port of
// ComputeStructureTensorFromGreen -> RotateStructureTensor -> AnalyzeStructureTensor ->
// ComputeGradientBlurring -> ConstructGaussianCovariance (bayer_4.glsl). RCam's result
// rr is the PRECISION (inverse covariance) consumed as exp2(-0.5 o^T rr o); our merge is
// exp(-0.5 o^T P o) over a stored COVARIANCE C=inv(P) that interp_inv_cov inverts. So we
// set P = ln2 * rcam_cov_scale * rr and store C=inv(P): the merge reproduces RCam's exp2
// kernel (scale=1). Guide resolution (raw/2), matching estimate_kernels' grey-decimate
// grid. The rr off-diagonal uses transpose(R)*D*R (see memory rcam-cfa-stencil-and-rr01).
// PACK/UNPACK (10-bit RGB10_A2 quantization) is intentionally dropped -- float is exact.
CovField compute_rcam_kernel_cov(const Image& raw, const Config& cfg) {
    if (raw.h <= 0 || raw.w <= 0 || !cfg.bayer_mode ||
        raw.data.size() < (size_t)raw.h * (size_t)raw.w)
        return CovField();
    const int gh = raw.h / 2, gw = raw.w / 2;
    if (gh <= 0 || gw <= 0) return CovField();
    CovField out(gh, gw);

    // CFA layout: R and B sites; Gr = green sharing R's row, Gb = green sharing B's row.
    int ry = 0, rx = 0, by = 0, bx = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const uint8_t c = cfg.cfa.p[i][j];
            if (c == 0) { ry = i; rx = j; } else if (c == 2) { by = i; bx = j; }
        }
    // bayer_4.glsl groupings: green_0/green_1 assignment and the gradient-formula branch.
    const bool blue_top    = (by == 0);               // BGGR/GBRG -> green_0=Gb, green_1=Gr
    const bool diag_branch = (cfg.cfa.p[0][0] == 1);  // GBRG/GRBG use the diagonal formulas

    auto quad = [&](int qy, int qx, f32& R, f32& Gr, f32& Gb, f32& B) {
        qy = (int)clampf((f32)qy, 0.f, (f32)(gh - 1));
        qx = (int)clampf((f32)qx, 0.f, (f32)(gw - 1));
        const f32 vR  = raw.at(2 * qy + ry, 2 * qx + rx);
        const f32 vB  = raw.at(2 * qy + by, 2 * qx + bx);
        const f32 vGr = raw.at(2 * qy + ry, 2 * qx + (1 - rx));  // green on R's row
        const f32 vGb = raw.at(2 * qy + by, 2 * qx + (1 - bx));  // green on B's row
        R  = std::sqrt(std::max(0.f, vR));  B  = std::sqrt(std::max(0.f, vB));
        Gr = std::sqrt(std::max(0.f, vGr)); Gb = std::sqrt(std::max(0.f, vGb));
    };

    const bool use_mc = cfg.rcam_mfm_noise_model;
    const RcamNoiseLut mc_lut = use_mc ? build_rcam_noise_lut(cfg) : RcamNoiseLut{};
    static constexpr f32 W3[3] = {0.25f, 0.5f, 0.25f};
    const f32 LN2 = 0.69314718056f;
    const f32 kprec = LN2 * ((cfg.rcam_cov_scale != 0.f) ? cfg.rcam_cov_scale : 1.f);
    auto mix = [](f32 a, f32 b, f32 t) { return a + (b - a) * t; };

    parallel_rows(gh, cfg.num_threads, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            f32 g0[9], g1[9];              // green_0_values / green_1_values (3x3 quads)
            f32 avg[3] = {0, 0, 0};
            f32 gm0 = 0.f, gm1 = 0.f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    f32 R, Gr, Gb, B; quad(y + dy, x + dx, R, Gr, Gb, B);
                    const int idx = (dy + 1) * 3 + (dx + 1);
                    g0[idx] = blue_top ? Gb : Gr;
                    g1[idx] = blue_top ? Gr : Gb;
                    const f32 rgb[3] = {R, 0.5f * (Gr + Gb), B};
                    const f32 wq = W3[dy + 1] * W3[dx + 1];
                    for (int c = 0; c < 3; ++c) avg[c] += wq * rgb[c];
                    gm0 += Gr + Gb; gm1 += Gr * Gr + Gb * Gb;
                }
            const f32 gmean = gm0 / 18.f;
            const f32 green_var = std::max(0.f, gm1 / 18.f - gmean * gmean);
            const f32 avg_luma = 0.25f * avg[0] + 0.5f * avg[1] + 0.25f * avg[2];
            f32 green_var_noise;
            if (use_mc) green_var_noise = 2.f * rcam_lut_sample(mc_lut, avg_luma, 1, 1);
            else { f32 nl[3]; rcam_noise_lut(cfg, avg_luma, nl); green_var_noise = 2.f * nl[1]; }

            // ---- ComputeStructureTensorFromGreen (sqrt space) ----
            f32 st[4] = {0, 0, 0, 0};      // Sxx, Syy, Sxy, N
            for (int sy = 0; sy < 2; ++sy)
                for (int sx = 0; sx < 2; ++sx) {
                    const f32 G00 = g0[sy * 3 + sx],       G01 = g0[sy * 3 + sx + 1];
                    const f32 G10 = g1[sy * 3 + sx],       G11 = g1[sy * 3 + sx + 1];
                    const f32 G20 = g0[(sy + 1) * 3 + sx], G21 = g0[(sy + 1) * 3 + sx + 1];
                    const f32 G30 = g1[(sy + 1) * 3 + sx], G31 = g1[(sy + 1) * 3 + sx + 1];
                    f32 b_dx, b_dy, r_dx, r_dy, g1_dx, g1_dy, g2_dx, g2_dy;
                    if (diag_branch) {
                        b_dx = 0.5f * ((G11 - G01) + (G21 - G10)); b_dy = 0.5f * ((G01 - G10) + (G11 - G21));
                        r_dx = 0.5f * ((G21 - G10) + (G30 - G20)); r_dy = 0.5f * ((G21 - G30) + (G10 - G20));
                    } else {
                        b_dx = 0.5f * ((G11 - G00) + (G20 - G10)); b_dy = 0.5f * ((G00 - G10) + (G11 - G20));
                        r_dx = 0.5f * ((G21 - G11) + (G31 - G20)); r_dy = 0.5f * ((G21 - G31) + (G11 - G20));
                    }
                    g1_dx = 0.5f * (G21 - G00); g1_dy = 0.5f * (G01 - G20);
                    g2_dx = 0.5f * (G31 - G10); g2_dy = 0.5f * (G11 - G30);
                    st[0] += b_dx * b_dx + r_dx * r_dx + g1_dx * g1_dx + g2_dx * g2_dx;
                    st[1] += b_dy * b_dy + r_dy * r_dy + g1_dy * g1_dy + g2_dy * g2_dy;
                    st[2] += b_dx * b_dy + r_dx * r_dy + g1_dx * g1_dy + g2_dx * g2_dy;
                }
            st[0] /= 16.f; st[1] /= 16.f; st[2] /= 16.f; st[3] = 3.f / 4.f;
            // RotateStructureTensor (45deg)
            {
                const f32 c0 = 0.5f * (st[0] + st[1]), c1 = 0.5f * (st[1] - st[0]);
                const f32 nx = c0 + st[2], ny = c0 - st[2], nz = c1;
                st[0] = nx; st[1] = ny; st[2] = nz;   // st[3] (N) unchanged
            }
            // AnalyzeStructureTensor(st, green_var_noise)
            const f32 sum_xx = st[0], sum_yy = st[1], sum_xy = st[2];
            const f32 trace = sum_xx + sum_yy, diff = sum_xx - sum_yy;
            const f32 sqrt_d = std::sqrt(std::max(diff * diff + 4.f * sum_xy * sum_xy, 0.f));
            const f32 ev1 = (trace + sqrt_d) * 0.5f, ev2 = (trace - sqrt_d) * 0.5f;
            f32 e1x = 1.f, e1y = 0.f, e2x = 0.f, e2y = 1.f;
            if (std::fabs(sum_xy) > 1e-4f) {
                f32 vx = sum_xy, vy = ev1 - sum_xx; const f32 n = std::sqrt(vx * vx + vy * vy);
                if (n > 0.f) { vx /= n; vy /= n; }
                const f32 s = (sum_xy < 0.f) ? 1.f : -1.f;     // * -sign(sum_xy)
                e1x = vx * s; e1y = vy * s; e2x = -e1y; e2y = e1x;
            } else if (sum_xx < sum_yy) { e1x = 0.f; e1y = 1.f; e2x = 1.f; e2y = 0.f; }
            const f32 sv1 = std::sqrt(std::max(ev1, 0.f));
            const f32 sv2 = std::sqrt(std::max(ev2, 0.f));
            const f32 noise_corr = st[3] * green_var_noise;
            f32 ev1d = ev1; ev1d *= ev1d / (ev1d + noise_corr + 1e-30f);
            const f32 strength = std::sqrt(std::max(ev1d, 0.f));
            const f32 coherence = (sv1 - sv2) / (sv1 + sv2 + 1e-6f);
            const f32 green_std = std::sqrt(green_var * green_var / (green_var + green_var_noise + 1e-30f));
            // ConstructGaussianCovariance
            const f32 base = cfg.rcam_cov_base_sigma, shrk = cfg.rcam_cov_shrinked_sigma;
            const f32 strc = cfg.rcam_cov_stretched_sigma, blur = cfg.rcam_cov_blurred_sigma;
            const f32 dom = std::max(strength, green_std) - cfg.rcam_cov_gradient_clip;
            const f32 gb  = clampf(1.f - dom * cfg.rcam_cov_gradient_transition, 0.f, 1.f);  // ComputeGradientBlurring
            const f32 aniso = mix(base, shrk, std::min(coherence, strength * 5.f));
            const f32 svp1 = mix(aniso, blur, gb);
            const f32 svp2 = mix(mix(base, strc, coherence), blur, gb);
            const f32 nev1 = svp1 * svp1, nev2 = svp2 * svp2;
            // rr = transpose(R) * diag(nev1,nev2) * R, R = mat2(e1,e2) columns -> precision
            const f32 rr00 = nev1 * e1x * e1x + nev2 * e1y * e1y;
            const f32 rr11 = nev1 * e2x * e2x + nev2 * e2y * e2y;
            const f32 rr01 = nev1 * e1x * e2x + nev2 * e1y * e2y;
            // Store the PRECISION P = kprec * rr DIRECTLY (not inv(P)): RCam's merge
            // bilinearly interpolates this precision and uses it as-is in exp2(-0.5 o^T P o)
            // (kernel_covariance_texture). Our merge, on the rcam-kernel path, reads it with
            // interp_inv_cov(..., no_invert=true) -- interpolate, no inversion -- so the
            // interpolation happens in the SAME (precision) domain as RCam. kprec folds in
            // ln2 so our exp(-0.5 z) reproduces RCam's exp2.
            f32* c = out.at(y, x);
            c[0] = kprec * rr00;   // Pxx
            c[1] = kprec * rr01;   // Pxy
            c[2] = c[1];
            c[3] = kprec * rr11;   // Pyy
        }
    });
    return out;
}

// §5.3 MirrorUVs in guide-pixel space: reflect a sample coordinate back into
// [0, n-1] (one reflection per side) so border regions still compare.
static inline f32 rcam_mirror(f32 v, f32 n) {
    const f32 hi = n - 1.f;
    if (v < 0.f) v = -v;
    if (v > hi)  v = 2.f * hi - v;
    return clampf(v, 0.f, hi);
}

// §5.4 SampleBicubicAbsolute: cubic B-spline of the comparison guide with abs() of
// each tap (edge-clamped; the caller mirrors first). Twin of the inline form in
// rob_rcam_mfm (HHSRKernels.metal). B-spline weights sum to 1.
static f32 sample_bicubic_abs(const Image& g, f32 fy, f32 fx, int ch) {
    const int iy = (int)std::floor(fy), ix = (int)std::floor(fx);
    f32 wy[4], wx[4];
    cubic_bspline_w(fy - (f32)iy, wy);
    cubic_bspline_w(fx - (f32)ix, wx);
    f32 buf = 0.f, wacc = 0.f;
    for (int m = 0; m < 4; ++m) {
        const int y_ = (int)clampf((f32)(iy - 1 + m), 0.f, (f32)(g.h - 1));
        for (int n = 0; n < 4; ++n) {
            const int x_ = (int)clampf((f32)(ix - 1 + n), 0.f, (f32)(g.w - 1));
            const f32 w = wy[m] * wx[n];
            buf  += std::fabs(g.at(y_, x_, ch)) * w;
            wacc += w;
        }
    }
    return (wacc != 0.f) ? buf / wacc : buf;
}

// The two samplers above for all four guide channels at once: the tap positions, the
// weights and their sum are computed once instead of per channel, and the four channels
// of a texel are adjacent in memory. Each channel still adds the same terms in the same
// order (and wacc is the same for every channel), so every output is bit-identical to
// four separate calls. Interior taps skip the edge clamp (same index either way).
// Requires g.c == 4.
static inline void sample_bicubic_abs4(const Image& g, f32 fy, f32 fx, f32 out[4]) {
    const int iy = (int)std::floor(fy), ix = (int)std::floor(fx);
    f32 wy[4], wx[4];
    cubic_bspline_w(fy - (f32)iy, wy);
    cubic_bspline_w(fx - (f32)ix, wx);
    int ys[4], xs[4];
    const bool in_y = iy - 1 >= 0 && iy + 2 <= g.h - 1;
    const bool in_x = ix - 1 >= 0 && ix + 2 <= g.w - 1;
    for (int m = 0; m < 4; ++m) {
        ys[m] = in_y ? iy - 1 + m : (int)clampf((f32)(iy - 1 + m), 0.f, (f32)(g.h - 1));
        xs[m] = in_x ? ix - 1 + m : (int)clampf((f32)(ix - 1 + m), 0.f, (f32)(g.w - 1));
    }
    f32 b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f, wacc = 0.f;
    const f32* base = g.data.data();
    for (int m = 0; m < 4; ++m) {
        const f32* row = base + (size_t)ys[m] * (size_t)g.w * 4u;
        for (int n = 0; n < 4; ++n) {
            const f32* p = row + (size_t)xs[n] * 4u;
            const f32 w = wy[m] * wx[n];
            b0 += std::fabs(p[0]) * w;
            b1 += std::fabs(p[1]) * w;
            b2 += std::fabs(p[2]) * w;
            b3 += std::fabs(p[3]) * w;
            wacc += w;
        }
    }
    if (wacc != 0.f) { out[0] = b0 / wacc; out[1] = b1 / wacc; out[2] = b2 / wacc; out[3] = b3 / wacc; }
    else             { out[0] = b0; out[1] = b1; out[2] = b2; out[3] = b3; }
}

static inline void sample_biquad_abs4(const Image& g, f32 gy, f32 gx, f32 out[4]) {
    if (!(gy >= 0.f && gy < (f32)g.h && gx >= 0.f && gx < (f32)g.w)) {
        for (int c = 0; c < 4; ++c) out[c] = std::numeric_limits<f32>::infinity();
        return;
    }
    // Same bilinear as sample_biquad_abs, all four channels per tap.
    auto bilin4 = [&](f32 y, f32 x, f32 v[4]) {
        y = clampf(y, 0.f, (f32)(g.h - 1)); x = clampf(x, 0.f, (f32)(g.w - 1));
        const int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
        const int y1 = std::min(y0 + 1, g.h - 1), x1 = std::min(x0 + 1, g.w - 1);
        const f32 fy = y - (f32)y0, fx = x - (f32)x0;
        const f32* pa = &g.data[((size_t)y0 * g.w + x0) * 4u];
        const f32* pb = &g.data[((size_t)y0 * g.w + x1) * 4u];
        const f32* pc = &g.data[((size_t)y1 * g.w + x0) * 4u];
        const f32* pd = &g.data[((size_t)y1 * g.w + x1) * 4u];
        for (int c = 0; c < 4; ++c) {
            const f32 a = pa[c], b = pb[c], cc = pc[c], d = pd[c];
            const f32 top = a + (b - a) * fx, bot = cc + (d - cc) * fx;
            v[c] = top + (bot - top) * fy;
        }
    };
    const f32 Py = gy + 0.5f, Px = gx + 0.5f;
    const f32 fy = Py - std::floor(Py), fx = Px - std::floor(Px);
    const f32 cy = fy * fy - fy + 0.5f, cx = fx * fx - fx + 0.5f;
    const f32 y0 = gy - cy, y1 = gy + cy, x0 = gx - cx, x1 = gx + cx;
    f32 t00[4], t10[4], t11[4], t01[4];
    bilin4(y0, x0, t00); bilin4(y1, x0, t10); bilin4(y1, x1, t11); bilin4(y0, x1, t01);
    for (int c = 0; c < 4; ++c) {
        const f32 s = std::fabs(t00[c]) + std::fabs(t10[c]) + std::fabs(t11[c]) + std::fabs(t01[c]);
        out[c] = s * 0.25f;
    }
}

// RCam Rejection samples alt_flow_texture with texture() = BILINEAR interpolation of the
// per-tile flow (x,y) AND the packed min-max motion extent (z). Tile (i,j) represents the
// raw tile CENTRE at (i+0.5)*tile_size, so a raw position maps to tile coordinate
// raw/tile - 0.5; blend the 4 surrounding tiles, edge-clamped (matches GL_LINEAR). Twin of
// the inline form in rob_rcam_mfm (HHSRKernels.metal).
static inline void rcam_tile_bilinear(f32 raw_y, f32 raw_x, int tile_size,
                                      const FlowField& flow, const std::vector<f32>& irr,
                                      f32& fdx, f32& fdy, f32& fz) {
    const int ny = flow.ny, nx = flow.nx;
    const f32 ty = raw_y / (f32)tile_size - 0.5f;
    const f32 tx = raw_x / (f32)tile_size - 0.5f;
    const int y0 = (int)std::floor(ty), x0 = (int)std::floor(tx);
    const f32 wy = ty - (f32)y0, wx = tx - (f32)x0;
    auto cl = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    const int ay = cl(y0, ny - 1), by = cl(y0 + 1, ny - 1);
    const int ax = cl(x0, nx - 1), bx = cl(x0 + 1, nx - 1);
    auto b2 = [&](f32 v00, f32 v01, f32 v10, f32 v11) {
        const f32 top = v00 + (v01 - v00) * wx, bot = v10 + (v11 - v10) * wx;
        return top + (bot - top) * wy;
    };
    fdx = b2(flow.dx(ay, ax), flow.dx(ay, bx), flow.dx(by, ax), flow.dx(by, bx));
    fdy = b2(flow.dy(ay, ax), flow.dy(ay, bx), flow.dy(by, ax), flow.dy(by, bx));
    auto IR = [&](int i, int j) -> f32 {
        const size_t p = (size_t)i * nx + j; return p < irr.size() ? irr[p] : 0.f;
    };
    fz = b2(IR(ay, ax), IR(ay, bx), IR(by, ax), IR(by, bx));
}

// §7 dilation: grade each guide pixel by the 5x5 sum of neighbours' rejection
// (1 - keep), apply (sum - deadzone)/div, store the keep mask. The shader's 2x
// downsample is dropped -- staying at guide resolution is a strictly finer mask
// that plugs into our merge's nearest guide-res read; the contrast math is
// unchanged. Edge-clamped.
Image robustness_rcam_dilate(const Image& R, const Config& cfg) {
    if (R.h <= 0 || R.w <= 0) return R;
    const f32 dz = cfg.rcam_mfm_dilate_deadzone;
    const f32 dv = (cfg.rcam_mfm_dilate_div != 0.f) ? cfg.rcam_mfm_dilate_div : 1.f;
    // 5x5 sum of neighbour rejection (1 - keep) centred at (cy,cx) -> keep weight,
    // via the (sum - deadzone)/div contrast rule. Edge-clamped.
    auto dilate_at = [&](int cy, int cx) -> f32 {
        f32 sum = 0.f;
        for (int i = -2; i <= 2; ++i) {
            const int yy = (int)clampf((f32)(cy + i), 0.f, (f32)(R.h - 1));
            for (int j = -2; j <= 2; ++j) {
                const int xx = (int)clampf((f32)(cx + j), 0.f, (f32)(R.w - 1));
                sum += 1.f - clampf(R.at(yy, xx, 0), 0.f, 1.f);   // rejection
            }
        }
        return clampf(1.f - (sum - dz) / dv, 0.f, 1.f);
    };
    Image out(R.h, R.w, 1);
    if (cfg.rcam_mfm_dilate_2x) {
        // RCam §7: dilate AND 2x-downsample (guide-res -> quarter-Bayer). The centre
        // is EXACT: output pixel o maps to source texel tc*source_size = 2*o+1, and
        // RCam's 25-texel gather footprint is source rows/cols 2*o-1 .. 2*o+3 -- a 5x5
        // centred at 2*o+1, which is exactly what dilate_at(2*oy+1, 2*ox+1) with its
        // +-2 window sums. The coarse mask is then nearest-upsampled back to guide
        // resolution (each decision filling its 2x2 block) so our guide-res merge
        // applies it. This guide-res-replicated read is PROVABLY identical to a
        // direct quarter-res read -- at scale 2, output hr -> coarse index
        // floor(floor((hr+1)/4)/2) == floor((hr+1)/8) by the nested-floor identity,
        // the same index a direct quarter fetch (rob=(lr-1.5)/4) yields -- so there
        // is NO double-rounding seam; reworking the merge to quarter-res changes
        // nothing. The only residual vs RCam is our merge's nearest-sampler half-
        // pixel convention (floor((hr+1)/8)) vs GL UV-nearest (floor((hr+0.5)/8)): a
        // 1-output-pixel shift at block edges, shared by every mask read in our merge
        // (raw/guide/quarter) and unverifiable without RCam's merge source.
        const int dh = std::max(1, R.h / 2), dw = std::max(1, R.w / 2);
        Image coarse(dh, dw, 1);
        parallel_rows(dh, 0, [&](int oy) {
            for (int ox = 0; ox < dw; ++ox)
                coarse.at(oy, ox, 0) = dilate_at(2 * oy + 1, 2 * ox + 1);
        });
        parallel_rows(R.h, 0, [&](int y) {
            for (int x = 0; x < R.w; ++x) {
                const int oy = std::min(y / 2, dh - 1), ox = std::min(x / 2, dw - 1);
                out.at(y, x, 0) = coarse.at(oy, ox, 0);
            }
        });
        return out;
    }
    // Finer: keep the mask at full guide resolution (dropped RCam's downsample).
    // Bands of rows are independent -> parallel (dispatch_apply on Apple, thread pool
    // else). Each band first computes the rejection 1 - clamp(R) of its rows +-2 once,
    // edge-replicated 2 px left/right, into a small buffer (~1 MB) -- instead of every
    // pixel recomputing 25 clamped reads with float->int edge clamps. The 5x5 sum then
    // adds the SAME values in the SAME order (row-major i, j) -> bit-identical to
    // dilate_at.
    const int h = R.h, w = R.w, pw = w + 4;
    constexpr int kBand = 32;
    const int n_bands = (h + kBand - 1) / kBand;
    parallel_rows(n_bands, 0, [&](int bi) {
        const int y0 = bi * kBand, y1 = std::min(h, y0 + kBand);
        const int r0 = y0 - 2, nr = (y1 - y0) + 4;
        std::vector<f32> rej((size_t)nr * pw);
        for (int r = 0; r < nr; ++r) {
            const int yy = std::min(h - 1, std::max(0, r0 + r));
            f32* row = &rej[(size_t)r * pw];
            for (int px = 0; px < pw; ++px) {
                const int xx = std::min(w - 1, std::max(0, px - 2));
                row[px] = 1.f - clampf(R.at(yy, xx, 0), 0.f, 1.f);
            }
        }
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < w; ++x) {
                f32 sum = 0.f;
                for (int i = -2; i <= 2; ++i) {
                    const f32* row = &rej[(size_t)(y + i - r0) * pw + x + 2];
                    for (int j = -2; j <= 2; ++j) sum += row[j];
                }
                out.at(y, x, 0) = clampf(1.f - (sum - dz) / dv, 0.f, 1.f);
            }
    });
    return out;
}

// Paper Alg. 6 ComputeLocalMin: the HARD minimum keep weight over a 5x5 window
// (R_hat = min_{j in N5} R(j)), edge-clamped. Used by the raw-res rcam path
// (rcam_mfm_raw_res) as the §7 refinement -- the paper's literal morphological min,
// in place of RCam's soft reject-grow (robustness_rcam_dilate), now that R is computed
// per raw pixel. Exported so the Metal rcam driver can apply it to the GPU-computed R.
// Generalised hard local-minimum over an n x n window (R_hat(p) = min over the
// n-neighbourhood). Separable: a horizontal n-min then a vertical n-min, which
// equals the 2D box min exactly but costs O(n) per pixel instead of O(n^2), so
// large windows (e.g. 20x20) stay fast. The window spans exactly n samples per
// axis, centred: offsets [-(n-1)/2 .. n/2] (so n=5 -> [-2..2], matching the old
// 5x5; n=6 -> [-2..3]; n=20 -> [-9..10]). Edge-clamped.
Image robustness_rcam_min_window(const Image& R, int n) {
    if (R.h <= 0 || R.w <= 0) return R;
    if (n < 1) n = 1;
    const int lo = -((n - 1) / 2), hi = n / 2;
    const int h = R.h, w = R.w;
    Image tmp(h, w, 1);
    // horizontal n-min (rows are independent -> parallel; dispatch_apply on Apple)
    parallel_rows(h, 0, [&](int y) {
        const f32* rin = &R.data[(size_t)y * w];
        f32* rout = &tmp.data[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            f32 mn = std::numeric_limits<f32>::infinity();
            for (int dx = lo; dx <= hi; ++dx) {
                int xx = x + dx; xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                mn = std::min(mn, rin[xx]);
            }
            rout[x] = mn;
        }
    });
    // vertical n-min (rows independent)
    Image out(h, w, 1);
    parallel_rows(h, 0, [&](int y) {
        f32* rout = &out.data[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            f32 mn = std::numeric_limits<f32>::infinity();
            for (int dy = lo; dy <= hi; ++dy) {
                int yy = y + dy; yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                mn = std::min(mn, tmp.data[(size_t)yy * w + x]);
            }
            rout[x] = mn;
        }
    });
    return out;
}

// Back-compat wrapper: the paper's literal 5x5 ComputeLocalMin.
Image robustness_rcam_min_5x5(const Image& R) { return robustness_rcam_min_window(R, 5); }

// n x n hard local-minimum directly on an 8-bit Mask8 (separable, parallel). Because
// quantisation (round, monotonic) commutes with min, min-on-uint8 == quantise(min on
// fp32), so this is bit-identical to robustness_rcam_min_window on the fp32 mask then
// quantised -- but never allocates a 48MP fp32 buffer. Used by the merge-res path.
Mask8 robustness_rcam_min_window_u8(const Mask8& in, int n) {
    if (in.empty()) return in;
    if (n < 1) n = 1;
    const int lo = -((n - 1) / 2), hi = n / 2;
    const int h = in.h, w = in.w;
    std::vector<uint8_t> tmp((size_t)h * w);
    parallel_rows(h, 0, [&](int y) {
        const uint8_t* rin = &in.data[(size_t)y * w];
        uint8_t* rout = &tmp[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            uint8_t mn = 255;
            for (int dx = lo; dx <= hi; ++dx) {
                int xx = x + dx; xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                if (rin[xx] < mn) mn = rin[xx];
            }
            rout[x] = mn;
        }
    });
    Mask8 out; out.h = h; out.w = w; out.data.resize((size_t)h * w);
    parallel_rows(h, 0, [&](int y) {
        uint8_t* rout = &out.data[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            uint8_t mn = 255;
            for (int dy = lo; dy <= hi; ++dy) {
                int yy = y + dy; yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                uint8_t v = tmp[(size_t)yy * w + x];
                if (v < mn) mn = v;
            }
            rout[x] = mn;
        }
    });
    return out;
}

// Quantise a single-channel keep mask (R in [0,1]) to 8-bit (round-half-up). Lets
// the rcam merge-output-res mask be cached at 1 byte/pixel instead of 4. Parallel.
Mask8 quantize_mask_u8(const Image& R) {
    Mask8 m;
    if (R.h <= 0 || R.w <= 0) return m;
    m.h = R.h; m.w = R.w; m.data.resize((size_t)R.h * R.w);
    const int w = R.w;
    parallel_rows(R.h, 0, [&](int y) {
        const f32* rin = &R.data[(size_t)y * w];
        uint8_t* rout = &m.data[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            f32 v = rin[x]; v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
            rout[x] = (uint8_t)(v * 255.f + 0.5f);
        }
    });
    return m;
}

// §4.1 per-component 3x3 median of the per-tile flow vectors (edge-clamped), in
// place. Cleans isolated outlier vectors before robustness AND merge read the
// field. Leaves affine/dense/global_h untouched (off in the rcam-faithful config).
void median3x3_tile_flow(FlowField& flow) {
    const int ny = flow.ny, nx = flow.nx;
    if (ny <= 0 || nx <= 0 || flow.flow.empty()) return;
    std::vector<f32> out(flow.flow.size());
    auto cl = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
    auto med9 = [](f32 v[9]) -> f32 { std::nth_element(v, v + 4, v + 9); return v[4]; };
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            f32 vx[9], vy[9]; int k = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int qy = cl(ty + dy, ny), qx = cl(tx + dx, nx);
                    vx[k] = flow.dx(qy, qx);
                    vy[k] = flow.dy(qy, qx);
                    ++k;
                }
            const size_t base = ((size_t)ty * nx + tx) * 2;
            out[base + 0] = med9(vx);
            out[base + 1] = med9(vy);
        }
    flow.flow = std::move(out);
}

// Structure match (Config::rcam_structure_match): per reference half-res pixel, compare
// the reference structure tensor with the comparison frame's at the flow-warped position
// (the same tile vector the RCam operator uses: nearest, or bilinear under
// rcam_mfm_flow_bilinear), and multiply the finished RCam mask by
//   S = exp(-0.5 ((D_strength / tau_s)^2 + (D_angle / tau_a)^2)).
// Each tensor first has its noise part (nv I) removed from the eigenvalues, so
// strength = l1 + l2 and coherence = (l1 - l2) / (l1 + l2) describe signal only:
//   D_strength = |ln((s_r + n) / (s_c + n))|, n = the noise trace (flat vs flat = 0)
//   D_angle    = sqrt(coh_r coh_c) |sin(theta_r - theta_c)|  (only edge-like vs edge-like)
// and pixels where neither side exceeds noise_k x the noise trace keep S = 1. S is
// spread by a local min, then mapped onto R's grid (guide-, raw- or merge-res; nearest
// half-res pixel) or onto the 8-bit merge-res mask.
// The reference tensor, once per burst: resident on the GPU (only the header kept on
// the host) when the RCam GPU path is on, else on the host.
static void rcam_structure_ref(RefStats& st, const Image& ref_raw, const Config& cfg) {
#ifdef __APPLE__
    if (cfg.rcam_mfm_gpu) {
        const uint64_t gen = structure_ref_tensor_metal(ref_raw, cfg, cfg.rcam_structure_sigma);
        if (gen != 0) {
            st.rcam_struct = Image();
            st.rcam_struct.h = ref_raw.h / 2;
            st.rcam_struct.w = ref_raw.w / 2;
            st.rcam_struct.c = 4;
            st.rcam_struct_gpu_gen = gen;
            return;
        }
    }
#endif
    st.rcam_struct = structure_tensor_half(ref_raw, cfg, cfg.rcam_structure_sigma);
    st.rcam_struct_gpu_gen = 0;
}

static void rcam_structure_match_apply(Image* R, Mask8* m8, const Image& comp_raw,
                                       const RefStats& rs, const FlowField& flow,
                                       int tile_size, const Config& cfg) {
    const Image& Jr = rs.rcam_struct;
    if (Jr.h <= 0 || Jr.w <= 0 || Jr.c != 4 || tile_size <= 0 || flow.ny <= 0 || flow.nx <= 0) return;
    const int gh = Jr.h, gw = Jr.w;
    const int nt = cfg.num_threads;
    std::vector<f32> S;
    bool have_s = false;
#ifdef __APPLE__
    // GPU: comparison tensor + match + local min in one command buffer against the
    // resident reference tensor (sm_* kernels).
    if (rs.rcam_struct_gpu_gen != 0) {
        int sh = 0, sw = 0;
        have_s = structure_match_metal(comp_raw, rs.rcam_struct_gpu_gen, flow, tile_size, cfg, S, sh, sw) &&
                 sh == gh && sw == gw && S.size() == (size_t)gh * gw;
        if (!have_s) return;   // reference only on the GPU: nothing to fall back to
    }
#endif
    if (!have_s) {
    if (Jr.data.size() != (size_t)gh * gw * 4) return;
    Image Jc = structure_tensor_half(comp_raw, cfg, cfg.rcam_structure_sigma);
    if (Jc.h != Jr.h || Jc.w != Jr.w || Jc.c != 4) return;
    const f32 kts = 1.f / std::max(1e-3f, cfg.rcam_structure_tau_strength);
    const f32 kta = 1.f / std::max(1e-3f, cfg.rcam_structure_tau_angle);
    const f32 ksig = std::max(0.f, cfg.rcam_structure_noise_k);
    const bool bil = cfg.rcam_flow_bilinear_active();
    const std::vector<f32> no_irr;
    // Noise-subtracted eigen-description of one tensor.
    struct Desc { f32 s, coh, ux, uy; };
    auto describe = [](f32 a, f32 b, f32 d, f32 nv) {
        const f32 rt = std::sqrt(0.25f * (a - d) * (a - d) + b * b);
        const f32 l1 = std::max(0.f, 0.5f * (a + d) + rt - nv);
        const f32 l2 = std::max(0.f, 0.5f * (a + d) - rt - nv);
        Desc o;
        o.s = l1 + l2;
        o.coh = (o.s > 1e-30f) ? (l1 - l2) / o.s : 0.f;
        // doubled-angle unit vector of the dominant gradient direction
        if (rt > 1e-30f) { o.ux = 0.5f * (a - d) / rt; o.uy = b / rt; }
        else { o.ux = 1.f; o.uy = 0.f; }
        return o;
    };
    S.assign((size_t)gh * gw, 1.f);
    parallel_rows(gh, nt, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            const f32 ry = 2.f * (f32)y + 0.5f, rx = 2.f * (f32)x + 0.5f;
            f32 fdx, fdy;
            if (bil) {
                f32 fz;
                rcam_tile_bilinear(ry, rx, tile_size, flow, no_irr, fdx, fdy, fz);
            } else {
                const int ty = std::min(flow.ny - 1, std::max(0, (int)(ry / (f32)tile_size)));
                const int tx = std::min(flow.nx - 1, std::max(0, (int)(rx / (f32)tile_size)));
                fdx = flow.dx(ty, tx);
                fdy = flow.dy(ty, tx);
            }
            const f32 sy = (f32)y + 0.5f * fdy, sx = (f32)x + 0.5f * fdx;
            if (!(sy >= 0.f && sy <= (f32)(gh - 1) && sx >= 0.f && sx <= (f32)(gw - 1))) continue;
            const int y0 = std::min(gh - 2, (int)sy), x0 = std::min(gw - 2, (int)sx);
            const f32 wy = sy - (f32)y0, wx = sx - (f32)x0;
            f32 c[4];
            for (int ch = 0; ch < 4; ++ch) {
                const f32 top = Jc.at(y0, x0, ch) + (Jc.at(y0, x0 + 1, ch) - Jc.at(y0, x0, ch)) * wx;
                const f32 bot = Jc.at(y0 + 1, x0, ch) + (Jc.at(y0 + 1, x0 + 1, ch) - Jc.at(y0 + 1, x0, ch)) * wx;
                c[ch] = top + (bot - top) * wy;
            }
            const f32 nvr = Jr.at(y, x, 3), nvc = c[3];
            const Desc r = describe(Jr.at(y, x, 0), Jr.at(y, x, 1), Jr.at(y, x, 2), nvr);
            const Desc m = describe(c[0], c[1], c[2], nvc);
            const f32 noise_tr = nvr + nvc;   // mean noise trace (2 axes x mean nv)
            if (!(std::max(r.s, m.s) > ksig * noise_tr)) continue;
            const f32 ds = std::fabs(std::log((r.s + noise_tr) / (m.s + noise_tr)));
            const f32 cos2 = std::min(1.f, std::max(-1.f, r.ux * m.ux + r.uy * m.uy));
            const f32 da = std::sqrt(r.coh * m.coh) * std::sqrt(std::max(0.f, 0.5f * (1.f - cos2)));
            const f32 e = ds * kts, f = da * kta;
            S[(size_t)y * gw + x] = std::exp(-0.5f * (e * e + f * f));
        }
    });
    // Spread like the mask's own dilation: separable local min.
    const int mr = std::max(0, cfg.rcam_structure_min_window / 2);
    if (mr > 0) {
        std::vector<f32> T(S.size());
        parallel_rows(gh, nt, [&](int y) {
            for (int x = 0; x < gw; ++x) {
                f32 v = 1.f;
                for (int j = -mr; j <= mr; ++j) v = std::min(v, S[(size_t)y * gw + std::min(gw - 1, std::max(0, x + j))]);
                T[(size_t)y * gw + x] = v;
            }
        });
        parallel_rows(gh, nt, [&](int y) {
            for (int x = 0; x < gw; ++x) {
                f32 v = 1.f;
                for (int i = -mr; i <= mr; ++i) v = std::min(v, T[(size_t)std::min(gh - 1, std::max(0, y + i)) * gw + x]);
                S[(size_t)y * gw + x] = v;
            }
        });
    }
    }   // CPU path
    auto s_at = [&](int Y, int X, int H, int W) {
        const int hy = std::min(gh - 1, (int)(((int64_t)Y * gh) / H));
        const int hx = std::min(gw - 1, (int)(((int64_t)X * gw) / W));
        return S[(size_t)hy * gw + hx];
    };
    if (R && R->h > 0 && R->w > 0 && R->data.size() == (size_t)R->h * R->w * R->c) {
        Image& M = *R;
        parallel_rows(M.h, nt, [&](int Y) {
            for (int X = 0; X < M.w; ++X) {
                const f32 s = s_at(Y, X, M.h, M.w);
                for (int ch = 0; ch < M.c; ++ch) M.at(Y, X, ch) *= s;
            }
        });
    }
    if (m8 && !m8->empty()) {
        Mask8& M = *m8;
        parallel_rows(M.h, nt, [&](int Y) {
            for (int X = 0; X < M.w; ++X) {
                uint8_t& v = M.data[(size_t)Y * M.w + X];
                v = (uint8_t)std::min(255.f, (f32)v * s_at(Y, X, M.h, M.w) + 0.5f);
            }
        });
    }
}

// HF-artifact rejection (Config::hf_artifact_removal_enabled) on the RCam path.
// The RCam operator returns before the Eq.5-9 paths that hold this rule, so the
// toggle used to do nothing with RCam on. Same rule as those paths: force the
// weight to 0 where the reference is almost entirely high-frequency texture
// (hf_loss > hf_variance_loss_threshold, guide grid) AND the tile's flow is
// irregular (compute_s's r_Mt test), spread by Eq. 9's 5x5 guide min exactly as on
// the Wronski path. Applied to whichever grid the mask is on
// (guide, raw, or the 8-bit merge-res mask) by nearest mapping.
static void rcam_hf_reject_apply(Image* R, Mask8* m8, const RefStats& rs, const FlowField& flow,
                                 int tile_size, const Config& cfg) {
    const Image& L = rs.hf_loss;
    // Settings makes the HF rule and the MFM Unblocker exclusive, but a preset saved
    // by an older build can carry both: then both apply rather than the HF rule being
    // silently dropped.
    if (!cfg.hf_artifact_removal_enabled || L.h <= 0 || L.w <= 0 ||
        L.data.size() != (size_t)L.h * L.w || tile_size <= 0 || flow.ny <= 0 || flow.nx <= 0)
        return;
    std::vector<uint32_t> irr;
    compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2, &irr);
    if (irr.size() != (size_t)flow.ny * flow.nx) return;
    const int gh = L.h, gw = L.w, nt = cfg.num_threads;
    std::vector<uint8_t> rej((size_t)gh * gw, 0);
    // Rows are independent (each writes its own row and its own "any" flag).
    std::vector<uint8_t> row_any((size_t)gh, 0);
    parallel_rows(gh, nt, [&](int y) {
        const int ty = std::min(flow.ny - 1, std::max(0, (int)((2.f * y + 0.5f) / (f32)tile_size)));
        for (int x = 0; x < gw; ++x) {
            const int tx = std::min(flow.nx - 1, std::max(0, (int)((2.f * x + 0.5f) / (f32)tile_size)));
            if (irr[(size_t)ty * flow.nx + tx] != 0u && L.at(y, x) > cfg.hf_variance_loss_threshold) {
                rej[(size_t)y * gw + x] = 1;
                row_any[(size_t)y] = 1;
            }
        }
    });
    bool any = false;
    for (uint8_t v : row_any) if (v) { any = true; break; }
    if (!any) return;
    // Spread like the Wronski path does: there the HF zero is written BEFORE Eq. 9
    // (2x2 min-reduce to the guide lattice, then a 5x5 min), so every flagged guide
    // pixel rejects its whole 5x5 guide neighbourhood (~10x10 raw px). Here the RCam
    // mask is already dilated, so apply that same 5x5 (radius-2) spread to the
    // reject map itself -- otherwise only the speckled flagged pixels are zeroed.
    {
        const int rr = 2;
        std::vector<uint8_t> t(rej.size(), 0);
        parallel_rows(gh, nt, [&](int y) {
            for (int x = 0; x < gw; ++x) {
                uint8_t v = 0;
                for (int j = -rr; j <= rr && !v; ++j)
                    v = rej[(size_t)y * gw + std::min(gw - 1, std::max(0, x + j))];
                t[(size_t)y * gw + x] = v;
            }
        });
        parallel_rows(gh, nt, [&](int y) {
            for (int x = 0; x < gw; ++x) {
                uint8_t v = 0;
                for (int i = -rr; i <= rr && !v; ++i)
                    v = t[(size_t)std::min(gh - 1, std::max(0, y + i)) * gw + x];
                rej[(size_t)y * gw + x] = v;
            }
        });
    }
    // Nearest guide pixel of each mask row / column, computed once (the same integer
    // expressions the per-pixel lookup used).
    auto map_axis = [](int n_out, int n_in) {
        std::vector<int> m((size_t)std::max(0, n_out));
        for (int k = 0; k < n_out; ++k)
            m[(size_t)k] = std::min(n_in - 1, (int)(((int64_t)k * n_in) / n_out));
        return m;
    };
    if (R && R->h > 0 && R->w > 0 && R->data.size() == (size_t)R->h * R->w * R->c) {
        Image& M = *R;
        const std::vector<int> my = map_axis(M.h, gh), mx = map_axis(M.w, gw);
        parallel_rows(M.h, nt, [&](int Y) {
            const uint8_t* rrow = &rej[(size_t)my[(size_t)Y] * gw];
            for (int X = 0; X < M.w; ++X)
                if (rrow[mx[(size_t)X]])
                    for (int ch = 0; ch < M.c; ++ch) M.at(Y, X, ch) = 0.f;
        });
    }
    if (m8 && !m8->empty()) {
        Mask8& M = *m8;
        const std::vector<int> my = map_axis(M.h, gh), mx = map_axis(M.w, gw);
        parallel_rows(M.h, nt, [&](int Y) {
            const uint8_t* rrow = &rej[(size_t)my[(size_t)Y] * gw];
            for (int X = 0; X < M.w; ++X)
                if (rrow[mx[(size_t)X]]) M.data[(size_t)Y * M.w + X] = 0;
        });
    }
}

RefStats init_robustness(const Image& ref_raw, const Config& cfg) {
    if (!cfg.robustness_enabled) return RefStats();
    // RCam robustness toggle: RCam 6.3.017 MFM's exact robustness (core/rob63s) instead of every other mask path.
    // If it cannot run (not a Bayer frame, missing ALU tables, ...) the pipeline fails the burst with the reason.
    if (cfg.robustness_rcam_enabled) {
        RefStats st;
        const Image* src = &ref_raw;
        Image host;
#ifdef __APPLE__
        const bool have_dn = ref_raw.dn && ref_raw.dn->size() == (size_t)ref_raw.h * (size_t)ref_raw.w;
        if (!have_dn && ref_raw.data.size() < (size_t)ref_raw.h * (size_t)ref_raw.w && metal_fetch_host_raw(host)) {
            host.exposure = ref_raw.exposure;
            host.shutter_s = ref_raw.shutter_s;
            host.iso = ref_raw.iso;
            host.raw_gain = ref_raw.raw_gain;
            src = &host;
        }
#endif
        std::string why;
        st.rob63s = rob63s::init_shot(*src, cfg, &why);
        if (!st.rob63s) std::fprintf(stderr, "[rob63s] RCam 6.3 robustness unavailable: %s\n", why.c_str());
        // No fallback to another operator: without st.rob63s the pipeline fails the burst with rob63s::last_error().
        return st;
    }
#ifdef __APPLE__
    // Metal GPU only — same math as the CPU path below (golden reference).
    RefStats gpu = init_robustness_metal(ref_raw, cfg);
    if (gpu.means.h > 0 && gpu.means.w > 0) {
        // RCam MFM (§2): the reference's 4-channel sqrt guide, pre-filtered
        // (§2.10), built once per burst on the host. The CPU operator reads it on
        // device; the opt-in Metal twin uploads it. Other paths leave it empty.
        // If the reference raw is a header-only shell (decoded into the GPU slot),
        // pull it back from the resident buffer first (same as the comp path).
        if (cfg.robustness_rcam_enabled) {
            // The reference guide on the GPU when the comparison guides are built there
            // (same kernels, so reference and comparison guides come from the same code);
            // the host build is the fallback.
            const bool gpu_guide = cfg.rcam_mfm_gpu && cfg.rcam_mfm_gpu_guide;
            auto ref_guide = [&](const Image& src) {
                Image g = gpu_guide ? compute_rcam_guide_metal(src, cfg) : Image();
                return (g.h > 0 && g.w > 0) ? g : compute_rcam_guide(src, cfg, /*prefilter_ref=*/true);
            };
            if (ref_raw.data.size() >= (size_t)ref_raw.h * (size_t)ref_raw.w) {
                gpu.rcam_guide = ref_guide(ref_raw);
                if (cfg.rcam_structure_match) rcam_structure_ref(gpu, ref_raw, cfg);
            } else {
                Image ref_host;
                if (metal_fetch_host_raw(ref_host) &&
                    ref_host.h == ref_raw.h && ref_host.w == ref_raw.w) {
                    gpu.rcam_guide = ref_guide(ref_host);
                    if (cfg.rcam_structure_match) rcam_structure_ref(gpu, ref_host, cfg);
                }
            }
            // HF-artifact rejection on the RCam path is applied on the host
            // (rcam_hf_reject_apply), so bring the GPU-resident map across once.
            if (cfg.hf_artifact_removal_enabled) metal_fetch_ref_hf_loss(gpu.hf_loss);
        }
        return gpu;
    }
    return RefStats();
#else
    RefStats st;
    Image guide = compute_guide(ref_raw, cfg);
    if (guide.h <= 0 || guide.w <= 0) return RefStats();
    Image means, vars;
    // Unchanged: the 3x3 window is the same, it is simply being run on a
    // full-resolution one-channel plane instead of a half-resolution
    // three-channel one. The support therefore stays ~5x5 raw pixels; what
    // changes is that every raw pixel gets its own centred estimate instead of
    // sharing one with the other three in its quad.
    local_stats_3x3(guide, means, vars);
    // 460-main keeps robustness local statistics on the guide grid
    // (H/2 x W/2 x RGB for Bayer), not upsampled back to raw resolution.
    st.means = std::move(means);
    st.stds  = std::move(vars);
    if (cfg.hf_artifact_removal_enabled) {
        // High-frequency variance-loss map on the reference guide: how much of
        // each pixel's local variance a 5x5 low-pass destroys, noise-corrected.
        // Read later (with motion_irregular) to reject repetitive HF texture the
        // block matcher cannot track. Guide resolution, same grid as st.means.
        Image lp_guide = local_lowpass_gaussian5x5(guide);
        Image lp_means, lp_vars;
        local_stats_3x3(lp_guide, lp_means, lp_vars);
        st.hf_loss = high_frequency_loss_map_adaptive(st.means, st.stds, lp_vars, cfg);
    }
    // The raw-res Dodgson upscale is for the standard path only. The RCam MFM
    // path computes at guide resolution and never reads means_hires/stds_hires,
    // so skip the big raw-res buffers entirely when rcam is enabled.
    if (cfg.robustness_raw_resolution_active() && !cfg.robustness_rcam_enabled) {
        // is_ref=true: no flow warp, just the Dodgson upscale (Algorithm 6
        // never warps the reference's own stats -- only Gn's). Once per
        // burst here, not once per comparison frame.
        st.means_hires = upscale_warp_stats(st.means, /*is_ref=*/true, nullptr,
                                            0, cfg.num_threads, false,
                                            /*use_affine=*/false,
                                            cfg.robustness_bicubic_guide,
                                            /*catmull=*/false);
        st.stds_hires = upscale_warp_stats(st.stds, /*is_ref=*/true, nullptr,
                                           0, cfg.num_threads, false,
                                           /*use_affine=*/false,
                                           cfg.robustness_bicubic_guide,
                                           /*catmull=*/false);
    }
    // RCam MFM (§2): the reference's 4-channel sqrt guide, pre-filtered (§2.10),
    // built once per burst. Read by the operator (CPU) / uploaded by the Metal
    // twin. Other paths leave it empty.
    if (cfg.robustness_rcam_enabled) {
        st.rcam_guide = compute_rcam_guide(ref_raw, cfg, /*prefilter_ref=*/true);
        if (cfg.rcam_structure_match) rcam_structure_ref(st, ref_raw, cfg);
    }
    return st;
#endif
}

// Algorithm 6, read literally: d^2/sigma^2/R computed at RAW resolution,
// reached by Dodgson-quadratic upscaling the guide-resolution local stats
// (warping the comparison frame's stats by the flow in the process) rather
// than computing everything directly at guide resolution the way
// compute_robustness below does. See Config::robustness_raw_resolution_
// enabled for why this exists and why it's decimate-only; RefStats::
// means_hires/stds_hires for the reference side (upscaled once per burst in
// init_robustness, not once per comparison frame).
//
// hf_artifact_removal_enabled's noise floor still reads ref_stats.hf_loss,
// which is guide-resolution (its own Dodgson upscale would be a further
// feature, not built here) -- mapped down from the raw pixel to its parent
// guide pixel for that one lookup. Not the common case this toggle is meant
// for; it stays correct, just at its existing granularity rather than the new one.
// Per-tile flow irregularity for the RCam-form robustness boost: the length of
// the min-max extent of the tile flow vectors over the 3x3 tile neighbourhood,
// in raw pixels. Large where neighbouring tiles disagree -- rotation, parallax,
// moving-object seams, block-match blunders -- which is where a one-vector-per-
// tile fetch is most likely wrong. (Measured to catch the gross/irregular ghosts,
// not the subtle sub-pixel band; see Config::robustness_rcam_enabled.)
std::vector<f32> rcam_unblocker_map(const Image& comp_raw, const FlowField& flow, int tile_size,
                                    const Config& cfg) {
    const int ny = flow.ny, nx = flow.nx;
    std::vector<f32> out((size_t)std::max(0, ny) * std::max(0, nx), 0.f);
    const int H = comp_raw.h, W = comp_raw.w;
    if (ny <= 0 || nx <= 0 || H < 4 || W < 4 || comp_raw.c != 1 ||
        comp_raw.data.size() < (size_t)H * W || tile_size <= 0)
        return out;
    // Dense half-res green plane: mean of the quad's two green sites.
    int gs[2][2], ng = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            if (cfg.cfa.p[i][j] == 1 && ng < 2) { gs[ng][0] = i; gs[ng][1] = j; ++ng; }
    if (ng < 2) return out;
    const int gh = H / 2, gw = W / 2, nt = cfg.num_threads;
    std::vector<f32> g((size_t)gh * gw), t((size_t)gh * gw), ga((size_t)gh * gw);
    parallel_rows(gh, nt, [&](int y) {
        for (int x = 0; x < gw; ++x)
            g[(size_t)y * gw + x] = 0.5f * (comp_raw.at(2 * y + gs[0][0], 2 * x + gs[0][1]) +
                                            comp_raw.at(2 * y + gs[1][0], 2 * x + gs[1][1]));
    });
    // 3x3 box average (edge-padded, separable): the kernel's urhadd/uhadd low-pass plane.
    parallel_rows(gh, nt, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            float s = 0.f;
            for (int j = -1; j <= 1; ++j) s += g[(size_t)y * gw + std::min(gw - 1, std::max(0, x + j))];
            t[(size_t)y * gw + x] = s * (1.f / 3.f);
        }
    });
    parallel_rows(gh, nt, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            float s = 0.f;
            for (int i = -1; i <= 1; ++i) s += t[(size_t)std::min(gh - 1, std::max(0, y + i)) * gw + x];
            ga[(size_t)y * gw + x] = s * (1.f / 3.f);
        }
    });
    const float alpha = std::max(0.f, cfg.alpha_dng[1]), beta = std::max(0.f, cfg.beta_dng[1]);
    const float kDen = 128.f / 9.f, scale = cfg.rcam_unblocker_scale, offset = cfg.rcam_unblocker_offset;
    const float tile_g = 0.5f * (float)tile_size;
    const int half = 4;                                   // 8x8 green window (= one 16x16 Bayer tile)
    parallel_rows(ny, nt, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            // Tile centre in green px, displaced by the tile's flow (the comparison frame's
            // content for this reference tile).
            const int cy = (int)std::lround(((float)ty + 0.5f) * tile_g + 0.5f * flow.dy(ty, tx));
            const int cx = (int)std::lround(((float)tx + 0.5f) * tile_g + 0.5f * flow.dx(ty, tx));
            const int y0 = std::max(0, cy - half), y1 = std::min(gh, cy + half);
            const int x0 = std::max(0, cx - half), x1 = std::min(gw, cx + half);
            if (y1 <= y0 || x1 <= x0) continue;
            double si = 0, si2 = 0, so = 0, so2 = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const double a = g[(size_t)y * gw + x], b = ga[(size_t)y * gw + x];
                    si += a; si2 += a * a; so += b; so2 += b * b;
                }
            const double n = (double)(y1 - y0) * (x1 - x0);
            const double mi = si / n, mo = so / n;
            const double v_inner = std::max(0.0, si2 / n - mi * mi);
            const double v_outer = std::max(0.0, so2 / n - mo * mo);
            const double signal = std::max(mi, 0.0);           // black already subtracted
            const double noise_var = beta + alpha * signal;
            const double num = std::max(v_outer - 4.0 * noise_var, 0.0);
            const double den = v_inner * kDen;
            float ub = 0.f;
            if (num > 0.0 && den > 0.0)
                ub = std::min(1.f, std::max(0.f, scale * ((float)std::sqrt(num / den) - offset)));
            out[(size_t)ty * nx + tx] = ub;
        }
    });
    return out;
}

std::vector<f32> compute_flow_irregularity(const FlowField& flow) {
    const int ny = flow.ny, nx = flow.nx;
    std::vector<f32> irr((size_t)std::max(0, ny) * std::max(0, nx), 0.f);
    if (ny <= 0 || nx <= 0 || flow.flow.empty()) return irr;
    auto cl = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            f32 mnx = 1e30f, mxx = -1e30f, mny = 1e30f, mxy = -1e30f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int qy = cl(ty + dy, ny), qx = cl(tx + dx, nx);
                    const f32 vx = flow.dx(qy, qx), vy = flow.dy(qy, qx);
                    mnx = std::min(mnx, vx); mxx = std::max(mxx, vx);
                    mny = std::min(mny, vy); mxy = std::max(mxy, vy);
                }
            const f32 rx = mxx - mnx, ry = mxy - mny;
            irr[(size_t)ty * nx + tx] = std::sqrt(rx * rx + ry * ry);
        }
    return irr;
}

// EXACT MFM ComputeFrameWeight -> frame weight (linear guide space), shared by
// both RCam CPU branches (raw-res and guide-res) so the operator lives in one
// place. Inputs are per-channel guide means (ref/comp), per-channel measured
// variances (ref/comp), and the per-channel single-frame noise variance at the
// reference luma (already green-halved by guide_noise_var). Matches the real
// shader (see Config::robustness_rcam_enabled): d2 unscaled; noise = 2*k*nv (the
// summed two-frame noise, Var(X-Y)=Var X+Var Y); the measured term is ONE scalar
// pv = 2*k*min(mean ref var, mean comp var) broadcast over channels (RCam's single
// .w, doubled); per-channel num/den averaged; boost passed in by the caller
// (needs the tile flow irregularity). k = rcam_filter_var_scale. NO Wiener shrink.
// Twin of the inline operator in rob_make_mask / rob_make_mask_raw (HHSRKernels.metal).
static inline f32 rcam_frame_weight(const f32* ref_mean, const f32* comp_mean,
                                    const f32* ref_var, const f32* comp_var,
                                    const f32* noise_var, int nch, f32 k,
                                    f32 mult, f32 thresh, f32 boost) {
    const f32 inv_nch = 1.f / (f32)(nch > 0 ? nch : 1);
    f32 rvs = 0.f, cvs = 0.f;
    for (int ch = 0; ch < nch; ++ch) { rvs += ref_var[ch]; cvs += comp_var[ch]; }
    rvs *= inv_nch; cvs *= inv_nch;
    const f32 pv = 2.f * k * std::min(rvs, cvs);             // scalar measured variance
    f32 acc = 0.f;
    for (int ch = 0; ch < nch; ++ch) {
        const f32 delta = comp_mean[ch] - ref_mean[ch];
        const f32 d2 = delta * delta;
        const f32 noise = 2.f * k * noise_var[ch];           // ref+cur noise ~ 2*nv
        const f32 num = std::max(0.f, d2 - noise);
        const f32 den = std::max(pv, noise) + 1e-20f;
        acc += num / den;
    }
    const f32 distance = mult * (acc * inv_nch) * boost;
    f32 arg = thresh - distance;
    if (arg > 0.f) arg = 0.f;
    f32 w = std::exp2(arg);
    if (!std::isfinite(w)) w = 0.f;
    return clampf(w, 0.f, 1.f);
}

// §5 the ComputeFrameWeight operator, at guide resolution, in sqrt space. Per
// guide pixel: fetch the pre-filtered reference colour, bicubic-abs sample the
// flow-warped comparison colour+variance, subtract noise, normalise by the
// measured variance, apply the motion-aware boost, map to a keep weight. The
// comparison is warped INSIDE the pass (§5.1/5.4), so the merge reads the dilated
// mask unwarped at the reference-frame position (matching §8). Returns a guide-
// resolution keep mask, dilated per §7. Empty if the reference guide was not
// built (robustness toggled on mid-burst) so the caller can fall through. Twin
// of the inline operator in rob_rcam_mfm (HHSRKernels.metal).
Image compute_robustness_rcam_mfm(const Image& comp_raw, const RefStats& ref_stats,
                                           const FlowField& flow, int tile_size,
                                           const Config& cfg, Image* s_select_out,
                                           Mask8* out8) {
    const Image& refg = ref_stats.rcam_guide;
    if (refg.h <= 0 || refg.w <= 0 || refg.c < 4 || tile_size <= 0) return Image();
    // rcam_mfm_raw_res (paper Alg. 6): instead of computing R on the ~3MP guide, the
    // guide statistics are Dodgson x2 upscaled + flow-warped to the INPUT-FRAME (raw)
    // resolution and R + the 5x5 are computed THERE (one weight per raw pixel, 4x the
    // guide detail; the merge reads it via its existing raw-res path). compg is then
    // PREFILTERED to match refg -- the paper's ComputeGuideImage is identical for G1/Gn;
    // without it the sharp Dodgson sampling + the 5x5 amplify the (ref-prefiltered vs
    // comp-raw) residual and reject aligned content (identical frames must stay R=1).
    // Off (default): the original guide-res operator (raw comp, bicubic sampling).
    // merge_res wins over raw_res when both are set (mutually exclusive -- they drive
    // different target grids). Both run the SAME operator in guide space; only the
    // target resolution (and hence the Dodgson upscale factor) differs.
    const bool merge_res = cfg.rcam_mfm_merge_res;
    const bool raw_res = cfg.rcam_mfm_raw_res && !merge_res;
    const bool resample = raw_res || merge_res;   // upsample both guides to the target grid
    // RCam's two BaseFrameRefColor/Rejection sampler variants, on EVERY path (guide-res
    // AND raw/merge-res): off = SampleBicubicAbsolute (#else, cubic B-spline) + the bicubic
    // kFilterVarianceScale pair; on = SampleBiquadraticAbsolute (#ifdef REJECTION_ONLY,
    // sharper Dodgson) + the biquadratic pair. The resample paths sample at the upsampled
    // (Dodgson-mapped) coordinates, still with the shader-exact kernel.
    const bool rej_only = cfg.rcam_mfm_rejection_only;
    const f32 k_rgb_eff   = rej_only ? cfg.rcam_mfm_k_rgb_biquad   : cfg.rcam_mfm_k_rgb;
    const f32 k_green_eff = rej_only ? cfg.rcam_mfm_k_green_biquad : cfg.rcam_mfm_k_green;
    // Prefilter BOTH guides identically (RCam builds every frame's guide the same way
    // via ComputeGuideImage -- no asymmetric blur). The reference guide
    // (ref_stats.rcam_guide) is always prefiltered, so the comparison guide must be too,
    // or an IDENTICAL frame reads ref=blurred vs comp=sharp -> d!=0 -> self-rejection.
    // Was `resample`, which prefiltered the comp only on the raw/merge-res paths and left
    // guide-res asymmetric (identical frames mean 236/255, 41% rejected).
    const Image compg = compute_rcam_guide(comp_raw, cfg, /*prefilter_ref=*/true);
    if (compg.h != refg.h || compg.w != refg.w || compg.c != 4 || refg.c != 4) return Image();
    const int gh = refg.h, gw = refg.w;
    const int rh = comp_raw.h, rw = comp_raw.w;   // input-frame (raw) resolution
    // merge-output grid = scale x the input frame (what the merge accumulates onto).
    const int oh = (int)std::llround((double)rh * (double)cfg.scale);
    const int ow = (int)std::llround((double)rw * (double)cfg.scale);
    const std::vector<f32> irr = compute_flow_irregularity(flow);  // §4.2 local motion extent (raw px)
    // MFM Unblocker (per tile, gated per pixel below by the same flow.z threshold).
    const std::vector<f32> unb = cfg.rcam_unblocker_enabled
        ? rcam_unblocker_map(comp_raw, flow, tile_size, cfg) : std::vector<f32>();
    // RCam's flow.z threshold (rcam_mfm_motion_thresh, normalized UV) was measured
    // over a 3x3 neighbourhood of its ~16-raw-px tiles (258 across a 4128px frame,
    // spec §1). Our M (compute_flow_irregularity) is the flow spread in RAW PIXELS
    // over OUR 3x3 tile neighbourhood, whose span is 2*tile_size raw px -- so M scales
    // with OUR tile size, not the frame width. Convert the UV threshold to raw px as
    // thresh * tile_size * (RCam frame / RCam tile) so the boost arms at the same flow
    // GRADIENT RCam does, regardless of grid density or sensor resolution. This is
    // identical to the old "* raw_width" at RCam's exact config (4128px, 16px tiles),
    // but corrects the under-firing when half-tile/dense subdivides the grid (smaller
    // tiles -> smaller M) or the sensor is wider than 4128 ("* raw_width" ran too high).
    constexpr f32 kRcamTilesAcross = 4128.f / 16.f;   // spec §1: 258 tiles / 4128px frame
    const f32 motion_thresh = cfg.rcam_mfm_motion_thresh * (f32)std::max(1, tile_size) * kRcamTilesAcross;
    const bool aff = cfg.affine_flow_enabled && flow.has_affine();
    const bool flow_bilin = cfg.rcam_flow_bilinear_active();   // smooth field for mask + merge
    // §3/§6: Monte-Carlo noise for the operator when the model is on (built once,
    // fixed seed -> matches the guide's and the GPU's copy). Off -> affine stand-in.
    const bool noise_model = cfg.rcam_mfm_noise_model;
    const RcamNoiseLut mc_lut = noise_model ? build_rcam_noise_lut(cfg) : RcamNoiseLut{};
    // target grid: merge-output (48MP) > raw (Alg.6) > guide (default).
    // target grid: merge-output (48MP) > raw (Alg.6) > guide (default). merge_res
    // computes R genuinely per OUTPUT pixel (stats sampled inline at guide res, so no
    // 48MP stats buffer); the caller quantises the fp32 result to an 8-bit Mask8 for
    // storage (~48MB/frame, the raw-res budget) so the full 48MP float mask is never
    // cached. See quantize_mask_u8 / the merge's Mask8 path.
    const int th = merge_res ? oh : (raw_res ? rh : gh);
    const int tw = merge_res ? ow : (raw_res ? rw : gw);
    // guide coords per target pixel: guide has gh/gw samples over the same field of
    // view as the th/tw target, so g = (t+0.5)*(g_dim/t_dim) - 0.5. raw-res -> *0.5
    // (2x), merge-res -> *0.25 (4x), guide-res -> *1 (the gy=ry branch below).
    const f32 g_per_ty = (f32)gh / (f32)th;
    const f32 g_per_tx = (f32)gw / (f32)tw;
    // merge-res: write the keep weight STRAIGHT to an 8-bit Mask8 (no 48MP fp32 mask,
    // and the §7 min runs on 8-bit) so the transient footprint stays at the raw-res
    // budget -- the 48MP fp32 R + fp32 min buffers (~0.6GB) were the on-device OOM.
    // Quantisation commutes with the min, so the result is identical to fp32-then-8bit.
    const bool to8 = (merge_res && out8 != nullptr);
    if (to8) { out8->h = th; out8->w = tw; out8->data.assign((size_t)th * tw, 0); }
    Image R;
    if (!to8) R = Image(th, tw, 1);
    // Per-output-pixel ComputeFrameWeight. Rows are independent (each writes its own
    // R row; everything else is read-only), so this parallelises exactly -- a big win
    // at raw/merge res (th up to 12MP) on the CPU path. dispatch_apply on Apple.
    parallel_rows(th, cfg.num_threads, [&](int ry) {
        uint8_t* r8row = to8 ? &out8->data[(size_t)ry * tw] : nullptr;
        for (int rx = 0; rx < tw; ++rx) {
            // Guide coordinate of this pixel. Raw-res: Dodgson x2 raw->guide (a guide
            // cell g sits at raw 2g+0.5 -> g=(raw+0.5)/2-0.5), edge-clamped. Guide-res:
            // the integer guide pixel (bit-exact with the original path).
            f32 gy, gx;
            if (resample) {
                gy = clampf(((f32)ry + 0.5f) * g_per_ty - 0.5f, 0.f, (f32)(gh - 1));
                gx = clampf(((f32)rx + 0.5f) * g_per_tx - 0.5f, 0.f, (f32)(gw - 1));
            } else { gy = (f32)ry; gx = (f32)rx; }
            // §5.1 flow at the raw position (2*g ~ raw); halved to guide units because the
            // stats are sampled in guide coords. rcam_mfm_flow_bilinear ON: the flow AND
            // the motion extent are bilinearly blended over the surrounding tiles
            // (rcam_tile_bilinear) -- the same smooth field the merge fetches. OFF: the
            // containing tile's vector + extent (RCam's NEAREST alt_flow_texture, and the
            // merge's nearest fetch). (The affine-flow path keeps its own affine sampling.)
            // through the frame's flow-grid offset (FlowField::tile_off_x / y; 0 = the plain grid)
            const bool toff = flow.tile_off_x != 0 || flow.tile_off_y != 0;
            const int patch_idy = toff ? offset_tile(2.f * gy + 0.5f, flow.tile_off_y, tile_size, flow.ny)
                                       : (int)((2.f * gy + 0.5f) / (f32)tile_size);
            const int patch_idx = toff ? offset_tile(2.f * gx + 0.5f, flow.tile_off_x, tile_size, flow.nx)
                                       : (int)((2.f * gx + 0.5f) / (f32)tile_size);
            f32 flow_x, flow_y, motion_extent;
            if (aff) {
                f32 rdx, rdy;
                flow.sample_affine(2.f * gy + 0.5f, 2.f * gx + 0.5f, tile_size, rdx, rdy);
                flow_x = 0.5f * rdx; flow_y = 0.5f * rdy;
                const size_t pidx = (size_t)std::min(std::max(patch_idy, 0), std::max(0, flow.ny - 1)) *
                                        (size_t)std::max(1, flow.nx) +
                                    std::min(std::max(patch_idx, 0), std::max(0, flow.nx - 1));
                motion_extent = (pidx < irr.size()) ? irr[pidx] : 0.f;
            } else if (flow_bilin) {
                f32 fdx, fdy, fz;
                rcam_tile_bilinear(2.f * gy + 0.5f + (f32)flow.tile_off_y, 2.f * gx + 0.5f + (f32)flow.tile_off_x,
                                   tile_size, flow, irr, fdx, fdy, fz);
                flow_x = 0.5f * fdx; flow_y = 0.5f * fdy; motion_extent = fz;
            } else {
                // Nearest = exactly the merge's fetch: no clamp on the tile index
                // (merge.cpp accumulate_comp: int(lr / tile_size)); the extent is clamped.
                flow_x = 0.5f * flow.dx(patch_idy, patch_idx);
                flow_y = 0.5f * flow.dy(patch_idy, patch_idx);
                const size_t pidx = (size_t)std::min(std::max(patch_idy, 0), std::max(0, flow.ny - 1)) *
                                        (size_t)std::max(1, flow.nx) +
                                    std::min(std::max(patch_idx, 0), std::max(0, flow.nx - 1));
                motion_extent = (pidx < irr.size()) ? irr[pidx] : 0.f;
            }
            f32 sx = gx + flow_x, sy = gy + flow_y;
            if (flow.has_global_h) {
                f32 hx, hy;
                apply_homography(flow.global_h, 2.f * sx, 2.f * sy, hx, hy);
                sx = 0.5f * hx; sy = 0.5f * hy;
            }
            sx = rcam_mirror(sx, (f32)gw);                 // §5.3
            sy = rcam_mirror(sy, (f32)gh);
            // §5.4 RCam BaseFrameRefColor + Rejection current_values, IDENTICAL on every
            // path: the reference (unwarped) and the comparison (flow-warped) guides are
            // SampleBicubicAbsolute (cubic-B-spline abs) -- or SampleBiquadraticAbsolute
            // (sharper Dodgson) when rej_only -- with the green-only flag from a POINT
            // sample of the variance sign and the magnitude restored with that sign
            // (reference_values.w = -reference_values.w). Only the gy/gx (ref) and sy/sx
            // (comp) coordinates differ between guide-res (integer) and raw/merge-res
            // (Dodgson-upsampled), computed above. Sampling both guides the same way and
            // prefiltering both keeps identical frames at d==0.
            // All four channels per guide in one fused call (bit-identical to sampling
            // each channel separately; see sample_bicubic_abs4).
            f32 rs4[4], cs4[4];
            if (rej_only) { sample_biquad_abs4(refg, gy, gx, rs4); sample_biquad_abs4(compg, sy, sx, cs4); }
            else          { sample_bicubic_abs4(refg, gy, gx, rs4); sample_bicubic_abs4(compg, sy, sx, cs4); }
            const int iy = std::min(std::max((int)std::lround(gy), 0), gh - 1);
            const int ix = std::min(std::max((int)std::lround(gx), 0), gw - 1);
            const bool green_pt = refg.at(iy, ix, 3) < 0.f;      // texture(guide, uv).w < 0
            f32 ref_var_signed, refc[3], curc[3], cur_a;
            const f32 ref_mag = std::fabs(rs4[3]);
            ref_var_signed = green_pt ? -ref_mag : ref_mag;      // reference_values.w sign
            for (int c = 0; c < 3; ++c) {
                refc[c] = rs4[c];
                curc[c] = cs4[c];
            }
            cur_a = cs4[3];
            const bool green_only = ref_var_signed < 0.f;
            f32 ref_a = std::fabs(ref_var_signed);
            // §5.5 noise at the reference luma. MC model on: ref/cur from the LUT
            // rows at full strength (the paper's noise subtraction). Off: the affine
            // stand-in scaled by rcam_mfm_rob_noise (0 = device noise-blind).
            const f32 luma = green_only ? refc[1] : (refc[0] + refc[1] + refc[2]) / 3.f;
            f32 ref_noise[3], cur_noise[3];
            if (noise_model) {
                for (int c = 0; c < 3; ++c) {
                    ref_noise[c] = rcam_lut_sample(mc_lut, luma, /*row=*/0, c);
                    cur_noise[c] = rcam_lut_sample(mc_lut, luma, /*row=*/1, c);
                }
            } else {
                f32 nlut[3]; rcam_noise_lut(cfg, luma, nlut);
                for (int c = 0; c < 3; ++c) {
                    ref_noise[c] = cfg.rcam_mfm_rob_noise * nlut[c];
                    cur_noise[c] = cfg.rcam_mfm_rob_noise * nlut[c];
                }
            }
            // §5.6 filter-variance scale on noise AND the measured variances.
            // rej_only uses the biquadratic kFilterVarianceScale pair (k_*_eff).
            const f32 k = green_only ? k_green_eff : k_rgb_eff;
            for (int c = 0; c < 3; ++c) { ref_noise[c] *= k; cur_noise[c] *= k; }
            ref_a *= k; cur_a *= k;
            // §5.7 variances.
            const f32 pixel_variance = 2.f * std::min(ref_a, cur_a);
            f32 noise_variance[3];
            for (int c = 0; c < 3; ++c) noise_variance[c] = ref_noise[c] + cur_noise[c];
            // §5.8 motion-aware boost (the parallax / rotation fix).
            const f32 min_variance = green_only
                ? ref_noise[1]
                : (ref_noise[0] + ref_noise[1] + ref_noise[2]) / 3.f;
            // motion_extent (= RCam flow.z, bilinearly sampled above) drives the boost.
            const bool motion_prior = motion_extent > motion_thresh;
            f32 boost = 1.f;
            if (ref_a > cfg.rcam_mfm_boost_var_mult * min_variance && motion_prior)
                boost = cfg.rcam_mfm_boost;
            // §5.9 noise-corrected normalized distance -> weight.
            f32 diff2n[3];
            for (int c = 0; c < 3; ++c) {
                const f32 d = curc[c] - refc[c];
                const f32 diff2 = std::max(0.f, d * d - noise_variance[c]);
                const f32 var_rgb = std::max(pixel_variance, noise_variance[c]) + 1e-20f;
                diff2n[c] = diff2 / var_rgb;
            }
            f32 distance = green_only
                ? cfg.rcam_mfm_mult_green * diff2n[1]
                : cfg.rcam_mfm_mult_rgb * (diff2n[0] + diff2n[1] + diff2n[2]) / 3.f;
            distance *= boost;
            f32 arg = -distance;
            if (arg > 0.f) arg = 0.f;
            f32 w = std::exp2(arg);
            if (!std::isfinite(w)) w = 0.f;
            f32 wc = clampf(w, 0.f, 1.f);                  // keep weight
            // MFM Unblocker: off where the flow is smooth (flow.z below the same
            // threshold that arms the boost); elsewhere weight = min(1 - unblocker, w).
            if (!unb.empty() && motion_extent > motion_thresh) {
                const int uy = std::min(std::max(patch_idy, 0), std::max(0, flow.ny - 1));
                const int ux = std::min(std::max(patch_idx, 0), std::max(0, flow.nx - 1));
                wc = std::min(wc, 1.f - unb[(size_t)uy * flow.nx + ux]);
            }
            if (to8) r8row[rx] = (uint8_t)(wc * 255.f + 0.5f);
            else     R.at(ry, rx, 0) = wc;
        }
    });
    const int min_win = std::max(1, cfg.rcam_mfm_min_window);  // n x n window (default 5)
    // merge-res: §7 HARD n x n min directly on the 8-bit mask (identical to fp32 min +
    // 8-bit, but no 48MP fp32 buffer). Returns an empty Image; the mask is in *out8.
    if (to8) {
        *out8 = robustness_rcam_min_window_u8(*out8, min_win);
        if (cfg.rcam_mfm_min5x5) *out8 = robustness_rcam_min_window_u8(*out8, min_win);
        if (s_select_out) {
            *s_select_out = Image(th, tw, 1);
            std::fill(s_select_out->data.begin(), s_select_out->data.end(), 1.f);
        }
        return Image();
    }
    // §7 refinement = RCam's soft reject-grow (DilateMask) in BOTH cases -- "rcam follows
    // its computations". Guide-res: robustness_rcam_dilate honouring rcam_mfm_dilate_2x
    // (the shader's guide->quarter 2x downsample). Raw-res: the SAME soft dilate at the
    // input-frame grid, but with the 2x downsample forced OFF -- we are already finer than
    // the guide, so downsampling raw->half-raw would throw away the localization the
    // upsample bought. (The paper's hard ComputeLocalMin is still available as the opt-in
    // extra-darkening pass rcam_mfm_min5x5 below.)
    Image dil;
    if (resample) {
        Config c2 = cfg; c2.rcam_mfm_dilate_2x = false;
        dil = robustness_rcam_dilate(R, c2);
    } else {
        dil = robustness_rcam_dilate(R, cfg);
    }
    // Opt-in extra darkening: an additional HARD n x n ComputeLocalMin (R_hat = min over
    // the n-window) applied ON TOP of the §7 result. min(window) <= center always, so
    // turning this on can only darken the mask (grows each rejection into its neighbours),
    // regardless of which §7 branch ran above. Window size = rcam_mfm_min_window.
    if (cfg.rcam_mfm_min5x5) dil = robustness_rcam_min_window(dil, min_win);
    // The operator makes no s1/s2 prior choice; report the strict prior uniformly
    // so the debug split masks stay well-formed (matches the learned-mask path).
    if (s_select_out) {
        *s_select_out = Image(dil.h, dil.w, 1);
        std::fill(s_select_out->data.begin(), s_select_out->data.end(), 1.f);
    }
    return dil;
}

static Image compute_robustness_raw_res(const Image& comp_raw, const RefStats& ref_stats,
                                        const FlowField& flow, int tile_size,
                                        const Config& cfg, Image* s_select_out) {
    if (ref_stats.means_hires.h <= 0 || ref_stats.means_hires.w <= 0 ||
        ref_stats.stds_hires.h <= 0 || ref_stats.stds_hires.w <= 0) {
        // init_robustness didn't populate the hires stats (e.g. robustness
        // was off when the burst started and got toggled mid-burst) --
        // no raw-res path to run.
        return Image();
    }

    const NoiseLut14& lut14 = active_noise_lut14();
    const bool use_lut = lut14.valid && !cfg.debug_noise_model_disabled &&
                         !cfg.robustness_perceptual_sqrt;
    const NoiseCurves* nc_ch[3] = {nullptr, nullptr, nullptr};
    if (!use_lut) {
        if (ref_stats.means.c == 3) {
            for (int ch = 0; ch < 3; ++ch)
                nc_ch[ch] = &mask_noise_curves_channel(cfg, ch);
        } else {
            nc_ch[0] = &mask_noise_curves(cfg);
        }
    }

    // Comparison frame's own local stats, still built at guide resolution
    // (compute_guide/local_stats_3x3 are unchanged) -- only the upscale step
    // is new. is_ref=false: warped by the flow during the upscale, so every
    // raw pixel of comp_means already sits in the reference's coordinate
    // frame -- no separate shift-and-bilinear-sample afterward. comp_vars_
    // guide is a byproduct of local_stats_3x3 but, like the guide-resolution
    // path above, is never read -- apply_noise_model only ever uses the
    // REFERENCE's variance (ref_vars), so it isn't worth its own upscale pass.
    // Memory: at raw resolution every full-size buffer here is H*W*3 floats
    // -- 146 MB each on a 12 MP frame. The scopes free each guide-resolution
    // intermediate the moment it is dead, and the d_p difference array is
    // never materialised at all (folded into apply_noise_model_fused), so the
    // peak is the upscaled comp_means plus the two scalar outputs rather than
    // the whole chain at once.
    // RCam-form robustness (Config::robustness_rcam_enabled) needs the comparison
    // frame's LOCAL VARIANCE too (for std_dev = max(min(std_ref, std_comp),
    // min_std)); the standard mask uses only the reference variance, so the comp
    // variance is normally the discarded byproduct of local_stats_3x3. When RCam
    // is on we keep it and Dodgson-upscale+warp it the same way as comp_means
    // (one extra hires buffer -- opt-in RAM cost).
    const bool rcam = cfg.robustness_rcam_enabled;
    Image comp_means, comp_vars;
    {
        Image comp_means_guide, comp_vars_guide;
        {
            Image guide = compute_guide(comp_raw, cfg);
            local_stats_3x3(guide, comp_means_guide, comp_vars_guide);
            if (!rcam) comp_vars_guide = Image();  // free unless RCam needs std_comp
        }
        // RCam's SampleBicubic is a cubic B-spline; force that interpolant for the
        // rcam comp-stats warp (not Catmull-Rom).
        const bool rcam_bicubic = cfg.robustness_bicubic_guide || rcam;
        comp_means = upscale_warp_stats(comp_means_guide, /*is_ref=*/false, &flow,
                                        tile_size, cfg.num_threads,
                                        /*bilinear_flow=*/cfg.rcam_flow_bilinear_active(),
                                        cfg.affine_flow_enabled, rcam_bicubic,
                                        /*catmull=*/false);
        if (rcam)
            comp_vars = upscale_warp_stats(comp_vars_guide, /*is_ref=*/false, &flow,
                                           tile_size, cfg.num_threads,
                                           /*bilinear_flow=*/cfg.rcam_flow_bilinear_active(),
                                           cfg.affine_flow_enabled, rcam_bicubic,
                                           /*catmull=*/false);
    }

    const Image& ref_means = ref_stats.means_hires;
    const Image& ref_vars = ref_stats.stds_hires;
    const int h = ref_means.h, w = ref_means.w;
    const int nch = ref_means.c;
    if (comp_means.h != h || comp_means.w != w || comp_means.c != nch)
        return Image();

    Image d_sq, sigma_sq, d_sq_ch, sigma_sq_ch;
    if (cfg.robustness_perceptual_sqrt)
        // Guide is already sqrt space; score d and sigma there (from scratch).
        apply_noise_model_fused_perceptual(ref_means, comp_means, ref_vars, cfg,
                                           d_sq, sigma_sq, cfg.num_threads,
                                           &d_sq_ch, &sigma_sq_ch);
    else if (use_lut)
        apply_noise_model_fused_1p4(ref_means, comp_means, ref_vars, lut14,
                                    d_sq, sigma_sq, cfg.num_threads);
    else
        apply_noise_model_fused(ref_means, comp_means, ref_vars, nc_ch, d_sq, sigma_sq,
                                cfg.num_threads, cfg.robustness_guide_sqrt_active(),
                                &d_sq_ch, &sigma_sq_ch);
    // HF-artifact rejection needs the per-tile irregular-motion flags (the r_Mt
    // test); request them from compute_s only when the feature is on.
    std::vector<uint32_t> motion_irregular;
    std::vector<f32> S = compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2,
                                   cfg.hf_artifact_removal_enabled ? &motion_irregular
                                                                   : nullptr);
    if (!cfg.hf_artifact_removal_enabled)
        motion_irregular.assign(S.size(), 0u);
    const bool have_hf_loss = !ref_stats.hf_loss.data.empty();

    // Per-tile flow irregularity for the RCam strictness boost.
    std::vector<f32> rcam_irr;
    if (rcam) rcam_irr = compute_flow_irregularity(flow);

    // Per-channel robustness (ISA, Config::robustness_per_channel). Default off
    // => a single channel-summed weight (Wronski Eq. 6), exactly as before.
    const int nmc = ref_means.c;
    const bool per_channel = cfg.robustness_per_channel &&
                             (d_sq_ch.c == nmc && sigma_sq_ch.c == nmc &&
                              d_sq_ch.h == h && d_sq_ch.w == w);
    const int rch = per_channel ? nmc : 1;
    Image R(h, w, rch);
    if (s_select_out) *s_select_out = Image(h, w, 1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Raw resolution throughout -- a plain tile_size divide is
            // already the raw tile grid, no guide->raw rescale needed.
            // through the frame's flow-grid offset (FlowField::tile_off_x / y; 0 = the plain grid)
            const bool toff = flow.tile_off_x != 0 || flow.tile_off_y != 0;
            const int patch_idy = toff ? offset_tile((f32)y, flow.tile_off_y, tile_size, flow.ny) : y / tile_size;
            const int patch_idx = toff ? offset_tile((f32)x, flow.tile_off_x, tile_size, flow.nx) : x / tile_size;
            const size_t pidx = (size_t)patch_idy * flow.nx + patch_idx;
            if (patch_idy < 0 || patch_idy >= flow.ny ||
                patch_idx < 0 || patch_idx >= flow.nx) {
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = 0.f;
                if (s_select_out) s_select_out->at(y, x) = 0.f;
                continue;
            }
            f32 s = S[pidx];
            const bool match_ambiguous =
                cfg.flow_reject_ambiguous_enabled &&
                pidx < flow.match_ambiguous.size() &&
                flow.match_ambiguous[pidx] != 0u;
            if (match_ambiguous) s = std::min(s, cfg.r_s1);
            // HF-artifact rejection: force R=0 where the reference patch is
            // almost entirely high-frequency (hf_loss above threshold) AND the
            // local flow field is irregular (same r_Mt test as the motion
            // prior). Both required -- hair tracks cleanly (irregular=0), a noisy
            // flat wall has no real HF signal (hf_loss~0). hf_loss is at guide
            // resolution, so map this raw pixel down to its parent guide pixel.
            if (cfg.hf_artifact_removal_enabled && have_hf_loss &&
                pidx < motion_irregular.size() && motion_irregular[pidx] != 0u) {
                const int gy = std::min(std::max(y / 2, 0),
                                        std::max(0, ref_stats.hf_loss.h - 1));
                const int gx = std::min(std::max(x / 2, 0),
                                        std::max(0, ref_stats.hf_loss.w - 1));
                if (ref_stats.hf_loss.at(gy, gx) > cfg.hf_variance_loss_threshold) {
                    for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = 0.f;
                    if (s_select_out) s_select_out->at(y, x) = 0.f;
                    continue;
                }
            }
            // Geometry-aware rejection (Config::motion_geom_reject_enabled) on the
            // RAW-RES path -- previously it existed only on the guide-res path, so
            // the Settings toggle was inert on the shipping (raw-res) mask. Twin
            // of the guide-res block below, with raw coordinates throughout
            // (ref_means is the Dodgson-upscaled raw-res stats, so sc == 1).
            // AFFINE-AWARE: the merge compensates the measured per-tile Jacobian
            // (flow = d + J*off, off in tile units -> per-raw-px gradient J/ts),
            // so only the RESIDUAL within-tile variation is a real fetch error;
            // with affine off J is absent and this reduces to the original test.
            if (cfg.motion_geom_reject_enabled && flow.ny >= 3 && flow.nx >= 3) {
                auto clt = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
                const int ptu = clt(patch_idy - 1, flow.ny), ptd = clt(patch_idy + 1, flow.ny);
                const int pxl = clt(patch_idx - 1, flow.nx), pxr = clt(patch_idx + 1, flow.nx);
                const f32 inv2ts = 1.f / (2.f * (f32)tile_size);
                f32 gdxdx = (flow.dx(patch_idy, pxr) - flow.dx(patch_idy, pxl)) * inv2ts;
                f32 gdydx = (flow.dy(patch_idy, pxr) - flow.dy(patch_idy, pxl)) * inv2ts;
                f32 gdxdy = (flow.dx(ptd, patch_idx) - flow.dx(ptu, patch_idx)) * inv2ts;
                f32 gdydy = (flow.dy(ptd, patch_idx) - flow.dy(ptu, patch_idx)) * inv2ts;
                if (cfg.affine_flow_enabled && flow.has_affine()) {
                    const f32* Jm = &flow.affine_jac[pidx * 4];
                    const f32 its = 1.f / (f32)tile_size;
                    gdxdx -= Jm[0] * its; gdxdy -= Jm[1] * its;
                    gdydx -= Jm[2] * its; gdydy -= Jm[3] * its;
                }
                // offset from the tile centre (the centre of tile t is (t + 0.5) ts - tile_off on a shifted grid)
                const f32 u = (f32)(x + flow.tile_off_x) - ((f32)patch_idx + 0.5f) * (f32)tile_size;
                const f32 v = (f32)(y + flow.tile_off_y) - ((f32)patch_idy + 0.5f) * (f32)tile_size;
                const f32 ex = gdxdx * u + gdxdy * v, ey = gdydx * u + gdydy * v;
                const f32 Emag = std::sqrt(ex * ex + ey * ey);
                const int xl = std::max(0, x - 1), xr = std::min(w - 1, x + 1);
                const int yu = std::max(0, y - 1), yd = std::min(h - 1, y + 1);
                const f32 gix = 0.5f * (ref_means.at(y, xr, 0) - ref_means.at(y, xl, 0));
                const f32 giy = 0.5f * (ref_means.at(yd, x, 0) - ref_means.at(yu, x, 0));
                const f32 gmag = std::sqrt(gix * gix + giy * giy);
                bool geom_reject = (gmag * Emag) > cfg.motion_geom_reject_threshold;
                if (!geom_reject && cfg.motion_geom_relative) {
                    const f32 bri = guide_brightness(ref_means, y, x);
                    const f32 nsig = std::sqrt(guide_noise_var(cfg, ref_means.c, 0, bri));
                    const f32 gmag_dn = std::max(0.f, gmag - cfg.motion_geom_noise_floor_mult * nsig);
                    geom_reject = (gmag_dn / (bri + 1e-4f)) * Emag >
                                  cfg.motion_geom_reject_threshold_relative;
                }
                if (geom_reject) {
                    for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = 0.f;
                    if (s_select_out) s_select_out->at(y, x) = 0.f;
                    continue;
                }
            }
            // An out-of-bounds Dodgson sample writes +inf into comp_means by
            // design ("infinite will imply R = 0"); it becomes the 1e15 sentinel
            // below so the noise-corrected difference is huge and w collapses to 0.
            if (rcam) {
                // EXACT MFM ComputeFrameWeight (raw-res path). The operator lives in
                // rcam_frame_weight (shared with the guide-res branch, twinned in
                // HHSRKernels.metal). Build the per-channel inputs here; the boost gate
                // needs the per-tile flow irregularity, computed from ref variance and
                // the noise floor.
                f32 mr[3], mc[3], rv[3], cv[3], nv[3];
                const int ncl = std::min(nch, 3);
                f32 ref_var_sum = 0.f, noise_var_sum = 0.f;
                for (int ch = 0; ch < ncl; ++ch) {
                    const f32 r = ref_means.at(y, x, ch);
                    const f32 c = comp_means.at(y, x, ch);
                    const f32 cvar = comp_vars.at(y, x, ch);
                    mr[ch] = r;
                    mc[ch] = std::isfinite(c) ? c : 1e15f;            // OOB comp -> huge diff
                    rv[ch] = ref_vars.at(y, x, ch);
                    cv[ch] = std::isfinite(cvar) ? cvar : rv[ch];     // OOB comp var -> ref var
                    nv[ch] = std::max(guide_noise_var(cfg, nch, ch, std::max(r, 0.f)), 1e-12f);
                    ref_var_sum += rv[ch];
                    noise_var_sum += nv[ch];
                }
                const f32 inv_ncl = 1.f / (f32)std::max(1, ncl);
                const f32 ref_std = std::sqrt(std::max(0.f, ref_var_sum * inv_ncl));
                const f32 min_std = std::sqrt(std::max(0.f, noise_var_sum * inv_ncl));  // noise floor
                const bool textured = ref_std > cfg.rcam_tex_gate * min_std;           // high-detail
                const f32 irr = (pidx < rcam_irr.size()) ? rcam_irr[pidx] : 0.f;
                const f32 boost = (textured && irr > cfg.rcam_irr_gate) ? cfg.rcam_boost : 1.f;
                const f32 r_val = rcam_frame_weight(mr, mc, rv, cv, nv, ncl,
                                                    cfg.rcam_filter_var_scale,
                                                    cfg.rcam_mult, cfg.rcam_thresh, boost);
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = r_val;
            } else if (per_channel) {
                for (int ch = 0; ch < rch; ++ch) {
                    f32 sc = sigma_sq_ch.at(y, x, ch);
                    f32 rc = clampf(s * std::exp(-d_sq_ch.at(y, x, ch) / sc) - cfg.r_t, 0.f, 1.f);
                    if (!std::isfinite(rc)) rc = 0.f;
                    R.at(y, x, ch) = rc;
                }
            } else {
                f32 sig = sigma_sq.at(y, x);
                f32 r_val = clampf(s * std::exp(-d_sq.at(y, x) / sig) - cfg.r_t, 0.f, 1.f);
                if (!std::isfinite(r_val)) r_val = 0.f;
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = r_val;
            }
            if (s_select_out) s_select_out->at(y, x) = (s <= cfg.r_s1) ? 1.f : 0.f;
        }
    }
    // Eq. 9 on Wronski's own lattice: 2x2 min-reduce to guide, 5x5 min
    // there (= the paper's 10x10-raw footprint), nearest-upsample back. The RCam
    // path uses its own dilate instead: GROW rejection by the weighted 5x5 sum/3
    // on the guide lattice (Super Res Zoom's dilate pass), blended by
    // rcam_dilate_soft. (robustness_guide_res_bilinear does not reach here -- it
    // routes to the guide-res mask path instead.)
    return rcam ? local_min_5x5_on_guide_grow(R, cfg.rcam_dilate_soft)
                : local_min_5x5_on_guide(R);
}

Image robustness_local_min_on_guide(const Image& R) {
    return local_min_5x5_on_guide(R);
}

// Public bilinear variant for the Metal raw-res host (Config::
// robustness_guide_res_bilinear). Declared locally in metal_gpu.mm.
Image robustness_local_min_on_guide_bilinear(const Image& R) {
    return local_min_5x5_on_guide_bilinear(R);
}

// Public soft variant for the Metal raw-res host (which runs Eq.9 on the CPU
// after readback). soft = 1 is the hard min; < 1 softens the spread for the
// RCam path (Config::rcam_dilate_soft). Declared locally in metal_gpu.mm.
Image robustness_local_min_on_guide_soft(const Image& R, f32 soft) {
    return local_min_5x5_on_guide_soft(R, soft);
}

// Public RCam dilate-GROW variant for the Metal raw-res host: 2x2 reduce to the
// guide lattice, weighted-5x5 grow of rejection, nearest-upsample. See
// local_min_5x5_on_guide_grow. Declared locally in metal_gpu.mm.
Image robustness_local_min_on_guide_grow(const Image& R, f32 soft) {
    return local_min_5x5_on_guide_grow(R, soft);
}

static Image local_min_5x5_on_guide(const Image& R) {
    const int nc = R.c;
    const int gh = R.h / 2, gw = R.w / 2;
    if (gh <= 0 || gw <= 0) return local_min_5x5(R);
    Image G(gh, gw, nc);
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            for (int ch = 0; ch < nc; ++ch) {
                f32 m = R.at(2 * gy, 2 * gx, ch);
                m = std::min(m, R.at(2 * gy, 2 * gx + 1, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx + 1, ch));
                G.at(gy, gx, ch) = m;
            }
        }
    }
    Image M = local_min_5x5(G);
    Image out(R.h, R.w, nc);
    // Nearest: each 2x2 raw block takes its parent guide cell's min
    // (piecewise-constant -> square mask pixels).
    for (int y = 0; y < R.h; ++y) {
        const int gy = std::min(gh - 1, y / 2);
        for (int x = 0; x < R.w; ++x)
            for (int ch = 0; ch < nc; ++ch)
                out.at(y, x, ch) = M.at(gy, std::min(gw - 1, x / 2), ch);
    }
    return out;
}

// Paper step 3: identical 2x2-min-reduce + 5x5 guide min, but BILINEARLY
// upsampled back to raw (de-blocked) instead of nearest. The guide position of
// raw pixel p is (p - 0.5)/2 -- the same guide<->raw convention the merge uses
// when it fetches a half-res mask (rob_y = (lr_y - 0.5)/2). Only the final
// upsample differs from local_min_5x5_on_guide, so the comparison that produced
// R is the same, working one -- this cannot manufacture the stale-path tile
// artifact. See Config::robustness_guide_res_bilinear.
static Image local_min_5x5_on_guide_bilinear(const Image& R) {
    const int nc = R.c;
    const int gh = R.h / 2, gw = R.w / 2;
    if (gh <= 0 || gw <= 0) return local_min_5x5(R);
    Image G(gh, gw, nc);
    for (int gy = 0; gy < gh; ++gy)
        for (int gx = 0; gx < gw; ++gx)
            for (int ch = 0; ch < nc; ++ch) {
                f32 m = R.at(2 * gy, 2 * gx, ch);
                m = std::min(m, R.at(2 * gy, 2 * gx + 1, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx + 1, ch));
                G.at(gy, gx, ch) = m;
            }
    Image M = local_min_5x5(G);
    Image out(R.h, R.w, nc);
    for (int y = 0; y < R.h; ++y) {
        f32 gfy = ((f32)y - 0.5f) * 0.5f;              // (raw - 0.5) / 2
        if (gfy < 0.f) gfy = 0.f; if (gfy > (f32)(gh - 1)) gfy = (f32)(gh - 1);
        const int gy0 = (int)gfy, gy1 = std::min(gh - 1, gy0 + 1);
        const f32 wy = gfy - (f32)gy0;
        for (int x = 0; x < R.w; ++x) {
            f32 gfx = ((f32)x - 0.5f) * 0.5f;
            if (gfx < 0.f) gfx = 0.f; if (gfx > (f32)(gw - 1)) gfx = (f32)(gw - 1);
            const int gx0 = (int)gfx, gx1 = std::min(gw - 1, gx0 + 1);
            const f32 wx = gfx - (f32)gx0;
            for (int ch = 0; ch < nc; ++ch) {
                const f32 a = M.at(gy0, gx0, ch), b = M.at(gy0, gx1, ch);
                const f32 c = M.at(gy1, gx0, ch), d = M.at(gy1, gx1, ch);
                const f32 top = a + (b - a) * wx, bot = c + (d - c) * wx;
                out.at(y, x, ch) = top + (bot - top) * wy;
            }
        }
    }
    return out;
}

// Soft 5x5 dilation for the RCam path. Same guide-lattice footprint as
// local_min_5x5_on_guide, but each output cell is a blend of the hard 5x5 min
// (M) and the pre-dilation guide value (G, the 2x2 min-reduce): soft = 1 is the
// hard min exactly; soft < 1 lets the cell keep part of its own weight, so a
// single rejected neighbour no longer nukes the whole 5x5 window. RCam spreads
// the mask more gently than a pure min (Wronski's hard Eq.9 min over-erodes
// clean detail); this is the tunable soft analogue, not the exact compiled form.
// Twin of the blend in rob_local_min_5x5 (HHSRKernels.metal).
static Image local_min_5x5_on_guide_soft(const Image& R, f32 soft) {
    soft = soft < 0.f ? 0.f : (soft > 1.f ? 1.f : soft);
    if (soft >= 1.f) return local_min_5x5_on_guide(R);
    const int nc = R.c;
    const int gh = R.h / 2, gw = R.w / 2;
    if (gh <= 0 || gw <= 0) {
        // No 2x2 reduce possible: blend at the native resolution.
        Image M = local_min_5x5(R);
        Image out(R.h, R.w, nc);
        for (int y = 0; y < R.h; ++y)
            for (int x = 0; x < R.w; ++x)
                for (int ch = 0; ch < nc; ++ch)
                    out.at(y, x, ch) = soft * M.at(y, x, ch) + (1.f - soft) * R.at(y, x, ch);
        return out;
    }
    Image G(gh, gw, nc);
    for (int gy = 0; gy < gh; ++gy)
        for (int gx = 0; gx < gw; ++gx)
            for (int ch = 0; ch < nc; ++ch) {
                f32 m = R.at(2 * gy, 2 * gx, ch);
                m = std::min(m, R.at(2 * gy, 2 * gx + 1, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx + 1, ch));
                G.at(gy, gx, ch) = m;
            }
    Image M = local_min_5x5(G);
    Image out(R.h, R.w, nc);
    for (int y = 0; y < R.h; ++y) {
        const int gy = std::min(gh - 1, y / 2);
        for (int x = 0; x < R.w; ++x) {
            const int gx = std::min(gw - 1, x / 2);
            for (int ch = 0; ch < nc; ++ch)
                out.at(y, x, ch) = soft * M.at(gy, gx, ch) + (1.f - soft) * G.at(gy, gx, ch);
        }
    }
    return out;
}

// RCam dilate pass (grows rejection) applied DIRECTLY at R's resolution -- the
// guide-res path, where R is already the half-res guide mask RCam builds. For
// each cell: rejection = sum over a 5x5 of w*(1-R), w = 1 inner 3x3 / 0.5 outer
// ring ("inner ring full, outer ring partial"); divide by 3; keep = 1-rejection.
// The weights sum to 17/3 > 1 so a small rejected cluster spreads outward
// (clamped). soft blends the grown keep with the original R. Twin of the
// rcam_dilate branch in rob_local_min_5x5 (HHSRKernels.metal).
static Image local_min_5x5_grow_direct(const Image& R, f32 soft) {
    soft = soft < 0.f ? 0.f : (soft > 1.f ? 1.f : soft);
    const int nc = R.c, H = R.h, W = R.w;
    Image out(H, W, nc);
    auto clampi = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int ch = 0; ch < nc; ++ch) {
                f32 rej = 0.f;
                for (int i = -2; i <= 2; ++i) {
                    const int yy = clampi(y + i, H - 1);
                    for (int j = -2; j <= 2; ++j) {
                        const int xx = clampi(x + j, W - 1);
                        const f32 w = (std::max(std::abs(i), std::abs(j)) <= 1) ? 1.f : 0.5f;
                        rej += w * (1.f - clampf(R.at(yy, xx, ch), 0.f, 1.f));
                    }
                }
                const f32 keep_grow = clampf(1.f - rej / 3.f, 0.f, 1.f);
                out.at(y, x, ch) = soft * keep_grow + (1.f - soft) * R.at(y, x, ch);
            }
        }
    }
    return out;
}

// RCam dilate pass for the RAW-res path: 2x2 min-reduce to the guide lattice
// (where RCam's mask natively lives), apply the same weighted-5x5 grow there,
// then nearest-upsample back. Mirrors local_min_5x5_on_guide_soft's structure
// with the grow operator in place of the min.
static Image local_min_5x5_on_guide_grow(const Image& R, f32 soft) {
    soft = soft < 0.f ? 0.f : (soft > 1.f ? 1.f : soft);
    const int nc = R.c;
    const int gh = R.h / 2, gw = R.w / 2;
    if (gh <= 0 || gw <= 0) return local_min_5x5_grow_direct(R, soft);
    Image G(gh, gw, nc);
    for (int gy = 0; gy < gh; ++gy)
        for (int gx = 0; gx < gw; ++gx)
            for (int ch = 0; ch < nc; ++ch) {
                f32 m = R.at(2 * gy, 2 * gx, ch);
                m = std::min(m, R.at(2 * gy, 2 * gx + 1, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx, ch));
                m = std::min(m, R.at(2 * gy + 1, 2 * gx + 1, ch));
                G.at(gy, gx, ch) = m;
            }
    Image M = local_min_5x5_grow_direct(G, 1.f);  // grow at full strength on the lattice
    Image out(R.h, R.w, nc);
    for (int y = 0; y < R.h; ++y) {
        const int gy = std::min(gh - 1, y / 2);
        for (int x = 0; x < R.w; ++x) {
            const int gx = std::min(gw - 1, x / 2);
            for (int ch = 0; ch < nc; ++ch)
                out.at(y, x, ch) = soft * M.at(gy, gx, ch) + (1.f - soft) * G.at(gy, gx, ch);
        }
    }
    return out;
}

Image build_robustness_nn_features(const RefStats& ref_stats, const Image& comp_means,
                                   const FlowField& flow, int tile_size,
                                   const Config& cfg, int y0, bool raw_res) {
    const Image& rm = raw_res ? ref_stats.means_hires : ref_stats.means;
    const Image& rv = raw_res ? ref_stats.stds_hires : ref_stats.stds;
    if (rm.h <= 0 || rm.w <= 0 || rm.c != 3 || rv.c != 3) return Image();
    // Dimensions are not enough. On the Metal path init_robustness returns a
    // RefStats with h/w/c filled and the pixel vectors EMPTY -- the statistics
    // stay resident on the GPU. Indexing that reads off the end of an empty
    // vector on every pixel, which is an out-of-bounds read on the first
    // comparison frame, not a graceful failure. Check the storage, not the
    // shape.
    if (rm.data.size() < (size_t)rm.h * rm.w * rm.c ||
        rv.data.size() < (size_t)rv.h * rv.w * rv.c)
        return Image();
    if (comp_means.h != rm.h || comp_means.w != rm.w || comp_means.c != 3) return Image();
    if (flow.ny <= 0 || flow.nx <= 0 || tile_size <= 0) return Image();

    const int h = rm.h, w = rm.w;
    const int strip_h = kRobustnessNnStripRows + 2 * kRobustnessNnHalo;
    Image feat(strip_h, w, kRobustnessNnChannels);
    // y0 is the first source row of the window, which the caller keeps fully
    // inside the image. That matters: the window's edges then coincide with
    // the image's, so the convolutions' zero-padding is the same padding
    // whole-plane inference would apply. Extending past the edge instead --
    // by replicating or zero-filling rows here -- does NOT reproduce it,
    // because those rows carry bias-driven activations into the next layer
    // where whole-plane inference has true zeros. Verified bit-identical to
    // whole-plane output with this windowing, and visibly seamed without it.
    parallel_rows(strip_h, cfg.num_threads, [&](int sy) {
        const int y = std::min(std::max(y0 + sy, 0), h - 1);
        for (int x = 0; x < w; ++x) {
            // Guide pixel (y,x) covers raw pixels (2y,2x); the flow grid is
            // indexed in raw pixels, same convention as the analytic mask.
            // The flow field is one vector per tile. Sampling it nearest --
            // which is what the MERGE correctly does, since it must fetch the
            // pixel the search actually evaluated -- makes three of the input
            // channels piecewise constant over 16 raw pixels, and the network
            // draws what it is shown: a mask tiled into visible squares with
            // stair-stepped edges. For the DECISION "is this motion plausible
            // and consistent with its neighbours" the tile grid is an artifact
            // of the search, not a property of the scene, so the flow-derived
            // channels are sampled bilinearly between tile centres. This does
            // not change what the merge fetches; only what the mask reasons
            // about.
            // At raw resolution a pixel IS a raw pixel, so the tile index is a
            // plain divide; at guide resolution it covers two.
            const f32 pos_scale = raw_res ? 1.f : 2.f;
            const f32 tcy = (pos_scale * (f32)y) / (f32)tile_size - 0.5f;
            const f32 tcx = (pos_scale * (f32)x) / (f32)tile_size - 0.5f;
            const int t0y = (int)std::floor(tcy), t0x = (int)std::floor(tcx);
            const f32 ay = tcy - (f32)t0y, ax = tcx - (f32)t0x;
            auto tclamp = [](int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); };
            const int iy0 = tclamp(t0y, flow.ny), iy1 = tclamp(t0y + 1, flow.ny);
            const int ix0 = tclamp(t0x, flow.nx), ix1 = tclamp(t0x + 1, flow.nx);
            auto bilerp = [&](f32 v00, f32 v01, f32 v10, f32 v11) {
                const f32 top = v00 + (v01 - v00) * ax;
                const f32 bot = v10 + (v11 - v10) * ax;
                return top + (bot - top) * ay;
            };
            const f32 fx = bilerp(flow.dx(iy0, ix0), flow.dx(iy0, ix1),
                                  flow.dx(iy1, ix0), flow.dx(iy1, ix1));
            const f32 fy = bilerp(flow.dy(iy0, ix0), flow.dy(iy0, ix1),
                                  flow.dy(iy1, ix0), flow.dy(iy1, ix1));
            // Nearest tile is still needed wherever a genuinely per-tile
            // quantity is required.
            const int pty = tclamp((int)std::floor(tcy + 0.5f), flow.ny);
            const int ptx = tclamp((int)std::floor(tcx + 0.5f), flow.nx);

            // Local span of the flow field, Wronski Eq. 7 -- the same motion
            // statistic the analytic mask reduces to a binary s1/s2 choice.
            // Handed over as a continuous value so the network can grade it,
            // and bilinearly blended for the same reason as the flow above.
            auto span_at = [&](int cy, int cx) {
                f32 mnx = std::numeric_limits<f32>::infinity(), mny = mnx;
                f32 mxx = -mnx, mxy = -mnx;
                for (int i = -1; i <= 1; ++i)
                    for (int j = -1; j <= 1; ++j) {
                        const int yy = cy + i, xx = cx + j;
                        if (yy < 0 || yy >= flow.ny || xx < 0 || xx >= flow.nx) continue;
                        const f32 vx = flow.dx(yy, xx), vy = flow.dy(yy, xx);
                        mnx = std::min(mnx, vx); mxx = std::max(mxx, vx);
                        mny = std::min(mny, vy); mxy = std::max(mxy, vy);
                    }
                const f32 dxs = (mxx > mnx) ? (mxx - mnx) : 0.f;
                const f32 dys = (mxy > mny) ? (mxy - mny) : 0.f;
                return std::sqrt(dxs * dxs + dys * dys);
            };
            const f32 Mspan = bilerp(span_at(iy0, ix0), span_at(iy0, ix1),
                                     span_at(iy1, ix0), span_at(iy1, ix1));

            // Comparison statistics sampled where the flow points, in guide
            // units (half the raw displacement), matching the generator.
            // upscale_warp_stats has already applied the flow when building the
            // hires comparison statistics, so at raw resolution the correct
            // sample sits at (y,x); shifting again would double-apply it.
            int qy = y, qx = x;
            if (!raw_res) {
                qy = std::min(std::max((int)std::lround((f32)y + 0.5f * fy), 0), h - 1);
                qx = std::min(std::max((int)std::lround((f32)x + 0.5f * fx), 0), w - 1);
            }

            f32 brightness = 0.f;
            for (int c = 0; c < 3; ++c) brightness += rm.at(y, x, c);
            brightness = clampf(brightness / 3.f, 0.f, 1.f);
            // Gated accessors, so the noise plane vanishes with the mask
            // noise-model toggle exactly as the analytic path's does.
            const f32 nsig = std::sqrt(std::max(cfg.noise_alpha_robustness() * brightness +
                                                cfg.noise_beta_robustness(), 0.f));

            f32* o = &feat.at(sy, x, 0);
            for (int c = 0; c < 3; ++c) o[c] = rm.at(y, x, c);
            // stds holds VARIANCE (see local_stats_3x3); the generator fed the
            // network standard deviations, so take the root here too.
            for (int c = 0; c < 3; ++c) o[3 + c] = std::sqrt(std::max(rv.at(y, x, c), 0.f));
            for (int c = 0; c < 3; ++c) o[6 + c] = comp_means.at(qy, qx, c);
            o[9] = fx;
            o[10] = fy;
            o[11] = Mspan;
            o[12] = nsig;
        }
    });
    return feat;
}

// The analytic mask exactly as it has always been. compute_robustness below
// is a thin wrapper that runs the learned refinement on top of whatever this
// returns, so every path through here -- Metal, raw-resolution, the learned
// replacement, the two degenerate early returns -- gets the same treatment
// without each having to remember to ask for it.
// refined_on_gpu is set when the Metal path's rob_refine_mask kernel has
// already applied the learned refinement, so the wrapper below does not apply
// it a second time.
static Image compute_robustness_core(const Image& comp_raw, const RefStats& ref_stats,
                                     const FlowField& flow, int tile_size,
                                     const Config& cfg, Image* s_select_out,
                                     bool* refined_on_gpu, Mask8* out8 = nullptr) {
    if (!cfg.robustness_enabled) {
        Image guide = compute_guide(comp_raw, cfg);
        Image r(guide.h, guide.w, 1);
        std::fill(r.data.begin(), r.data.end(), 1.f);
        // Nothing was scored, so no prior was chosen. Report s2 uniformly so the
        // split masks stay well-formed and still sum to the combined one.
        if (s_select_out) *s_select_out = Image(guide.h, guide.w, 1);
        return r;
    }
    // Empty flow (e.g. grey/align failed) — do not index flow.flow.data()==nullptr.
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0) {
        // Do not fully trust comps when alignment produced no flow (Python has no
        // such bandage; ones here made the mask white and let ghosts through).
        Image guide = compute_guide(comp_raw, cfg);
        Image r(guide.h, guide.w, 1);
        std::fill(r.data.begin(), r.data.end(), 0.f);
        if (s_select_out) *s_select_out = Image(guide.h, guide.w, 1);
        return r;
    }

    // RCam MFM exact robustness (Config::robustness_rcam_enabled): a self-
    // contained ComputeFrameWeight port that REPLACES the standard Eq.5-9 mask,
    // the learned mask, and the earlier rcam approximation. ALL rcam routing is
    // handled here, before the NN / Metal / raw-res dispatch, so rcam can never
    // fall through to those. With rcam_mfm_gpu the §5 operator runs as the
    // rob_rcam_mfm Metal kernel (guides built on the host); otherwise -- and
    // whenever the GPU twin is unavailable -- it runs the VERIFIED CPU operator,
    // which runs on device too. On an empty return (reference guide not built,
    // e.g. robustness toggled on mid-burst) fall through to the standard paths.
    if (cfg.robustness_rcam_enabled) {
        // merge-res: produce the 48MP mask straight into the 8-bit out8 (no 48MP fp32
        // buffer). On success out8 is filled and an empty Image is returned as the
        // "handled" signal (the caller reads out8, not the Image).
        const bool want8 = (cfg.rcam_mfm_merge_res && out8 != nullptr);
        const Image* craw = &comp_raw;
#ifdef __APPLE__
        // Capture path: the Bayer frame is decoded straight into the GPU slot, so
        // comp_raw is a header-only host shell (no pixels). The rcam guide is built
        // on the host, so pull the resident raw back first. (Import path keeps host
        // pixels, so the fetch is skipped.)
        Image comp_host;
        if (comp_raw.data.size() < (size_t)comp_raw.h * (size_t)comp_raw.w &&
            metal_fetch_host_raw(comp_host) &&
            comp_host.h == comp_raw.h && comp_host.w == comp_raw.w)
            craw = &comp_host;
        // merge-res uses the CPU operator (below), which writes the keep weight
        // straight to 8-bit -- no 48MP fp32 mask on GPU or host. The Metal kernel
        // would allocate a 48MP fp32 buffer (the on-device OOM), so skip it here.
        if (cfg.rcam_mfm_gpu && !want8) {
            Image g = compute_robustness_rcam_mfm_metal(*craw, ref_stats, flow,
                                                          tile_size, cfg, s_select_out);
            if (g.h > 0 && g.w > 0) {
                if (cfg.rcam_structure_match)
                    rcam_structure_match_apply(&g, nullptr, *craw, ref_stats, flow, tile_size, cfg);
                rcam_hf_reject_apply(&g, nullptr, ref_stats, flow, tile_size, cfg);
                return g;
            }
            // GPU twin unavailable -> fall through to the CPU operator below.
        }
#endif
        Image r = compute_robustness_rcam_mfm(*craw, ref_stats, flow, tile_size,
                                                cfg, s_select_out, want8 ? out8 : nullptr);
        if (want8) {
            if (out8 && !out8->empty()) {
                if (cfg.rcam_structure_match)
                    rcam_structure_match_apply(nullptr, out8, *craw, ref_stats, flow, tile_size, cfg);
                rcam_hf_reject_apply(nullptr, out8, ref_stats, flow, tile_size, cfg);
                return Image();
            }
        } else if (r.h > 0 && r.w > 0) {
            if (cfg.rcam_structure_match)
                rcam_structure_match_apply(&r, nullptr, *craw, ref_stats, flow, tile_size, cfg);
            rcam_hf_reject_apply(&r, nullptr, ref_stats, flow, tile_size, cfg);
            return r;
        }
    }

    // Learned mask (robustness_nn.h) in place of Eq. 5-9. Tried before both
    // the Metal and CPU analytic paths, and falls through to them whenever the
    // model is absent, fails to load, or the features cannot be built -- so a
    // missing model degrades to the reference behaviour rather than to no mask.
    //
    // Eq. 9's 5x5 minimum is deliberately NOT applied on top. That step exists
    // to spread rejection outward from a pointwise test with no spatial
    // context; this network has a ~30 raw-pixel receptive field and was
    // trained and measured to emit the final per-pixel decision, so dilating
    // it again would double-count and would not match the reported numbers.
    if (cfg.use_neural_robustness && robustness_nn_available()) {
#ifdef __APPLE__
        // See metal_fetch_host_ref_stats: on this path the reference stats are
        // GPU-resident by design, so bring them across before building
        // features from them. One readback per burst, not per frame -- the
        // copy stays in ref_stats.
        RefStats* mutable_stats = const_cast<RefStats*>(&ref_stats);
        if (mutable_stats->means.data.empty() &&
            !metal_fetch_host_ref_stats(*mutable_stats)) {
            // Could not get them; the analytic path below reads the same
            // statistics straight from the GPU and is unaffected.
            return compute_robustness_metal(comp_raw, ref_stats, flow, tile_size,
                                            cfg, s_select_out);
        }
#endif
        // Honour the raw-resolution toggle. Previously this hook ran before the
        // raw-res dispatch and always returned a 3 MP mask, so enabling that
        // setting alongside the learned mask silently did nothing.
        const bool nn_raw = cfg.robustness_raw_resolution_active() &&
                            ref_stats.means_hires.h > 0 &&
                            ref_stats.means_hires.data.size() ==
                                (size_t)ref_stats.means_hires.h *
                                ref_stats.means_hires.w * ref_stats.means_hires.c;
        Image cm_nn;
        {
            Image guide_nn = compute_guide(comp_raw, cfg);
            Image cv_nn;   // variance is not a feature; freed with this scope
            local_stats_3x3(guide_nn, cm_nn, cv_nn);
            if (nn_raw) {
                // Dodgson upscale + flow warp into the reference frame, the
                // same transform the analytic raw-res path applies.
                Image hires = upscale_warp_stats(cm_nn, /*is_ref=*/false, &flow,
                                                 tile_size, cfg.num_threads, false,
                                                 cfg.affine_flow_enabled, cfg.robustness_bicubic_guide);
                cm_nn = std::move(hires);
            }
        }
        const int nh = cm_nn.h, nw = cm_nn.w;
        const int strip_h = kRobustnessNnStripRows + 2 * kRobustnessNnHalo;
        Image nn_mask(nh, nw, 1);
        // Every window is strip_h tall and fully inside the image, so Core ML
        // sees one input shape for the whole burst (no reshape per strip) and
        // the result matches whole-plane inference exactly. An image shorter
        // than one window would make that impossible; there is nothing to
        // save there either, so fall back to the analytic mask.
        bool ok = (nh >= strip_h && nw > 0);
        for (int y0 = 0; ok && y0 < nh; y0 += kRobustnessNnStripRows) {
            const int top = std::min(std::max(y0 - kRobustnessNnHalo, 0), nh - strip_h);
            Image feat = build_robustness_nn_features(ref_stats, cm_nn, flow,
                                                      tile_size, cfg, top, nn_raw);
            Image strip;
            if (feat.h != strip_h || !robustness_nn_infer(feat, strip) ||
                strip.h != strip_h || strip.w != nw) {
                ok = false;
                break;
            }
            const int rows = std::min(kRobustnessNnStripRows, nh - y0);
            for (int r = 0; r < rows; ++r)
                std::memcpy(&nn_mask.at(y0 + r, 0),
                            &strip.at(y0 - top + r, 0),
                            (size_t)nw * sizeof(f32));
        }
        if (ok) {
            // The learned mask makes no s1/s2 choice, so report the strict
            // prior uniformly rather than leaving the split masks undefined.
            if (s_select_out) {
                *s_select_out = Image(nn_mask.h, nn_mask.w, 1);
                std::fill(s_select_out->data.begin(), s_select_out->data.end(), 1.f);
            }
            return nn_mask;
        }
    }

#ifdef __APPLE__
    // Metal GPU path — same Alg. robustness math as the CPU path below. The
    // Metal noise kernel only implements the per-channel model, so when a 1.4
    // single-curve LUT is loaded (Config parity mode) skip Metal and run the
    // VERIFIED CPU path below instead. Robustness then runs on CPU for this
    // frame, but the expensive runtime Monte-Carlo curve build is skipped (the
    // LUT replaces it), so it is not necessarily slower overall. The RCam-form
    // (robustness_rcam_enabled) has Metal twins in BOTH rob_make_mask (guide-res)
    // and rob_make_mask_raw (raw-res) -- and since a Bayer burst always takes the
    // raw-res path (robustness_raw_resolution_active == bayer_mode), the raw-res
    // twin is the one that actually runs on device. So it runs on the GPU here --
    // no host readback, no raw-res host buffers.
    if (!active_noise_lut14().valid) {
        Image gpu = compute_robustness_metal(comp_raw, ref_stats, flow, tile_size, cfg,
                                             s_select_out, refined_on_gpu);
        if (gpu.h > 0 && gpu.w > 0) return gpu;
        return Image();
    }
#endif
    // RCam-form robustness normally uses the raw-res twin, EXCEPT the guide-res
    // combo (robustness_guide_res_bilinear): then RCam R is computed at guide
    // resolution and the MERGE bilinearly upsamples it (RCam MFM sec. 4-5), so
    // it must take the guide-res path below -- exactly as compute_robustness_metal
    // routes (robustness_raw_resolution_active() == bayer && !guide_res_bilinear).
    if (cfg.robustness_raw_resolution_active() ||
        (cfg.robustness_rcam_enabled && !cfg.robustness_guide_res_bilinear)) {
        Image raw_res = compute_robustness_raw_res(comp_raw, ref_stats, flow, tile_size,
                                                    cfg, s_select_out);
        if (raw_res.h > 0 && raw_res.w > 0) return raw_res;
        // Falls through to the guide-resolution path below if the hires ref
        // stats weren't populated (e.g. robustness was off when the burst
        // started).
    }

    // 1.4 single-curve LUT (parity) vs the per-channel runtime model. When the
    // LUT is used the per-channel Monte-Carlo curves are NOT built at all, so
    // the runtime MC cost disappears.
    const NoiseLut14& lut14 = active_noise_lut14();
    const bool use_lut = lut14.valid && !cfg.debug_noise_model_disabled &&
                         !cfg.robustness_perceptual_sqrt;
    // One curve per guide channel (3 for Bayer, matching R/(G1+G2)/2/B; 1
    // otherwise) rather than one curve shared by all channels -- see
    // Config::noise_alpha_ch/noise_beta_ch and make_noise_curves_channel.
    const NoiseCurves* nc_ch[3] = {nullptr, nullptr, nullptr};
    if (!use_lut) {
        if (ref_stats.means.c == 3) {
            for (int ch = 0; ch < 3; ++ch)
                nc_ch[ch] = &mask_noise_curves_channel(cfg, ch);
        } else {
            nc_ch[0] = &mask_noise_curves(cfg);
        }
    }

    Image guide = compute_guide(comp_raw, cfg);
    Image comp_means, comp_vars;
    local_stats_3x3(guide, comp_means, comp_vars);

    const int h = comp_means.h, w = comp_means.w;
    // RCam guide-res combo (sec. 4-5): compute the EXACT ComputeFrameWeight at
    // guide resolution here; the merge bilinearly upsamples R to the merge grid.
    // Twin of the raw-res CPU branch, except the comparison stats are SAMPLED at
    // the warped guide coordinate (comp_vars gives the real min(std_ref,std_comp)).
    const bool rcam = cfg.robustness_rcam_enabled;
    const int nch_g = ref_stats.means.c;
    std::vector<f32> rcam_irr;
    if (rcam) rcam_irr = compute_flow_irregularity(flow);
    Image R_rcam;
    if (rcam) R_rcam = Image(h, w, 1);
    Image d_p(h, w, ref_stats.means.c);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            f32 flow_x = 0.f, flow_y = 0.f;
            int patch_idy = 0, patch_idx = 0;
            // Same sampling as the merge, deliberately: the mask must score
            // the correspondence the merge will actually fetch.
            const bool aff = cfg.affine_flow_enabled && flow.has_affine();
            if (d_p.c == 1) {
                // Full-res guide: guide position IS the raw position.
                patch_idy = y / tile_size;
                patch_idx = x / tile_size;
                if (flow.tile_off_x || flow.tile_off_y) {   // the frame's flow-grid offset
                    patch_idy = offset_tile((f32)y, flow.tile_off_y, tile_size, flow.ny);
                    patch_idx = offset_tile((f32)x, flow.tile_off_x, tile_size, flow.nx);
                }
                if (aff) {
                    flow.sample_affine((f32)y, (f32)x, tile_size, flow_x, flow_y);
                } else if (cfg.rcam_flow_bilinear_active()) {   // merge's smooth field
                    flow.sample_bilinear((f32)y, (f32)x, tile_size, flow_x, flow_y);
                } else {
                    flow_x = flow.dx(patch_idy, patch_idx);
                    flow_y = flow.dy(patch_idy, patch_idx);
                }
            } else {
                // Half-res 3ch guide: raw position is 2*guide+0.5, flow halved.
                patch_idy = (int)((2.f * (f32)y + 0.5f) / (f32)tile_size);
                patch_idx = (int)((2.f * (f32)x + 0.5f) / (f32)tile_size);
                if (flow.tile_off_x || flow.tile_off_y) {   // the frame's flow-grid offset
                    patch_idy = offset_tile(2.f * (f32)y + 0.5f, flow.tile_off_y, tile_size, flow.ny);
                    patch_idx = offset_tile(2.f * (f32)x + 0.5f, flow.tile_off_x, tile_size, flow.nx);
                }
                if (aff) {
                    f32 rdx, rdy;
                    flow.sample_affine(2.f * (f32)y + 0.5f, 2.f * (f32)x + 0.5f,
                                       tile_size, rdx, rdy);
                    flow_x = 0.5f * rdx;
                    flow_y = 0.5f * rdy;
                } else if (cfg.rcam_flow_bilinear_active()) {   // merge's smooth field
                    f32 rdx, rdy;
                    flow.sample_bilinear(2.f * (f32)y + 0.5f, 2.f * (f32)x + 0.5f,
                                         tile_size, rdx, rdy);
                    flow_x = 0.5f * rdx;
                    flow_y = 0.5f * rdy;
                } else {
                    flow_x = 0.5f * flow.dx(patch_idy, patch_idx);
                    flow_y = 0.5f * flow.dy(patch_idy, patch_idx);
                }
            }

            f32 sample_x = (f32)x + flow_x;
            f32 sample_y = (f32)y + flow_y;
            // Global homography: compose H*(comp position) as the merge does.
            // The guide may be half-res (3ch), so convert guide->raw (x2), apply
            // H (raw/lr coords), convert back (/2); the full-res 1ch guide is raw.
            if (flow.has_global_h) {
                f32 hx, hy;
                if (d_p.c == 1) {
                    apply_homography(flow.global_h, sample_x, sample_y, hx, hy);
                    sample_x = hx; sample_y = hy;
                } else {
                    apply_homography(flow.global_h, 2.f * sample_x, 2.f * sample_y, hx, hy);
                    sample_x = 0.5f * hx; sample_y = 0.5f * hy;
                }
            }
            for (int ch = 0; ch < d_p.c; ++ch) {
                // 460-parity: nearest (round) comp sample, not bilinear. But that
                // quantizes the comparison to the nearest guide pixel (~2 raw px),
                // so the mask scores a different correspondence than the merge
                // fetches (exact sub-pixel flow) -> misaligned samples slip
                // through. robustness_guide_res_bilinear samples SMOOTHLY (Dodgson,
                // same interpolant the raw-res stats-warp uses) at the exact
                // position so the mask matches the merge's correspondence.
                const f32 comp = cfg.robustness_guide_res_bilinear
                    ? sample_dogson(comp_means, sample_y, sample_x, ch)
                    : sample_nearest_or_inf(comp_means, sample_y, sample_x, ch);
                const f32 dp = std::isfinite(comp)
                    ? std::fabs(ref_stats.means.at(y, x, ch) - comp)
                    : std::numeric_limits<f32>::infinity();
                d_p.at(y, x, ch) = dp;
            }
            if (rcam) {
                // EXACT MFM ComputeFrameWeight at guide resolution (twin of the
                // raw-res branch; operator in rcam_frame_weight). Comparison stats are
                // SAMPLED warped here with RCam's SampleBicubic (cubic B-spline),
                // matching the fetch the merge will make.
                f32 mr[3], mc[3], rv[3], cv[3], nv[3];
                const int ncl = std::min(nch_g, 3);
                f32 ref_var_sum = 0.f, noise_var_sum = 0.f;
                for (int ch = 0; ch < ncl; ++ch) {
                    const f32 r = ref_stats.means.at(y, x, ch);
                    const f32 c = sample_bicubic(comp_means, sample_y, sample_x, ch);
                    const f32 cvar = sample_bicubic(comp_vars, sample_y, sample_x, ch);
                    mr[ch] = r;
                    mc[ch] = std::isfinite(c) ? c : 1e15f;                 // OOB comp -> huge diff
                    rv[ch] = ref_stats.stds.at(y, x, ch);
                    cv[ch] = std::isfinite(cvar) ? cvar : rv[ch];          // OOB comp var -> ref var
                    nv[ch] = std::max(guide_noise_var(cfg, nch_g, ch, std::max(r, 0.f)), 1e-12f);
                    ref_var_sum += rv[ch];
                    noise_var_sum += nv[ch];
                }
                const f32 inv_ncl = 1.f / (f32)std::max(1, ncl);
                const f32 ref_std = std::sqrt(std::max(0.f, ref_var_sum * inv_ncl));
                const f32 min_std = std::sqrt(std::max(0.f, noise_var_sum * inv_ncl));
                const bool textured = ref_std > cfg.rcam_tex_gate * min_std;
                const size_t pidx = (size_t)patch_idy * flow.nx + patch_idx;
                const f32 irr = (pidx < rcam_irr.size()) ? rcam_irr[pidx] : 0.f;
                const f32 boost = (textured && irr > cfg.rcam_irr_gate) ? cfg.rcam_boost : 1.f;
                R_rcam.at(y, x, 0) = rcam_frame_weight(mr, mc, rv, cv, nv, ncl,
                                                       cfg.rcam_filter_var_scale,
                                                       cfg.rcam_mult, cfg.rcam_thresh, boost);
            }
        }
    }

    Image d_sq, sigma_sq, d_sq_ch, sigma_sq_ch;
    // 1.4 parity: use the LUT's exact single-curve correction, else per-channel.
    if (cfg.robustness_perceptual_sqrt)
        // Guide is already sqrt space; score d and sigma there (from scratch).
        apply_noise_model_perceptual(d_p, ref_stats.means, ref_stats.stds, cfg,
                                     d_sq, sigma_sq, &d_sq_ch, &sigma_sq_ch);
    else if (use_lut)
        apply_noise_model_1p4(d_p, ref_stats.means, ref_stats.stds, lut14, d_sq, sigma_sq);
    else
        apply_noise_model(d_p, ref_stats.means, ref_stats.stds, nc_ch, d_sq, sigma_sq,
                          cfg.robustness_guide_sqrt_active(), &d_sq_ch, &sigma_sq_ch);
    // HF-artifact rejection needs the per-tile irregular-motion flags (the r_Mt
    // test); request them from compute_s only when the feature is on.
    std::vector<uint32_t> motion_irregular;
    std::vector<f32> S = compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2,
                                   cfg.hf_artifact_removal_enabled ? &motion_irregular
                                                                   : nullptr);
    if (!cfg.hf_artifact_removal_enabled)
        motion_irregular.assign(S.size(), 0u);
    const bool have_hf_loss = !ref_stats.hf_loss.data.empty();

    // Per-channel robustness (ISA, Config::robustness_per_channel). Default off
    // => a single channel-summed weight (Wronski Eq. 6), exactly as before.
    const int nmc = ref_stats.means.c;
    const bool per_channel = cfg.robustness_per_channel &&
                             (d_sq_ch.c == nmc && sigma_sq_ch.c == nmc &&
                              d_sq_ch.h == h && d_sq_ch.w == w);
    const int rch = per_channel ? nmc : 1;
    Image R(h, w, rch);
    if (s_select_out) *s_select_out = Image(h, w, 1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int patch_idy, patch_idx;
            if (ref_stats.means.c == 3) {
                patch_idy = (int)((2.f * (f32)y + 0.5f) / (f32)tile_size);
                patch_idx = (int)((2.f * (f32)x + 0.5f) / (f32)tile_size);
                if (flow.tile_off_x || flow.tile_off_y) {   // the frame's flow-grid offset
                    patch_idy = offset_tile(2.f * (f32)y + 0.5f, flow.tile_off_y, tile_size, flow.ny);
                    patch_idx = offset_tile(2.f * (f32)x + 0.5f, flow.tile_off_x, tile_size, flow.nx);
                }
            } else {
                patch_idy = y / tile_size;
                patch_idx = x / tile_size;
                if (flow.tile_off_x || flow.tile_off_y) {
                    patch_idy = offset_tile((f32)y, flow.tile_off_y, tile_size, flow.ny);
                    patch_idx = offset_tile((f32)x, flow.tile_off_x, tile_size, flow.nx);
                }
            }
            const size_t pidx = (size_t)patch_idy * flow.nx + patch_idx;
            f32 s = S[pidx];
            f32 sig = sigma_sq.at(y, x);
            // Block matching found two near-equal minima here, so the offset it
            // picked is not distinguishable from at least one other. Demote to
            // the strict prior. This is the one input to the mask that does not
            // come from the image residual, which matters because the residual
            // cannot see this failure: the wrong offset was selected precisely
            // for producing a small difference.
            const bool match_ambiguous =
                cfg.flow_reject_ambiguous_enabled &&
                pidx < flow.match_ambiguous.size() &&
                flow.match_ambiguous[pidx] != 0u;
            if (match_ambiguous) s = std::min(s, cfg.r_s1);
            // HF-artifact rejection: force R=0 where the reference patch is
            // almost entirely high-frequency (hf_loss above threshold) AND the
            // local flow field is irregular (same r_Mt test as the motion
            // prior). Both required -- hair tracks cleanly (irregular=0), a noisy
            // flat wall has no real HF signal (hf_loss~0). Here the mask loop and
            // hf_loss share the guide grid, so (y,x) indexes it directly.
            bool hf_reject = false;
            if (cfg.hf_artifact_removal_enabled && have_hf_loss &&
                pidx < motion_irregular.size() && motion_irregular[pidx] != 0u &&
                y < ref_stats.hf_loss.h && x < ref_stats.hf_loss.w) {
                hf_reject = ref_stats.hf_loss.at(y, x) > cfg.hf_variance_loss_threshold;
            }
            // Geometry-aware rejection (Config::motion_geom_reject_enabled):
            // reject where the per-tile TRANSLATION is a poor model of the local
            // motion. E = flow-gradient * offset-from-tile-centre (within-tile
            // motion variation, from neighbouring tile vectors), weighted by the
            // reference gradient so only visible-edge errors reject. Inert under
            // translation (flow gradient ~ 0). Validated on APC bursts.
            bool geom_reject = false;
            if (cfg.motion_geom_reject_enabled && flow.ny >= 3 && flow.nx >= 3) {
                auto clt = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
                const int ptu = clt(patch_idy - 1, flow.ny), ptd = clt(patch_idy + 1, flow.ny);
                const int pxl = clt(patch_idx - 1, flow.nx), pxr = clt(patch_idx + 1, flow.nx);
                const f32 inv2ts = 1.f / (2.f * (f32)tile_size);
                f32 gdxdx = (flow.dx(patch_idy, pxr) - flow.dx(patch_idy, pxl)) * inv2ts;
                f32 gdydx = (flow.dy(patch_idy, pxr) - flow.dy(patch_idy, pxl)) * inv2ts;
                f32 gdxdy = (flow.dx(ptd, patch_idx) - flow.dx(ptu, patch_idx)) * inv2ts;
                f32 gdydy = (flow.dy(ptd, patch_idx) - flow.dy(ptu, patch_idx)) * inv2ts;
                // Affine-aware: the merge compensates the measured Jacobian
                // (per-raw-px gradient J/ts), so test only the residual.
                if (cfg.affine_flow_enabled && flow.has_affine()) {
                    const f32* Jm = &flow.affine_jac[pidx * 4];
                    const f32 its = 1.f / (f32)tile_size;
                    gdxdx -= Jm[0] * its; gdxdy -= Jm[1] * its;
                    gdydx -= Jm[2] * its; gdydy -= Jm[3] * its;
                }
                const f32 sc = (ref_stats.means.c == 3) ? 2.f : 1.f;
                const f32 rawx = sc * (f32)x + 0.5f * (sc - 1.f);
                const f32 rawy = sc * (f32)y + 0.5f * (sc - 1.f);
                const f32 u = rawx - ((f32)patch_idx + 0.5f) * (f32)tile_size;
                const f32 v = rawy - ((f32)patch_idy + 0.5f) * (f32)tile_size;
                const f32 ex = gdxdx * u + gdxdy * v, ey = gdydx * u + gdydy * v;
                const f32 Emag = std::sqrt(ex * ex + ey * ey);
                const int xl = std::max(0, x - 1), xr = std::min(w - 1, x + 1);
                const int yu = std::max(0, y - 1), yd = std::min(h - 1, y + 1);
                const f32 gix = 0.5f * (ref_stats.means.at(y, xr, 0) - ref_stats.means.at(y, xl, 0)) / sc;
                const f32 giy = 0.5f * (ref_stats.means.at(yd, x, 0) - ref_stats.means.at(yu, x, 0)) / sc;
                const f32 gmag = std::sqrt(gix * gix + giy * giy);
                // Absolute criterion (|grad I| * |E|): preserves the good-light
                // behaviour exactly -- the bright-scene rejections you already get
                // stay. ALWAYS applied.
                geom_reject = (gmag * Emag) > cfg.motion_geom_reject_threshold;
                // Relative (exposure-invariant) criterion ADDED on top: contrast
                // (|grad g|/g, noise-floor-subtracted) * |E|. This is what catches
                // the low-light misalignments the absolute form misses (its
                // gradient shrinks in dim scenes). Union, so nothing good-light is
                // lost. bri = local guide mean; nsig = per-raw-pixel guide noise
                // sigma (same 1/sc units as gmag). See types.h.
                if (!geom_reject && cfg.motion_geom_relative) {
                    const f32 bri = guide_brightness(ref_stats.means, y, x);
                    const f32 nsig = std::sqrt(guide_noise_var(cfg, ref_stats.means.c, 0, bri)) / sc;
                    const f32 gmag_dn = std::max(0.f, gmag - cfg.motion_geom_noise_floor_mult * nsig);
                    geom_reject = (gmag_dn / (bri + 1e-4f)) * Emag >
                                  cfg.motion_geom_reject_threshold_relative;
                }
            }
            const bool hard_reject = geom_reject || hf_reject;
            if (hard_reject) {
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = 0.f;
            } else if (rcam) {
                // RCam guide-res weight precomputed above (sec. 4-5). Single
                // channel-summed R, broadcast to every output channel.
                const f32 r_val = R_rcam.at(y, x, 0);
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = r_val;
            } else if (per_channel) {
                for (int ch = 0; ch < rch; ++ch) {
                    f32 sc2 = sigma_sq_ch.at(y, x, ch);
                    f32 rc = clampf(s * std::exp(-d_sq_ch.at(y, x, ch) / sc2) - cfg.r_t, 0.f, 1.f);
                    if (!std::isfinite(rc)) rc = 0.f;
                    R.at(y, x, ch) = rc;
                }
            } else {
                f32 r_val = clampf(s * std::exp(-d_sq.at(y, x) / sig) - cfg.r_t, 0.f, 1.f);
                if (!std::isfinite(r_val)) r_val = 0.f;
                for (int ch = 0; ch < rch; ++ch) R.at(y, x, ch) = r_val;
            }
            if (s_select_out) s_select_out->at(y, x) = (s <= cfg.r_s1) ? 1.f : 0.f;
        }
    }
    // Eq. 9 min. R is ALREADY at guide resolution here, so the dilate runs
    // directly on it (no 2x2 reduce -- that is the raw-res path's job). RCam's
    // dilate pass (sec. 4) GROWS rejection by the weighted 5x5 sum/3 at guide
    // resolution, blended by rcam_dilate_soft; the merge then bilinearly
    // upsamples. Non-RCam keeps the hard Eq.9 5x5 min.
    if (rcam) return local_min_5x5_grow_direct(R, cfg.rcam_dilate_soft);
    return local_min_5x5(R);
}

// ======================= learned refinement (Config::
// robustness_refine_nn_enabled) ===========================================
//
// See stages.h for the channel contract and types.h for why this stage
// exists at all. The short version: Eq. 5-9 decides from a photometric
// statistic, and the residual misalignment left by ONE FLOW VECTOR PER TILE
// under rotation or parallax makes that statistic more confident, not less
// -- sigma picks up the edge's own texture faster than d picks up a
// fraction-of-a-pixel shift. Everything below is in service of handing a
// network the geometric evidence instead, and of making sure it can only
// ever subtract.

std::vector<f32> robustness_motion_prior(const FlowField& flow, const Config& cfg) {
    return compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2);
}

void robustness_correspondence(const Image& ref_means, const Image& ref_vars,
                               const Image& comp_means, const FlowField& flow,
                               int tile_size, bool raw_res, const Config& cfg,
                               Image& d_sq, Image& sigma_sq) {
    d_sq = Image(); sigma_sq = Image();
    if (ref_means.h <= 0 || ref_means.w <= 0 || ref_means.c <= 0) return;
    if (comp_means.c != ref_means.c) return;
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0) return;

    Image d_p(ref_means.h, ref_means.w, ref_means.c);
    parallel_rows(ref_means.h, cfg.num_threads, [&](int y) {
        for (int x = 0; x < ref_means.w; ++x) {
            f32 fx = 0.f, fy = 0.f;
            if (!raw_res) {
                // Nearest tile, and the displacement halved into guide units:
                // the same sampling compute_robustness_core uses, because the
                // mask has to score the correspondence the MERGE will fetch.
                if (cfg.affine_flow_enabled && flow.has_affine()) {
                    f32 rdx, rdy;
                    flow.sample_affine(2.f * (f32)y + 0.5f, 2.f * (f32)x + 0.5f,
                                       tile_size, rdx, rdy);
                    fx = 0.5f * rdx;
                    fy = 0.5f * rdy;
                } else {
                    const int pty = std::min(flow.ny - 1,
                        std::max(0, (int)((2.f * (f32)y + 0.5f) / (f32)tile_size)));
                    const int ptx = std::min(flow.nx - 1,
                        std::max(0, (int)((2.f * (f32)x + 0.5f) / (f32)tile_size)));
                    fx = 0.5f * flow.dx(pty, ptx);
                    fy = 0.5f * flow.dy(pty, ptx);
                }
            }
            // Global homography: compose H into the comp sample position (guide
            // is half-res here, so x2 to raw / apply H / /2 back), matching the
            // merge. Only on the !raw_res (guide) branch.
            f32 s_x = (f32)x + fx, s_y = (f32)y + fy;
            if (!raw_res && flow.has_global_h) {
                f32 hx, hy;
                apply_homography(flow.global_h, 2.f * s_x, 2.f * s_y, hx, hy);
                s_x = 0.5f * hx; s_y = 0.5f * hy;
            }
            for (int ch = 0; ch < ref_means.c; ++ch) {
                const f32 cv = raw_res
                    ? comp_means.at(y, x, ch)
                    // 460-parity: nearest (round) comp sample, not bilinear.
                    : sample_nearest_or_inf(comp_means, s_y, s_x, ch);
                d_p.at(y, x, ch) = std::isfinite(cv)
                    ? std::fabs(ref_means.at(y, x, ch) - cv)
                    : std::numeric_limits<f32>::infinity();
            }
        }
    });
    const NoiseLut14& lut14 = active_noise_lut14();
    if (cfg.robustness_perceptual_sqrt) {
        // Guide already sqrt space (keeps the refine feature builder consistent
        // with the analytic mask under the flag).
        apply_noise_model_perceptual(d_p, ref_means, ref_vars, cfg, d_sq, sigma_sq,
                                     nullptr, nullptr);
    } else if (lut14.valid && !cfg.debug_noise_model_disabled) {
        apply_noise_model_1p4(d_p, ref_means, ref_vars, lut14, d_sq, sigma_sq);
    } else {
        const NoiseCurves* nc_ch[3] = {nullptr, nullptr, nullptr};
        if (ref_means.c == 3)
            for (int ch = 0; ch < 3; ++ch) nc_ch[ch] = &mask_noise_curves_channel(cfg, ch);
        else
            nc_ch[0] = &mask_noise_curves(cfg);
        apply_noise_model(d_p, ref_means, ref_vars, nc_ch, d_sq, sigma_sq,
                          cfg.robustness_guide_sqrt_active());
    }
}

static_assert(RR_CHANNELS == kRobustnessRefineChannels,
              "robustness_refine_shared.h and types.h disagree on the channel "
              "count; the trained weights match one of them");

Image build_robustness_refine_features(const RefStats& ref_stats,
                                       const Image& comp_means, const Image& R,
                                       const Image& d_sq, const Image& sigma_sq,
                                       const FlowField& flow, int tile_size,
                                       const Config& cfg, int y0, int strip_h) {
    if (R.h <= 0 || R.w <= 0 || strip_h <= 0) return Image();
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0) return Image();

    // Which set of reference statistics this mask was made from. Decided by
    // matching R's own dimensions rather than by reading the toggle, for the
    // same reason merge.cpp does: the raw-resolution path silently falls back
    // to guide resolution when the hires stats are missing, so the flag is not
    // the authority on what actually ran.
    const bool raw_res = (R.h != ref_stats.means.h || R.w != ref_stats.means.w);
    const Image& rm = raw_res ? ref_stats.means_hires : ref_stats.means;
    const Image& rv = raw_res ? ref_stats.stds_hires : ref_stats.stds;
    if (rm.h != R.h || rm.w != R.w || rm.c < 1) return Image();
    // Dimensions are not enough: on the Metal path RefStats can carry shape
    // with the pixel vectors empty (the statistics stay GPU-resident), and
    // indexing that reads off the end of an empty vector on every pixel.
    if (rm.data.size() < (size_t)rm.h * rm.w * rm.c ||
        rv.data.size() < (size_t)rv.h * rv.w * rv.c)
        return Image();
    if (comp_means.c != rm.c || comp_means.h <= 0 || comp_means.w <= 0) return Image();
    if (d_sq.h != R.h || d_sq.w != R.w || sigma_sq.h != R.h || sigma_sq.w != R.w)
        return Image();

    const int h = R.h, w = R.w, nch = rm.c;
    // Raw pixels per feature pixel. Every length reaching rr_features is
    // converted with it, so |E| here and motion_geom_reject_threshold there
    // are the same quantity.
    // Raw pixels per guide pixel. The FFT guide is already the raw lattice, so
    // it is 1 there for the same reason the upscaled path is 1: the feature
    // builder's lengths and gradients are in RAW pixels either way, which is
    // what makes them comparable with motion_geom_reject_threshold.
    const f32 sc = (raw_res || cfg.robustness_fft_guide_active()) ? 1.f : 2.f;
    const f32 inv2ts = 1.f / (2.f * (f32)tile_size);

    const std::vector<f32> S = compute_s(flow, cfg.r_Mt, cfg.r_s1, cfg.r_s2);

    // ---- two scalar luma planes for the strip, built once -----------------
    // Everything spatial in rr_features -- the gradient, the 3x3 structure
    // tensor, the Laplacian, the local mean residual -- would otherwise
    // re-read nch interleaved channels for every tap, which is ~200 scattered
    // loads per output pixel and, measured, 1.8 s per 3 MP frame against
    // 0.27 s this way. The Metal kernel does gather per thread instead: on a
    // GPU the scattered reads are cheap and a prepass would cost a buffer.
    //
    // The comparison plane is sampled WHERE THE FLOW POINTS, which is also a
    // correctness fix: the local mean residual previously differenced the
    // reference against the comparison frame at the same coordinate, with no
    // flow applied at all, so channel 19 was measuring the scene's global
    // motion rather than the residual after alignment.
    //
    // Two rows of margin: the structure tensor evaluates a gradient at y+-1,
    // and that gradient reaches y+-2.
    const int MARGIN = 2;
    const int lum_h = strip_h + 2 * MARGIN;
    std::vector<f32> refl((size_t)lum_h * w), cmpl((size_t)lum_h * w);
    // Divide rather than multiply by a reciprocal: rr_luma in the shared header
    // divides, and the two differ by up to one ULP. Measured, that alone was
    // the entire disagreement between this path and the GPU one on 28 of 3.28
    // million pixels, so matching it is free and makes the parity check exact
    // enough to be worth trusting.
    const f32 fnch = (f32)nch;
    parallel_rows(lum_h, cfg.num_threads, [&](int ly) {
        const int y = std::min(std::max(y0 - MARGIN + ly, 0), h - 1);
        f32* rrow = &refl[(size_t)ly * w];
        f32* crow = &cmpl[(size_t)ly * w];
        for (int x = 0; x < w; ++x) {
            f32 s = 0.f;
            for (int c = 0; c < nch; ++c) s += rm.at(y, x, c);
            rrow[x] = s / fnch;

            f32 cs = 0.f;
            bool ok = true;
            if (raw_res) {
                // upscale_warp_stats already applied the flow when building
                // the hires comparison statistics, so the correct sample sits
                // at (y,x) and shifting again would double-apply it.
                for (int c = 0; c < nch; ++c) cs += comp_means.at(y, x, c);
            } else {
                const f32 rawy = sc * (f32)y + 0.5f * (sc - 1.f);
                const f32 rawx = sc * (f32)x + 0.5f * (sc - 1.f);
                auto cl0 = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
                const int pty = cl0((int)((rawy + 0.5f) / (f32)tile_size), flow.ny);
                const int ptx = cl0((int)((rawx + 0.5f) / (f32)tile_size), flow.nx);
                const f32 fyg = 0.5f * flow.dy(pty, ptx);
                const f32 fxg = 0.5f * flow.dx(pty, ptx);
                for (int c = 0; c < nch; ++c) {
                    const f32 v = sample_bilinear_or_inf(comp_means, (f32)y + fyg,
                                                         (f32)x + fxg, c);
                    if (!std::isfinite(v)) { ok = false; break; }
                    cs += v;
                }
            }
            // The flow points outside the comparison frame. Eq. 6 gives that
            // pixel d = inf and R = 0, so the refinement has nothing left to
            // take; matching the reference makes the residual zero rather than
            // infinite, which keeps the features finite.
            crow[x] = ok ? cs / fnch : rrow[x];
        }
    });
    auto plane_at = [&](const std::vector<f32>& p, int sy, int x) -> f32 {
        const int ly = std::min(std::max(sy + MARGIN, 0), lum_h - 1);
        return p[(size_t)ly * w + (size_t)std::min(std::max(x, 0), w - 1)];
    };

    Image feat(strip_h, w, kRobustnessRefineChannels);
    parallel_rows(strip_h, cfg.num_threads, [&](int sy) {
        const int y = std::min(std::max(y0 + sy, 0), h - 1);
        // The affine fit is per TILE and identical for every pixel in it, and
        // x advances along a row, so it changes only every tile_size/sc pixels.
        int aff_ty = -1, aff_tx = -1;
        RefineAffine aff{};
        for (int x = 0; x < w; ++x) {
            RefineInputs in;
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j)
                    in.refl[i][j] = plane_at(refl, sy + i - 2, x + j - 2);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    in.cmpl[i][j] = plane_at(cmpl, sy + i - 1, x + j - 1);

            // ---- tile addressing. Nearest tile, deliberately: this is the
            // vector the merge will actually fetch with, and the quantity
            // being judged is how badly THAT vector misrepresents the motion
            // inside its own tile. Smoothing it between tile centres would
            // describe a flow field the merge does not use.
            const f32 rawy = sc * (f32)y + 0.5f * (sc - 1.f);
            const f32 rawx = sc * (f32)x + 0.5f * (sc - 1.f);
            auto clt = [](int a, int hi) { return a < 0 ? 0 : (a >= hi ? hi - 1 : a); };
            const int pty = clt((int)((rawy + 0.5f) / (f32)tile_size), flow.ny);
            const int ptx = clt((int)((rawx + 0.5f) / (f32)tile_size), flow.nx);
            const size_t pidx = (size_t)pty * flow.nx + ptx;
            const int ptu = clt(pty - 1, flow.ny), ptd = clt(pty + 1, flow.ny);
            const int pxl = clt(ptx - 1, flow.nx), pxr = clt(ptx + 1, flow.nx);

            in.R = R.at(y, x);
            in.d_sq = d_sq.at(y, x);
            in.sigma_sq = sigma_sq.at(y, x);
            f32 noise_var_sum = 0.f;
            for (int c = 0; c < nch; ++c)
                noise_var_sum += guide_noise_var(cfg, nch, c, rm.at(y, x, c));
            in.noise_var_sum = noise_var_sum;
            // Free here: the reference variances are already to hand. See
            // RefineInputs::sigma_ms_sq for why it is worth a channel.
            f32 sigma_ms_sq = 0.f;
            for (int c = 0; c < nch; ++c) sigma_ms_sq += rv.at(y, x, c);
            in.sigma_ms_sq = sigma_ms_sq;
            in.gdxdx = (flow.dx(pty, pxr) - flow.dx(pty, pxl)) * inv2ts;
            in.gdydx = (flow.dy(pty, pxr) - flow.dy(pty, pxl)) * inv2ts;
            in.gdxdy = (flow.dx(ptd, ptx) - flow.dx(ptu, ptx)) * inv2ts;
            in.gdydy = (flow.dy(ptd, ptx) - flow.dy(ptu, ptx)) * inv2ts;
            in.u = rawx - ((f32)ptx + 0.5f) * (f32)tile_size;
            in.v = rawy - ((f32)pty + 0.5f) * (f32)tile_size;
            in.tile_size = (f32)tile_size;

            // Twin of the block in rr_gather; FlowField::flow is already the
            // (ty*nx+tx)*2 layout rr_fit_affine expects, so the two read the
            // same numbers and the GPU parity check covers this too.
            if (pty != aff_ty || ptx != aff_tx) {
                rr_fit_affine(flow.flow.data(), flow.ny, flow.nx, pty, ptx,
                              (f32)tile_size, &aff);
                aff_ty = pty; aff_tx = ptx;
            }
            in.aEx = flow.dx(pty, ptx) - (aff.a11 * in.u + aff.a12 * in.v + aff.t1);
            in.aEy = flow.dy(pty, ptx) - (aff.a21 * in.u + aff.a22 * in.v + aff.t2);
            in.a_res = aff.res;
            in.a_rot = (aff.a21 - aff.a12) * (f32)tile_size;
            in.a_div = (aff.a11 + aff.a22) * (f32)tile_size;

            f32 mnx = std::numeric_limits<f32>::infinity(), mny = mnx;
            f32 mxx = -mnx, mxy = -mnx;
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j) {
                    const int yy = pty + i, xx = ptx + j;
                    if (yy < 0 || yy >= flow.ny || xx < 0 || xx >= flow.nx) continue;
                    const f32 vx = flow.dx(yy, xx), vy = flow.dy(yy, xx);
                    mnx = std::min(mnx, vx); mxx = std::max(mxx, vx);
                    mny = std::min(mny, vy); mxy = std::max(mxy, vy);
                }
            const f32 spx = (mxx > mnx) ? (mxx - mnx) : 0.f;
            const f32 spy = (mxy > mny) ? (mxy - mny) : 0.f;
            in.Mspan = std::sqrt(spx * spx + spy * spy);

            f32 s_prior = S[pidx];
            if (cfg.flow_reject_ambiguous_enabled &&
                pidx < flow.match_ambiguous.size() && flow.match_ambiguous[pidx] != 0u)
                s_prior = std::min(s_prior, cfg.r_s1);
            in.s_prior = s_prior;
            in.sc = sc;
            in.nch = nch;
            in.alpha = cfg.noise_alpha_robustness();
            in.beta = cfg.noise_beta_robustness();
            in.geom_relative = cfg.motion_geom_relative ? 1 : 0;
            in.geom_threshold = cfg.motion_geom_reject_threshold;
            in.geom_threshold_rel = cfg.motion_geom_reject_threshold_relative;
            in.geom_noise_mult = cfg.motion_geom_noise_floor_mult;

            rr_features(&in, &feat.at(sy, x, 0));
        }
    });
    return feat;
}

bool apply_robustness_refinement(Image& R, const Image& comp_raw,
                                 const RefStats& ref_stats, const FlowField& flow,
                                 int tile_size, const Config& cfg,
                                 float* changed_frac) {
    if (changed_frac) *changed_frac = 0.f;
    if (!cfg.robustness_refine_nn_enabled) return false;
    // The network's input normalisation was fitted on the DECIMATED guide: three
    // channels, sqrt domain, sc = 2. The FFT guide is one channel, linear, sc = 1,
    // so the same features arrive on a different scale and the network is being
    // asked about inputs it has never seen. Measured on the merged image, that
    // configuration is slightly WORSE than not refining at all (-0.12 dB at
    // 2.1 px of flow error, against +2.9 dB on the guide it was trained for), so
    // declining is the honest behaviour until it is retrained against this guide.
    // Not silent: this is the one combination where the toggle cannot be obeyed,
    // and it says so here rather than quietly producing a meaningless mask.
    if (cfg.robustness_fft_guide_active()) return false;
    if (R.h <= 0 || R.w <= 0 || R.c != 1) return false;
    // compute_robustness_metal returns dimensions with no pixels when the mask
    // stays GPU-resident for the merge. Nothing on the host can refine that --
    // and nothing needs to, because the GPU path refines in its own kernel; the
    // only way to arrive here with an empty mask is that kernel being absent,
    // in which case leaving R alone is the correct fail-closed behaviour.
    if (R.data.size() < (size_t)R.h * (size_t)R.w) return false;
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty() || tile_size <= 0) return false;
    if (!robustness_refine_available()) return false;

#ifdef __APPLE__
    // The Metal path keeps the reference statistics on the GPU; bring them
    // across once per burst, exactly as the replacement network's caller does.
    if (ref_stats.means.data.empty()) {
        RefStats* mutable_stats = const_cast<RefStats*>(&ref_stats);
        if (!metal_fetch_host_ref_stats(*mutable_stats)) return false;
    }
#endif
    const bool raw_res = (R.h != ref_stats.means.h || R.w != ref_stats.means.w);
    const Image& rm = raw_res ? ref_stats.means_hires : ref_stats.means;
    const Image& rv = raw_res ? ref_stats.stds_hires : ref_stats.stds;
    if (rm.h != R.h || rm.w != R.w) return false;
    if (rm.data.size() < (size_t)rm.h * rm.w * rm.c ||
        rv.data.size() < (size_t)rv.h * rv.w * rv.c)
        return false;

    // Comparison statistics on the same lattice as R, by the same route the
    // mask took to get there.
    Image comp_means;
    {
        Image guide = compute_guide(comp_raw, cfg);
        Image comp_vars;
        local_stats_3x3(guide, comp_means, comp_vars);
        if (raw_res)
            comp_means = upscale_warp_stats(comp_means, /*is_ref=*/false, &flow,
                                            tile_size, cfg.num_threads, false,
                                            cfg.affine_flow_enabled, cfg.robustness_bicubic_guide);
    }
    if (comp_means.h <= 0 || comp_means.w <= 0) return false;

    // Eq. 6 again, for the two channels that have to be the mask's own
    // numbers rather than a reimplementation of them.
    Image d_sq, sigma_sq;
    robustness_correspondence(rm, rv, comp_means, flow, tile_size, raw_res, cfg,
                              d_sq, sigma_sq);
    if (d_sq.h != rm.h || sigma_sq.h != rm.h) return false;

    // Strips, for the same reason the replacement network uses them: the
    // weights are negligible but the activations are not, and this pipeline
    // is already close enough to the footprint limit that a gigabyte of
    // intermediates is a jetsam kill rather than a slowdown.
    const int strip_rows = kRobustnessRefineStripRows;
    const int halo = kRobustnessRefineHalo;
    const int strip_h = strip_rows + 2 * halo;
    if (R.h < strip_h) return false;

    Image refined(R.h, R.w, 1);
    const f32 kappa = clampf(cfg.robustness_refine_max_reduction, 0.f, 1.f);
    const f32 dead = clampf(cfg.robustness_refine_deadzone, 0.f, 1.f);
    const f32 gate = std::max(0.f, cfg.robustness_refine_gate_px);
    const f32 reg_gate = std::max(0.f, cfg.robustness_refine_regional_gate_px);

    // Regional misalignment, one value per tile, from the same rr_fit_affine the
    // kernel runs. Per tile rather than per pixel is not an approximation here:
    // the quantity is a property of the tile neighbourhood, so every pixel in a
    // tile shares it by construction, and the kernel computing it inline gets
    // bit-identical numbers from the same function.
    std::vector<f32> tile_reg;
    if (reg_gate > 0.f && flow.ny > 0 && flow.nx > 0) {
        tile_reg.resize((size_t)flow.ny * flow.nx);
        parallel_rows(flow.ny, cfg.num_threads, [&](int ty) {
            for (int tx = 0; tx < flow.nx; ++tx) {
                RefineAffine aff{};
                rr_fit_affine(flow.flow.data(), flow.ny, flow.nx, ty, tx,
                              (f32)tile_size, &aff);
                tile_reg[(size_t)ty * flow.nx + tx] = aff.reg;
            }
        });
    }
    size_t changed = 0;

    for (int y0 = 0; y0 < R.h; y0 += strip_rows) {
        const int top = std::min(std::max(y0 - halo, 0), R.h - strip_h);
        Image feat = build_robustness_refine_features(ref_stats, comp_means, R, d_sq,
                                                      sigma_sq, flow, tile_size, cfg,
                                                      top, strip_h);
        Image q;
        if (feat.h != strip_h || !robustness_refine_infer(feat, q) ||
            q.h != strip_h || q.w != R.w) {
            // Any failure leaves R exactly as the analytic mask produced it.
            return false;
        }
        const int rows = std::min(strip_rows, R.h - y0);
        for (int r = 0; r < rows; ++r) {
            const f32* qp = &q.at(y0 - top + r, 0);
            const f32* rp = &R.at(y0 + r, 0);
            f32* op = &refined.at(y0 + r, 0);
            // The gate reads the same feature channel the kernel reads, out of
            // the plane already built above, so the two paths cannot disagree
            // about which pixels the stage is allowed to touch.
            const f32* gp = &feat.at(y0 - top + r, 0, RR_CH_AEMAG);
            // Same tile addressing rr_gather uses, so the two paths gate the
            // same pixels.
            const f32 sc_g = (ref_stats.means.c == 3) ? 2.f : 1.f;
            const f32 rawy_g = sc_g * (f32)(y0 + r) + 0.5f * (sc_g - 1.f);
            const int pty_g = std::min(std::max((int)((rawy_g + 0.5f) / (f32)tile_size), 0),
                                       flow.ny - 1);
            for (int x = 0; x < R.w; ++x) {
                if (!tile_reg.empty()) {
                    const f32 rawx_g = sc_g * (f32)x + 0.5f * (sc_g - 1.f);
                    const int ptx_g = std::min(
                        std::max((int)((rawx_g + 0.5f) / (f32)tile_size), 0),
                        flow.nx - 1);
                    if (tile_reg[(size_t)pty_g * flow.nx + ptx_g] < reg_gate) {
                        op[x] = rp[x];
                        continue;
                    }
                }
                if (gate > 0.f && gp[(size_t)x * feat.c] < gate) {
                    op[x] = rp[x];
                    continue;
                }
                // q is confidence that the pixel should be KEPT. Every part of
                // this is deliberate: the reduction is bounded by kappa, it
                // MULTIPLIES R rather than replacing it (so R == 0 stays 0 and
                // the network can never resurrect a pixel Eq. 5-9 rejected),
                // and anything inside the dead zone passes through bit for bit
                // so the stage stays a sparse correction rather than a new
                // mask wearing the old one as a hat.
                const f32 drop = 1.f - clampf(qp[x], 0.f, 1.f);
                if (drop <= dead) { op[x] = rp[x]; continue; }
                op[x] = rp[x] * (1.f - kappa * drop);
                if (rp[x] > 0.f && op[x] != rp[x]) ++changed;
            }
        }
    }
    R = std::move(refined);
    if (changed_frac)
        *changed_frac = (f32)((double)changed / ((double)R.h * (double)R.w));
    return true;
}

Image compute_robustness(const Image& comp_raw, const RefStats& ref_stats,
                         const FlowField& flow, int tile_size, const Config& cfg,
                         Image* s_select_out, Mask8* out8) {
    // RCam robustness toggle: RCam 6.3.017 MFM's per-frame weight (core/rob63s), guide resolution, read by the merge
    // as RCam 6.3's merge shader does (Config::rob63s_mask_uv). Nothing is applied on top.
    if (cfg.robustness_rcam_enabled && ref_stats.rob63s) {
        if (s_select_out) *s_select_out = Image();
        const Image* src = &comp_raw;
        Image host;
#ifdef __APPLE__
        const bool have_dn = comp_raw.dn && comp_raw.dn->size() == (size_t)comp_raw.h * (size_t)comp_raw.w;
        if (!have_dn && comp_raw.data.size() < (size_t)comp_raw.h * (size_t)comp_raw.w && metal_fetch_host_raw(host)) {
            host.exposure = comp_raw.exposure;
            host.shutter_s = comp_raw.shutter_s;
            host.iso = comp_raw.iso;
            host.raw_gain = comp_raw.raw_gain;
            src = &host;
        }
#endif
        return rob63s::frame_weight(*src, *ref_stats.rob63s, flow, tile_size, cfg);
    }
    bool refined_on_gpu = false;
    Image R = compute_robustness_core(comp_raw, ref_stats, flow, tile_size, cfg,
                                      s_select_out, &refined_on_gpu, out8);
    // merge-res: the mask is in *out8 (empty R); learned refinement isn't used with
    // the rcam operator, so return the empty R and let the caller read out8.
    if (out8 && !out8->empty()) return R;
    // The Metal path refines inside its own command buffer -- one kernel over
    // the finished mask, with the guide, the statistics and the flow already in
    // GPU buffers and nothing read back. Doing it again here would apply the
    // reduction twice, and would also be the expensive way round: this CPU
    // implementation has to rebuild on the host everything that path already
    // holds.
    if (!refined_on_gpu && R.h > 0 && R.w > 0)
        apply_robustness_refinement(R, comp_raw, ref_stats, flow, tile_size, cfg);
    return R;
}

// ---- build-105 "new" NN mask refiner (Config::rob_mask_nn_enabled) ----------
//
// Darken-only refine of the robustness mask using tools/nn_mask_refine's tiny
// net (core/rob_mask_nn.h). Features are computed from the full-res FFT greys
// in the net's own grayscale training domain -- the same quantities common.py
// built -- so the trained weights apply with no retraining:
//   0 R           the mask value being refined (per pixel, luma-reduced)
//   1 d/sigma     |ref - comp_aligned| / sqrt(alpha*ref + beta)
//   2 |grad ref|
//   3-5 gradv/div/curl   per-tile flow-field derivatives (the flow is already
//                        one vector per tile, so no averaging -- see common.py)
//   6 dist        within-tile distance from the tile centre
//   7 gradv*dist
//   8 cons_dev    |comp_aligned - consensus| / sigma, the multi-frame outlier
//                 signal; consensus is the mean of all aligned comparison greys
//
// R is multiplied in place by g in [0,1]. ref_grey / comp_aligned_grey /
// consensus_grey are single-channel, same resolution as R here (the full-res
// FFT path); flow is the raw/grey tile flow. Matches tools/nn_mask_refine
// exactly (CPU parity harness: 9e-7 vs the Python net).
void rob_mask_nn_refine(Image& R, const Image& ref_grey,
                        const Image& comp_aligned_grey,
                        const Image& consensus_grey, const FlowField& flow,
                        int tile_size, const Config& cfg) {
    if (!cfg.rob_mask_nn_enabled) return;
    const int h = R.h, w = R.w, c = std::max(1, R.c);
    if (h <= 0 || w <= 0) return;
    // GPU-resident mask (header only, no host pixels): nothing to refine here --
    // the device applies the gate in a Metal kernel instead. Safe no-op.
    if (R.data.size() != (size_t)h * w * c) return;
    if (ref_grey.h != h || ref_grey.w != w ||
        comp_aligned_grey.h != h || comp_aligned_grey.w != w ||
        consensus_grey.h != h || consensus_grey.w != w) return;
    if (flow.ny <= 0 || flow.nx <= 0 || tile_size <= 0) return;
    // Net's grayscale training constants (tools/nn_mask_refine/common.py).
    const f32 A = 2.0e-3f, B = 1.0e-3f;
    const int TS = tile_size;
    auto tile_dx = [&](int ty, int tx) {
        ty = ty < 0 ? 0 : (ty >= flow.ny ? flow.ny - 1 : ty);
        tx = tx < 0 ? 0 : (tx >= flow.nx ? flow.nx - 1 : tx);
        return flow.dx(ty, tx);
    };
    auto tile_dy = [&](int ty, int tx) {
        ty = ty < 0 ? 0 : (ty >= flow.ny ? flow.ny - 1 : ty);
        tx = tx < 0 ? 0 : (tx >= flow.nx ? flow.nx - 1 : tx);
        return flow.dy(ty, tx);
    };
    parallel_rows(h, cfg.num_threads, [&](int y) {
        const int ty = std::min(y / TS, flow.ny - 1);
        for (int x = 0; x < w; ++x) {
            const int tx = std::min(x / TS, flow.nx - 1);
            const f32 ref = ref_grey.at(y, x);
            const f32 cmp = comp_aligned_grey.at(y, x);
            const f32 con = consensus_grey.at(y, x);
            const f32 sig = std::sqrt(std::max(A * std::max(ref, 0.f) + B, 1e-12f));
            const f32 d_over_sig = std::fabs(ref - cmp) / std::max(sig, 1e-4f);
            // |grad ref|, 0.5*central difference (common.grad_mag).
            const f32 gx = 0.5f * (ref_grey.at(y, std::min(x + 1, w - 1)) -
                                   ref_grey.at(y, std::max(x - 1, 0)));
            const f32 gy = 0.5f * (ref_grey.at(std::min(y + 1, h - 1), x) -
                                   ref_grey.at(std::max(y - 1, 0), x));
            const f32 gref = std::sqrt(gx * gx + gy * gy);
            // Per-tile flow derivatives (central difference over neighbour tiles).
            const f32 gdx = 0.5f * (tile_dx(ty, tx + 1) - tile_dx(ty, tx - 1));
            const f32 gdy = 0.5f * (tile_dx(ty + 1, tx) - tile_dx(ty - 1, tx));
            const f32 gdxv = 0.5f * (tile_dy(ty, tx + 1) - tile_dy(ty, tx - 1));
            const f32 gdyv = 0.5f * (tile_dy(ty + 1, tx) - tile_dy(ty - 1, tx));
            const f32 gradv = std::sqrt(gdx * gdx + gdy * gdy + gdxv * gdxv + gdyv * gdyv);
            const f32 divv = gdx + gdyv;
            const f32 curl = gdxv - gdy;
            const f32 offx = ((f32)(x % TS) - TS / 2 + 0.5f) / (f32)TS;
            const f32 offy = ((f32)(y % TS) - TS / 2 + 0.5f) / (f32)TS;
            const f32 dist = std::sqrt(offx * offx + offy * offy);
            const f32 cons_dev = std::fabs(cmp - con) / std::max(sig, 1e-4f);
            // Feature 0 is the net's OWN grayscale analytic R (common.analytic_R,
            // r_t=0.12), computed from the greys so the net sees its training
            // domain; the gate g is then applied to the device mask R below.
            const f32 sig2 = std::max(A * std::max(ref, 0.f) + B, 1e-6f);
            f32 Rg = std::exp(-(ref - cmp) * (ref - cmp) / sig2) - 0.12f;
            Rg = Rg < 0.f ? 0.f : (Rg > 1.f ? 1.f : Rg);
            f32 g = rob_mask_nn_gate_from(Rg, d_over_sig, gref, gradv,
                                          divv, curl, dist, cons_dev);
            // Hard gate: snap the confident ends so a bad pixel is rejected
            // OUTRIGHT (g=0, not the sigmoid's residual few percent) and a clean
            // pixel is kept bit-identical (g=1). lo/hi leave the ambiguous
            // middle soft. This is the "off switch" the plain sigmoid lacked --
            // it completes the rejection of the far-from-centre rotated pixels
            // the net already marks low.
            g = rob_mask_nn_hard_gate(g, 0.55f, 0.90f);
            if (!(g >= 0.f && g <= 1.f)) g = 1.f;   // never brighten / never NaN
            for (int ch = 0; ch < c; ++ch) R.at(y, x, ch) *= g;
        }
    });
}

// Config::rcam_hf_reject_enabled (the RCam robustness paths, core/rob63s): the reference's high-frequency artifact map,
// test 1 of high_frequency_loss_map_adaptive (same guide, 3x3 statistics, 5x5 [1 4 6 4 1] low-pass, noise correction and
// texture-SNR gate), row-parallel, thresholded to 0 / 1 at guide resolution.
std::vector<uint8_t> hf_artifact_map(const Image& ref_raw, const Config& cfg, float loss_threshold, float texture_snr,
                                     int* gw, int* gh) {
    const Image guide = compute_guide(ref_raw, cfg);
    if (gw) *gw = guide.w;
    if (gh) *gh = guide.h;
    if (guide.h <= 0 || guide.w <= 0 || guide.c <= 0) return {};
    const int H = guide.h, W = guide.w, C = guide.c;
    const int nt = cfg.num_threads;
    auto cl = [](int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); };
    // 5x5 Gaussian low-pass (local_lowpass_gaussian5x5), separable: rows then columns, clamped borders
    static constexpr f32 k5[5] = {1.f, 4.f, 6.f, 4.f, 1.f};
    Image tmp(H, W, C), lp(H, W, C);
    parallel_rows(H, nt, [&](int y) {
        for (int x = 0; x < W; ++x)
            for (int ch = 0; ch < C; ++ch) {
                f32 s = 0.f;
                for (int j = -2; j <= 2; ++j) s += k5[j + 2] * guide.at(y, cl(x + j, W), ch);
                tmp.at(y, x, ch) = s;
            }
    });
    parallel_rows(H, nt, [&](int y) {
        for (int x = 0; x < W; ++x)
            for (int ch = 0; ch < C; ++ch) {
                f32 s = 0.f;
                for (int i = -2; i <= 2; ++i) s += k5[i + 2] * tmp.at(cl(y + i, H), x, ch);
                lp.at(y, x, ch) = s / 256.f;
            }
    });
    std::vector<uint8_t> map((size_t)W * H, 0);
    constexpr f32 kLocalVarianceNoiseScale = 8.f / 9.f;
    constexpr f32 kGaussian5x5NoiseEnergy = 4900.f / 65536.f;
    const f32 snr = std::max(texture_snr, 0.f);
    const f32 thr = loss_threshold;
    parallel_rows(H, nt, [&](int y) {
        for (int x = 0; x < W; ++x) {
            f32 var = 0.f, lp_var = 0.f, noise_var = 0.f, lp_noise_var = 0.f;
            for (int ch = 0; ch < C; ++ch) {
                f32 s = 0.f, s2 = 0.f, l = 0.f, l2 = 0.f;
                for (int i = -1; i <= 1; ++i) {
                    const int yy = cl(y + i, H);
                    for (int j = -1; j <= 1; ++j) {
                        const int xx = cl(x + j, W);
                        const f32 v = guide.at(yy, xx, ch), u = lp.at(yy, xx, ch);
                        s += v; s2 += v * v;
                        l += u; l2 += u * u;
                    }
                }
                const f32 m = s / 9.f, lm = l / 9.f;
                var += std::max(s2 / 9.f - m * m, 0.f);
                lp_var += std::max(l2 / 9.f - lm * lm, 0.f);
                const f32 n = guide_noise_var(cfg, C, ch, m);
                noise_var += kLocalVarianceNoiseScale * n;
                lp_noise_var += kLocalVarianceNoiseScale * kGaussian5x5NoiseEnergy * n;
            }
            const f32 signal_var = std::max(var - noise_var, 0.f);
            const f32 signal_lp_var = std::max(lp_var - lp_noise_var, 0.f);
            const f32 min_signal_var = snr * std::max(noise_var, 1.0e-20f);
            const f32 loss = (signal_var > min_signal_var) ? std::max((signal_var - signal_lp_var) / signal_var, 0.f) : 0.f;
            map[(size_t)y * W + x] = loss > thr ? 1 : 0;
        }
    });
    return map;
}

} // namespace hhsr
