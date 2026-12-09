// SPDX-License-Identifier: Apache-2.0
// CPU stages of the RawLens MFSR default path (see mfsr_cpu.h). Every function names the
// Kotlin (or srp_host.cpp) original it mirrors; float/double widths and the evaluation order
// follow the original so the results are bit-identical to the desktop CLI.
#include "mfsr_cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>

// Kotlin/JVM never fuses a*b+c: keep the same rounding (clang; GCC: -ffp-contract=off).
#pragma STDC FP_CONTRACT OFF

namespace rawlens::mfsr::detail {

namespace {

// srp_host.cpp ParallelFor: items handed out one by one, <= 8 workers.
template <class F>
void ParallelFor(int n, F f) {
  const int workers = std::min<int>(n, std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
  std::atomic<int> next{0};
  auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
  std::vector<std::thread> pool;
  for (int t = 1; t < workers; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
}

// java.lang.Math.max/min on floats for finite inputs.
inline float MaxF(float a, float b) { return a >= b ? a : b; }
inline float MinF(float a, float b) { return a <= b ? a : b; }

}  // namespace

// ---------------------------------------------------------------- DngRead / CfaFlips
bool NormalizeFrame(const uint16_t* src, int w, int h, const int cfa[4], const float black[4],
                    float white, float* out) {
  const bool rggb = cfa[0] == 0 && cfa[1] == 1 && cfa[2] == 1 && cfa[3] == 2;
  const bool bggr = cfa[0] == 2 && cfa[1] == 1 && cfa[2] == 1 && cfa[3] == 0;
  const bool gbrg = cfa[0] == 1 && cfa[1] == 0 && cfa[2] == 2 && cfa[3] == 1;
  const bool grbg = cfa[0] == 1 && cfa[1] == 2 && cfa[2] == 0 && cfa[3] == 1;
  if (!rggb && !bggr && !gbrg && !grbg) return false;
  // SrpReadDngNormalized: unsigned value, flip index map, (white - plane) in double (exact for
  // the CLI's integer levels), float64 divide, rounded once to float.
  const double wd = static_cast<double>(white);
  const double bl[4] = {black[0], black[1], black[2], black[3]};
  for (int y = 0; y < h; ++y) {
    const double* rowb = bl;
    for (int x = 0; x < w; ++x) {
      size_t si;
      if (rggb) si = static_cast<size_t>(y) * w + x;
      else if (bggr) si = static_cast<size_t>(h - 1 - y) * w + (w - 1 - x);
      else if (gbrg) si = static_cast<size_t>(y) * w + (w - 1 - x);
      else si = static_cast<size_t>(h - 1 - y) * w + x;
      const double u = static_cast<double>(src[si]);
      double plane;
      if ((y & 1) == 0 && (x & 1) == 0) plane = rowb[0];
      else if ((y & 1) == 0) plane = rowb[1];
      else if ((x & 1) == 0) plane = rowb[3];
      else plane = rowb[2];
      out[static_cast<size_t>(y) * w + x] = static_cast<float>((u - plane) / (wd - plane));
    }
  }
  return true;
}

bool RggbFlips(const int cfa[4], bool* fx, bool* fy) {
  auto is = [&](int a, int b, int c, int d) { return cfa[0] == a && cfa[1] == b && cfa[2] == c && cfa[3] == d; };
  if (is(0, 1, 1, 2)) { *fx = false; *fy = false; return true; }
  if (is(2, 1, 1, 0)) { *fx = true; *fy = true; return true; }
  if (is(1, 0, 2, 1)) { *fx = true; *fy = false; return true; }
  if (is(1, 2, 0, 1)) { *fx = false; *fy = true; return true; }
  return false;
}

// ---------------------------------------------------------------- HotPixels.kt
namespace {
constexpr float kHotThreshold = 0.05f, kHotMultiplier = 2.f, kHotAdjacent = 1.5f;
constexpr int kOffs[8][2] = {{-2, -2}, {-2, 0}, {-2, 2}, {0, -2}, {0, 2}, {2, -2}, {2, 0}, {2, 2}};

// HotPixels.isOutlier
bool IsOutlier(const float* f, int h, int w, int y, int x) {
  if (y < 2 || x < 2 || y >= h - 2 || x >= w - 2) return false;
  auto at = [&](int yy, int xx) { return f[static_cast<size_t>(yy) * w + xx]; };
  const float v = at(y, x);
  float mx = -std::numeric_limits<float>::max();
  float mn = std::numeric_limits<float>::max();
  for (const auto& o : kOffs) {
    const float n = at(y + o[0], x + o[1]);
    if (n > mx) mx = n;
    if (n < mn) mn = n;
  }
  const float a0 = at(y - 1, x), a1 = at(y + 1, x), a2 = at(y, x - 1), a3 = at(y, x + 1);
  const float amx = MaxF(MaxF(a0, a1), MaxF(a2, a3));
  const float amn = MinF(MinF(a0, a1), MinF(a2, a3));
  const bool hot = v > kHotThreshold && v > kHotMultiplier * MaxF(mx, 0.f) && v > kHotAdjacent * MaxF(amx, 0.f);
  const bool dead = mx > kHotThreshold && v < mn / kHotMultiplier && v < amn / kHotAdjacent;
  return hot || dead;
}
}  // namespace

// HotPixels.candidates
std::vector<int32_t> HotPixelCandidates(const float* rows, int h, int w) {
  std::vector<int32_t> out;
  auto row = [&](int y) { return rows + static_cast<size_t>(y) * w; };
  for (int y = 2; y < h - 2; ++y) {
    const float* up = row(y - 2); const float* r = row(y); const float* dn = row(y + 2);
    for (int x = 2; x < w - 2; ++x) {
      const float v = r[x];
      const float a = up[x - 2], b = up[x], c = up[x + 2], d = r[x - 2];
      const float e = r[x + 2], f = dn[x - 2], g = dn[x], k = dn[x + 2];
      const float mx = MaxF(MaxF(MaxF(a, b), MaxF(c, d)), MaxF(MaxF(e, f), MaxF(g, k)));
      const float q0 = row(y - 1)[x], q1 = row(y + 1)[x], q2 = r[x - 1], q3 = r[x + 1];
      if (v > kHotThreshold && v > kHotMultiplier * MaxF(mx, 0.f) &&
          v > kHotAdjacent * MaxF(MaxF(MaxF(q0, q1), MaxF(q2, q3)), 0.f)) { out.push_back(y * w + x); continue; }
      if (mx > kHotThreshold) {
        const float mn = MinF(MinF(MinF(a, b), MinF(c, d)), MinF(MinF(e, f), MinF(g, k)));
        if (v < mn / kHotMultiplier && v < MinF(MinF(q0, q1), MinF(q2, q3)) / kHotAdjacent) out.push_back(y * w + x);
      }
    }
  }
  return out;
}

// HotPixels.confirm, one verification frame at a time (the Kotlin `all` over frames).
std::vector<int32_t> HotPixelConfirm(const std::vector<int32_t>& cands, int h, int w, const float* frame) {
  std::vector<int32_t> out;
  for (int32_t idx : cands) if (IsOutlier(frame, h, w, idx / w, idx % w)) out.push_back(idx);
  return out;
}

// HotPixels.correct
void HotPixelCorrect(float* rows, int h, int w, const std::vector<int32_t>& defects) {
  if (defects.empty()) return;
  std::vector<float> values(defects.size());
  float nb[8];
  for (size_t k = 0; k < defects.size(); ++k) {
    const int idx = defects[k], y = idx / w, x = idx % w;
    int c = 0;
    for (const auto& o : kOffs) {
      const int yy = y + o[0], xx = x + o[1];
      if (yy >= 0 && yy < h && xx >= 0 && xx < w) nb[c++] = rows[static_cast<size_t>(yy) * w + xx];
    }
    std::sort(nb, nb + c);
    values[k] = (c % 2 == 1) ? nb[c / 2] : 0.5f * (nb[c / 2 - 1] + nb[c / 2]);
  }
  for (size_t k = 0; k < defects.size(); ++k) rows[defects[k]] = values[k];
}

// ---------------------------------------------------------------- SceneNoise.kt
bool SceneNoiseEstimate(const float* image, int h, int w, double alpha[4], double beta[4], std::string* err) {
  if (h < 4 || w < 4) { *err = "Noise estimation requires a rectangular frame of at least 4x4"; return false; }
  const double kFloatLevelEps = 16.0 * std::ldexp(1.0, -23);  // 16 * Math.ulp(1f)
  auto median = [](const std::vector<double>& s) { return (s[(s.size() - 1) / 2] + s[s.size() / 2]) / 2; };
  const int phases[4] = {0, 1, 3, 2};  // RGGB raster phases -> R,G1,B,G2 model order
  for (int plane = 0; plane < 4; ++plane) {
    const int phase = phases[plane];
    std::vector<std::pair<double, double>> samples;
    const int nx = std::min(128, w / 4), ny = std::min(128, h / 4);
    for (int gy = 0; gy < ny; ++gy) for (int gx = 0; gx < nx; ++gx) {
      const int x = gx * (w / 4) / nx * 4 + phase % 2;
      const int y = gy * (h / 4) / ny * 4 + phase / 2;
      const double a = image[static_cast<size_t>(y) * w + x];
      const double b = image[static_cast<size_t>(y) * w + x + 2];
      const double c = image[static_cast<size_t>(y + 2) * w + x];
      const double d = image[static_cast<size_t>(y + 2) * w + x + 2];
      bool bad = false;
      for (double v : {a, b, c, d}) if (!std::isfinite(v) || v <= 0.0 || v >= 1.0) bad = true;
      if (bad) continue;
      samples.emplace_back((a + b + c + d) / 4.0, (a - b - c + d) / 2.0);
    }
    if (samples.size() < 512) { *err = "Insufficient unclipped noise samples"; return false; }
    std::stable_sort(samples.begin(), samples.end(),
                     [](const std::pair<double, double>& p, const std::pair<double, double>& q) { return p.first < q.first; });
    const int n = static_cast<int>(samples.size());
    const int bins = std::min(32, n / 64);
    double sxx = 0.0, sx1 = 0.0, s11 = 0.0, sx = 0.0, s1 = 0.0;
    int used = 0;
    for (int bin = 0; bin < bins; ++bin) {
      const int from = bin * n / bins, to = (bin + 1) * n / bins;
      std::vector<double> co(static_cast<size_t>(to - from));
      for (int i = 0; i < to - from; ++i) co[i] = samples[from + i].second;
      std::sort(co.begin(), co.end());
      double quantum = std::numeric_limits<double>::max();
      for (size_t i = 1; i < co.size(); ++i) {
        const double gap = co[i] - co[i - 1];
        if (gap > kFloatLevelEps && gap < quantum) quantum = gap;
      }
      const double center = median(co);
      for (double& v : co) v = std::fabs(v - center);
      std::sort(co.begin(), co.end());
      const double sigma = median(co) / 0.6744897501960817;
      const double variance = sigma * sigma;
      if (!(variance > 0.0) || sigma < 0.5 * quantum) continue;
      const double level = samples[(from + to) / 2].first;
      const double u = level / variance;
      const double v = 1.0 / variance;
      sxx += u * u; sx1 += u * v; s11 += v * v; sx += u; s1 += v;
      ++used;
    }
    if (used < 3) { *err = "Cannot estimate noise from quantized/flat data"; return false; }
    const double det = sxx * s11 - sx1 * sx1;
    double a = det > 1e-12 * sxx * s11 ? (sx * s11 - s1 * sx1) / det : -1.0;
    double b = det > 1e-12 * sxx * s11 ? (s1 * sxx - sx * sx1) / det : -1.0;
    if (a < 0.0 || b < 0.0) {
      if (b < 0.0 && a > 0.0) { a = sx / sxx; b = 0.0; }
      else { a = 0.0; b = s1 / s11; }
    }
    if (!(std::isfinite(a) && std::isfinite(b) && a >= 0 && b >= 0 && std::sqrt(a + b) > 0)) {
      *err = "Noise estimate failed"; return false;
    }
    alpha[plane] = a;
    beta[plane] = b;
  }
  return true;
}

// ---------------------------------------------------------------- NoiseLutGen.kt
namespace {
// splitmix64 + polar Gaussian (NoiseLutGen.Rng), Kotlin Long arithmetic wraps like uint64.
struct Rng {
  uint64_t s;
  double spare = 0.0;
  bool has_spare = false;
  explicit Rng(int64_t seed) : s(static_cast<uint64_t>(seed)) {}
  uint64_t NextLong() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double NextDouble() { return static_cast<double>(NextLong() >> 11) * (1.0 / static_cast<double>(1ull << 53)); }
  double Gaussian() {
    if (has_spare) { has_spare = false; return spare; }
    while (true) {
      const double u = 2 * NextDouble() - 1;
      const double v = 2 * NextDouble() - 1;
      const double q = u * u + v * v;
      if (q > 0 && q < 1) {
        const double f = std::sqrt(-2 * std::log(q) / q);
        spare = v * f; has_spare = true;
        return u * f;
      }
    }
  }
};

inline double Noisy(Rng& rng, double b, double a, double be) {
  const double sd = std::sqrt(std::max(a * b + be, 0.0));
  const double v = b + sd * rng.Gaussian();
  return std::min(std::max(v, 0.0), 1.0);
}

// Welford over 9 samples -> (mean, population var).
template <class S>
inline void Patch(double* out, S sample) {
  double mean = 0.0, m2 = 0.0;
  for (int k = 0; k < 9; ++k) {
    const double v = sample();
    const double d = v - mean;
    mean += d / (k + 1);
    m2 += d * (v - mean);
  }
  out[0] = mean;
  out[1] = std::max(m2 / 9.0, 0.0);
}

struct Acc {
  std::vector<int64_t> counts; std::vector<double> sig, d;
  explicit Acc(int bins) : counts(bins, 0), sig(bins, 0.0), d(bins, 0.0) {}
};

std::vector<float> LutFinalize(const std::vector<int64_t>& counts, const std::vector<double>& sums) {
  std::vector<int> pop;
  for (size_t i = 0; i < counts.size(); ++i) if (counts[i] > 0) pop.push_back(static_cast<int>(i));
  std::vector<float> out(counts.size());
  if (pop.empty()) return {};
  std::vector<double> mean(counts.size(), 0.0);
  for (int i : pop) mean[i] = sums[i] / static_cast<double>(counts[i]);
  size_t k = 0;
  for (int i = 0; i < static_cast<int>(counts.size()); ++i) {
    double v;
    if (i <= pop.front()) v = mean[pop.front()];
    else if (i >= pop.back()) v = mean[pop.back()];
    else {
      while (pop[k + 1] < i) ++k;
      const int x0 = pop[k], x1 = pop[k + 1];
      v = i == x0 ? mean[x0] : mean[x0] + (mean[x1] - mean[x0]) * (i - x0) / (x1 - x0);
    }
    out[i] = static_cast<float>(v);
  }
  return out;
}
}  // namespace

bool NoiseLutGenerate(const double alpha[4], const double beta[4], int trials, int threads_param,
                      std::vector<float>* sigma_sq, std::vector<float>* d_sq, std::string* err) {
  constexpr int bins = 1001;
  constexpr int64_t seed = 0;
  for (int i = 0; i < 4; ++i)
    if (!(std::isfinite(alpha[i]) && alpha[i] >= 0.0 && std::isfinite(beta[i]) && beta[i] >= 0.0)) {
      *err = "alpha/beta must be finite and >= 0"; return false;
    }
  if (trials < 1) { *err = "bad trial count"; return false; }
  const int threads = std::max(1, threads_param);
  const int blocks = threads * 4;
  std::vector<Acc> accs(blocks, Acc(bins));
  auto run_block = [&](int blk) {
    Acc& acc = accs[blk];
    Rng rng(seed * 1000003LL + 104729LL * (blk + 1));
    double o[2];
    const int start = static_cast<int>(static_cast<int64_t>(trials) * blk / blocks);
    const int stop = static_cast<int>(static_cast<int64_t>(trials) * (blk + 1) / blocks);
    for (int t = start; t < stop; ++t) {
      const double lat = (t + 0.5) / trials;
      auto green = [&] {  // left operand first, as Kotlin evaluates it
        const double g1 = Noisy(rng, lat, alpha[1], beta[1]);
        const double g2 = Noisy(rng, lat, alpha[3], beta[3]);
        return std::sqrt(0.5 * (g1 + g2));
      };
      Patch(o, [&] { return std::sqrt(Noisy(rng, lat, alpha[0], beta[0])); });
      const double rr = o[0], vr = o[1];
      Patch(o, green);
      const double rg = o[0], vg = o[1];
      Patch(o, [&] { return std::sqrt(Noisy(rng, lat, alpha[2], beta[2])); });
      const double rb = o[0], vb = o[1];
      Patch(o, [&] { return std::sqrt(Noisy(rng, lat, alpha[0], beta[0])); });
      const double mr = o[0];
      Patch(o, green);
      const double mg = o[0];
      Patch(o, [&] { return std::sqrt(Noisy(rng, lat, alpha[2], beta[2])); });
      const double mb = o[0];
      int i = static_cast<int>(std::floor((rr + rg + rb) / 3.0 * (bins - 1) + 0.5));
      i = std::min(std::max(i, 0), bins - 1);
      acc.counts[i]++;
      acc.sig[i] += vr + vg + vb;
      const double dr = rr - mr, dg = rg - mg, db = rb - mb;
      acc.d[i] += dr * dr + dg * dg + db * db;
    }
  };
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int workers = std::min(threads, hw);
  std::atomic<int> next{0};
  auto work = [&] { for (int b; (b = next.fetch_add(1)) < blocks;) run_block(b); };
  std::vector<std::thread> pool;
  for (int t = 1; t < workers; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  Acc total(bins);
  for (const Acc& a : accs) for (int i = 0; i < bins; ++i) {
    total.counts[i] += a.counts[i]; total.sig[i] += a.sig[i]; total.d[i] += a.d[i];
  }
  *sigma_sq = LutFinalize(total.counts, total.sig);
  *d_sq = LutFinalize(total.counts, total.d);
  if (sigma_sq->empty()) { *err = "Monte Carlo simulation did not populate any bins"; return false; }
  return true;
}

// ---------------------------------------------------------------- BurstConfig.kt
double EstimateSnr(const float* image, int h, int w, const double alpha[4], const double beta[4]) {
  double sum_top = 0.0, sum_bot = 0.0;
  auto px = [&](int y, int x) { return static_cast<double>(image[static_cast<size_t>(y) * w + x]); };
  // Plane order R, G1, G2, B, mirroring the concatenate order.
  const int dy[4] = {0, 0, 1, 1}, dx[4] = {0, 1, 0, 1}, model[4] = {0, 1, 3, 2};
  for (int p = 0; p < 4; ++p)
    for (int py = 0; py < h / 2; ++py) for (int pxi = 0; pxi < w / 2; ++pxi) {
      const double v = px(2 * py + dy[p], 2 * pxi + dx[p]);
      if (v > 0 && v < 1) {
        sum_top += v * v;
        sum_bot += alpha[model[p]] * v + beta[model[p]];
      }
    }
  return 20.0 * std::log10(std::sqrt(sum_top / sum_bot));
}

namespace {
double Lerp(double snr, double y0, double y1) {
  const double t = std::min(std::max((snr - 6.0) / 24.0, 0.0), 1.0);
  return y0 + (y1 - y0) * t;
}
}  // namespace

BurstFinal BurstFinalize(double snr) {
  BurstFinal f{};
  const double c = std::min(std::max(snr, 6.0), 30.0);
  f.snr = c;
  f.tile_size = c <= 14 ? 64 : c <= 22 ? 32 : 16;
  f.tile_sizes[0] = f.tile_sizes[1] = f.tile_sizes[2] = f.tile_size;
  f.tile_sizes[3] = static_cast<int>(f.tile_size * 0.5);
  f.k_detail = Lerp(c, 0.33, 0.25);
  f.k_denoise = Lerp(c, 5.0, 3.0);
  f.d_th = Lerp(c, 0.81, 0.71);
  f.d_tr = Lerp(c, 1.24, 1.0);
  return f;
}

bool BurstSanitize(float scale, int t, const int* factors, const int* tile_sizes, int levels, int h, int w,
                   std::string* err) {
  if (!(scale >= 1.f)) { *err = "BurstConfig: scale must be >= 1"; return false; }
  int ly = t * ((h + t - 1) / t);
  int lx = t * ((w + t - 1) / t);
  for (int lvl = 0; lvl < levels; ++lvl) {
    ly = static_cast<int>(std::floor(ly / static_cast<double>(factors[lvl])));
    lx = static_cast<int>(std::floor(lx / static_cast<double>(factors[lvl])));
    const int ts = tile_sizes[lvl];
    if (!(ly / ts >= 1 && lx / ts >= 1)) {
      *err = "BurstConfig: image " + std::to_string(h) + "x" + std::to_string(w) +
             " incompatible with tile size " + std::to_string(ts) + " at level " + std::to_string(lvl);
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------- BlackPedestal.kt
PedestalEstimate BlackPedestalEstimate(const float* f, int h, int w, const float a[4], const float b[4]) {
  constexpr double kDarkFraction = 0.005;
  constexpr int kMinBlocks = 200;
  PedestalEstimate est;
  const int bh = h / 8, bw = w / 8;
  const int nb = bh * bw;
  if (nb < kMinBlocks * 4) return est;
  std::vector<double> rank(nb), meas0(nb), meas1(nb), meas2(nb);
  ParallelFor(bh, [&](int by) {
    for (int bx = 0; bx < bw; ++bx) {
      double rk = 0.0, mr = 0.0, mg = 0.0, mb = 0.0;
      for (int q = 0; q < 16; ++q) {
        const int y = by * 8 + (q / 4) * 2, x = bx * 8 + (q % 4) * 2;
        const float* r0 = f + static_cast<size_t>(y) * w;
        const float* r1 = r0 + w;
        const float R = r0[x];
        const float G = 0.5f * (r0[x + 1] + r1[x]);
        const float B = r1[x + 1];
        if (q < 8) rk += static_cast<double>(R + G + B);
        else { mr += R; mg += G; mb += B; }
      }
      const int i = by * bw + bx;
      rank[i] = rk; meas0[i] = mr / 8; meas1[i] = mg / 8; meas2[i] = mb / 8;
    }
  });
  const int k = std::max(kMinBlocks, static_cast<int>(nb * kDarkFraction));
  std::vector<double> sorted = rank;
  std::sort(sorted.begin(), sorted.end());
  const double cut = sorted[k - 1];
  std::vector<int> order;
  for (int i = 0; i < nb; ++i) if (rank[i] <= cut) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return rank[p] < rank[q]; });
  if (static_cast<int>(order.size()) > k) order.resize(k);
  const std::vector<double>* meas[3] = {&meas0, &meas1, &meas2};
  double m[3];
  for (int c = 0; c < 3; ++c) {
    double s = 0.0;
    for (int i : order) s += (*meas[c])[i];
    m[c] = s / k;
  }
  double se[3];
  for (int c = 0; c < 3; ++c) {
    double v;
    if (c == 1) v = (a[1] + a[3]) / 2.0 * std::max(0.0, m[c]) + (b[1] + b[3]) / 2.0;
    else v = a[c == 0 ? 0 : 2] * std::max(0.0, m[c]) + b[c == 0 ? 0 : 2];
    se[c] = std::sqrt((c == 1 ? v / 2 : v) / (8.0 * k));
  }
  double ss = 0.0;
  for (double s : se) ss += s * s;
  const double sigma = std::sqrt(ss / 3);
  const double lo = std::min(std::min(m[0], m[1]), m[2]);
  const double hi = std::max(std::max(m[0], m[1]), m[2]);
  const bool neutral = hi - lo <= 3.0 * sigma * std::sqrt(2.0);
  est.pedestal = neutral && lo > 0 ? static_cast<float>(lo) : 0.f;
  est.r = m[0]; est.g = m[1]; est.b = m[2]; est.sigma = sigma; est.blocks = k; est.neutral = neutral;
  return est;
}

// ---------------------------------------------------------------- FrameSharpness.kt
double FrameSharpnessEnergy(const float* f, int hh, int ww, float a, float b, int row_step) {
  const int h = hh & ~1, w = ww & ~1;
  double s = 0.0, noise = 0.0;
  int64_t n = 0;
  for (int y = 0; y + 1 < h; y += 2 * row_step) {
    const float* r0 = f + static_cast<size_t>(y) * ww;
    const float* r1 = r0 + ww;
    for (int x = 1; x + 2 < w; x += 2) {
      const float g0 = r0[x], g1 = r0[x + 2];
      const double d = static_cast<double>(g1 - g0);
      if (!std::isnan(d)) { s += d * d; noise += 2.0 * static_cast<double>(a * MaxF(0.f, 0.5f * (g0 + g1)) + b); ++n; }
      const float h0 = r1[x - 1], h1 = r1[x + 1];
      const double e = static_cast<double>(h1 - h0);
      if (!std::isnan(e)) { s += e * e; noise += 2.0 * static_cast<double>(a * MaxF(0.f, 0.5f * (h0 + h1)) + b); ++n; }
    }
  }
  if (n == 0) return 0.0;
  return std::max(0.0, (s - noise) / static_cast<double>(n));
}

float FrameSharpnessWeight(double e, double e_ref, float gamma) {
  if (e_ref <= 0.0 || std::isnan(e)) return 1.f;
  return static_cast<float>(std::pow(std::min(1.0, e / e_ref), static_cast<double>(gamma)));
}

// ---------------------------------------------------------------- LumaFrameWeights.kt
std::vector<float> LumaFrameWeights(int frames, float retention) {
  const int kept = std::min(frames, 6);
  std::vector<bool> selected(frames, false);
  if (kept == 1) selected[0] = true;
  else for (int i = 0; i < kept; ++i) {
    const double x = static_cast<double>(i) * (frames - 1) / (kept - 1);
    selected[static_cast<int>(std::floor(x + 0.5))] = true;  // Double.roundToInt
  }
  std::vector<float> out(frames);
  for (int i = 0; i < frames; ++i)
    out[i] = (1.f - retention) + (selected[i] ? retention * static_cast<float>(frames) / static_cast<float>(kept) : 0.f);
  return out;
}

// ---------------------------------------------------------------- Grey.kt / Resample.kt
std::vector<float> HalfBandTaps(int radius) {
  const double kPi = 3.141592653589793;  // Math.PI
  std::vector<double> h(radius + 1);
  for (int n = 0; n <= radius; ++n) {
    if (n == 0) h[n] = 0.5;
    else if (n % 2 == 0) h[n] = 0.0;
    else {
      const double x = kPi * n / 2.0;
      const double wx = kPi * n / (radius + 1.0);
      h[n] = 0.5 * (std::sin(x) / x) * (std::sin(wx) / wx);
    }
  }
  double tail = 0.0;
  for (int i = 1; i <= radius; ++i) tail += h[i];
  const double sum = h[0] + 2 * tail;
  std::vector<float> t(radius + 1);
  for (int i = 0; i <= radius; ++i) t[i] = static_cast<float>(h[i] / sum);
  // MobileMerge.firTaps: centre + the odd taps.
  std::vector<float> folded((radius + 1) / 2 + 1);
  for (size_t i = 0; i < folded.size(); ++i) folded[i] = i == 0 ? t[0] : t[2 * i - 1];
  return folded;
}

std::vector<float> PyramidKernel(int factor) {
  const double sigma = factor * 0.5;
  const int radius = static_cast<int>(4 * factor * 0.5 + 0.5);
  std::vector<double> xs(2 * radius + 1);
  for (int i = 0; i < 2 * radius + 1; ++i) {
    const double x = static_cast<double>(i - radius);
    xs[i] = std::exp(-0.5 * x * x / (sigma * sigma));
  }
  double sum = 0.0;
  for (double v : xs) sum += v;
  std::vector<float> k(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) k[i] = static_cast<float>(xs[i] / sum);
  return k;
}

std::vector<std::pair<int, int>> PyramidShapes(int h, int w, const std::vector<int>& factors) {
  std::vector<std::pair<int, int>> fine;
  int ch = h, cw = w;
  for (int f : factors) {
    if (f != 1) {
      const int k = static_cast<int>(PyramidKernel(f).size());
      ch = (ch - k + 1) / f;
      cw = (cw - k + 1) / f;
    }
    fine.emplace_back(ch, cw);
  }
  std::reverse(fine.begin(), fine.end());
  return fine;
}

// ---------------------------------------------------------------- MotionField.kt
std::vector<float> MotionFieldWeights(int width, int height, const float* hessian) {
  const int count = width * height;
  std::vector<float> support(count);
  for (int i = 0; i < count; ++i) {
    const double a = hessian[4 * i], b = hessian[4 * i + 1], c = hessian[4 * i + 2];
    support[i] = static_cast<float>(std::max(0.0, .5 * (a + c - std::sqrt((a - c) * (a - c) + 4 * b * b))));
  }
  std::vector<float> ordered = support;
  std::sort(ordered.begin(), ordered.end());
  const float floor_v = std::max(ordered[count / 2], 1e-12f);
  std::vector<float> w(count);
  for (int i = 0; i < count; ++i)
    w[i] = 0.05f + std::min(16.f, std::max(0.f, support[i] - floor_v) / (4.f * floor_v));
  return w;
}

// srp_host.cpp nativeMotionRegularize (MotionField.regularize on an interleaved flow, in place).
void MotionRegularize(float* flow, const float* weight, int width, int height, float threshold_in) {
  const int count = width * height;
  std::vector<float> observed(flow, flow + 2 * static_cast<size_t>(count)), current(2 * static_cast<size_t>(count));
  const float* q = weight;
  ParallelFor(height, [&](int y) {
    float sx[25], sy[25];
    for (int x = 0; x < width; ++x) {
      int n = 0;
      for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
        const int i = (std::clamp(y + dy, 0, height - 1) * width + std::clamp(x + dx, 0, width - 1)) * 2;
        sx[n] = observed[i]; sy[n++] = observed[i + 1];
      }
      std::nth_element(sx, sx + 12, sx + 25);
      std::nth_element(sy, sy + 12, sy + 25);
      current[(y * width + x) * 2] = sx[12];
      current[(y * width + x) * 2 + 1] = sy[12];
    }
  });
  const float threshold = std::max(std::fabs(threshold_in), 1e-3f);
  const float inv = 1.0f / (threshold * threshold);
  const int stride = width + 2;
  std::vector<float> cx(static_cast<size_t>(stride) * (height + 2)), cy(cx.size()), nx(cx.size()), ny(cx.size()), ox(count), oy(count);
  for (int t = 0; t < count; ++t) {
    const int i = (t / width + 1) * stride + t % width + 1;
    cx[i] = current[2 * t]; cy[i] = current[2 * t + 1];
    ox[t] = observed[2 * t]; oy[t] = observed[2 * t + 1];
  }
  auto replicate = [&](std::vector<float>& v) {
    for (int y = 1; y <= height; ++y) { v[y * stride] = v[y * stride + 1]; v[y * stride + width + 1] = v[y * stride + width]; }
    std::copy_n(v.begin() + stride, stride, v.begin());
    std::copy_n(v.begin() + static_cast<size_t>(height) * stride, stride, v.begin() + static_cast<size_t>(height + 1) * stride);
  };
  for (int it = 0; it < 160; ++it) {
    replicate(cx); replicate(cy);
    int32_t change = 0;  // bits of the largest |step| (ordered like the floats)
    for (int y = 0; y < height; ++y) {
      const float* fx = cx.data() + (y + 1) * stride + 1;
      const float* fy = cy.data() + (y + 1) * stride + 1;
      const float* px = ox.data() + y * width;
      const float* py = oy.data() + y * width;
      const float* c = q + y * width;
      float* gx = nx.data() + (y + 1) * stride + 1;
      float* gy = ny.data() + (y + 1) * stride + 1;
      for (int x = 0; x < width; ++x) {
        float sumX = 0, sumY = 0, sumW = 0;
        auto add = [&](int o) {
          const float dx = fx[x + o] - fx[x], dy = fy[x + o] - fy[x];
          const float w = 1.0f / std::sqrt(1.0f + (dx * dx + dy * dy) * inv);
          sumX += w * fx[x + o]; sumY += w * fy[x + o]; sumW += w;
        };
        add(-1); add(1); add(-stride); add(stride);
        gx[x] = (c[x] * px[x] + sumX / sumW) / (c[x] + 1.0f);
        gy[x] = (c[x] * py[x] + sumY / sumW) / (c[x] + 1.0f);
      }
      for (int x = 0; x < width; ++x) {
        const float ax = std::fabs(gx[x] - fx[x]), ay = std::fabs(gy[x] - fy[x]);
        int32_t bx, by;
        std::memcpy(&bx, &ax, 4);
        std::memcpy(&by, &ay, 4);
        change = std::max(change, std::max(bx, by));
      }
    }
    cx.swap(nx); cy.swap(ny);
    float max_change;
    std::memcpy(&max_change, &change, 4);
    if (max_change < 1e-4f) break;
  }
  for (int t = 0; t < count; ++t) {
    const int i = (t / width + 1) * stride + t % width + 1;
    flow[2 * t] = cx[i]; flow[2 * t + 1] = cy[i];
  }
}

// ---------------------------------------------------------------- LateralCa (srp_host.cpp FitLateralCa)
namespace {
struct Pt { double x, y, ux, uy, d; };
}  // namespace

CaFit FitLateralCa(const float* rgb, int w, int h, float scale) {
  constexpr float kMaxK = 0.003f, kStep = 0.0000125f;
  constexpr int kMaxPoints = 40000, kMinPoints = 2000;
  constexpr float kMinNcc = 0.5f;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double cx = w / 2.0, cy = h / 2.0, rMax = std::sqrt(cx * cx + cy * cy);
  const double step = 2.0 * std::max(1.0f, scale);
  const int m = static_cast<int>(step + 3);
  auto bil = [&](int ch, double x, double y) {
    if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return nan;
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    const double fx = x - x0, fy = y - y0;
    auto v = [&](int xx, int yy) {
      const float* p = rgb + 3 * (static_cast<size_t>(yy) * w + xx);
      return ch == 1 ? static_cast<double>(p[1]) : p[ch] + static_cast<double>(p[1]);
    };
    const double a = v(x0, y0) * (1 - fx) + v(x0 + 1, y0) * fx;
    const double b = v(x0, y0 + 1) * (1 - fx) + v(x0 + 1, y0 + 1) * fx;
    const double r = a * (1 - fy) + b * fy;
    return std::isfinite(r) ? r : nan;
  };
  const int stride = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(w) * h / (kMaxPoints * 8.0))));
  const int rows = h - 2 * m <= 0 ? 0 : (h - 2 * m - 1) / stride + 1;
  std::vector<std::vector<Pt>> rowPts(rows);
  ParallelFor(rows, [&](int i) {
    const int y = m + i * stride;
    for (int x = m; x < w - m; x += stride) {
      const double dx = x + 0.5 - cx, dy = y + 0.5 - cy, rr = std::sqrt(dx * dx + dy * dy);
      if (rr < 0.3 * rMax) continue;
      const double ux = dx / rr, uy = dy / rr;
      const double d = bil(1, x + step * ux, y + step * uy) - bil(1, x - step * ux, y - step * uy);
      if (!std::isnan(d)) rowPts[i].push_back({static_cast<double>(x), static_cast<double>(y), ux, uy, d});
    }
  });
  std::vector<Pt> cand;
  for (auto& r : rowPts) cand.insert(cand.end(), r.begin(), r.end());
  CaFit out;
  out.points = static_cast<int>(cand.size());
  if (out.points < kMinPoints) return out;
  std::vector<double> mags;
  for (const Pt& p : cand) mags.push_back(std::fabs(p.d));
  const size_t qn = static_cast<size_t>(mags.size() * 0.8);
  std::nth_element(mags.begin(), mags.begin() + qn, mags.end());
  const double thr = mags[qn];
  std::vector<Pt> strong, pts;
  for (const Pt& p : cand) if (std::fabs(p.d) >= thr && thr > 0) strong.push_back(p);
  if (static_cast<int>(strong.size()) <= kMaxPoints) pts = strong;
  else for (int i = 0; i < kMaxPoints; ++i) pts.push_back(strong[static_cast<int64_t>(i) * strong.size() / kMaxPoints]);
  out.points = static_cast<int>(pts.size());
  if (out.points < kMinPoints) return out;
  constexpr int kBlock = 6;
  auto ncc = [&](int ch, const double* ks, int count, double* res) {
    struct Sum { double gg = 0, pp = 0, gp = 0, g = 0, p = 0; int n = 0; } sum[kBlock];
    for (const Pt& p : pts) for (int i = 0; i < count; ++i) {
      const double k = ks[i];
      const double qx = cx + (p.x + 0.5 - cx) * (1 + k) - 0.5, qy = cy + (p.y + 0.5 - cy) * (1 + k) - 0.5;
      const double d = bil(ch, qx + step * p.ux, qy + step * p.uy) - bil(ch, qx - step * p.ux, qy - step * p.uy);
      if (std::isnan(d)) continue;
      Sum& s = sum[i];
      s.g += p.d; s.p += d; s.gg += p.d * p.d; s.pp += d * d; s.gp += p.d * d; ++s.n;
    }
    for (int i = 0; i < count; ++i) {
      const Sum& s = sum[i];
      const int n = s.n;
      if (n < kMinPoints) { res[i] = 0.0; continue; }
      const double cov = s.gp / n - s.g / n * s.p / n;
      const double vg = s.gg / n - (s.g / n) * (s.g / n), vp = s.pp / n - (s.p / n) * (s.p / n);
      res[i] = vg <= 0 || vp <= 0 ? 0.0 : cov / std::sqrt(vg * vp);
    }
  };
  auto fit = [&](int ch, float* kOut, float* nOut) {
    const double coarseStep = 8.0 * kStep;
    const int coarseN = static_cast<int>(kMaxK / coarseStep);
    std::vector<double> ks, ns;
    auto scan = [&] {
      ns.assign(ks.size(), 0.0);
      const int n = static_cast<int>(ks.size());
      ParallelFor((n + kBlock - 1) / kBlock, [&](int b) {
        ncc(ch, &ks[b * kBlock], std::min(kBlock, n - b * kBlock), &ns[b * kBlock]);
      });
    };
    for (int i = -coarseN; i <= coarseN; ++i) ks.push_back(i * coarseStep);
    scan();
    const double c0 = ks[std::max_element(ns.begin(), ns.end()) - ns.begin()];
    ks.clear();
    for (int i = -8; i <= 8; ++i) {
      const double k = c0 + i * static_cast<double>(kStep);
      if (std::fabs(k) <= kMaxK + 1e-9) ks.push_back(k);
    }
    scan();
    const int i = static_cast<int>(std::max_element(ns.begin(), ns.end()) - ns.begin());
    double k = ks[i];
    if (i >= 1 && i < static_cast<int>(ks.size()) - 1) {
      const double a = ns[i - 1], b = ns[i], cc = ns[i + 1], den = a - 2 * b + cc;
      if (den < 0) k += kStep * std::min(0.5, std::max(-0.5, 0.5 * (a - cc) / den));
    }
    *nOut = static_cast<float>(ns[i]);
    const float kf = static_cast<float>(k);
    *kOut = *nOut >= kMinNcc && std::fabs(kf) < kMaxK - kStep ? kf : 0.0f;
  };
  fit(0, &out.kR, &out.nR);
  fit(2, &out.kB, &out.nB);
  return out;
}

float CaCornerShift(const CaFit& f, int w, int h) {
  const float wf = static_cast<float>(w), hf = static_cast<float>(h);
  return std::max(std::fabs(f.kR), std::fabs(f.kB)) * 0.5f * std::sqrt(wf * w + hf * h);
}

}  // namespace rawlens::mfsr::detail
